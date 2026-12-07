"""LoRA fine-tuning of FashionCLIP's vision tower (PLAN.md Phase 5, DECISIONS.md D33-D34).

    python -m lookalike.train.lora_clip --config configs/train/e1.yaml
    python -m lookalike.train.lora_clip --config configs/train/e1.yaml --smoke

Loop per epoch: P x K batches of grade-3 attribute groups from the `train` split -> SupCon loss
-> AdamW on the LoRA weights only. After every epoch (and once before training, "epoch 0"):
embed the `val` split, score proxy nDCG@10, save a resumable checkpoint in `out_dir/last/`, and
the adapter of the best epoch in `out_dir/best/`. Rerunning the same command resumes after the
last finished epoch. `--smoke` runs 3 steps per epoch on a small slice to test the plumbing.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from lookalike.config import load_config
from lookalike.data.subset import image_path
from lookalike.embed.models import resolve_revision
from lookalike.eval.run_baselines import evaluate_split, split_items
from lookalike.train.groups import group_summary, training_groups
from lookalike.train.sampler import pk_batches

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_transforms(size: int, crop_scale):
    """Train: random resized crop + flip. Eval: resize + centre crop, as CLIP's processor."""
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)]
    bicubic = T.InterpolationMode.BICUBIC
    train = T.Compose(
        [
            T.RandomResizedCrop(size, scale=tuple(crop_scale), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            *norm,
        ]
    )
    evaluate = T.Compose([T.Resize(size, interpolation=bicubic), T.CenterCrop(size), *norm])
    return train, evaluate


class ImageDataset:
    """article ids -> transformed image tensors (a torch map-style dataset)."""

    def __init__(self, article_ids, images_dir, transform, draft_px: int):
        self.ids = np.asarray(article_ids)
        self.images_dir = images_dir
        self.transform = transform
        self.draft_px = draft_px

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(image_path(self.images_dir, int(self.ids[i]))) as img:
            img.draft("RGB", (self.draft_px, self.draft_px))  # fast JPEG decode at reduced size
            return self.transform(img.convert("RGB"))


def build_model(cfg: dict, device: str):
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPVisionModelWithProjection

    revision = resolve_revision(cfg["base"]["hf_id"], cfg["base"].get("revision"))
    base = CLIPVisionModelWithProjection.from_pretrained(cfg["base"]["hf_id"], revision=revision)
    lora = cfg["lora"]
    config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=list(lora["target_modules"]),
        bias="none",
    )
    model = get_peft_model(base, config).to(device)
    return model, revision


def embed(model, loader, device: str, half: bool) -> np.ndarray:
    import torch

    model.eval()
    parts = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        for x in loader:
            parts.append(model(pixel_values=x.to(device)).image_embeds.float().cpu().numpy())
    return np.concatenate(parts)


def score_val(model, val_items, val_loader, device, half, cfg) -> float:
    emb = embed(model, val_loader, device, half)
    per_query = evaluate_split(emb, val_items, cfg)
    return float(np.nanmean(per_query[f"ndcg@{cfg['ndcg_k']}"]))


def save_checkpoint(path: Path, model, state: dict) -> None:
    """Trainable (LoRA) weights + optimiser/scheduler/scaler state, written then renamed."""
    import torch
    from peft import get_peft_model_state_dict

    path.mkdir(parents=True, exist_ok=True)
    tmp = path / "state.tmp.pt"
    torch.save({**state, "lora": get_peft_model_state_dict(model)}, tmp)
    tmp.replace(path / "state.pt")


def _mlflow(cfg):
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["mlflow_experiment"])
    return mlflow


def main() -> None:
    import torch
    from peft import set_peft_model_state_dict
    from transformers import get_cosine_schedule_with_warmup

    from lookalike.train.losses import supcon_loss

    parser = argparse.ArgumentParser(description="LoRA fine-tuning of FashionCLIP (vision).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="3 steps/epoch on a small slice")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["out_dir"] + ("_smoke" if args.smoke else ""))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda"  # fp16 autocast + GradScaler on T4 (no bf16)

    subset = pd.read_parquet(cfg["subset_path"])
    splits = pd.read_csv(cfg["splits_path"])
    train_items, labels = training_groups(split_items(subset, splits, "train"))
    val_items = split_items(subset, splits, cfg["eval_split"])
    if args.smoke:
        val_items = val_items.iloc[:256].reset_index(drop=True)
    stats = group_summary(labels)
    print(f"train: {stats}; val ({cfg['eval_split']}): {len(val_items)} items, device {device}")

    train_tf, eval_tf = build_transforms(cfg["image_size"], cfg["crop_scale"])
    draft = 2 * cfg["image_size"]
    train_ds = ImageDataset(train_items["article_id"], cfg["images_dir"], train_tf, draft)
    val_ds = ImageDataset(val_items["article_id"], cfg["images_dir"], eval_tf, draft)
    loader_kw = {"num_workers": cfg["num_workers"], "pin_memory": half}
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg["eval_batch_size"], **loader_kw)

    model, revision = build_model(cfg, device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_train:,} of {n_all:,} ({100 * n_train / n_all:.2f}%)")

    p, k = cfg["groups_per_batch"], cfg["items_per_group"]
    first = pk_batches(labels, p, k, cfg["seed"], 1)
    coverage = len({i for b in first for i in b}) / len(labels)
    print(f"{len(first)} batches of {p}x{k} per epoch; they use {coverage:.0%} of train items")
    stats["epoch_coverage"] = round(coverage, 3)
    steps_per_epoch = 3 if args.smoke else len(first)
    total_steps = steps_per_epoch * cfg["epochs"]
    trainable = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    state = {"epoch": 0, "step": 0, "best_ndcg": -1.0, "best_epoch": None, "history": []}
    last = out_dir / "last" / "state.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        set_peft_model_state_dict(model, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        state = {key: saved[key] for key in state} | {"mlflow_run_id": saved.get("mlflow_run_id")}
        print(f"resumed after epoch {state['epoch']} (best val nDCG {state['best_ndcg']:.4f})")

    mlflow = _mlflow(cfg)
    run = None
    if mlflow is not None:
        run = mlflow.start_run(run_id=state.get("mlflow_run_id"), run_name=out_dir.name)
        state["mlflow_run_id"] = run.info.run_id
        if state["epoch"] == 0:
            mlflow.log_params(
                {"base": cfg["base"]["hf_id"], "base_revision": revision, **stats,
                 "lora_r": cfg["lora"]["r"], "lora_alpha": cfg["lora"]["alpha"],
                 "lora_dropout": cfg["lora"]["dropout"], "P": p, "K": k,
                 "temperature": cfg["temperature"], "lr": cfg["lr"], "epochs": cfg["epochs"],
                 "weight_decay": cfg["weight_decay"], "seed": cfg["seed"],
                 "trainable_params": n_train, "smoke": args.smoke}
            )  # fmt: skip

    def end_of_epoch(epoch: int, train_loss: float) -> None:
        ndcg = score_val(model, val_items, val_loader, device, half, cfg)
        row = {"epoch": epoch, "train_loss": train_loss, "val_ndcg@10": ndcg}
        state["history"].append(row)
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val proxy nDCG@10 {ndcg:.4f}")
        if mlflow is not None:
            mlflow.log_metric("val_ndcg_at_10", ndcg, step=epoch)
            if not np.isnan(train_loss):
                mlflow.log_metric("train_loss_epoch", train_loss, step=epoch)
        if ndcg > state["best_ndcg"]:
            state["best_ndcg"], state["best_epoch"] = ndcg, epoch
            model.save_pretrained(out_dir / "best")
        state["epoch"] = epoch
        save_checkpoint(
            out_dir / "last",
            model,
            {**state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "scaler": scaler.state_dict()},
        )  # fmt: skip
        pd.DataFrame(state["history"]).to_csv(out_dir / "history.csv", index=False)

    if state["epoch"] == 0 and not state["history"]:
        end_of_epoch(0, float("nan"))  # LoRA starts as identity: this is frozen FashionCLIP

    for epoch in range(state["epoch"] + 1, cfg["epochs"] + 1):
        batches = pk_batches(labels, p, k, cfg["seed"], epoch)[:steps_per_epoch]
        loader = torch.utils.data.DataLoader(train_ds, batch_sampler=batches, **loader_kw)
        label_t = torch.tensor(np.array(labels), device=device)
        model.train()
        losses, t0 = [], time.time()
        for i, (x, idx) in enumerate(zip(loader, batches, strict=True), start=1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                emb = model(pixel_values=x.to(device, non_blocking=True)).image_embeds
            loss = supcon_loss(emb, label_t[idx], cfg["temperature"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state["step"] += 1
            losses.append(loss.item())
            if i % cfg["log_every"] == 0 or i == len(batches):
                rate = i / (time.time() - t0)
                print(f"  epoch {epoch} step {i}/{len(batches)} loss {np.mean(losses[-10:]):.4f} "
                      f"({rate:.2f} steps/s)", flush=True)  # fmt: skip
                if mlflow is not None:
                    mlflow.log_metric("train_loss", float(loss.item()), step=state["step"])
        end_of_epoch(epoch, float(np.mean(losses)))

    meta = {
        "base": cfg["base"]["hf_id"],
        "base_revision": revision,
        "best_epoch": state["best_epoch"],
        "best_val_ndcg@10": state["best_ndcg"],
        "frozen_val_ndcg@10": state["history"][0]["val_ndcg@10"],
        "mlflow_run_id": state.get("mlflow_run_id"),
        "date": date.today().isoformat(),
        "smoke": args.smoke,
        **stats,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if run is not None:
        mlflow.log_metric("best_val_ndcg_at_10", state["best_ndcg"])
        mlflow.end_run()
    print(f"best epoch {state['best_epoch']}: val nDCG@10 {state['best_ndcg']:.4f} "
          f"(frozen {meta['frozen_val_ndcg@10']:.4f}); adapter in {out_dir / 'best'}")  # fmt: skip


if __name__ == "__main__":
    main()
