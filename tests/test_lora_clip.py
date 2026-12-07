"""End-to-end smoke test of training, resume and extraction on a tiny random CLIP (CPU)."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")
from PIL import Image  # noqa: E402

from lookalike.config import load_config  # noqa: E402
from lookalike.data.subset import image_path  # noqa: E402
from lookalike.train import lora_clip  # noqa: E402

SIZE = 32


def tiny_clip(path):
    vision = transformers.CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=SIZE,
        patch_size=8,
        projection_dim=16,
    )
    torch.manual_seed(0)
    transformers.CLIPVisionModelWithProjection(vision).save_pretrained(path)
    transformers.CLIPImageProcessor(
        size={"shortest_edge": SIZE}, crop_size={"height": SIZE, "width": SIZE}
    ).save_pretrained(path)


def make_data(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for g in range(6):  # 6 groups x 4 items in train, 3 per group in val (>= 11 for top-10)
        for v in range(7):
            aid = 100000 + 10 * g + v
            rows.append(
                {
                    "article_id": aid,
                    "product_code": 1000 + 10 * g + v,
                    "product_type_name": f"T{g % 3}",
                    "colour_group_name": ["Black", "Red"][g // 3],
                    "graphical_appearance_name": "Solid",
                    "split": "val" if v >= 4 else "train",
                }
            )
            p = image_path(tmp_path / "images", aid)
            p.parent.mkdir(parents=True, exist_ok=True)
            colour = (40 * g, 200 - 30 * g, 100)
            noise = rng.integers(0, 30, size=(48, 40, 3))
            Image.fromarray((np.array(colour) + noise).clip(0, 255).astype("uint8")).save(p)
    df = pd.DataFrame(rows)
    df.drop(columns="split").to_parquet(tmp_path / "subset.parquet")
    df[["article_id", "product_code", "split"]].to_csv(tmp_path / "splits.csv", index=False)


def run_train(tmp_path, monkeypatch, epochs):
    cfg = load_config("configs/train/e1.yaml")
    cfg.update(
        subset_path=str(tmp_path / "subset.parquet"),
        splits_path=str(tmp_path / "splits.csv"),
        images_dir=str(tmp_path / "images"),
        out_dir=str(tmp_path / "e1"),
        base={"hf_id": str(tmp_path / "base"), "revision": "local"},
        epochs=epochs,
        groups_per_batch=3,
        items_per_group=2,
        image_size=SIZE,
        num_workers=0,
        eval_batch_size=8,
        log_every=1,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(path), "--smoke"])
    lora_clip.main()
    return tmp_path / "e1_smoke"


def test_train_resume_and_extract(tmp_path, monkeypatch):
    tiny_clip(tmp_path / "base")
    make_data(tmp_path)

    out = run_train(tmp_path, monkeypatch, epochs=1)
    hist = pd.read_csv(out / "history.csv")
    assert list(hist.epoch) == [0, 1]  # epoch 0 = frozen model, before any update
    assert np.isfinite(hist.loc[1, "train_loss"])

    out = run_train(tmp_path, monkeypatch, epochs=2)  # same command, more epochs: resumes
    hist = pd.read_csv(out / "history.csv")
    assert list(hist.epoch) == [0, 1, 2]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["best_epoch"] in (0, 1, 2)
    assert (out / "best" / "adapter_config.json").exists()

    from lookalike.embed.models import ImageEncoder

    spec = {"hf_id": str(tmp_path / "base"), "revision": "local", "kind": "clip_lora"}
    imgs = [Image.new("RGB", (40, 48), (200, 10, 10)), Image.new("RGB", (40, 48), (0, 90, 200))]
    tuned = ImageEncoder({**spec, "adapter": str(out / "best")}, device="cpu").encode(imgs)
    assert tuned.shape == (2, 16)


def test_fresh_adapter_equals_base_model(tmp_path):
    """LoRA starts as an identity: before training, the merged model is the base model."""
    from peft import LoraConfig, get_peft_model

    from lookalike.embed.models import ImageEncoder

    tiny_clip(tmp_path / "base")
    base = transformers.CLIPVisionModelWithProjection.from_pretrained(tmp_path / "base")
    get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj", "v_proj"])).save_pretrained(
        tmp_path / "adapter"
    )
    spec = {"hf_id": str(tmp_path / "base"), "revision": "local", "kind": "clip_lora"}
    img = [Image.new("RGB", (40, 48), (120, 60, 30))]
    tuned = ImageEncoder({**spec, "adapter": str(tmp_path / "adapter")}, device="cpu").encode(img)

    fresh = transformers.CLIPVisionModelWithProjection.from_pretrained(tmp_path / "base").eval()
    proc = transformers.CLIPImageProcessor.from_pretrained(tmp_path / "base")
    with torch.inference_mode():
        ref = fresh(**proc(images=img, return_tensors="pt")).image_embeds.numpy()
    np.testing.assert_allclose(tuned, ref, atol=1e-5)
