"""Resumable text-embedding extraction with a CLIP-family text tower (DECISIONS.md D20).

Each item gets one caption built from configured columns (default: `detail_desc` only). The
caption is embedded with `get_text_features`, so the vector lives in the same space as the
image vectors of the same model. Output layout matches image extraction:
<out_root>/<name>/{embeddings.npy, ids.npy, meta.json}.

    python -m lookalike.embed.text --config configs/embed/text.yaml --model fashionclip_text_desc
    (add --limit 64 for a smoke test on the first 64 items)
"""

import argparse
import json
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from lookalike.config import load_config
from lookalike.embed.extract import run_extraction

WORD_RE = re.compile(r"[A-Za-z0-9]+")
# Common description words that name a product type without using its catalogue name
# (e.g. jeans are type "Trousers"). Hand-picked, so the removal is approximate (D28).
TYPE_SYNONYMS = ("jeans", "jumper", "joggers", "chinos", "tee", "trainers", "vest")


def type_words(type_names: Iterable, extra: Iterable[str] = TYPE_SYNONYMS) -> frozenset[str]:
    """Words that name a garment type, for the "type-name" ablation (D28).

    Only the last word of each type name is taken ("Vest top" -> "top", "Long John" -> "john"),
    so describing words such as "long" or "flat" are kept. "a/b" names give both heads
    ("Hat/beanie" -> "hat", "beanie"). Each word also gets its plural forms (+s, +es).
    """
    heads = set(extra)
    for name in type_names:
        if not isinstance(name, str):
            continue
        for part in name.split("/"):
            words = WORD_RE.findall(part.lower())
            if words:
                heads.add(words[-1])
    return frozenset(w + suffix for w in heads for suffix in ("", "s", "es"))


def strip_words(text: str, words: frozenset[str]) -> str:
    """Remove whole words (case-insensitive) that are in `words`, then tidy the spaces."""
    if not words or not text:
        return text
    out = WORD_RE.sub(lambda m: "" if m.group(0).lower() in words else m.group(0), text)
    return re.sub(r"\s+", " ", out).strip()


def build_caption(row: pd.Series, fields: list[str], sep: str = ". ") -> str:
    """Join the non-missing, non-blank values of `fields` in order. Missing everything -> ''."""
    parts = []
    for field in fields:
        value = row.get(field)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            parts.append(text)
    return sep.join(parts)


def build_captions(
    df: pd.DataFrame, fields: list[str], drop_words: frozenset[str] = frozenset()
) -> list[str]:
    """One caption per row. With `drop_words`, those words are removed from each caption."""
    missing = [f for f in fields if f not in df.columns]
    if missing:
        raise KeyError(f"caption fields not in the data: {missing}")
    return [strip_words(build_caption(row, fields), drop_words) for _, row in df.iterrows()]


class TextEncoder:
    """CLIP text tower. torch/transformers are imported here so the module imports without them."""

    max_length = 77  # CLIP's context length; longer captions are truncated

    def __init__(self, spec: dict, device: str | None = None):
        import torch
        import transformers
        from transformers import AutoTokenizer, CLIPModel

        from lookalike.embed.models import resolve_revision

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device == "cuda"  # fp16 on GPU; T4 has no bf16

        revision = resolve_revision(spec["hf_id"], spec.get("revision"))
        self.tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"], revision=revision)
        model = CLIPModel.from_pretrained(spec["hf_id"], revision=revision).eval().to(self.device)
        self.model = model.half() if self.half else model
        self.meta = {
            "hf_id": spec["hf_id"],
            "kind": "clip_text",
            "commit_hash": revision,
            "revision_pinned_in_config": bool(spec.get("revision")),
            "device": self.device,
            "fp16": self.half,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def encode(self, texts: list[str]) -> np.ndarray:
        """list of captions -> float32 array (len(texts), dim)."""
        torch = self.torch
        tokens = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            out = self.model.get_text_features(**tokens)
        out = out if torch.is_tensor(out) else out.pooler_output
        return out.float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache text embeddings.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="a key under `models:` in the config")
    parser.add_argument("--limit", type=int, default=None, help="smoke test on the first N items")
    args = parser.parse_args()
    cfg = load_config(args.config)
    spec = cfg["models"][args.model]

    subset = pd.read_parquet(cfg["subset_path"])
    # Built from every type in the subset (before --limit), so a smoke test strips the same words.
    drop = type_words(subset["product_type_name"]) if spec.get("strip_type_words") else frozenset()
    if args.limit:
        subset = subset.iloc[: args.limit]
    ids = subset["article_id"].to_numpy()
    captions = build_captions(subset, spec["fields"], drop)
    caption_of = dict(zip(ids, captions, strict=True))
    n_empty = sum(1 for c in caption_of.values() if not c)
    print(f"{len(ids)} captions from {spec['fields']}; {n_empty} are empty")
    if drop:
        original = build_captions(subset, spec["fields"])
        changed = sum(a != b for a, b in zip(original, captions, strict=True))
        print(f"type words removed ({len(drop)} forms); {changed} of {len(ids)} captions changed")
        print("removed words (+ plurals):", " ".join(sorted(w for w in drop if w + "s" in drop)))

    out_root = cfg["out_root"] + ("_smoke" if args.limit else "")
    out_dir = Path(out_root) / args.model
    encoder = TextEncoder(spec)
    batch_size = cfg["batch_size"]

    def encode(batch_ids: np.ndarray) -> np.ndarray:
        texts = [caption_of[a] for a in batch_ids]
        parts = [
            encoder.encode(texts[s : s + batch_size]) for s in range(0, len(texts), batch_size)
        ]
        return np.concatenate(parts)

    emb = run_extraction(ids, encode, out_dir, cfg["shard_size"])
    np.save(out_dir / "embeddings.npy", emb)
    np.save(out_dir / "ids.npy", ids.astype(np.int64))
    meta = {
        **encoder.meta,
        "fields": spec["fields"],
        "strip_type_words": bool(drop),
        "n_items": int(len(ids)),
        "n_empty_captions": int(n_empty),
        "dim": int(emb.shape[1]),
        "date": date.today().isoformat(),
        "smoke_test": bool(args.limit),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{args.model}: {emb.shape} saved to {out_dir}")


if __name__ == "__main__":
    main()
