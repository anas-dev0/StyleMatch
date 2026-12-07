import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from lookalike.config import load_config
from lookalike.eval import run_hybrid
from lookalike.eval.harness import evaluate_embeddings

TYPES = ["Shirt", "Dress", "Shoe"]
COLOURS = ["Black", "White", "Red"]
PATTERNS = ["Solid", "Stripe"]


def make_catalogue(n_products: int = 30, seed: int = 0):
    """Products with 1-2 colour variants; embeddings and text loosely follow the attributes."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_products):
        t = TYPES[p % 3]
        for v in range(1 + p % 2):
            c, g = COLOURS[rng.integers(3)], PATTERNS[rng.integers(2)]
            rows.append(
                {
                    "article_id": 1000 + 10 * p + v,
                    "product_code": p,
                    "product_type_name": t,
                    "colour_group_name": c,
                    "graphical_appearance_name": g,
                    "detail_desc": f"{c.lower()} {t.lower()} {'striped' if g == 'Stripe' else ''}",
                }
            )
    subset = pd.DataFrame(rows)
    one_hot = pd.get_dummies(subset[["product_type_name", "colour_group_name"]]).to_numpy(float)
    image = one_hot + rng.normal(scale=0.3, size=one_hot.shape)
    text = one_hot + rng.normal(scale=0.5, size=one_hot.shape)
    codes = subset.product_code.unique()
    split_of = {c: ("test" if i % 3 else "train") for i, c in enumerate(codes)}
    splits = subset[["article_id", "product_code"]].assign(split=subset.product_code.map(split_of))
    return subset, splits, image, text


def write_inputs(tmp_path):
    subset, splits, image, text = make_catalogue()
    subset.to_parquet(tmp_path / "subset.parquet")
    splits.to_csv(tmp_path / "splits.csv", index=False)
    for name, emb in (("fashionclip", image), ("fashionclip_text_desc", text)):
        d = tmp_path / "emb" / name
        d.mkdir(parents=True)
        order = np.random.default_rng(1).permutation(len(subset))  # file order != subset order
        np.save(d / "embeddings.npy", emb[order].astype(np.float32))
        np.save(d / "ids.npy", subset.article_id.to_numpy()[order])
    return subset, splits, image


def small_cfg(tmp_path) -> dict:
    cfg = load_config("configs/eval/hybrid.yaml")
    cfg.update(
        subset_path=str(tmp_path / "subset.parquet"),
        splits_path=str(tmp_path / "splits.csv"),
        embeddings_root=str(tmp_path / "emb"),
        results_path=str(tmp_path / "out" / "hybrid.csv"),
        paired_path=str(tmp_path / "out" / "paired.csv"),
        eval_splits=["test"],
        candidates=20,
        n_boot=50,
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    return cfg


def test_image_only_system_equals_the_phase2_harness(tmp_path):
    subset, splits, image = write_inputs(tmp_path)
    cfg = small_cfg(tmp_path)
    cfg["systems"] = {"image": ["image"]}
    items = run_hybrid.split_items_with_text(subset, splits, "test", ["detail_desc"])
    got = run_hybrid.evaluate_split(items, cfg)["image"]
    rows = subset.set_index("article_id").index.get_indexer(items.article_id)
    expected = evaluate_embeddings(
        image[rows], image[rows], items, items, ks=(1, 5, 10), ndcg_k=10, map_k=10, threshold=2
    )
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], equal_nan=True, rtol=1e-5)


def test_cli_writes_results_and_paired_tables(tmp_path, monkeypatch):
    write_inputs(tmp_path)
    cfg = small_cfg(tmp_path)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_hybrid", "--config", str(path)])
    run_hybrid.main()

    results = pd.read_csv(tmp_path / "out" / "hybrid.csv")
    assert set(results.system) == set(cfg["systems"])
    assert results.loc[results.system == "image+attr_bm25", "circular"].all()
    assert not results.loc[results.system == "image+text+bm25", "circular"].any()
    ndcg = results[results.metric == "ndcg@10"].set_index("system")["mean"]
    assert ndcg.between(0, 1).all()
    paired = pd.read_csv(tmp_path / "out" / "paired.csv")
    assert set(paired.model) == set(cfg["systems"]) - {"image"}
    assert (paired.vs == "image").all()


@pytest.mark.parametrize("path", ["configs/eval/hybrid.yaml", "configs/eval/hybrid_notype.yaml"])
def test_hybrid_config_is_consistent(path):
    cfg = load_config(path)
    assert cfg["reference_system"] in cfg["systems"]
    for signals in cfg["systems"].values():
        assert set(signals) <= set(cfg["signals"])
    for system, vs in cfg.get("pairs", []):
        assert system in cfg["systems"] and vs in cfg["systems"]
    assert (
        cfg["relevance_threshold"]
        == load_config("configs/eval/baselines.yaml")["relevance_threshold"]
    )
    assert cfg["candidates"] >= max(*cfg["ks"], cfg["ndcg_k"], cfg["map_k"])
    # A dense text signal must use the captions its embeddings were made from.
    text_models = load_config("configs/embed/text.yaml")["models"]
    for spec in cfg["signals"].values():
        if spec["kind"] == "dense" and spec["model"] in text_models:
            made_with = text_models[spec["model"]]
            assert spec["fields"] == made_with["fields"]
            assert spec.get("strip_type_words", False) == made_with.get("strip_type_words", False)


def test_notype_ablation_cli_writes_the_extra_pairs(tmp_path, monkeypatch):
    subset, _, _ = write_inputs(tmp_path)
    # Stand-in "no type words" text embeddings: the real ones come from configs/embed/text.yaml.
    src, dst = tmp_path / "emb" / "fashionclip_text_desc", tmp_path / "emb"
    (dst / "fashionclip_text_desc_notype").mkdir()
    for f in ("embeddings.npy", "ids.npy"):
        (dst / "fashionclip_text_desc_notype" / f).write_bytes((src / f).read_bytes())
    cfg = small_cfg(tmp_path)
    notype = load_config("configs/eval/hybrid_notype.yaml")
    cfg.update(signals=notype["signals"], systems=notype["systems"], pairs=notype["pairs"])
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_hybrid", "--config", str(path)])
    run_hybrid.main()

    paired = pd.read_csv(tmp_path / "out" / "paired.csv")
    pairs = set(zip(paired.model, paired.vs, strict=True))
    assert {("text_notype", "text"), ("bm25_notype", "bm25")} <= pairs
    assert ("image+text_notype", "image+text") in pairs
    # In the fake data every description names its type, so BM25 must change without it.
    bm25 = paired[(paired.model == "bm25_notype") & (paired.vs == "bm25")]
    assert bm25["diff"].abs().iloc[0] > 0


def test_type_stripping_without_a_vocabulary_is_refused():
    spec = {"kind": "bm25", "fields": ["detail_desc"], "strip_type_words": True}
    with pytest.raises(ValueError):
        run_hybrid.signal_ranking(spec, pd.DataFrame(), np.zeros((0, 0), bool), 5, {})


def test_empty_captions_are_never_matched_by_the_text_signal(tmp_path):
    # 4 products, one item each. Items 0 and 1 have no description, so their text vectors are
    # identical (cosine 1). Without the fix they would be each other's top text match.
    items = pd.DataFrame(
        {
            "article_id": [1, 2, 3, 4],
            "product_code": [10, 20, 30, 40],
            "detail_desc": [None, "  ", "red dress", "blue dress"],
        }
    )
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    d = tmp_path / "text_model"
    d.mkdir()
    np.save(d / "embeddings.npy", emb)
    np.save(d / "ids.npy", items.article_id.to_numpy())
    spec = {"kind": "dense", "model": "text_model", "fields": ["detail_desc"]}
    exclude = np.eye(4, dtype=bool)  # own product
    ranked = run_hybrid.signal_ranking(spec, items, exclude, 3, {"embeddings_root": tmp_path})

    assert (ranked[0] == -1).all() and (ranked[1] == -1).all()  # empty query: no results
    assert set(ranked[2][ranked[2] >= 0]) == {3}  # never returns items 0 or 1
    assert set(ranked[3][ranked[3] >= 0]) == {2}


def test_text_signal_fields_match_the_text_embedding_config():
    hybrid = load_config("configs/eval/hybrid.yaml")["signals"]["text"]
    text = load_config("configs/embed/text.yaml")["models"][hybrid["model"]]
    assert hybrid["fields"] == text["fields"]


def test_unknown_signal_kind_is_rejected():
    with pytest.raises(ValueError):
        run_hybrid.signal_ranking({"kind": "magic"}, pd.DataFrame(), np.zeros((0, 0), bool), 5, {})
