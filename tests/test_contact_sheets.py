import sys

import pandas as pd
import pytest
import yaml

from lookalike.config import load_config
from lookalike.data.subset import image_path
from lookalike.labeling import contact_sheets as cs

Image = pytest.importorskip("PIL.Image")


def test_sheet_parts_split_in_order():
    assert cs.sheet_parts([5, 1, 3, 2, 4], 2) == [[1, 2], [3, 4], [5]]
    assert cs.sheet_parts([1], 20) == [[1]]


def test_fit_tile_keeps_aspect_and_size():
    tile = cs.fit_tile(Image.new("RGB", (100, 300), "red"), 60)
    assert tile.size == (60, 60)
    assert tile.getpixel((0, 30)) == (255, 255, 255)  # white padding at the side
    assert tile.getpixel((30, 30))[0] > 200  # red product in the middle


def test_render_sheet_size_and_missing_tile():
    q = Image.new("RGB", (50, 80), "blue")
    tiles = [(1, Image.new("RGB", (40, 40), "green")), (2, None), (3, q)]
    sheet = cs.render_sheet(q, tiles, tile_px=50, cols=2, title="test")
    assert sheet.width == 8 + 100 + 16 + 2 * (50 + 8)
    assert sheet.height >= 2 * (50 + 8)


def test_cli_writes_one_sheet_per_part(tmp_path, monkeypatch):
    images = tmp_path / "images"
    ids = [1001, 1002, 1003, 1004]
    for i, aid in enumerate(ids):
        path = image_path(images, aid)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (30, 40), (60 * i, 0, 0)).save(path)
    pool = pd.DataFrame(
        {
            "query_index": [1, 1, 1, 2],
            "query_id": [1001, 1001, 1001, 1004],
            "candidate_id": [1002, 1003, 9999, 1001],  # 9999 has no image: drawn as missing
            "tile": [2, 1, 3, 1],
            "best_rank": [1, 1, 2, 1],
            "systems": ["a", "a", "b", "a"],
        }
    )
    pool.to_csv(tmp_path / "pool.csv", index=False)
    cfg = load_config("configs/eval/gold_pool.yaml")
    cfg.update(
        pool_path=str(tmp_path / "pool.csv"),
        images_dir=str(images),
        sheets_dir=str(tmp_path / "sheets"),
        tiles_per_sheet=2,
        tile_px=40,
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["contact_sheets", "--config", str(path)])
    cs.main()

    names = sorted(p.name for p in (tmp_path / "sheets").iterdir())
    assert names == ["q001_1001_part1.jpg", "q001_1001_part2.jpg", "q002_1004_part1.jpg"]

    # Round 2 of an extended pool: only the new tiles are drawn, in separately named files.
    pool.assign(round=[1, 2, 1, 1]).to_csv(tmp_path / "pool.csv", index=False)
    cfg.update(sheets_dir=str(tmp_path / "sheets_r2"), sheets_round=2)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cs.main()
    assert [p.name for p in (tmp_path / "sheets_r2").iterdir()] == ["q001_1001_r2_part1.jpg"]
