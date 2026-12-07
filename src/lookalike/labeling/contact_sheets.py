"""Contact sheets for gold-set judging (PLAN.md section 7, DECISIONS.md D30).

    python -m lookalike.labeling.contact_sheets --config configs/eval/gold_pool.yaml

One JPEG per query and part: the QUERY photo large on the left, numbered candidate tiles on the
right (tile numbers from the pool CSV, which are already shuffled). A query with more candidates
than `tiles_per_sheet` gets several sheets (part 1, 2, ...); each repeats the query photo.
With `sheets_round: N` in the config, only the candidates added in round N of an extended pool
are drawn (DECISIONS.md D36), so already-judged tiles are not shown again.
The sheets contain H&M images: keep them out of git (write them under data/ or /kaggle/working).
"""

import argparse
from pathlib import Path

import pandas as pd

from lookalike.config import load_config
from lookalike.data.subset import image_path


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument
        return ImageFont.load_default()


def fit_tile(img, px: int):
    """`img` scaled to fit a px x px white square, centred, aspect ratio kept."""
    from PIL import Image

    img = img.convert("RGB")
    img.thumbnail((px, px))
    tile = Image.new("RGB", (px, px), "white")
    tile.paste(img, ((px - img.width) // 2, (px - img.height) // 2))
    return tile


def render_sheet(query_img, tiles: list[tuple[int, object]], tile_px: int, cols: int, title: str):
    """QUERY (2 x tile size) on the left, tiles in a grid on the right, numbers in red boxes.

    `tiles`: [(tile_number, PIL image or None)]; None draws a grey "missing" tile.
    """
    from PIL import Image, ImageDraw

    gap, header = 8, 36
    rows = max(1, -(-len(tiles) // cols))
    q_px = 2 * tile_px
    width = gap + q_px + 2 * gap + cols * (tile_px + gap)
    height = header + gap + max(q_px + 30, rows * (tile_px + gap))
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    label_font, small = _font(max(14, tile_px // 8)), _font(18)

    draw.text((gap, 8), title, fill="black", font=small)
    sheet.paste(fit_tile(query_img, q_px), (gap, header + gap))
    draw.rectangle(
        [gap, header + gap, gap + q_px - 1, header + gap + q_px - 1], outline="blue", width=4
    )
    draw.text((gap, header + gap + q_px + 4), "QUERY", fill="blue", font=small)

    x0 = gap + q_px + 2 * gap
    for i, (number, img) in enumerate(tiles):
        x = x0 + (i % cols) * (tile_px + gap)
        y = header + gap + (i // cols) * (tile_px + gap)
        if img is None:
            draw.rectangle([x, y, x + tile_px - 1, y + tile_px - 1], fill=(200, 200, 200))
            draw.text((x + 10, y + tile_px // 2), "missing", fill="black", font=small)
        else:
            sheet.paste(fit_tile(img, tile_px), (x, y))
        draw.rectangle([x, y, x + tile_px - 1, y + tile_px - 1], outline=(160, 160, 160))
        box = label_font.getbbox(str(number))
        draw.rectangle([x, y, x + box[2] + 10, y + box[3] + 8], fill="red")
        draw.text((x + 5, y + 2), str(number), fill="white", font=label_font)
    return sheet


def sheet_parts(tiles: list[int], per_sheet: int) -> list[list[int]]:
    """Tile numbers split into consecutive sheets of at most `per_sheet`."""
    ordered = sorted(tiles)
    return [ordered[i : i + per_sheet] for i in range(0, len(ordered), per_sheet)]


def _open(images_dir, article_id: int):
    from PIL import Image

    path = image_path(images_dir, article_id)
    if not Path(path).exists():
        return None
    with Image.open(path) as img:
        return img.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render gold-set contact sheets.")
    parser.add_argument("--config", required=True)
    cfg = load_config(parser.parse_args().config)

    pool = pd.read_csv(cfg["pool_path"])
    suffix = ""
    if cfg.get("sheets_round"):  # an extended pool: draw only the candidates added in that round
        pool = pool[pool["round"] == cfg["sheets_round"]]
        suffix = f"_r{cfg['sheets_round']}"
    out_dir = Path(cfg["sheets_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet, px, cols = cfg["tiles_per_sheet"], cfg["tile_px"], cfg["tile_cols"]

    n_sheets = 0
    queries = pool[["query_index", "query_id"]].drop_duplicates().sort_values("query_index")
    for q_index, qid in queries.itertuples(index=False):
        cands = pool[pool.query_id == qid].set_index("tile")["candidate_id"]
        query_img = _open(cfg["images_dir"], qid)
        if query_img is None:
            raise FileNotFoundError(f"query image missing for {qid}")
        parts = sheet_parts(list(cands.index), per_sheet)
        for p, tile_numbers in enumerate(parts, start=1):
            tiles = [(t, _open(cfg["images_dir"], int(cands[t]))) for t in tile_numbers]
            title = f"Query {q_index:03d} (id {qid}){suffix} - sheet {p}/{len(parts)}"
            sheet = render_sheet(query_img, tiles, px, cols, title)
            sheet.save(out_dir / f"q{q_index:03d}_{qid}{suffix}_part{p}.jpg", quality=90)
            n_sheets += 1
    print(f"{n_sheets} sheets for {len(queries)} queries written to {out_dir}")


if __name__ == "__main__":
    main()
