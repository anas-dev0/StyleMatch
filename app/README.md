# LookAlike search app

Two searches:
- **Text search.** Type a description, get the closest catalogue photos. FashionCLIP (text
  tower) -> Qdrant (original FashionCLIP image vectors + item fields, optional type/colour
  filter) -> FastAPI -> plain HTML page.
- **More like this.** Click the button on a result to get the items that look most like it,
  using the fine-tuned **E1b** image vectors (Phase 5). E1b changed only the image tower, so it
  is used for photo-to-photo search only (DECISIONS.md D37). If the E1b vectors were not
  exported, the button is hidden and text search works as before.

Data is derived from H&M images (non-commercial / academic licence): keep `app_data/` local.

## One-time data preparation
1. On Kaggle, with `artifacts/embeddings/fashionclip` and `artifacts/embeddings/fashionclip_lora_e1b`
   present (made by `lookalike.embed.extract` with configs/embed/baselines.yaml and lora.yaml):
   `python -m app.tools.export_assets --config configs/app/app.yaml --out /kaggle/working/app_data`
   then zip and download it; extract to e.g. `C:\lookalike_data\app_data`. The folder now also
   holds `lookalike_embeddings.npy` (the E1b vectors, about 37 MB).
2. Point the app at it: `$env:LOOKALIKE_DATA_DIR="C:\lookalike_data\app_data"`
   (and `$env:HF_HOME="C:\lookalike_data\hf_cache"` to keep the model cache off OneDrive).

## Vector database
Option A, embedded (no server): nothing to start.
Option B, Qdrant server in Docker:
```
docker run -d --name qdrant -p 6333:6333 -v C:\lookalike_data\qdrant_storage:/qdrant/storage qdrant/qdrant
$env:LOOKALIKE_QDRANT_URL="http://localhost:6333"
```
Load the vectors into two collections, `fashion_items` (text search) and `fashion_items_e1b`
(More like this). Rerun any time; add `--recreate` to start from empty:
```
python -m app.tools.ingest
```

## Run
From the repo root, in an environment with torch + transformers + the `app` group:
```
python -m app --data-dir C:\lookalike_data\app_data --hf-home C:\lookalike_data\hf_cache
```
Open http://127.0.0.1:8000. API docs at /docs. Endpoints:
- `POST /search` (`query`, optional `k`, `product_type`, `colour`)
- `GET /similar/{article_id}` (optional `k`, `product_type`, `colour`; the item itself is left out)
- `GET /facets`
- `GET /health` (also says which look-alike model is loaded, or null)
