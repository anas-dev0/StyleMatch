"""The HTTP API. Results carry image URLs; the browser fetches the images from /thumbs/...

`store` is a vector store (QdrantStore or BruteForceStore) and `encoder` is anything with
`.encode(text) -> vector`, so tests can plug in fakes.

Two searches, two vector spaces:
- `POST /search` (text -> photos): the text goes through FashionCLIP's text tower and is compared
  with the *original* FashionCLIP image vectors (`store`). Those two towers were trained together.
- `GET /similar/{article_id}` (photo -> photos, "More like this"): the item's vector from the
  *fine-tuned* E1b image tower (`lookalike_store`) is compared with every other E1b vector. E1b only
  changed the image tower, so its vectors are not used for text queries (DECISIONS.md D37).
"""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


def thumbnail_url(article_id: int) -> str:
    """Where the browser can fetch an item's thumbnail. The only place that knows the URL scheme,
    so moving images to MinIO/S3 later means changing this one function."""
    return f"/thumbs/{article_id:010d}.jpg"


class SearchRequest(BaseModel):
    query: str = Field(max_length=200)
    k: int | None = Field(default=None, ge=1)
    product_type: str | None = Field(default=None, max_length=100)  # exact match, see /facets
    colour: str | None = Field(default=None, max_length=100)

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be empty")
        return value


class SearchResult(BaseModel):
    rank: int
    article_id: int
    score: float
    name: str
    product_type: str
    colour: str
    description: str
    image_url: str


class SearchResponse(BaseModel):
    query: str
    took_ms: float
    results: list[SearchResult]


class SimilarResponse(BaseModel):
    article_id: int  # the item whose look-alikes these are
    model: str  # which vectors were used, e.g. fashionclip_lora_e1b
    took_ms: float
    results: list[SearchResult]


def to_results(hits) -> list[SearchResult]:
    return [
        SearchResult(
            rank=rank,
            article_id=hit.article_id,
            score=round(hit.score, 4),
            name=hit.name,
            product_type=hit.product_type,
            colour=hit.colour,
            description=hit.description,
            image_url=thumbnail_url(hit.article_id),
        )
        for rank, hit in enumerate(hits, start=1)
    ]


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def create_app(
    store,
    encoder,
    thumbs_dir: str | Path,
    *,
    default_k: int = 12,
    max_k: int = 50,
    min_score: float | None = None,
    frontend_dir: str | Path = FRONTEND_DIR,
    lookalike_store=None,
    lookalike_model: str = "fashionclip_lora_e1b",
) -> FastAPI:
    """`min_score`: text-search results whose cosine score is below it are dropped, so a query
    unrelated to the catalogue returns nothing instead of the "least bad" items. None keeps
    everything. It was chosen on text-to-image scores (D19), so `/similar` does not use it.

    `lookalike_store`: a store of fine-tuned image vectors for `/similar`. None turns it off
    (the endpoint answers 503 and the page hides the button)."""
    app = FastAPI(title="LookAlike search")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "n_items": len(store),
            "lookalike_model": lookalike_model if lookalike_store is not None else None,
        }

    @app.get("/facets")
    def facets() -> dict[str, list[str]]:
        """Values the frontend offers in its filter dropdowns."""
        return store.facets()

    # A plain `def` (not `async def`): encoding blocks, so FastAPI runs it in a worker thread
    # and other requests are not frozen while one query is being encoded.
    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        k = min(req.k or default_k, max_k)
        hits = store.search(
            encoder.encode(req.query), k, product_type=req.product_type, colour=req.colour
        )
        if min_score is not None:
            hits = [hit for hit in hits if hit.score >= min_score]
        return SearchResponse(query=req.query, took_ms=elapsed_ms(start), results=to_results(hits))

    @app.get("/similar/{article_id}", response_model=SimilarResponse)
    def similar(
        article_id: int,
        k: int | None = Query(default=None, ge=1),
        product_type: str | None = Query(default=None, max_length=100),
        colour: str | None = Query(default=None, max_length=100),
    ) -> SimilarResponse:
        """Items that look like `article_id`, best first, the item itself left out."""
        if lookalike_store is None:
            raise HTTPException(503, "look-alike vectors not loaded (see app/README.md)")
        start = time.perf_counter()
        query_vec = lookalike_store.vector(article_id)
        if query_vec is None:
            raise HTTPException(404, f"article {article_id} is not in the index")
        k = min(k or default_k, max_k)
        # Ask for one extra: the item is its own best match (cosine 1) and is then dropped.
        hits = lookalike_store.search(query_vec, k + 1, product_type=product_type, colour=colour)
        hits = [hit for hit in hits if hit.article_id != article_id][:k]
        return SimilarResponse(
            article_id=article_id,
            model=lookalike_model,
            took_ms=elapsed_ms(start),
            results=to_results(hits),
        )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(Path(frontend_dir) / "index.html")

    app.mount("/thumbs", StaticFiles(directory=str(thumbs_dir)), name="thumbs")
    return app
