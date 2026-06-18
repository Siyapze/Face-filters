from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
STICKERS_DIR = FRONTEND_DIR / "stickers"

app = FastAPI(
    title="Face Filters Web App",
    description="Browser-first face filter app (client-side MediaPipe + canvas).",
    version="1.0.0",
)

# Allow the frontend to request the API (kept permissive for local/dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend and sticker static directories
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/stickers", StaticFiles(directory=str(STICKERS_DIR)), name="stickers")


@app.get("/", response_class=FileResponse)
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    return index_path


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "face-filters-web"}


@app.get("/api/filters")
async def get_filters():
    return {
        "filters": [
            "None",
            "Cartoon",
            "Big Eyes",
            "Big Mouth",
            "Big Nose",
            "Rainbow Face",
            "Cartoon Colors",
            "Alien Eyes",
        ],
        "stickers": ["sunglasses", "hat", "mustache", "nose", "ears", "blush"],
    }


@app.get("/api/stickers")
async def list_stickers():
    if not STICKERS_DIR.exists():
        return {"stickers": []}
    available = [p.name for p in STICKERS_DIR.glob("*") if p.is_file() and p.suffix.lower() in ('.png', '.svg')]
    return {"stickers": available}
