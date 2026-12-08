import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from starlette.concurrency import run_in_threadpool

from model_def import DEVICE, DEFAULT_MODEL, MODEL_INFO, model_catalog, enhance_with_model

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MAX_SIZE_MB = 10
MAX_SIDE = 1600
Image.MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "HEIF", "HEIC"}
register_heif_opener()

app = FastAPI(title="CISC Enlighten", version="2.0.0")
logger = logging.getLogger(__name__)


async def read_image(image: UploadFile) -> Image.Image:
    data = await image.read(MAX_SIZE_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_SIZE_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in SUPPORTED_FORMATS:
                raise HTTPException(400, "Upload JPG, PNG, HEIC or HEIF.")
            if img.width * img.height > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image dimensions are too large.")
            return ImageOps.exif_transpose(img).convert("RGB")
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "The file could not be decoded as an image.")


def bounded_size(size):
    w, h = size
    scale = min(1.0, MAX_SIDE / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def png_response(img, model_id=None):
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    headers = {"X-Enhancement-Model": model_id} if model_id else {}
    return Response(buffer.getvalue(), media_type="image/png", headers=headers)


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "heic_support": True,
            "mode": "trained", "default_model": DEFAULT_MODEL}


@app.get("/models")
def models():
    return {"default_model": DEFAULT_MODEL, "models": model_catalog()}


@app.post("/convert")
async def convert_image(image: UploadFile = File(...)):
    img = await read_image(image)
    return png_response(img.resize(bounded_size(img.size), Image.Resampling.LANCZOS))


def process_image(img, model_id):
    # Original deployment code performs its own 256x256 preprocessing.
    enhanced = enhance_with_model(model_id, img)
    # Restore source proportions for an aligned comparison.
    # This is interpolation, not high-resolution model inference.
    return png_response(
        enhanced.resize(bounded_size(img.size), Image.Resampling.BICUBIC),
        model_id,
    )


@app.post("/enhance")
async def enhance(image: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    if model not in MODEL_INFO:
        raise HTTPException(400, "Unknown enhancement model.")
    img = await read_image(image)
    try:
        return await run_in_threadpool(process_image, img, model)
    except Exception:
        logger.exception("Enhancement failed for %s", model)
        raise HTTPException(500, "Model enhancement failed. Check the backend terminal.")


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
