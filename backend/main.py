
import asyncio
import io
import logging

from pathlib import Path

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)

from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError
)

from pillow_heif import register_heif_opener

from starlette.concurrency import run_in_threadpool

from model_def import (
    DEVICE,
    DEFAULT_MODEL,
    MODEL_INFO,
    model_catalog,
    enhance_with_model
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FRONTEND_DIR = BASE_DIR.parent / "frontend"

MAX_SIZE_MB = 10

MAX_SIDE = 1600

Image.MAX_IMAGE_PIXELS = 50_000_000

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "HEIF",
    "HEIC"
}


# ==========================================
# HEIC SUPPORT
# ==========================================

register_heif_opener()


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="CISC Enlighten",
    description="Low-Light Image Enhancement",
    version="2.3.0"
)

logger = logging.getLogger(__name__)

image_lock = asyncio.Lock()


# ==========================================
# CALCULATE OUTPUT DIMENSIONS
# ==========================================

def bounded_size(size):

    width, height = size

    scale = min(
        1.0,
        MAX_SIDE / max(width, height)
    )

    return (
        max(1, round(width * scale)),
        max(1, round(height * scale))
    )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

async def read_image(
    image: UploadFile,
    inference=False
):

    data = await image.read(
        MAX_SIZE_MB * 1024 * 1024 + 1
    )

    if not data:

        raise HTTPException(
            400,
            "The uploaded file is empty."
        )

    if len(data) > MAX_SIZE_MB * 1024 * 1024:

        raise HTTPException(
            413,
            f"File exceeds {MAX_SIZE_MB} MB."
        )

    try:

        with Image.open(io.BytesIO(data)) as img:

            if img.format not in SUPPORTED_FORMATS:

                raise HTTPException(
                    400,
                    "Upload JPG, PNG, HEIC or HEIF."
                )

            if (
                img.width * img.height >
                Image.MAX_IMAGE_PIXELS
            ):

                raise HTTPException(
                    413,
                    "Image exceeds the 50 megapixel limit."
                )

            # Preserve the original preprocessing order.

            with ImageOps.exif_transpose(img).convert(
                "RGB"
            ) as rgb:

                output_size = bounded_size(
                    rgb.size
                )

                if inference:

                    # Match the trained models.

                    target = (256, 256)

                    method = Image.Resampling.BICUBIC

                else:

                    target = output_size

                    method = Image.Resampling.LANCZOS

                return rgb.resize(
                    target,
                    method
                ), output_size

    except HTTPException:

        raise

    except Image.DecompressionBombError:

        raise HTTPException(
            413,
            "Image exceeds the 50 megapixel limit."
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            400,
            "The file could not be decoded as an image."
        )


# ==========================================
# RETURN PNG RESPONSE
# ==========================================

def png_response(
    img,
    model_id=None
):

    buffer = io.BytesIO()

    img.save(
        buffer,
        format="PNG"
    )

    headers = {}

    if model_id:

        headers["X-Enhancement-Model"] = model_id

    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers=headers
    )


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "device": DEVICE,
        "heic_support": True,
        "mode": "trained",
        "default_model": DEFAULT_MODEL
    }


# ==========================================
# AVAILABLE MODELS
# ==========================================

@app.get("/models")
def models():

    return {
        "default_model": DEFAULT_MODEL,
        "models": model_catalog()
    }


# ==========================================
# HEIC / HEIF CONVERSION
# ==========================================

@app.post("/convert")
async def convert_image(
    image: UploadFile = File(...)
):

    async with image_lock:

        img, _ = await read_image(
            image
        )

        return await run_in_threadpool(
            png_response,
            img
        )


# ==========================================
# PROCESS IMAGE
# ==========================================

def process_image(
    img,
    model_id,
    output_size
):

    # Perform inference in an isolated process.

    enhanced = enhance_with_model(
        model_id,
        img
    )

    # Restore the source image proportions.
    # This does not reconstruct lost details.

    enhanced = enhanced.resize(
        output_size,
        Image.Resampling.BICUBIC
    )

    return png_response(
        enhanced,
        model_id
    )


# ==========================================
# IMAGE ENHANCEMENT ENDPOINT
# ==========================================

@app.post("/enhance")
async def enhance(
    image: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL)
):

    if model not in MODEL_INFO:

        raise HTTPException(
            400,
            "Unknown enhancement model."
        )

    async with image_lock:

        img, output_size = await read_image(
            image,
            inference=True
        )

        try:

            return await run_in_threadpool(
                process_image,
                img,
                model,
                output_size
            )

        except Exception:

            logger.exception(
                "Enhancement failed for %s",
                model
            )

            raise HTTPException(
                500,
                "Model enhancement failed. "
                "Check the backend terminal."
            )


# ==========================================
# SERVE FRONTEND
# ==========================================

app.mount(
    "/",
    StaticFiles(
        directory=FRONTEND_DIR,
        html=True
    ),
    name="frontend"
)
