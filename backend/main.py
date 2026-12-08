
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

# Maximum upload file size.
MAX_SIZE_MB = 10

# Maximum output image dimension.
MAX_SIDE = 1600

# Allow high-resolution smartphone images,
# including 48-megapixel photographs.
Image.MAX_IMAGE_PIXELS = 50_000_000

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "HEIF",
    "HEIC",
}


# ==========================================
# ENABLE HEIC / HEIF SUPPORT
# ==========================================

register_heif_opener()


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="CISC Enlighten",
    description="Low-Light Image Enhancement",
    version="2.1.0"
)

logger = logging.getLogger(__name__)

# Process only one image at a time to reduce
# memory consumption on Render.
image_lock = asyncio.Lock()


# ==========================================
# CALCULATE OUTPUT IMAGE SIZE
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
# READ AND VALIDATE UPLOADED IMAGE
# ==========================================

async def read_image(
    image: UploadFile,
    inference=False
):

    data = await image.read(
        MAX_SIZE_MB * 1024 * 1024 + 1
    )

    # Check if the uploaded file is empty.

    if not data:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    # Validate the uploaded file size.

    if len(data) > MAX_SIZE_MB * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_SIZE_MB} MB."
        )

    try:

        with Image.open(io.BytesIO(data)) as img:

            # Validate image format.

            if img.format not in SUPPORTED_FORMATS:

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Unsupported image format. "
                        "Upload JPG, PNG, HEIC or HEIF."
                    )
                )

            width, height = img.size

            # Accept images up to 50 megapixels.

            if (
                width * height >
                Image.MAX_IMAGE_PIXELS
            ):

                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Image exceeds the "
                        "50 megapixel limit."
                    )
                )

            # Read the original image orientation.

            orientation = img.getexif().get(
                274,
                1
            )

            # Preserve the correct image proportions.

            if orientation in (5, 6, 7, 8):

                output_size = bounded_size(
                    (height, width)
                )

            else:

                output_size = bounded_size(
                    (width, height)
                )

            # All three trained models use
            # 256 x 256 image inference.

            if inference:

                target_size = (256, 256)

                resize_method = (
                    Image.Resampling.BICUBIC
                )

            else:

                target_size = bounded_size(
                    (width, height)
                )

                resize_method = (
                    Image.Resampling.LANCZOS
                )

            # Reduce decoding memory for large
            # JPEG images before loading pixels.

            if (
                img.format == "JPEG"
                and width * height > 16_000_000
            ):

                img.draft(
                    "RGB",
                    target_size
                )

            # Resize before creating additional
            # full-resolution RGB or rotated copies.

            resized = img.resize(
                target_size,
                resize_method,
                reducing_gap=2.0
            )

            # Correct image orientation.

            resized = ImageOps.exif_transpose(
                resized
            )

            # Convert all supported formats to RGB.

            resized = resized.convert("RGB")

            return resized, output_size

    except HTTPException:

        raise

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail=(
                "Image exceeds the "
                "50 megapixel limit."
            )
        )

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded file could not be "
                "identified as a supported image."
            )
        )

    except (OSError, ValueError):

        logger.exception("Image decoding failed.")

        raise HTTPException(
            status_code=400,
            detail=(
                "The file could not be decoded "
                "as an image."
            )
        )


# ==========================================
# RETURN PNG IMAGE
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
# AVAILABLE MODELS ENDPOINT
# ==========================================

@app.get("/models")
def models():

    return {
        "default_model": DEFAULT_MODEL,
        "models": model_catalog()
    }


# ==========================================
# HEIC / HEIF CONVERSION ENDPOINT
# ==========================================

@app.post("/convert")
async def convert_image(
    image: UploadFile = File(...)
):

    async with image_lock:

        img, _ = await read_image(
            image,
            inference=False
        )

        return await run_in_threadpool(
            png_response,
            img
        )


# ==========================================
# PROCESS IMAGE USING SELECTED MODEL
# ==========================================

def process_image(
    img,
    model_id,
    output_size
):

    # Run the selected trained model.

    enhanced = enhance_with_model(
        model_id,
        img
    )

    # Restore the source image proportions.
    # This is interpolation, not high-resolution
    # model inference.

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

    # Validate the selected model.

    if model not in MODEL_INFO:

        raise HTTPException(
            status_code=400,
            detail="Unknown enhancement model."
        )

    # Process one image at a time.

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
                status_code=500,
                detail=(
                    "Model enhancement failed. "
                    "Check the backend terminal."
                )
            )


# ==========================================
# SERVE FRONTEND
# KEEP THIS AT THE BOTTOM
# ==========================================

app.mount(
    "/",
    StaticFiles(
        directory=FRONTEND_DIR,
        html=True
    ),
    name="frontend"
)
