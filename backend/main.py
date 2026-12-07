import io
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from pillow_heif import register_heif_opener


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FRONTEND_DIR = BASE_DIR.parent / "frontend"

MAX_SIZE_MB = 10

MAX_SIDE = 1600

Image.MAX_IMAGE_PIXELS = 40_000_000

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
    version="1.0.0"
)


# ==========================================
# READ AND VALIDATE UPLOADED IMAGE
# ==========================================

async def read_image(image: UploadFile) -> Image.Image:

    data = await image.read(
        MAX_SIZE_MB * 1024 * 1024 + 1
    )

    if not data:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(data) > MAX_SIZE_MB * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_SIZE_MB} MB."
        )

    try:

        with Image.open(io.BytesIO(data)) as img:

            image_format = img.format

            if image_format not in SUPPORTED_FORMATS:

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Unsupported image format. "
                        "Upload JPG, PNG, HEIC or HEIF."
                    )
                )

            if img.width * img.height > Image.MAX_IMAGE_PIXELS:

                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large."
                )

            # Correct image orientation.
            img = ImageOps.exif_transpose(img)

            # Convert HEIC, HEIF, PNG and JPG to RGB.
            img = img.convert("RGB")

            return img

    except HTTPException:

        raise

    except Image.DecompressionBombError:

        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large."
        )

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded file could not be identified "
                "as a supported image."
            )
        )

    except Exception as error:

        print("Image decoding error:", repr(error))

        raise HTTPException(
            status_code=400,
            detail=f"Image decoding failed: {error}"
        )


# ==========================================
# RESIZE IMAGE
# ==========================================

def resize_image(img: Image.Image) -> Image.Image:

    width, height = img.size

    scale = min(
        1.0,
        MAX_SIDE / max(width, height)
    )

    if scale < 1.0:

        new_width = max(1, int(width * scale))

        new_height = max(1, int(height * scale))

        img = img.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

    return img


# ==========================================
# RETURN PNG IMAGE
# ==========================================

def png_response(img: Image.Image) -> Response:

    buffer = io.BytesIO()

    img.save(
        buffer,
        format="PNG"
    )

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )


# ==========================================
# PREVIEW ENHANCEMENT
# ==========================================

def preview_enhance(img: Image.Image) -> Image.Image:

    gamma = 0.45

    lookup_table = [

        min(
            255,
            int(255 * ((value / 255) ** gamma))
        )

        for value in range(256)

    ]

    # Apply gamma correction to RGB channels.
    enhanced = img.point(lookup_table * 3)

    return enhanced


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {

        "status": "ok",

        "device": "cpu",

        "heic_support": True,

        "mode": "preview"

    }


# ==========================================
# HEIC / HEIF CONVERSION ENDPOINT
# ==========================================

@app.post("/convert")
async def convert_image(
    image: UploadFile = File(...)
):

    img = await read_image(image)

    img = resize_image(img)

    return png_response(img)


# ==========================================
# IMAGE ENHANCEMENT ENDPOINT
# ==========================================

@app.post("/enhance")
async def enhance(
    image: UploadFile = File(...)
):

    img = await read_image(image)

    img = resize_image(img)

    try:

        # Temporary enhancement while the trained
        # deep learning model is unavailable.

        enhanced = preview_enhance(img)

        return png_response(enhanced)

    except Exception as error:

        print("Enhancement error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail=f"Image enhancement failed: {error}"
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