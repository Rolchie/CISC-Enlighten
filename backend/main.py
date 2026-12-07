import io
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

# EDIT 1 of 2: change YourModelClass to the class name in model_def.py
from model_def import YourModelClass

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
WEIGHTS_PATH = BASE_DIR / "weights" / "best_model.pth"

# EDIT 2 of 2: if your model returns several outputs (a tuple), set the index
# of the enhanced image. Zero-DCE returns 3 outputs and the result is index 1.
# If your model returns just one image, leave this as None.
OUTPUT_INDEX = None

MAX_SIZE_MB = 10
MAX_SIDE = 1600  # longest side is reduced to this to avoid running out of memory
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Low-Light Enhancement")

# ---------------------------------------------------------------
# Load the model once, when the server starts
# ---------------------------------------------------------------
model = YourModelClass()  # add constructor arguments here if your model needs any
state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
# If you saved a full checkpoint dictionary, uncomment the next line:
# state = state["model_state_dict"]
model.load_state_dict(state)
model.to(DEVICE)
model.eval()


def preprocess(img: Image.Image) -> torch.Tensor:
    """PIL image -> tensor (1, 3, H, W) with values in [0, 1]."""
    w, h = img.size
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32) / 255.0
    # If you used Normalize(mean, std) during training, apply it here too.
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def postprocess(out: torch.Tensor) -> Image.Image:
    """Model output tensor -> PIL image."""
    # If you normalized in training, reverse it before this line.
    out = out.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((out * 255).astype(np.uint8))


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/enhance")
async def enhance(image: UploadFile = File(...)):
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(400, "Only JPG and PNG images are supported.")

    data = await image.read()
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_SIZE_MB} MB.")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "The file could not be read as an image.")

    x = preprocess(img)

    with torch.no_grad():
        y = model(x)
        if isinstance(y, (tuple, list)):
            y = y[OUTPUT_INDEX if OUTPUT_INDEX is not None else 0]

    result = postprocess(y)
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# Serves the website. Keep this LAST so it does not block the routes above.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")