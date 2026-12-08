"""Connect the original model deployment packages without altering them."""
import importlib.util
import json
from pathlib import Path
from threading import Lock

import torch
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_MODEL = "transformer"
MODEL_INFO = {
    "gan": ("GAN", "01_GAN"),
    "diffusion": ("Diffusion", "02_Diffusion"),
    "transformer": ("Transformer_TGSAGC", "03_Transformer_TGSAGC"),
}
_cache = {}
_lock = Lock()


def model_catalog():
    entries = []
    for key, (name, folder) in MODEL_INFO.items():
        selection = json.loads((MODELS_DIR / folder / "selection.json").read_text())
        entries.append({
            "id": key,
            "name": name,
            "recommended": key == DEFAULT_MODEL,
            "validation": selection["validation_metrics"]["common128"],
        })
    return entries


def enhance_with_model(model_id: str, image: Image.Image) -> Image.Image:
    if model_id not in MODEL_INFO:
        raise ValueError("Unknown enhancement model.")
    # Serialize inference and load each model only on its first request.
    with _lock:
        if model_id not in _cache:
            folder = MODELS_DIR / MODEL_INFO[model_id][1]
            spec = importlib.util.spec_from_file_location(
                "cisc_" + model_id + "_inference", folder / "inference.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.load_model(device=DEVICE)
            _cache[model_id] = (module, model)
        module, model = _cache[model_id]
        return module.enhance_image(model, image)
