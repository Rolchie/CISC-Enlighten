
import gc
import importlib.util
import json
from pathlib import Path
from threading import Lock

import torch
from PIL import Image


# ==========================================
# CONFIGURATION
# ==========================================

MODELS_DIR = Path(__file__).resolve().parent / "models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reduce CPU resource consumption on Render.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# Best-performing model based on validation results.
DEFAULT_MODEL = "transformer"

MODEL_INFO = {
    "gan": ("GAN", "01_GAN"),
    "diffusion": ("Diffusion", "02_Diffusion"),
    "transformer": (
        "Transformer_TGSAGC",
        "03_Transformer_TGSAGC"
    ),
}


# ==========================================
# MODEL CACHE
# ==========================================

_cache = {}

_lock = Lock()


# ==========================================
# MODEL CATALOG
# ==========================================

def model_catalog():

    entries = []

    for key, (name, folder) in MODEL_INFO.items():

        selection_path = (
            MODELS_DIR / folder / "selection.json"
        )

        selection = json.loads(
            selection_path.read_text()
        )

        entries.append({

            "id": key,

            "name": name,

            "recommended": key == DEFAULT_MODEL,

            "validation": selection[
                "validation_metrics"
            ]["common128"],

        })

    return entries


# ==========================================
# MODEL INFERENCE
# ==========================================

def enhance_with_model(
    model_id: str,
    image: Image.Image
) -> Image.Image:

    if model_id not in MODEL_INFO:

        raise ValueError(
            "Unknown enhancement model."
        )

    # Allow only one model operation at a time.

    with _lock:

        # Load the selected model only when needed.

        if model_id not in _cache:

            # Release the previously loaded model
            # instead of keeping all three in memory.

            _cache.clear()

            gc.collect()

            if DEVICE == "cuda":

                torch.cuda.empty_cache()

            folder = (
                MODELS_DIR /
                MODEL_INFO[model_id][1]
            )

            spec = (
                importlib.util.spec_from_file_location(
                    "cisc_" + model_id + "_inference",
                    folder / "inference.py"
                )
            )

            module = (
                importlib.util.module_from_spec(spec)
            )

            spec.loader.exec_module(module)

            model = module.load_model(
                device=DEVICE
            )

            # Keep only the currently selected model.

            _cache[model_id] = (
                module,
                model
            )

        module, model = _cache[model_id]

        # Disable gradient tracking during inference
        # to reduce unnecessary memory consumption.

        with torch.inference_mode():

            return module.enhance_image(
                model,
                image
            )
