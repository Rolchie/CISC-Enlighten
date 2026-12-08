
import ctypes
import gc
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

from pathlib import Path
from threading import Lock
from PIL import Image


# ==========================================
# CONFIGURATION
# ==========================================

MODELS_DIR = Path(__file__).resolve().parent / "models"

DEVICE = "cpu"

DEFAULT_MODEL = "transformer"

MODEL_INFO = {
    "gan": (
        "GAN",
        "01_GAN"
    ),

    "diffusion": (
        "Diffusion",
        "02_Diffusion"
    ),

    "transformer": (
        "Transformer_TGSAGC",
        "03_Transformer_TGSAGC"
    ),
}

_lock = Lock()


# ==========================================
# MEMORY CLEANUP
# ==========================================

def release_memory():

    gc.collect()

    if sys.platform.startswith("linux"):

        try:

            trim = ctypes.CDLL(
                "libc.so.6"
            ).malloc_trim

            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int

            trim(0)

        except (OSError, AttributeError):

            pass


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
# TEMPORARY MODEL WORKER
# ==========================================

def run_worker(
    model_id,
    input_path,
    output_path
):

    # Import PyTorch only inside the temporary
    # worker, not inside the FastAPI server.

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    folder = (
        MODELS_DIR / MODEL_INFO[model_id][1]
    )

    spec = importlib.util.spec_from_file_location(
        "cisc_" + model_id + "_inference",
        folder / "inference.py"
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    # Load the original trained model.

    model = module.load_model(
        device=DEVICE
    )

    model.eval()

    # Read the prepared image.

    with Image.open(input_path) as source:

        image = source.convert("RGB")

    # Execute the actual trained model.

    with torch.inference_mode():

        enhanced = module.enhance_image(
            model,
            image
        )

    enhanced.save(
        output_path,
        format="PNG"
    )


# ==========================================
# ISOLATED MODEL ENHANCEMENT
# ==========================================

def enhance_with_model(
    model_id: str,
    image: Image.Image
) -> Image.Image:

    if model_id not in MODEL_INFO:

        raise ValueError(
            "Unknown enhancement model."
        )

    # Allow only one inference worker at a time.

    with _lock, tempfile.TemporaryDirectory() as temp:

        source = Path(temp) / "input.png"

        target = Path(temp) / "output.png"

        image.save(
            source,
            format="PNG"
        )

        release_memory()

        # Limit worker CPU and memory overhead.

        env = os.environ.copy()

        env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "0",
            "DNNL_PRIMITIVE_CACHE_CAPACITY": "0",
            "MALLOC_ARENA_MAX": "2",
        })

        try:

            # Start an independent Python process
            # for each enhancement.

            subprocess.run(

                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    model_id,
                    str(source),
                    str(target)
                ],

                env=env,

                check=True,

                timeout=300

            )

            # The worker has exited.
            # Retrieve the enhanced result.

            with Image.open(target) as result:

                return result.convert("RGB")

        finally:

            release_memory()


# ==========================================
# WORKER ENTRY POINT
# ==========================================

if __name__ == "__main__":

    run_worker(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3]
    )
