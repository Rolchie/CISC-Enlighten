
import os
import gc
import ctypes
import sys
import logging
import importlib.util
import json

from pathlib import Path
from threading import Lock


# ==========================================
# CPU MEMORY OPTIMIZATION
# Must be configured before importing torch
# ==========================================

os.environ["OMP_NUM_THREADS"] = "1"

os.environ["MKL_NUM_THREADS"] = "1"

os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "0"

os.environ["DNNL_PRIMITIVE_CACHE_CAPACITY"] = "0"


import torch

from PIL import Image


# ==========================================
# CONFIGURATION
# ==========================================

MODELS_DIR = Path(__file__).resolve().parent / "models"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

torch.set_num_threads(1)

torch.set_num_interop_threads(1)


# ==========================================
# DEFAULT MODEL
# ==========================================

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

logger = logging.getLogger(__name__)


# ==========================================
# RELEASE MEMORY
# ==========================================

def release_memory():

    # Release unused Python objects.

    gc.collect()

    # Release unused GPU memory when available.

    if DEVICE == "cuda":

        torch.cuda.empty_cache()

    # Attempt to return unused CPU heap memory
    # to the operating system.
    # This is used on Linux-based Render servers.

    if sys.platform.startswith("linux"):

        try:

            trim = ctypes.CDLL(
                "libc.so.6"
            ).malloc_trim

            trim.argtypes = [
                ctypes.c_size_t
            ]

            trim.restype = ctypes.c_int

            trim(0)

        except (
            OSError,
            AttributeError
        ):

            pass


# ==========================================
# MEMORY MONITORING
# ==========================================

def log_memory(stage):

    try:

        with open(
            "/proc/self/status",
            encoding="utf-8"
        ) as stats:

            for line in stats:

                if line.startswith("VmRSS:"):

                    logger.info(
                        "%s: %s",
                        stage,
                        line.strip()
                    )

                    break

    except OSError:

        # Linux memory monitoring is unavailable
        # when running locally on Windows.

        pass


# ==========================================
# MODEL CATALOG
# ==========================================

def model_catalog():

    entries = []

    for key, (name, folder) in MODEL_INFO.items():

        selection_path = (

            MODELS_DIR /

            folder /

            "selection.json"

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
# LOAD AND RUN SELECTED MODEL
# ==========================================

def _run_model(
    model_id,
    image
):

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

    model = None

    try:

        # Load the original model inference script.

        spec.loader.exec_module(module)

        # Load only the selected trained model.

        model = module.load_model(

            device=DEVICE

        )

        model.eval()

        # Run without gradient tracking.

        with torch.inference_mode():

            return module.enhance_image(

                model,

                image

            )

    finally:

        # Remove model references after every
        # enhancement instead of caching them.

        del model

        del module


# ==========================================
# MODEL ENHANCEMENT
# ==========================================

def enhance_with_model(

    model_id: str,

    image: Image.Image

) -> Image.Image:

    if model_id not in MODEL_INFO:

        raise ValueError(

            "Unknown enhancement model."

        )

    # Prevent multiple model operations
    # from running simultaneously.

    with _lock:

        # Clean memory before loading a model.

        release_memory()

        log_memory(

            "Before " + model_id

        )

        try:

            return _run_model(

                model_id,

                image

            )

        finally:

            # Release model memory after every
            # enhancement, including failed requests.

            release_memory()

            log_memory(

                "After " + model_id

            )
