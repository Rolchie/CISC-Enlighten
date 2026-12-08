from pathlib import Path
import importlib.util
import json

import numpy as np
import torch

from PIL import Image, ImageOps


PACKAGE = Path(__file__).resolve().parent

CONFIG = json.loads(
    (PACKAGE/"config.json").read_text()
)


def load_module(name,filename):

    spec = importlib.util.spec_from_file_location(
        name,PACKAGE/filename
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


backbone_module = load_module(
    "deployed_retinexformer",
    "RetinexFormer_arch.py"
)

gamma_module = load_module(
    "deployed_tgsagc",
    "model.py"
)


def load_model(device="cpu",checkpoint_path=None):

    backbone = backbone_module.RetinexFormer(
        **CONFIG["backbone"]
    )

    model = gamma_module.SpatialGammaTransformer(
        backbone
    )

    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else PACKAGE/"best_model.pth"
    )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    return model.float().to(device).eval()


@torch.inference_mode()
def enhance_tensor(model,image,return_map=False):

    if image.ndim == 3:
        image = image.unsqueeze(0)

    if tuple(image.shape) != (1,3,256,256):
        raise ValueError(
            "Expected one RGB image at 256x256."
        )

    if not torch.isfinite(image).all():
        raise ValueError(
            "Input contains non-finite values."
        )

    if image.min() < 0 or image.max() > 1:
        raise ValueError(
            "Input values must be in [0,1]."
        )

    device = next(model.parameters()).device

    image = image.to(
        device=device,
        dtype=torch.float32
    )

    return model(
        image,
        return_map=return_map
    )


def preprocess_image(image):

    if not isinstance(image,Image.Image):
        raise TypeError("Expected a PIL Image.")

    rgb = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    rgb = rgb.resize(
        (256,256),
        Image.Resampling.BICUBIC
    )

    array = np.array(
        rgb,dtype=np.float32
    )/255.0

    return torch.from_numpy(
        array
    ).permute(2,0,1).contiguous()


@torch.inference_mode()
def enhance_image(model,image):

    x = preprocess_image(image)

    z = enhance_tensor(
        model,x
    )[0].cpu()

    array = (
        z.clamp(0,1)
        .permute(1,2,0)
        .numpy()*255
    ).round().astype(np.uint8)

    return Image.fromarray(array)
