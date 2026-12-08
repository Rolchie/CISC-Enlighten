
import importlib.util
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps


PACKAGE = Path(__file__).resolve().parent


def _load_source(name, filename):

    spec = importlib.util.spec_from_file_location(
        name, PACKAGE / filename
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def load_model(device=None):

    if device is None:

        device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    base = _load_source(
        "gg_sagc_deploy_base",
        "base_model.py"
    )

    adaptive = _load_source(
        "gg_sagc_deploy_model",
        "model.py"
    )

    model = adaptive.SpatialGammaGAN(
        base.Generator()
    )

    checkpoint = torch.load(
        PACKAGE / "best_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["generator"],
        strict=True
    )

    return model.to(device).eval()


@torch.inference_mode()
def enhance_tensor(model, image):

    # Accept NCHW RGB tensors in [0,1].
    # Input spatial resolution must be 256x256.

    if image.ndim != 4 or image.shape[1:] != (3,256,256):

        raise ValueError(
            "Expected RGB tensor of shape N,3,256,256."
        )

    if not torch.isfinite(image).all():

        raise ValueError(
            "Input contains non-finite values."
        )

    if image.min() < 0 or image.max() > 1:

        raise ValueError(
            "Expected input values between 0 and 1."
        )

    device = next(model.parameters()).device

    image = image.to(
        device=device,
        dtype=torch.float32
    )

    result = model(image * 2 - 1)

    result = (
        (result.float() + 1) / 2
    ).clamp(0,1)

    if not torch.isfinite(result).all():

        raise RuntimeError(
            "Model produced non-finite values."
        )

    return result


def enhance_image(model, image):

    # Accept a Pillow image or an image file path.
    # Match the research preprocessing pipeline.

    if isinstance(image, Image.Image):

        rgb = ImageOps.exif_transpose(
            image
        ).convert("RGB")

    else:

        with Image.open(image) as im:

            rgb = ImageOps.exif_transpose(
                im
            ).convert("RGB")

    rgb = rgb.resize(
        (256,256),
        Image.Resampling.BICUBIC
    )

    array = np.asarray(
        rgb,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        array
    ).permute(2,0,1).unsqueeze(0).contiguous()

    enhanced = enhance_tensor(
        model,tensor
    )[0].cpu()

    output = (
        enhanced.permute(1,2,0).numpy()*255
    ).round().astype(np.uint8)

    return Image.fromarray(output)
