from pathlib import Path
import importlib.util
import json

import numpy as np
import torch

from PIL import Image, ImageOps


PACKAGE = Path(__file__).resolve().parent

CONFIG = json.loads(
    (PACKAGE / "config.json").read_text()
)

spec = importlib.util.spec_from_file_location(
    "deployed_dg_sagc_architecture",
    PACKAGE / "model.py"
)

architecture = importlib.util.module_from_spec(spec)

spec.loader.exec_module(architecture)


def load_model(device="cpu", checkpoint_path=None):

    device = torch.device(device)

    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else PACKAGE / "best_model.pth"
    )

    model = architecture.build()

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.float().to(device)

    model.eval()

    return model


@torch.inference_mode()
def enhance_tensor(
    model,
    image,
    seed=None,
    return_map=False
):

    # Accept a single RGB tensor:
    # [3,256,256] or [1,3,256,256].
    # Tensor values must be in [0,1].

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

    x = image.to(
        device=device,
        dtype=torch.float32
    )

    if seed is None:

        seed = CONFIG["default_inference_seed"]

    # Genuine iterative diffusion sampling.

    _,gamma_map = architecture.predict(

        model,

        x,

        seed=int(seed),

        steps=CONFIG["sampling_steps"],

        return_map=True
    )

    # Apply the selected conservative calibration.

    mean = gamma_map.mean(

        dim=(-2,-1),

        keepdim=True
    )

    calibrated = (

        0.5

        +CONFIG["calibration_alpha"]*(mean-0.5)

        +CONFIG["calibration_beta"]*(gamma_map-mean)

    ).clamp(*CONFIG["gamma_bounds"])

    enhanced = architecture.apply_gamma_map(
        x,calibrated
    ).clamp(0,1)

    if return_map:

        return enhanced,calibrated

    return enhanced


def preprocess_image(image):

    # Accept a PIL Image object.

    if not isinstance(image,Image.Image):

        raise TypeError(
            "Expected a PIL Image."
        )

    rgb = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    resized = rgb.resize(
        (256,256),
        Image.Resampling.BICUBIC
    )

    array = np.array(
        resized,
        dtype=np.float32
    ) / 255.0

    return torch.from_numpy(
        array
    ).permute(2,0,1).contiguous()


@torch.inference_mode()
def enhance_image(model,image,seed=None):

    x = preprocess_image(image)

    output = enhance_tensor(

        model,

        x,

        seed=seed
    )[0].cpu()

    array = (

        output.clamp(0,1)

        .permute(1,2,0)

        .numpy()*255

    ).round().astype(np.uint8)

    return Image.fromarray(array)
