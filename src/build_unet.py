import segmentation_models_pytorch as smp
import torch
import urllib.request
import os

from config import WEIGHTS_DIR
from environment import DEVICE


def load_flair_state():
    """Download the FLAIR-INC weights if they are not saved locally, and return the U-Net state_dict."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    name = "FLAIR-INC_rgbie_15cl_resnet34-unet_weights.pth"
    weights = WEIGHTS_DIR / name
    if not weights.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/IGNF/FLAIR-INC_rgbie_15cl_resnet34-unet/resolve/main/"
            + name,
            str(weights) + ".part",
        )
        os.replace(
            str(weights) + ".part", weights
        )  # only a complete download gets the final name
    assert (
        weights.stat().st_size == 97957843
    )  # expected file size in bytes, sanity check

    raw = torch.load(weights, map_location="cpu", weights_only=True)
    prefix = "model.seg_model."
    state = {
        k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)
    }  # strip prefix to match Unet names
    del raw  # free memory
    return state


def build_model():
    """Pretrained FLAIR U-Net with a new, randomly initialised 2-class head."""
    model = smp.Unet(  # empty network with the right architecture and random weights
        encoder_name="resnet34",  # backbone, ResNet34 is a convolutional network with 34 layers
        encoder_weights=None,  # no ImageNet download; the FLAIR-INC weights are loaded below
        in_channels=5,  # number of input bands (R, G, B, NIR, E), must agree with the pretrained file
        classes=19,  # number of output channels the model was pretrained with; replaced by 2 below
        activation=None,  # returns raw scores (logits); softmax is applied inside cross_entropy
    )
    model.load_state_dict(
        load_flair_state(), strict=True
    )  # copy pretrained numbers, raise an error if any layer is missing

    # replace the 19-class head with a binary (2-class) head
    old = model.segmentation_head[0]
    model.segmentation_head[0] = torch.nn.Conv2d(
        old.in_channels,
        2,
        old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
    )
    return model.to(DEVICE)


def flair_weights(flair_model):
    """Path to the pretrained weights; downloaded from Hugging Face if not saved locally."""
    path = WEIGHTS_DIR / f"{flair_model}_weights.pth"
    if not path.exists():
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/IGNF/{flair_model}/resolve/main/{flair_model}_weights.pth"
        urllib.request.urlretrieve(url, str(path) + ".part")
        os.replace(
            str(path) + ".part", path
        )  # only a complete download gets the final name
    return path


def build_variant_model(variant):
    """Pretrained FLAIR U-Net for the variant's bands, with a new, randomly initialised 2-class head."""
    FLAIR_PREFIX = "model.seg_model."
    raw = torch.load(
        flair_weights(variant["flair_model"]), map_location="cpu", weights_only=True
    )
    state = {
        k.removeprefix(FLAIR_PREFIX): v
        for k, v in raw.items()
        if k.startswith(FLAIR_PREFIX)
    }
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=len(variant["bands"]),  # 3 (RGB) or 4 (RGBI) input bands
        classes=19,  # FLAIR output channels; replaced by 2 below
        activation=None,
    )
    model.load_state_dict(
        state, strict=True
    )  # raises an error if the checkpoint doesn't fit the architecture

    # replace the 19-class head with a binary (2-class) head
    old = model.segmentation_head[0]
    model.segmentation_head[0] = torch.nn.Conv2d(
        old.in_channels,
        2,
        old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
    )
    return model.to(DEVICE)
