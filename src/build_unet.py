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
