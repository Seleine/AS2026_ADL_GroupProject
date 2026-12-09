import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("ZURICH_DATA", REPO_ROOT / "data" / "extracted"))

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"
CALIB_DIR = DATA_ROOT / "calibration"
VAL_DIR = DATA_ROOT / "validation"

RUN_DIR = REPO_ROOT / "runs" / "progressive_v1"
WEIGHTS_DIR = REPO_ROOT / "weights"

COUNTS = {"train": 5070, "test": 573, "calibration": 368, "validation": 286}
CHANNELS = ["R", "G", "B", "NIR", "E"]
MEAN = [105.08, 110.87, 101.82, 106.38, 53.26]
STD = [52.17, 45.38, 44.0, 39.69, 79.3]
# mean and std are original values from FLAIR
# https://huggingface.co/IGNF/FLAIR-INC_rgbie_15cl_resnet34-unet/blob/bd39dc44e1e36aa1db5642c185f35024ab726441/README.md
IGNORE_INDEX = 255
TILE_SHAPE = (5, 512, 512)

# training settings
SEED = 42
BATCH = 8
WORKERS = 2
STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 15
PATIENCE = 5
DECODER_LR = 1e-4
ENCODER_LR = 1e-5
WEIGHT_DECAY = 0.01
