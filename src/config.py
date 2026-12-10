import os
from pathlib import Path

# Paths
# --------------------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("ZURICH_DATA", REPO_ROOT / "data" / "extracted"))

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"
CALIB_DIR = DATA_ROOT / "calibration"
VAL_DIR = DATA_ROOT / "validation"

RUNS_ROOT = REPO_ROOT / "runs"
WEIGHTS_DIR = REPO_ROOT / "weights"

# Data
# --------------------------------------------------------------------------------------
COUNTS = {"train": 5070, "test": 573, "calibration": 368, "validation": 286}
CHANNELS = ["R", "G", "B", "NIR", "E"]
MEAN = [105.08, 110.87, 101.82, 106.38, 53.26]
STD = [52.17, 45.38, 44.0, 39.69, 79.3]
# mean and std are original values from FLAIR
# https://huggingface.co/IGNF/FLAIR-INC_rgbie_15cl_resnet34-unet/blob/bd39dc44e1e36aa1db5642c185f35024ab726441/README.md
IGNORE_INDEX = 255
TILE_SHAPE = (5, 512, 512)

# Benchmarks settings
# --------------------------------------------------------------------------------------
NDVI_THRESHOLD = -0.06
# FLAIR classes counted as impervious
ZERO_SHOT_IMPERVIOUS = ["building", "impervious surface", "swimming pool", "greenhouse", "pervious surface"]

# Training settings shared
# --------------------------------------------------------------------------------------
SEED = 42
BATCH = 8
WORKERS = 2
STAGE1_EPOCHS = 5   # Decoder + head only
STAGE2_EPOCHS = 15  # Plus the unfrozen encoder blocks
PATIENCE = 5
WEIGHT_DECAY = 0.01
RETRAIN = False

# Training settings by training run
# --------------------------------------------------------------------------------------
# Default: initial settings
# Tuned: best settings of the hyperparameter tuning
TRAINING_RUNS = {
    "default": dict(decoder_lr=1e-4, encoder_lr=1e-5, unfreeze=["layer3", "layer4"]),
    "tuned": dict(decoder_lr=3.9e-4, encoder_lr=3.3e-5, unfreeze=["layer3", "layer4"]),   # Filled in after tuning
}
FINAL_RUN = "tuned"                                         # model used for the test evaluation
FINAL_MODEL = RUNS_ROOT / FINAL_RUN / "best_model.pth"     # weights of the final model