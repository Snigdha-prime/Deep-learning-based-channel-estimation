"""
config.py
=========
Central configuration for the DVB-S2 channel estimation project.

Every hyperparameter that must stay IDENTICAL between the CNN and the
Residual CNN — for a fair comparison, per thesis requirement — lives here
and is imported by both training scripts (training/train_cnn.py and
training/train_rescnn.py). The only thing that should differ between the
two models is the architecture itself (defined in models/cnn.py and
models/residual_cnn.py).
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data_processed")   # output of preprocess.py
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

for _d in (WEIGHTS_DIR, PLOTS_DIR, LOGS_DIR, CHECKPOINTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Training hyperparameters — SHARED between CNN and Residual CNN.
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 150
LEARNING_RATE = 1e-3
LOSS = "mse"                 # primary training loss (thesis requirement)
METRICS = ["mse", "mae"]

# ReduceLROnPlateau
LR_PLATEAU_FACTOR = 0.5
LR_PLATEAU_PATIENCE = 8
LR_MIN = 1e-6

# EarlyStopping
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MONITOR = "val_loss"

# Dropout rates and layer widths are architecture-specific and defined
# inside models/cnn.py and models/residual_cnn.py — NOT here, since they
# are part of the intentional architectural difference between the models,
# not a training-configuration difference.
