"""
training/train_cnn.py
======================
Train the baseline CNN (models/cnn.py) using the shared training pipeline
in training/train_utils.py, and the shared hyperparameters in config.py.

Run:
    python -m training.train_cnn

If interrupted (Ctrl+C, crash, preemption), simply re-run the same command
— it will automatically resume from checkpoints/cnn/latest.keras.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn import build_cnn_model
from training.train_utils import run_training

if __name__ == "__main__":
    run_training(model_builder=build_cnn_model, model_name="cnn")
