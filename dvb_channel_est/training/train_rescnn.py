"""
training/train_rescnn.py
=========================
Train the Residual CNN (models/residual_cnn.py) using the shared training
pipeline in training/train_utils.py, and the shared hyperparameters in
config.py — identical to training/train_cnn.py except for the model
builder, so the comparison between CNN and Residual CNN is fair.

Run:
    python -m training.train_rescnn

If interrupted (Ctrl+C, crash, preemption), simply re-run the same command
— it will automatically resume from checkpoints/rescnn/latest.keras.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.residual_cnn import build_residual_cnn_model
from training.train_utils import run_training

if __name__ == "__main__":
    run_training(model_builder=build_residual_cnn_model, model_name="rescnn")
