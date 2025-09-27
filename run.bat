@echo off
REM This script runs the entire pipeline: training and evaluation.

echo --- Starting GAT Instrument Synthesizer Training ---

REM Create a directory for saved models if it doesn't exist
if not exist models mkdir models

REM Run the training script
REM Hyperparameters can be tuned here
python src/train.py --epochs 150 --lr 0.005 --lambda_val 0.8 --model_path models/gat_model.pth

echo --- Training Finished ---
echo.
echo --- Starting Evaluation and ATE Estimation ---

REM Run the evaluation script using the saved model
python src/evaluate.py --model_path models/gat_model.pth

echo --- Evaluation Finished ---
pause