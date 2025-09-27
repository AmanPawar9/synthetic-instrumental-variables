import torch
import numpy as np
import argparse
from sklearn.linear_model import LinearRegression

from data_loader import load_lalonde_data
from model import GATInstrumentSynthesizer

def estimate_ate_2sls(s, T, Y):
    """
    Estimates the Average Treatment Effect (ATE) using Two-Stage Least Squares (2SLS).

    Args:
        s (np.ndarray): The synthetic instrumental variable, shape (N, 1).
        T (np.ndarray): The treatment variable, shape (N, 1).
        Y (np.ndarray): The outcome variable, shape (N, 1).

    Returns:
        float: The estimated ATE.
    """
    # Ensure proper shapes for sklearn
    s = s.reshape(-1, 1) if s.ndim == 1 else s
    T = T.reshape(-1, 1) if T.ndim == 1 else T
    Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
    
    # --- Stage 1: Regress treatment T on instrument s ---
    stage1 = LinearRegression()
    stage1.fit(s, T)
    T_hat = stage1.predict(s)
    T_hat = T_hat.reshape(-1, 1)  # Ensure 2D for stage 2
    
    # --- Stage 2: Regress outcome Y on predicted treatment T_hat ---
    stage2 = LinearRegression()
    stage2.fit(T_hat, Y)
    
    ate = stage2.coef_[0][0]
    return ate

def estimate_ate_ols(T, Y):
    """
    Estimates the ATE using a simple Ordinary Least Squares (OLS) regression.
    This provides a biased (confounded) estimate for comparison.
    """
    # Ensure proper shapes for sklearn
    T = T.reshape(-1, 1) if T.ndim == 1 else T
    Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
    
    ols_model = LinearRegression()
    ols_model.fit(T, Y)
    ate_ols = ols_model.coef_[0][0]
    return ate_ols

def evaluate(args):
    """
    Loads a trained model, generates the synthetic instrument, and estimates the ATE.
    """
    print("\n--- Starting Evaluation ---")
    
    # Load data
    data = load_lalonde_data()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)
    
    # Initialize model
    model = GATInstrumentSynthesizer(
        num_variables=data.num_nodes,
        embedding_dim=64,
        heads=8
    ).to(device)

    # Load the trained model weights
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Model loaded successfully from {args.model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model_path}.")
        print("Please run the training script first (run.sh or src/train.py).")
        return

    model.eval()
    with torch.no_grad():
        # Generate the synthetic instrument
        s_tensor = model(data.x, data.edge_index)

    # Convert tensors to numpy for scikit-learn
    s_np = s_tensor.cpu().numpy()
    T_np = data.T.cpu().numpy()
    Y_np = data.Y.cpu().numpy()

    # --- ATE Estimation ---
    # 1. Biased OLS estimate for comparison
    ate_ols = estimate_ate_ols(T_np, Y_np)
    
    # 2. 2SLS estimate using the synthetic instrument
    ate_2sls = estimate_ate_2sls(s_np, T_np, Y_np)

    print("\n--- Causal Effect Estimation Results ---")
    print(f"📈 Biased OLS Estimate (Y ~ T): {ate_ols:.4f}")
    print(f"✅ GAT-IV (2SLS) ATE Estimate: {ate_2sls:.4f}")
    print("\nNote: Estimates are on standardized data. The true effect on the original scale is positive.")
    print("A positive ATE suggests the job training program had a positive effect on earnings.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate GAT-IV model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model file')
    
    args = parser.parse_args()
    evaluate(args)