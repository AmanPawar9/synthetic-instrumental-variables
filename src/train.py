import torch
import torch.optim as optim
import argparse
import os

from data_loader import load_lalonde_data
from model import GATInstrumentSynthesizer
from loss import custom_iv_loss

def train(args):
    """
    Main training loop for the GAT Instrument Synthesizer.
    """
    # For reproducibility
    torch.manual_seed(42)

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
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("\n--- Starting Training ---")
    print(f"Device: {device}, Epochs: {args.epochs}, LR: {args.lr}, Lambda: {args.lambda_val}")

    model.train()
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        
        # Forward pass: generate synthetic instrument
        synthetic_instrument = model(data.x, data.edge_index)
        
        # Calculate custom loss
        loss, l_rel, l_exo = custom_iv_loss(
            synthetic_instrument,
            data.T,
            data.Y,
            args.lambda_val
        )
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % max(1, args.epochs // 10) == 0 or args.epochs <= 10:
            print(f'Epoch {epoch+1:03d}/{args.epochs} | Total Loss: {loss.item():.6f} | '
                  f'Relevance Loss: {l_rel.item():.6f} | Exogeneity Loss: {l_exo.item():.6f}')

    print("--- Training Finished ---")

    # Save the trained model
    if args.model_path:
        # Ensure the directory exists
        model_dir = os.path.dirname(args.model_path)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GAT for Synthetic IV')
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=150, help='Number of training epochs')
    parser.add_argument('--lambda_val', type=float, default=0.8, help='Weight for the exogeneity loss')
    parser.add_argument('--model_path', type=str, default='models/gat_model.pth', help='Path to save the trained model')
    
    args = parser.parse_args()
    train(args)