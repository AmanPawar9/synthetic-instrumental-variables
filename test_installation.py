#!/usr/bin/env python3
"""
Test script to verify the GAT-IV installation and basic functionality.
Run this script to ensure all components are working correctly.
"""

import sys
import os
import torch
import numpy as np

def test_imports():
    """Test that all required packages can be imported."""
    print("🔍 Testing imports...")
    
    try:
        import torch
        print(f"  ✅ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"  ❌ PyTorch import failed: {e}")
        return False
        
    try:
        import torch_geometric
        print(f"  ✅ PyTorch Geometric: {torch_geometric.__version__}")
    except ImportError as e:
        print(f"  ❌ PyTorch Geometric import failed: {e}")
        return False
        
    try:
        import sklearn
        print(f"  ✅ scikit-learn: {sklearn.__version__}")
    except ImportError as e:
        print(f"  ❌ scikit-learn import failed: {e}")
        return False
        
    try:
        import pandas as pd
        print(f"  ✅ pandas: {pd.__version__}")
    except ImportError as e:
        print(f"  ❌ pandas import failed: {e}")
        return False
        
    try:
        import numpy as np
        print(f"  ✅ numpy: {np.__version__}")
    except ImportError as e:
        print(f"  ❌ numpy import failed: {e}")
        return False
        
    return True

def test_data_loading():
    """Test data loading functionality."""
    print("\n📊 Testing data loading...")
    
    try:
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        from data_loader import load_lalonde_data
        
        data = load_lalonde_data()
        print(f"  ✅ Data loaded successfully")
        print(f"  📈 Shape: {data.x.shape}")
        print(f"  🔗 Edges: {data.edge_index.shape[1]}")
        print(f"  🎯 Treatment samples: {data.T.shape[0]}")
        print(f"  📊 Outcome samples: {data.Y.shape[0]}")
        
        return True
    except Exception as e:
        print(f"  ❌ Data loading failed: {e}")
        return False

def test_model_creation():
    """Test model instantiation."""
    print("\n🧠 Testing model creation...")
    
    try:
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        from model import GATInstrumentSynthesizer
        
        model = GATInstrumentSynthesizer(num_variables=8, embedding_dim=32, heads=4)
        print(f"  ✅ Model created successfully")
        print(f"  🔢 Parameters: {sum(p.numel() for p in model.parameters())}")
        
        return True
    except Exception as e:
        print(f"  ❌ Model creation failed: {e}")
        return False

def test_forward_pass():
    """Test a forward pass through the model."""
    print("\n⚡ Testing forward pass...")
    
    try:
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        from data_loader import load_lalonde_data
        from model import GATInstrumentSynthesizer
        
        # Load data
        data = load_lalonde_data()
        
        # Create model
        model = GATInstrumentSynthesizer(num_variables=data.num_nodes)
        model.eval()
        
        # Forward pass
        with torch.no_grad():
            synthetic_instrument = model(data.x, data.edge_index)
        
        print(f"  ✅ Forward pass successful")
        print(f"  📊 Synthetic instrument shape: {synthetic_instrument.shape}")
        print(f"  📈 Sample values: {synthetic_instrument[:5].flatten()}")
        
        return True
    except Exception as e:
        print(f"  ❌ Forward pass failed: {e}")
        return False

def test_loss_computation():
    """Test loss function computation."""
    print("\n📉 Testing loss computation...")
    
    try:
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        from loss import custom_iv_loss
        
        # Create dummy data
        s = torch.randn(100, 1)
        T = torch.randn(100, 1) 
        Y = torch.randn(100, 1)
        
        # Compute loss
        total_loss, rel_loss, exo_loss = custom_iv_loss(s, T, Y, lambda_val=0.8)
        
        print(f"  ✅ Loss computation successful")
        print(f"  📊 Total loss: {total_loss.item():.6f}")
        print(f"  🎯 Relevance loss: {rel_loss.item():.6f}")
        print(f"  🔒 Exogeneity loss: {exo_loss.item():.6f}")
        
        return True
    except Exception as e:
        print(f"  ❌ Loss computation failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 GAT-IV Installation Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_data_loading, 
        test_model_creation,
        test_forward_pass,
        test_loss_computation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        else:
            break  # Stop on first failure for debugging
    
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! Your installation is working correctly.")
        print("\n💡 You can now run:")
        print("   - python src/train.py (for training)")
        print("   - python src/evaluate.py --model_path <path> (for evaluation)")
        print("   - run.bat (Windows) or bash run.sh (Linux/macOS) (for full pipeline)")
        return 0
    else:
        print("❌ Some tests failed. Please check the error messages above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())