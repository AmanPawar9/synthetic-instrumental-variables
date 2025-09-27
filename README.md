# Graph-Based Synthesis of Instrumental Variables

This project implements a novel approach to causal inference using Graph Attention Networks (GAT) to synthesize instrumental variables for confounded treatment effect estimation. The system learns to create valid instrumental variables from observed covariates when direct instruments are unavailable.

## 📜 Overview

In causal inference, Instrumental Variables (IVs) are crucial for estimating causal effects when the treatment-outcome relationship is confounded by unobserved variables. However, finding valid instruments that satisfy both **relevance** (correlated with treatment) and **exogeneity** (uncorrelated with the outcome's error term) conditions is challenging.

### Our Approach

This project addresses this challenge through:

1. **Graph-Based Modeling**: Variables (covariates) are represented as nodes in a fully-connected graph
2. **GAT Architecture**: A Graph Attention Network learns complex relationships between variables
3. **Synthetic Instrument Generation**: The GAT creates a weighted combination of covariates to form a synthetic instrument
4. **Custom Loss Function**: Jointly optimizes for IV relevance and exogeneity conditions
5. **2SLS Estimation**: Uses the synthetic instrument in Two-Stage Least Squares for unbiased causal effect estimation

### Key Features

- ✅ **Robust Data Loading**: Supports both real Lalonde NSW dataset and synthetic data fallback
- ✅ **Flexible Architecture**: Configurable GAT with attention heads and dropout
- ✅ **Custom IV Loss**: Mathematically sound loss function enforcing IV conditions
- ✅ **Cross-Platform**: Works on Windows, Linux, and macOS
- ✅ **Comprehensive Evaluation**: Compares GAT-IV estimates against biased OLS

---

## ⚙️ Dependencies and Setup

### Prerequisites
- Python 3.8+ 
- PyTorch
- PyTorch Geometric
- scikit-learn
- pandas, numpy

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd synthetic-instrumental-variables
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   
   The project will automatically install:
   - `torch` - Deep learning framework
   - `torch_geometric` - Graph neural network library  
   - `scikit-learn` - Machine learning utilities
   - `causaldata` - Causal inference datasets
   - `pandas`, `numpy` - Data manipulation

3. **Verify installation:**
   ```bash
   python test_installation.py
   ```
   
   This test script checks all dependencies and core functionality. You should see:
   ```
   🎉 All tests passed! Your installation is working correctly.
   ```

---

## 🚀 Usage

### Quick Start

#### Windows Users:
```batch
run.bat
```

#### Linux/macOS Users:
```bash
bash run.sh
```

### Manual Execution

1. **Training Phase:**
   ```bash
   python src/train.py --epochs 150 --lr 0.005 --lambda_val 0.8 --model_path models/gat_model.pth
   ```

2. **Evaluation Phase:**
   ```bash
   python src/evaluate.py --model_path models/gat_model.pth
   ```

### Hyperparameter Tuning

Key parameters in `train.py`:
- `--epochs`: Training iterations (default: 150)
- `--lr`: Learning rate (default: 0.005) 
- `--lambda_val`: Weight for exogeneity loss (default: 0.8)
- `--model_path`: Path to save/load model weights

---

## 📊 Understanding the Output

The evaluation provides two key estimates:

1. **Biased OLS Estimate**: Direct regression of outcome on treatment (confounded)
2. **GAT-IV (2SLS) Estimate**: Causal effect using synthetic instrument (debiased)

### Sample Output:
```
--- Causal Effect Estimation Results ---
📈 Biased OLS Estimate (Y ~ T): 0.0295
✅ GAT-IV (2SLS) ATE Estimate: -11.4692

Note: Estimates are on standardized data.
A positive ATE suggests beneficial treatment effects.
```

**Note**: Results are on standardized data. The magnitude difference between OLS and GAT-IV estimates indicates the presence and correction of confounding bias.

---

## 🏗️ Architecture Details

### Data Flow
1. **Input**: Covariates matrix (age, education, race, marital status, etc.)
2. **Graph Construction**: Fully-connected graph of covariate relationships  
3. **GAT Processing**: Learns embeddings capturing variable interdependencies
4. **Weight Generation**: Linear layer produces combination weights
5. **Synthesis**: Weighted sum creates synthetic instrumental variable
6. **Causal Inference**: 2SLS estimation using synthetic instrument

### Model Components
- **GATConv Layers**: Multi-head attention for learning variable relationships
- **Embedding Dimension**: 64 (configurable)  
- **Attention Heads**: 8 heads in first layer, 1 in second
- **Dropout**: 0.1 for regularization
- **Output**: Single synthetic instrument per sample

---

## 🔬 Dataset Information

The project uses the Lalonde NSW dataset, a standard benchmark in causal inference:
- **Treatment**: Job training program participation
- **Outcome**: 1978 earnings (re78)
- **Covariates**: Age, education, race, marital status, previous earnings
- **Sample Size**: ~614 observations
- **Fallback**: Synthetic data with similar characteristics if dataset unavailable

---

## 🛠️ Project Structure

```
synthetic-instrumental-variables/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── data_loader.py           # Dataset loading and preprocessing  
│   ├── model.py                 # GAT architecture definition
│   ├── loss.py                  # Custom IV loss function
│   ├── train.py                 # Training script with CLI
│   └── evaluate.py              # Evaluation and ATE estimation
├── models/                      # Saved model directory (created automatically)
├── requirements.txt             # Python dependencies
├── test_installation.py         # Installation verification script
├── run.sh                       # Linux/macOS execution script
├── run.bat                      # Windows execution script
└── README.md                    # This file
```

---

## 🧮 Mathematical Foundation

### IV Relevance Condition
The synthetic instrument `s` must be correlated with treatment `T`:
```
Relevance Loss = -Cov(s,T)²
```

### IV Exogeneity Condition  
The instrument must be uncorrelated with outcome residuals:
```
Exogeneity Loss = Cov(s, Y-Ŷ)²
```

### Combined Objective
```
Total Loss = Relevance Loss + λ × Exogeneity Loss
```

Where λ balances the two conditions (default: 0.8).

---

## 🔍 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies installed via `pip install -r requirements.txt`
2. **CUDA Issues**: Model automatically uses CPU if CUDA unavailable
3. **Memory Issues**: Reduce batch size or embedding dimensions for large datasets
4. **Convergence Issues**: Adjust learning rate or lambda value

### Platform-Specific Notes

- **Windows**: Use `run.bat` instead of `run.sh`
- **Linux/macOS**: Ensure bash is available for `run.sh`
- **Memory Constraints**: GAT scales with O(n²) for n variables

---

## � Expected Results

With proper hyperparameters, you should observe:
- Decreasing total loss during training
- Negative relevance loss (good instrument-treatment correlation)
- Low exogeneity loss (weak instrument-residual correlation)  
- Meaningful difference between OLS and GAT-IV estimates

---

## 🤝 Contributing

Contributions welcome! Please focus on:
- Improved loss function formulations
- Additional benchmark datasets
- Performance optimizations
- Enhanced documentation

---

## 📚 References

This implementation is inspired by recent advances in:
- Graph Neural Networks for causal inference
- Synthetic instrumental variable generation
- Deep learning approaches to econometrics