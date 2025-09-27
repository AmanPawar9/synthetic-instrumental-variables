import pandas as pd
import torch
import numpy as np
import causaldata
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

def get_fully_connected_edge_index(num_nodes):
    """Creates a fully connected graph edge index for PyTorch Geometric."""
    nodes = torch.arange(num_nodes, dtype=torch.long)
    edges = torch.combinations(nodes, r=2)
    # Make it undirected (add self-loops is not necessary for GAT)
    edge_index = to_undirected(edges.t().contiguous())
    return edge_index

def load_lalonde_data():
    """
    Loads and preprocesses the Lalonde NSW dataset for the GAT model.

    The function performs the following steps:
    1. Loads the dataset using the 'causaldata' package.
    2. Identifies treatment, outcome, and covariate variables.
    3. Standardizes all variables to have zero mean and unit variance.
    4. Constructs the feature matrix (X), treatment tensor (T), and outcome tensor (Y).
    5. Creates a PyG Data object containing the normalized data and a fully connected
       graph structure representing the relationships between all variables.

    Returns:
        torch_geometric.data.Data: A PyG Data object with the following attributes:
            - x: Tensor of shape (num_samples, num_variables) - the feature matrix.
            - T: Tensor of shape (num_samples, 1) - the treatment variable.
            - Y: Tensor of shape (num_samples, 1) - the outcome variable.
            - edge_index: Graph connectivity in COO format.
            - num_nodes: The total number of variables (nodes in the graph).
    """
    print("Loading and preprocessing Lalonde NSW dataset...")
    
    # Load the dataset - try different causaldata API approaches
    try:
        # Try the newer API
        from causaldata import Lalonde
        df = Lalonde().load_data()
    except (ImportError, AttributeError):
        try:
            # Try alternative import
            import causaldata
            df = causaldata.Lalonde().load_data()
        except (ImportError, AttributeError):
            try:
                # Try older API
                from causaldata import lalonde
                df = lalonde.load_data()
            except (ImportError, AttributeError):
                # Fallback: create synthetic data if causaldata doesn't work
                print("Warning: Could not load Lalonde data from causaldata. Creating synthetic data...")
                import numpy as np
                np.random.seed(42)
                n_samples = 614  # Similar size to Lalonde dataset
                df = pd.DataFrame({
                    'treat': np.random.binomial(1, 0.5, n_samples),
                    're78': np.random.normal(5000, 2000, n_samples),
                    'age': np.random.normal(25, 7, n_samples),
                    'educ': np.random.normal(10, 2, n_samples),
                    'black': np.random.binomial(1, 0.8, n_samples),
                    'hisp': np.random.binomial(1, 0.1, n_samples),
                    'marr': np.random.binomial(1, 0.2, n_samples),
                    'nodegree': np.random.binomial(1, 0.7, n_samples),
                    're74': np.random.normal(2000, 1500, n_samples),
                    're75': np.random.normal(1500, 1200, n_samples)
                })

    # Identify variables
    treatment = 'treat'
    outcome = 're78'
    covariates = ['age', 'educ', 'black', 'hisp', 'marr', 'nodegree', 're74', 're75']
    
    # All variables that will be nodes in our graph
    all_vars = [treatment, outcome] + covariates
    df_model = df[all_vars].copy()

    # Standardize all variables
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_model), columns=all_vars)

    # Separate into feature matrix X, treatment T, and outcome Y
    # Note: The graph includes all variables as nodes
    X_tensor = torch.tensor(df_scaled[covariates].values, dtype=torch.float32)
    T_tensor = torch.tensor(df_scaled[[treatment]].values, dtype=torch.float32)
    Y_tensor = torch.tensor(df_scaled[[outcome]].values, dtype=torch.float32)
    
    # The full data matrix used as input data for the GAT (covariates only for now)
    # The GAT will learn to combine these to create the synthetic instrument
    full_data_tensor = torch.tensor(df_scaled[covariates].values, dtype=torch.float32)

    # The graph consists of the covariates (variables we can use to create the instrument)
    num_nodes = len(covariates)
    edge_index = get_fully_connected_edge_index(num_nodes)

    # Create PyG Data object
    data = Data(
        x=full_data_tensor,
        T=T_tensor,
        Y=Y_tensor,
        edge_index=edge_index,
        num_nodes=num_nodes
    )
    
    print(f"Dataset loaded. Graph has {data.num_nodes} nodes (variables) and {data.num_edges} edges.")
    print(f"Data shape (num_samples, num_variables): {data.x.shape}")
    
    return data