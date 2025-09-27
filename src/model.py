import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATInstrumentSynthesizer(nn.Module):
    """
    A Graph Attention Network (GAT) to synthesize an instrumental variable.

    This model learns an optimal combination of input variables (covariates) to
    form a synthetic instrument 's'. The architecture is as follows:
    1. An initial feature matrix for the variables (nodes) is created, e.g., an identity matrix.
    2. Two GAT layers process the graph of variables to learn sophisticated embeddings
       that capture their interdependencies.
    3. A final linear layer maps these learned embeddings to a single weight vector.
    4. The synthetic instrument 's' is constructed by taking a weighted sum of the
       original input data, using the learned weights.
    """
    def __init__(self, num_variables, embedding_dim=32, heads=4, dropout=0.1):
        """
        Args:
            num_variables (int): The number of input variables (nodes in the graph).
            embedding_dim (int): The dimensionality of the hidden embeddings.
            heads (int): The number of attention heads in the GAT layers.
            dropout (float): Dropout rate for regularization.
        """
        super(GATInstrumentSynthesizer, self).__init__()
        self.num_variables = num_variables
        self.embedding_dim = embedding_dim
        
        # An identity matrix serves as the initial unique feature for each variable node
        self.initial_features = nn.Parameter(torch.eye(num_variables), requires_grad=False)

        # GAT layers
        self.gat1 = GATConv(num_variables, embedding_dim, heads=heads, dropout=dropout)
        self.gat2 = GATConv(embedding_dim * heads, embedding_dim, heads=1, concat=False, dropout=dropout)

        # Output layer to generate the final weights for combining variables
        self.output_weights_layer = nn.Linear(embedding_dim, 1)

    def forward(self, data_matrix, edge_index):
        """
        Forward pass to generate the synthetic instrument.

        Args:
            data_matrix (torch.Tensor): The input data of shape (num_samples, num_variables).
            edge_index (torch.Tensor): The graph connectivity.

        Returns:
            torch.Tensor: The synthesized instrumental variable 's' of shape (num_samples, 1).
        """
        # The GAT operates on the graph of variables, so we use the initial features
        x = self.initial_features

        # Apply GAT layers
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)
        variable_embeddings = self.gat2(x, edge_index) # Shape: (num_variables, embedding_dim)

        # Generate the weights for combining variables
        # These weights are learned based on the graph structure
        instrument_weights = self.output_weights_layer(variable_embeddings) # Shape: (num_variables, 1)
        
        # Normalize weights to prevent scale explosion (optional but good practice)
        instrument_weights = F.softmax(instrument_weights, dim=0)

        # Synthesize the instrument 's' by applying learned weights to the input data
        # s = X * w
        synthetic_instrument = torch.matmul(data_matrix, instrument_weights) # Shape: (num_samples, 1)

        return synthetic_instrument