import torch
import torch.nn.functional as F
from torch_geometric.nn.models import AttentiveFP

class SolubilityGNN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels, edge_dim):
        super(SolubilityGNN, self).__init__()
        torch.manual_seed(12345)
        
        self.model = AttentiveFP(
            in_channels=num_node_features,
            hidden_channels=hidden_channels,
            out_channels=1,
            edge_dim=edge_dim,
            num_layers=3,
            num_timesteps=2,
            dropout=0.2
        )

    def forward(self, x, edge_index, edge_attr, batch):
        out = self.model(x, edge_index, edge_attr, batch)
        return out
