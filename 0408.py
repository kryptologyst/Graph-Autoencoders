#!/usr/bin/env python3
"""
Modernized Graph Autoencoder Implementation

This is the original simple implementation, now modernized with:
- Type hints and proper documentation
- Device fallback (CUDA → MPS → CPU)
- Deterministic seeding
- Better error handling
- Cleaner code structure

For the full-featured implementation, see the src/ directory.
"""

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, GAE
from torch_geometric.utils import train_test_split_edges
from typing import Tuple


def get_device() -> torch.device:
    """Get the best available device with fallback chain."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GCNEncoder(torch.nn.Module):
    """GCN-based encoder for Graph Autoencoder."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


def train_epoch(model: GAE, x: torch.Tensor, train_edge_index: torch.Tensor, 
                optimizer: torch.optim.Optimizer) -> float:
    """Train for one epoch."""
    model.train()
    optimizer.zero_grad()
    z = model.encode(x, train_edge_index)
    loss = model.recon_loss(z, train_edge_index)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model: GAE, x: torch.Tensor, train_edge_index: torch.Tensor,
             test_pos_edge_index: torch.Tensor, test_neg_edge_index: torch.Tensor) -> float:
    """Evaluate the model."""
    model.eval()
    z = model.encode(x, train_edge_index)
    auc = model.test(z, test_pos_edge_index, test_neg_edge_index)
    return auc


def main():
    """Main training function."""
    # Set up
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")
    
    # Load and prepare the Cora dataset
    print("Loading Cora dataset...")
    dataset = Planetoid(root='data/Cora', name='Cora')
    data = dataset[0]
    data = train_test_split_edges(data)
    
    print(f"Dataset: {data.num_nodes} nodes, {data.edge_index.size(1)} edges")
    print(f"Features: {data.num_node_features}")
    
    # Create model
    encoder = GCNEncoder(data.num_node_features, 64)
    model = GAE(encoder).to(device)
    
    # Prepare data
    x = data.x.to(device)
    train_edge_index = data.train_pos_edge_index.to(device)
    
    # Initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Starting training...")
    
    # Training loop
    for epoch in range(1, 101):
        loss = train_epoch(model, x, train_edge_index, optimizer)
        
        if epoch % 10 == 0:
            auc = evaluate(model, x, train_edge_index, 
                          data.test_pos_edge_index, data.test_neg_edge_index)
            print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, Test AUC: {auc:.4f}")
    
    print("Training completed!")


if __name__ == "__main__":
    main()