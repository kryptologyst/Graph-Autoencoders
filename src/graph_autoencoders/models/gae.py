"""Graph Autoencoder model implementations."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GAE, VGAE, GATConv, SAGEConv


class GCNEncoder(nn.Module):
    """GCN-based encoder for Graph Autoencoder.
    
    Args:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        num_layers: Number of GCN layers.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, out_channels))
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features.
            edge_index: Edge indices.
            
        Returns:
            Node embeddings.
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GATEncoder(nn.Module):
    """GAT-based encoder for Graph Autoencoder.
    
    Args:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        num_heads: Number of attention heads.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dropout = dropout
        
        self.conv1 = GATConv(in_channels, hidden_channels, heads=num_heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * num_heads, out_channels, heads=1, dropout=dropout)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features.
            edge_index: Edge indices.
            
        Returns:
            Node embeddings.
        """
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGEEncoder(nn.Module):
    """GraphSAGE-based encoder for Graph Autoencoder.
    
    Args:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        num_layers: Number of GraphSAGE layers.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, out_channels))
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features.
            edge_index: Edge indices.
            
        Returns:
            Node embeddings.
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class VariationalGCNEncoder(nn.Module):
    """Variational GCN encoder for VGAE.
    
    Args:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dropout = dropout
        
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv_mu = GCNConv(hidden_channels, out_channels)
        self.conv_logvar = GCNConv(hidden_channels, out_channels)
    
    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Node features.
            edge_index: Edge indices.
            
        Returns:
            Tuple of (mean, log_variance) for variational inference.
        """
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv_mu(x, edge_index), self.conv_logvar(x, edge_index)


def create_gae_model(
    encoder_type: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    **kwargs,
) -> GAE:
    """Create a Graph Autoencoder model.
    
    Args:
        encoder_type: Type of encoder ('gcn', 'gat', 'sage').
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        **kwargs: Additional arguments for encoder.
        
    Returns:
        Graph Autoencoder model.
    """
    if encoder_type.lower() == "gcn":
        encoder = GCNEncoder(in_channels, hidden_channels, out_channels, **kwargs)
    elif encoder_type.lower() == "gat":
        encoder = GATEncoder(in_channels, hidden_channels, out_channels, **kwargs)
    elif encoder_type.lower() == "sage":
        encoder = GraphSAGEEncoder(in_channels, hidden_channels, out_channels, **kwargs)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
    
    return GAE(encoder)


def create_vgae_model(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    dropout: float = 0.0,
) -> VGAE:
    """Create a Variational Graph Autoencoder model.
    
    Args:
        in_channels: Number of input features.
        hidden_channels: Number of hidden features.
        out_channels: Number of output features.
        dropout: Dropout rate.
        
    Returns:
        Variational Graph Autoencoder model.
    """
    encoder = VariationalGCNEncoder(in_channels, hidden_channels, out_channels, dropout)
    return VGAE(encoder)
