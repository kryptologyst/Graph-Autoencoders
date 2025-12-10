"""Data loading and preprocessing utilities."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import train_test_split_edges, to_networkx
import networkx as nx


def load_cora_dataset(data_dir: str = "data") -> Tuple[Data, str]:
    """Load the Cora dataset.
    
    Args:
        data_dir: Directory to store the dataset.
        
    Returns:
        Tuple of (data, dataset_name).
    """
    dataset = Planetoid(root=data_dir, name="Cora")
    data = dataset[0]
    data = train_test_split_edges(data, val_ratio=0.05, test_ratio=0.1)
    return data, "Cora"


def generate_synthetic_graph(
    num_nodes: int = 1000,
    num_edges: int = 2000,
    num_features: int = 16,
    num_classes: int = 7,
    seed: int = 42,
) -> Data:
    """Generate a synthetic graph for testing.
    
    Args:
        num_nodes: Number of nodes.
        num_edges: Number of edges.
        num_features: Number of node features.
        num_classes: Number of node classes.
        seed: Random seed.
        
    Returns:
        Synthetic graph data.
    """
    np.random.seed(seed)
    
    # Generate random features
    x = torch.randn(num_nodes, num_features)
    
    # Generate random edges
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_index = torch.unique(edge_index, dim=1)  # Remove duplicates
    
    # Generate random labels
    y = torch.randint(0, num_classes, (num_nodes,))
    
    data = Data(x=x, edge_index=edge_index, y=y)
    
    # Split edges for link prediction
    data = train_test_split_edges(data, val_ratio=0.05, test_ratio=0.1)
    
    return data


def get_graph_statistics(data: Data) -> Dict[str, Union[int, float]]:
    """Get basic statistics about the graph.
    
    Args:
        data: Graph data object.
        
    Returns:
        Dictionary of graph statistics.
    """
    stats = {
        "num_nodes": data.num_nodes,
        "num_edges": data.edge_index.size(1),
        "num_features": data.num_node_features,
        "num_classes": data.num_classes if hasattr(data, "num_classes") else None,
        "density": data.edge_index.size(1) / (data.num_nodes * (data.num_nodes - 1) / 2),
    }
    
    # Add train/val/test edge counts if available
    if hasattr(data, "train_pos_edge_index"):
        stats["train_edges"] = data.train_pos_edge_index.size(1)
    if hasattr(data, "val_pos_edge_index"):
        stats["val_edges"] = data.val_pos_edge_index.size(1)
    if hasattr(data, "test_pos_edge_index"):
        stats["test_edges"] = data.test_pos_edge_index.size(1)
    
    return stats


def to_networkx_graph(data: Data, max_nodes: int = 1000) -> nx.Graph:
    """Convert PyG data to NetworkX graph for visualization.
    
    Args:
        data: PyTorch Geometric data object.
        max_nodes: Maximum number of nodes to include (for large graphs).
        
    Returns:
        NetworkX graph.
    """
    if data.num_nodes > max_nodes:
        # Sample a subgraph
        node_indices = torch.randperm(data.num_nodes)[:max_nodes]
        subgraph = data.subgraph(node_indices)
        return to_networkx(subgraph, to_undirected=True)
    else:
        return to_networkx(data, to_undirected=True)
