"""Tests for Graph Autoencoder implementation."""

import pytest
import torch
import numpy as np

from src.graph_autoencoders.data.loader import generate_synthetic_graph, get_graph_statistics
from src.graph_autoencoders.models.gae import create_gae_model, create_vgae_model
from src.graph_autoencoders.train.trainer import Trainer
from src.graph_autoencoders.eval.metrics import evaluate_model
from src.graph_autoencoders.utils.device import set_seed, get_device


class TestDataLoader:
    """Test data loading utilities."""
    
    def test_synthetic_graph_generation(self):
        """Test synthetic graph generation."""
        data = generate_synthetic_graph(num_nodes=100, num_edges=200)
        
        assert data.num_nodes == 100
        assert data.edge_index.size(1) <= 200  # May be less due to duplicate removal
        assert data.x.size(1) == 16  # Default num_features
        assert hasattr(data, "train_pos_edge_index")
        assert hasattr(data, "test_pos_edge_index")
    
    def test_graph_statistics(self):
        """Test graph statistics calculation."""
        data = generate_synthetic_graph(num_nodes=50, num_edges=100)
        stats = get_graph_statistics(data)
        
        assert stats["num_nodes"] == 50
        assert stats["num_features"] == 16
        assert "density" in stats
        assert stats["density"] >= 0 and stats["density"] <= 1


class TestModels:
    """Test model implementations."""
    
    def test_gae_model_creation(self):
        """Test GAE model creation."""
        model = create_gae_model(
            encoder_type="gcn",
            in_channels=16,
            hidden_channels=32,
            out_channels=8
        )
        
        assert isinstance(model, torch.nn.Module)
        assert hasattr(model, "encode")
        assert hasattr(model, "decode")
        assert hasattr(model, "recon_loss")
    
    def test_vgae_model_creation(self):
        """Test VGAE model creation."""
        model = create_vgae_model(
            in_channels=16,
            hidden_channels=32,
            out_channels=8
        )
        
        assert isinstance(model, torch.nn.Module)
        assert hasattr(model, "encode")
        assert hasattr(model, "decode")
        assert hasattr(model, "recon_loss")
        assert hasattr(model, "kl_loss")
    
    def test_model_forward_pass(self):
        """Test model forward pass."""
        data = generate_synthetic_graph(num_nodes=50, num_edges=100)
        model = create_gae_model(
            encoder_type="gcn",
            in_channels=data.num_node_features,
            hidden_channels=16,
            out_channels=8
        )
        
        # Test encoding
        z = model.encode(data.x, data.train_pos_edge_index)
        assert z.size(0) == data.num_nodes
        assert z.size(1) == 8
        
        # Test decoding
        edge_scores = model.decode(z, data.test_pos_edge_index)
        assert edge_scores.size(0) == data.test_pos_edge_index.size(1)


class TestTraining:
    """Test training utilities."""
    
    def test_trainer_initialization(self):
        """Test trainer initialization."""
        data = generate_synthetic_graph(num_nodes=50, num_edges=100)
        model = create_gae_model(
            encoder_type="gcn",
            in_channels=data.num_node_features,
            hidden_channels=16,
            out_channels=8
        )
        
        trainer = Trainer(model=model, device=torch.device("cpu"))
        assert trainer.model == model
        assert isinstance(trainer.optimizer, torch.optim.Adam)
    
    def test_training_epoch(self):
        """Test single training epoch."""
        set_seed(42)
        data = generate_synthetic_graph(num_nodes=50, num_edges=100)
        model = create_gae_model(
            encoder_type="gcn",
            in_channels=data.num_node_features,
            hidden_channels=16,
            out_channels=8
        )
        
        trainer = Trainer(model=model, device=torch.device("cpu"))
        loss = trainer.train_epoch(data)
        
        assert isinstance(loss, float)
        assert loss >= 0
    
    def test_evaluation(self):
        """Test model evaluation."""
        set_seed(42)
        data = generate_synthetic_graph(num_nodes=50, num_edges=100)
        model = create_gae_model(
            encoder_type="gcn",
            in_channels=data.num_node_features,
            hidden_channels=16,
            out_channels=8
        )
        
        trainer = Trainer(model=model, device=torch.device("cpu"))
        metrics = trainer.evaluate(data)
        
        assert "auc" in metrics
        assert isinstance(metrics["auc"], float)
        assert 0 <= metrics["auc"] <= 1


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_link_prediction_metrics(self):
        """Test link prediction metrics calculation."""
        from src.graph_autoencoders.eval.metrics import MetricsCalculator
        
        pos_scores = torch.rand(100)
        neg_scores = torch.rand(100)
        
        metrics = MetricsCalculator.link_prediction_metrics(pos_scores, neg_scores)
        
        assert "auc" in metrics
        assert "ap" in metrics
        assert 0 <= metrics["auc"] <= 1
        assert 0 <= metrics["ap"] <= 1
    
    def test_embedding_quality_metrics(self):
        """Test embedding quality metrics."""
        from src.graph_autoencoders.eval.metrics import MetricsCalculator
        
        embeddings = torch.randn(100, 16)
        metrics = MetricsCalculator.embedding_quality_metrics(embeddings)
        
        assert "embedding_norm_mean" in metrics
        assert "embedding_norm_std" in metrics
        assert "pairwise_distance_mean" in metrics
        assert "pairwise_distance_std" in metrics


class TestDeviceUtils:
    """Test device utilities."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test that seeds are set
        torch_rand = torch.rand(1)
        np_rand = np.random.rand(1)
        
        # Reset and set seed again
        set_seed(42)
        torch_rand2 = torch.rand(1)
        np_rand2 = np.random.rand(1)
        
        assert torch.allclose(torch_rand, torch_rand2)
        assert np.allclose(np_rand, np_rand2)
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda", "mps"]


if __name__ == "__main__":
    pytest.main([__file__])
