"""Evaluation metrics and utilities for Graph Autoencoders."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.data import Data


class MetricsCalculator:
    """Calculator for various evaluation metrics."""
    
    @staticmethod
    def link_prediction_metrics(
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
    ) -> Dict[str, float]:
        """Calculate link prediction metrics.
        
        Args:
            pos_scores: Scores for positive edges.
            neg_scores: Scores for negative edges.
            
        Returns:
            Dictionary of metrics.
        """
        # Combine positive and negative scores
        scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
        labels = torch.cat([
            torch.ones(pos_scores.size(0)),
            torch.zeros(neg_scores.size(0))
        ]).cpu().numpy()
        
        # Calculate metrics
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
        
        return {"auc": auc, "ap": ap}
    
    @staticmethod
    def hits_at_k(
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        k_values: List[int] = [1, 3, 10],
    ) -> Dict[str, float]:
        """Calculate Hits@K metrics.
        
        Args:
            pos_scores: Scores for positive edges.
            neg_scores: Scores for negative edges.
            k_values: List of K values to evaluate.
            
        Returns:
            Dictionary of Hits@K metrics.
        """
        metrics = {}
        
        for k in k_values:
            # For each positive edge, check if it ranks in top-k
            hits = 0
            total = pos_scores.size(0)
            
            for i in range(total):
                pos_score = pos_scores[i]
                neg_scores_sample = neg_scores[i * 100:(i + 1) * 100]  # Sample negatives
                
                # Count how many negatives have higher scores
                higher_negatives = (neg_scores_sample > pos_score).sum().item()
                
                if higher_negatives < k:
                    hits += 1
            
            metrics[f"hits@{k}"] = hits / total
        
        return metrics
    
    @staticmethod
    def embedding_quality_metrics(
        embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Calculate embedding quality metrics.
        
        Args:
            embeddings: Node embeddings.
            labels: Node labels (optional).
            
        Returns:
            Dictionary of quality metrics.
        """
        metrics = {}
        
        # Embedding statistics
        metrics["embedding_norm_mean"] = torch.norm(embeddings, dim=1).mean().item()
        metrics["embedding_norm_std"] = torch.norm(embeddings, dim=1).std().item()
        
        # Pairwise distance statistics
        pairwise_distances = torch.pdist(embeddings)
        metrics["pairwise_distance_mean"] = pairwise_distances.mean().item()
        metrics["pairwise_distance_std"] = pairwise_distances.std().item()
        
        return metrics


def evaluate_model(
    model: torch.nn.Module,
    data: Data,
    device: torch.device,
    num_neg_samples: int = 100,
) -> Dict[str, float]:
    """Comprehensive model evaluation.
    
    Args:
        model: Trained model.
        data: Graph data object.
        device: Device to run evaluation on.
        num_neg_samples: Number of negative samples per positive edge.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    model.eval()
    
    with torch.no_grad():
        # Get embeddings
        x = data.x.to(device)
        train_edge_index = data.train_pos_edge_index.to(device)
        z = model.encode(x, train_edge_index)
        
        # Link prediction on test set
        test_pos_edge_index = data.test_pos_edge_index.to(device)
        test_neg_edge_index = data.test_neg_edge_index.to(device)
        
        # Calculate scores
        pos_scores = model.decode(z, test_pos_edge_index)
        neg_scores = model.decode(z, test_neg_edge_index)
        
        # Calculate metrics
        calculator = MetricsCalculator()
        
        metrics = calculator.link_prediction_metrics(pos_scores, neg_scores)
        
        # Add embedding quality metrics
        embedding_metrics = calculator.embedding_quality_metrics(z, data.y)
        metrics.update(embedding_metrics)
        
        # Add model complexity metrics
        metrics["num_parameters"] = sum(p.numel() for p in model.parameters())
        metrics["num_trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
    
    return metrics


def compare_models(
    models: Dict[str, torch.nn.Module],
    data: Data,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Compare multiple models.
    
    Args:
        models: Dictionary of model names to models.
        data: Graph data object.
        device: Device to run evaluation on.
        
    Returns:
        Dictionary of model names to metrics.
    """
    results = {}
    
    for name, model in models.items():
        results[name] = evaluate_model(model, data, device)
    
    return results
