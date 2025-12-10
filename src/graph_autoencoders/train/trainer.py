"""Training utilities for Graph Autoencoders."""

import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data
from tqdm import tqdm

from ..utils.device import get_device


class Trainer:
    """Trainer class for Graph Autoencoders.
    
    Args:
        model: Graph Autoencoder model.
        device: Device to train on.
        lr: Learning rate.
        weight_decay: Weight decay for optimizer.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
    ):
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)
        
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        
        self.train_losses = []
        self.val_metrics = []
    
    def train_epoch(self, data: Data) -> float:
        """Train for one epoch.
        
        Args:
            data: Graph data object.
            
        Returns:
            Training loss.
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move data to device
        x = data.x.to(self.device)
        train_edge_index = data.train_pos_edge_index.to(self.device)
        
        # Forward pass
        z = self.model.encode(x, train_edge_index)
        loss = self.model.recon_loss(z, train_edge_index)
        
        # Add KL divergence loss for VGAE
        if hasattr(self.model, "kl_loss"):
            kl_loss = self.model.kl_loss()
            loss = loss + kl_loss
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, data: Data) -> Dict[str, float]:
        """Evaluate the model.
        
        Args:
            data: Graph data object.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        self.model.eval()
        
        with torch.no_grad():
            x = data.x.to(self.device)
            train_edge_index = data.train_pos_edge_index.to(self.device)
            
            z = self.model.encode(x, train_edge_index)
            
            # Link prediction metrics
            auc = self.model.test(
                z, data.test_pos_edge_index, data.test_neg_edge_index
            )
            
            # Additional metrics
            metrics = {"auc": auc}
            
            # Add KL divergence for VGAE
            if hasattr(self.model, "kl_loss"):
                kl_loss = self.model.kl_loss()
                metrics["kl_loss"] = kl_loss.item()
        
        return metrics
    
    def train(
        self,
        data: Data,
        epochs: int = 100,
        eval_freq: int = 10,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """Train the model.
        
        Args:
            data: Graph data object.
            epochs: Number of training epochs.
            eval_freq: Evaluation frequency.
            verbose: Whether to print progress.
            
        Returns:
            Dictionary of training history.
        """
        if verbose:
            pbar = tqdm(range(epochs), desc="Training")
        else:
            pbar = range(epochs)
        
        start_time = time.time()
        
        for epoch in pbar:
            # Training
            train_loss = self.train_epoch(data)
            self.train_losses.append(train_loss)
            
            # Evaluation
            if epoch % eval_freq == 0 or epoch == epochs - 1:
                val_metrics = self.evaluate(data)
                self.val_metrics.append(val_metrics)
                
                if verbose:
                    pbar.set_postfix(
                        {
                            "loss": f"{train_loss:.4f}",
                            "auc": f"{val_metrics['auc']:.4f}",
                        }
                    )
        
        training_time = time.time() - start_time
        
        return {
            "train_losses": self.train_losses,
            "val_metrics": self.val_metrics,
            "training_time": training_time,
        }
