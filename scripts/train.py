#!/usr/bin/env python3
"""Main training script for Graph Autoencoders."""

import argparse
import os
from pathlib import Path
from typing import Dict, Any

import torch
import yaml
from omegaconf import OmegaConf

from src.graph_autoencoders.data.loader import load_cora_dataset, generate_synthetic_graph
from src.graph_autoencoders.models.gae import create_gae_model, create_vgae_model
from src.graph_autoencoders.train.trainer import Trainer
from src.graph_autoencoders.eval.metrics import evaluate_model
from src.graph_autoencoders.utils.device import set_seed, get_device


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Graph Autoencoder")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="outputs",
        help="Output directory for results"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    set_seed(config["system"]["seed"])
    
    # Get device
    if config["system"]["device"] == "auto":
        device = get_device()
    else:
        device = torch.device(config["system"]["device"])
    
    print(f"Using device: {device}")
    
    # Load data
    if config["data"]["dataset"] == "cora":
        data, dataset_name = load_cora_dataset(config["data"]["data_dir"])
    elif config["data"]["dataset"] == "synthetic":
        data = generate_synthetic_graph(**config["data"]["synthetic"])
        dataset_name = "synthetic"
    else:
        raise ValueError(f"Unknown dataset: {config['data']['dataset']}")
    
    print(f"Loaded dataset: {dataset_name}")
    print(f"Graph statistics: {data.num_nodes} nodes, {data.edge_index.size(1)} edges")
    
    # Create model
    if config["model"]["encoder_type"] == "variational":
        model = create_vgae_model(
            in_channels=data.num_node_features,
            hidden_channels=config["model"]["hidden_channels"],
            out_channels=config["model"]["out_channels"],
            dropout=config["model"]["dropout"],
        )
    else:
        model = create_gae_model(
            encoder_type=config["model"]["encoder_type"],
            in_channels=data.num_node_features,
            hidden_channels=config["model"]["hidden_channels"],
            out_channels=config["model"]["out_channels"],
            num_layers=config["model"]["num_layers"],
            dropout=config["model"]["dropout"],
        )
    
    print(f"Created model: {config['model']['encoder_type']}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        data=data,
        epochs=config["training"]["epochs"],
        eval_freq=config["training"]["eval_freq"],
        verbose=args.verbose,
    )
    
    # Final evaluation
    print("Evaluating model...")
    final_metrics = evaluate_model(model, data, device)
    
    # Print results
    print("\n" + "="*50)
    print("TRAINING RESULTS")
    print("="*50)
    print(f"Final AUC: {final_metrics['auc']:.4f}")
    print(f"Final AP: {final_metrics['ap']:.4f}")
    print(f"Training time: {history['training_time']:.2f} seconds")
    
    if "kl_loss" in final_metrics:
        print(f"KL Loss: {final_metrics['kl_loss']:.4f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Save model
    torch.save(model.state_dict(), output_dir / "model.pt")
    
    # Save metrics
    import json
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    
    # Save training history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
