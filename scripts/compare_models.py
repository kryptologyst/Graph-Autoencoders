#!/usr/bin/env python3
"""Compare different Graph Autoencoder architectures."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any

import torch
import yaml

from src.graph_autoencoders.data.loader import load_cora_dataset, generate_synthetic_graph
from src.graph_autoencoders.models.gae import create_gae_model, create_vgae_model
from src.graph_autoencoders.train.trainer import Trainer
from src.graph_autoencoders.eval.metrics import compare_models
from src.graph_autoencoders.utils.device import set_seed, get_device


def main():
    """Compare different GAE architectures."""
    parser = argparse.ArgumentParser(description="Compare Graph Autoencoder architectures")
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="cora",
        choices=["cora", "synthetic"],
        help="Dataset to use"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="comparison_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=50,
        help="Number of training epochs"
    )
    
    args = parser.parse_args()
    
    # Set up
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")
    
    # Load data
    if args.dataset == "cora":
        data, dataset_name = load_cora_dataset()
    else:
        data = generate_synthetic_graph()
        dataset_name = "synthetic"
    
    print(f"Loaded dataset: {dataset_name}")
    print(f"Graph statistics: {data.num_nodes} nodes, {data.edge_index.size(1)} edges")
    
    # Define models to compare
    models_config = {
        "GCN-GAE": {
            "encoder_type": "gcn",
            "hidden_channels": 64,
            "out_channels": 32,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "GAT-GAE": {
            "encoder_type": "gat",
            "hidden_channels": 64,
            "out_channels": 32,
            "num_heads": 4,
            "dropout": 0.0,
        },
        "GraphSAGE-GAE": {
            "encoder_type": "sage",
            "hidden_channels": 64,
            "out_channels": 32,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "VGAE": {
            "encoder_type": "variational",
            "hidden_channels": 64,
            "out_channels": 32,
            "dropout": 0.0,
        },
    }
    
    # Train and evaluate models
    results = {}
    models = {}
    
    for model_name, config in models_config.items():
        print(f"\nTraining {model_name}...")
        
        # Create model
        if config["encoder_type"] == "variational":
            model = create_vgae_model(
                in_channels=data.num_node_features,
                hidden_channels=config["hidden_channels"],
                out_channels=config["out_channels"],
                dropout=config["dropout"],
            )
        else:
            model = create_gae_model(
                encoder_type=config["encoder_type"],
                in_channels=data.num_node_features,
                hidden_channels=config["hidden_channels"],
                out_channels=config["out_channels"],
                num_layers=config.get("num_layers", 2),
                dropout=config["dropout"],
            )
        
        # Train model
        trainer = Trainer(model=model, device=device, lr=0.01)
        
        start_time = time.time()
        history = trainer.train(
            data=data,
            epochs=args.epochs,
            eval_freq=10,
            verbose=False,
        )
        training_time = time.time() - start_time
        
        # Evaluate model
        metrics = compare_models({model_name: model}, data, device)[model_name]
        
        # Store results
        results[model_name] = {
            "config": config,
            "metrics": metrics,
            "training_time": training_time,
            "final_loss": history["train_losses"][-1],
            "num_parameters": sum(p.numel() for p in model.parameters()),
        }
        
        models[model_name] = model
        
        print(f"  AUC: {metrics['auc']:.4f}")
        print(f"  AP: {metrics['ap']:.4f}")
        print(f"  Training time: {training_time:.2f}s")
        print(f"  Parameters: {results[model_name]['num_parameters']:,}")
    
    # Print comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON RESULTS")
    print("="*80)
    print(f"{'Model':<15} {'AUC':<8} {'AP':<8} {'Time(s)':<10} {'Params':<10}")
    print("-"*80)
    
    for model_name, result in results.items():
        print(f"{model_name:<15} {result['metrics']['auc']:<8.4f} {result['metrics']['ap']:<8.4f} "
              f"{result['training_time']:<10.2f} {result['num_parameters']:<10,}")
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]["metrics"]["auc"])
    print(f"\nBest model: {best_model[0]} (AUC: {best_model[1]['metrics']['auc']:.4f})")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Save detailed results
    with open(output_dir / "comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Save best model
    torch.save(best_model[0], output_dir / "best_model.pt")
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
