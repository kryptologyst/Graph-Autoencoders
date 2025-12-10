#!/usr/bin/env python3
"""Quick start script for Graph Autoencoders."""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False


def main():
    """Main quick start function."""
    print("🚀 Graph Autoencoders Quick Start")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detected")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Run tests
    if not run_command("python -m pytest tests/ -v", "Running tests"):
        print("⚠️  Tests failed, but continuing...")
    
    # Train a simple model
    print("\n🎯 Training a simple GCN-based Graph Autoencoder...")
    if run_command("python scripts/train.py --config configs/default.yaml --epochs 20", 
                   "Training model"):
        print("✅ Model training completed!")
    else:
        print("❌ Model training failed")
        sys.exit(1)
    
    # Show demo instructions
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the interactive demo:")
    print("   streamlit run demo/app.py")
    print("\n2. Compare different models:")
    print("   python scripts/compare_models.py")
    print("\n3. Train with different configurations:")
    print("   python scripts/train.py --config configs/vgae.yaml")
    print("\n4. Explore the code in src/ directory")
    print("\n📚 See README.md for detailed documentation")


if __name__ == "__main__":
    main()
