#!/usr/bin/env python3
"""
GAN Image Generator - Main Execution Script
Trains a DCGAN on CIFAR-10 and generates synthetic images
"""

import torch
import argparse
import os

from models.generator import Generator
from models.discriminator import Discriminator
from utils.data_loader import get_cifar10_dataloader
from utils.generate import create_comparison_grid
from train import train_gan, plot_losses


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train DCGAN on CIFAR-10')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0002, help='Learning rate')
    parser.add_argument('--latent-dim', type=int, default=100, help='Dimension of latent space')
    parser.add_argument('--output-dir', type=str, default='output', help='Output directory')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--num-generate', type=int, default=16, help='Number of images to generate')
    args = parser.parse_args()
    
    # Set device (with MPS support for Apple Silicon)
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device
    
    print("=" * 60)
    print("GAN Image Generator - DCGAN on CIFAR-10")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"Latent Dimension: {args.latent_dim}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    print("\nLoading CIFAR-10 dataset...")
    dataloader = get_cifar10_dataloader(batch_size=args.batch_size)
    print(f"Dataset loaded: {len(dataloader.dataset)} images")
    print(f"Batches per epoch: {len(dataloader)}")
    
    # Initialize models
    print("\nInitializing Generator and Discriminator...")
    generator = Generator(latent_dim=args.latent_dim)
    discriminator = Discriminator()
    
    # Count parameters
    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Generator parameters: {g_params:,}")
    print(f"Discriminator parameters: {d_params:,}")
    
    # Train GAN
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    generator, discriminator, g_losses, d_losses = train_gan(
        generator=generator,
        discriminator=discriminator,
        dataloader=dataloader,
        num_epochs=args.epochs,
        lr=args.lr,
        latent_dim=args.latent_dim,
        device=device,
        output_dir=args.output_dir
    )
    
    # Plot training losses
    print("\nPlotting training losses...")
    plot_losses(g_losses, d_losses, args.output_dir)
    
    # Generate final images
    print("\n" + "=" * 60)
    print("Generating Final Images...")
    print("=" * 60)
    generator.eval()
    fake_images = create_comparison_grid(
        generator=generator,
        num_images=args.num_generate,
        latent_dim=args.latent_dim,
        device=device,
        output_dir=args.output_dir
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nGenerated images saved to: {args.output_dir}/")
    print(f"  - Final grid: {args.output_dir}/final_generated_grid.png")
    print(f"  - Individual images: {args.output_dir}/generated_image_*.png")
    print(f"  - Training samples: {args.output_dir}/generated_images/")
    print(f"  - Model checkpoints: {args.output_dir}/checkpoints/")
    print(f"  - Loss plot: {args.output_dir}/training_losses.png")
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
