import torch
import torch.nn as nn
import torch.optim as optim
import os
from torchvision.utils import save_image
import matplotlib.pyplot as plt

from models.generator import Generator
from models.discriminator import Discriminator
from utils.data_loader import get_cifar10_dataloader


def train_gan(
    generator,
    discriminator,
    dataloader,
    num_epochs=50,
    lr=0.0002,
    beta1=0.5,
    latent_dim=100,
    device='cuda',
    output_dir='output'
):
    """
    Train GAN with adversarial training
    
    Args:
        generator: Generator network
        discriminator: Discriminator network
        dataloader: DataLoader for training data
        num_epochs: Number of training epochs
        lr: Learning rate
        beta1: Adam optimizer beta1 parameter
        latent_dim: Dimension of latent space
        device: Device to train on ('cuda' or 'cpu')
        output_dir: Directory to save outputs
    
    Returns:
        Tuple of (generator, discriminator, g_losses, d_losses)
    """
    
    # Create output directories
    os.makedirs(f'{output_dir}/checkpoints', exist_ok=True)
    os.makedirs(f'{output_dir}/generated_images', exist_ok=True)
    
    # Move models to device
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Optimizers
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
    
    # Fixed noise for consistent sample generation
    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)
    
    # Training history
    g_losses = []
    d_losses = []
    
    print(f"Starting training on {device}...")
    print(f"Total epochs: {num_epochs}")
    print(f"Batches per epoch: {len(dataloader)}")
    
    for epoch in range(num_epochs):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        
        for i, (real_images, _) in enumerate(dataloader):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            
            # Labels with label smoothing
            real_labels = torch.full((batch_size, 1, 1, 1), 0.9, device=device)
            fake_labels = torch.full((batch_size, 1, 1, 1), 0.0, device=device)
            
            # ==================
            # Train Discriminator
            # ==================
            optimizer_d.zero_grad()
            
            # Real images
            output_real = discriminator(real_images)
            loss_d_real = criterion(output_real, real_labels)
            
            # Fake images
            noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
            fake_images = generator(noise)
            output_fake = discriminator(fake_images.detach())
            loss_d_fake = criterion(output_fake, fake_labels)
            
            # Total discriminator loss
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_d.step()
            
            # ==================
            # Train Generator
            # ==================
            optimizer_g.zero_grad()
            
            # Generate fake images and get discriminator output
            output_fake = discriminator(fake_images)
            loss_g = criterion(output_fake, real_labels)  # Generator wants discriminator to think images are real
            
            loss_g.backward()
            optimizer_g.step()
            
            # Track losses
            epoch_g_loss += loss_g.item()
            epoch_d_loss += loss_d.item()
            
            # Print progress
            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{i}/{len(dataloader)}] "
                      f"Loss_D: {loss_d.item():.4f} Loss_G: {loss_g.item():.4f}")
        
        # Average losses for epoch
        avg_g_loss = epoch_g_loss / len(dataloader)
        avg_d_loss = epoch_d_loss / len(dataloader)
        g_losses.append(avg_g_loss)
        d_losses.append(avg_d_loss)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] completed - Avg Loss_D: {avg_d_loss:.4f}, Avg Loss_G: {avg_g_loss:.4f}")
        
        # Save sample images every 5 epochs
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                fake_samples = generator(fixed_noise)
                save_image(
                    fake_samples,
                    f'{output_dir}/generated_images/epoch_{epoch+1:03d}.png',
                    normalize=True,
                    nrow=8
                )
                print(f"Saved sample images for epoch {epoch+1}")
        
        # Save checkpoints every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(generator.state_dict(), f'{output_dir}/checkpoints/generator_epoch_{epoch+1}.pth')
            torch.save(discriminator.state_dict(), f'{output_dir}/checkpoints/discriminator_epoch_{epoch+1}.pth')
            print(f"Saved checkpoints for epoch {epoch+1}")
    
    # Save final models
    torch.save(generator.state_dict(), f'{output_dir}/checkpoints/generator_final.pth')
    torch.save(discriminator.state_dict(), f'{output_dir}/checkpoints/discriminator_final.pth')
    print("Training completed! Final models saved.")
    
    return generator, discriminator, g_losses, d_losses


def plot_losses(g_losses, d_losses, output_dir='output'):
    """Plot and save training losses"""
    plt.figure(figsize=(10, 5))
    plt.plot(g_losses, label='Generator Loss')
    plt.plot(d_losses, label='Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('GAN Training Losses')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{output_dir}/training_losses.png')
    plt.close()
    print(f"Training loss plot saved to {output_dir}/training_losses.png")
