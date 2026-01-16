import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    DCGAN Generator Network
    Transforms random noise vectors (latent space) into synthetic images
    """
    
    def __init__(self, latent_dim=100, img_channels=3, feature_maps=64):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        
        self.main = nn.Sequential(
            # Input: (batch_size, latent_dim, 1, 1)
            # Layer 1: latent_dim -> 512 feature maps, 4x4
            nn.ConvTranspose2d(latent_dim, feature_maps * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.ReLU(True),
            
            # Layer 2: 512 -> 256 feature maps, 8x8
            nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(True),
            
            # Layer 3: 256 -> 128 feature maps, 16x16
            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(True),
            
            # Layer 4: 128 -> 3 channels (RGB), 32x32
            nn.ConvTranspose2d(feature_maps * 2, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()  # Output range: [-1, 1]
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with normal distribution (mean=0, std=0.02)"""
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)
    
    def forward(self, z):
        """
        Forward pass
        Args:
            z: Latent vector of shape (batch_size, latent_dim, 1, 1)
        Returns:
            Generated image of shape (batch_size, 3, 32, 32)
        """
        return self.main(z)
