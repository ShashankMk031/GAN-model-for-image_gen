import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """
    DCGAN Discriminator Network
    Classifies images as real or fake
    """
    
    def __init__(self, img_channels=3, feature_maps=64):
        super(Discriminator, self).__init__()
        
        self.main = nn.Sequential(
            # Input: (batch_size, 3, 32, 32)
            # Layer 1: 3 -> 128 feature maps, 16x16
            nn.Conv2d(img_channels, feature_maps * 2, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 2: 128 -> 256 feature maps, 8x8
            nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3: 256 -> 512 feature maps, 4x4
            nn.Conv2d(feature_maps * 4, feature_maps * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4: 512 -> 1 (probability), 1x1
            nn.Conv2d(feature_maps * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()  # Output range: [0, 1]
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with normal distribution (mean=0, std=0.02)"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)
    
    def forward(self, img):
        """
        Forward pass
        Args:
            img: Image tensor of shape (batch_size, 3, 32, 32)
        Returns:
            Probability of shape (batch_size, 1, 1, 1)
        """
        return self.main(img)
