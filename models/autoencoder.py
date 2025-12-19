"""
Autoencoder моделі для зображень.
Включає стандартний Autoencoder та Variational Autoencoder (VAE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder для зображень.
    
    Архітектура:
    - Encoder: Conv -> BatchNorm -> ReLU -> MaxPool
    - Decoder: Upsample -> Conv -> BatchNorm -> ReLU
    """
    
    def __init__(self, latent_dim=128, input_channels=3):
        """
        Args:
            latent_dim: Розмірність латентного простору
            input_channels: Кількість каналів вхідного зображення (3 для RGB)
        """
        super(ConvAutoencoder, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            # 224x224 -> 112x112
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 112x112
            
            # 112x112 -> 56x56
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56
            
            # 56x56 -> 28x28
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28
            
            # 28x28 -> 14x14
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14
        )
        
        # Latent space
        self.fc1 = nn.Linear(512 * 14 * 14, latent_dim)
        self.fc2 = nn.Linear(latent_dim, 512 * 14 * 14)
        
        # Decoder
        self.decoder = nn.Sequential(
            # 14x14 -> 28x28
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 28x28
            
            # 28x28 -> 56x56
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 56x56
            
            # 56x56 -> 112x112
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 112x112
            
            # 112x112 -> 224x224
            nn.Conv2d(64, input_channels, kernel_size=3, padding=1),
            nn.Sigmoid()  # Нормалізуємо до [0, 1]
        )
    
    def encode(self, x):
        """Кодування зображення в латентний простір."""
        x = self.encoder(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc1(x)
        return x
    
    def decode(self, z):
        """Декодування з латентного простору в зображення."""
        z = self.fc2(z)
        z = z.view(z.size(0), 512, 14, 14)  # Reshape
        z = self.decoder(z)
        return z
    
    def forward(self, x):
        """Forward pass."""
        z = self.encode(x)
        x_reconstructed = self.decode(z)
        return x_reconstructed, z


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder (VAE) для генерації зображень.
    
    Відрізняється від стандартного AE тим, що:
    - Latent space представлений як розподіл (mean, log_var)
    - Використовується reparameterization trick
    - Додається KL divergence loss для регуляризації
    """
    
    def __init__(self, latent_dim=128, input_channels=3):
        """
        Args:
            latent_dim: Розмірність латентного простору
            input_channels: Кількість каналів вхідного зображення
        """
        super(VariationalAutoencoder, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 112x112
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14
        )
        
        # Latent space (mean та log variance)
        self.fc_mu = nn.Linear(512 * 14 * 14, latent_dim)
        self.fc_logvar = nn.Linear(512 * 14 * 14, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 512 * 14 * 14)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 28x28
            
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 56x56
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),  # 112x112
            
            nn.Conv2d(64, input_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        """Кодування в параметри розподілу."""
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick для VAE."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Декодування з латентного простору."""
        z = self.fc_decode(z)
        z = z.view(z.size(0), 512, 14, 14)
        z = self.decoder(z)
        return z
    
    def forward(self, x):
        """Forward pass."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_reconstructed = self.decode(z)
        return x_reconstructed, mu, logvar, z


def vae_loss(reconstructed, original, mu, logvar, beta=1.0):
    """
    Loss функція для VAE.
    
    Args:
        reconstructed: Відновлене зображення
        original: Оригінальне зображення
        mu: Mean латентного розподілу
        logvar: Log variance латентного розподілу
        beta: Коефіцієнт для KL divergence (beta-VAE)
    
    Returns:
        Total loss, reconstruction loss, KL loss
    """
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(reconstructed, original, reduction='sum')
    
    # KL divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    # Тест моделей
    print("Тестування Autoencoder моделей...\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_input = torch.randn(2, 3, 224, 224).to(device)
    
    # Тест стандартного Autoencoder
    print("1. Тест ConvAutoencoder:")
    ae = ConvAutoencoder(latent_dim=128).to(device)
    reconstructed, latent = ae(test_input)
    print(f"   Вхід: {test_input.shape}")
    print(f"   Latent: {latent.shape}")
    print(f"   Вихід: {reconstructed.shape}")
    print(f"   ✅ Працює!")
    
    # Тест VAE
    print("\n2. Тест VariationalAutoencoder:")
    vae = VariationalAutoencoder(latent_dim=128).to(device)
    reconstructed, mu, logvar, z = vae(test_input)
    print(f"   Вхід: {test_input.shape}")
    print(f"   Mu: {mu.shape}, LogVar: {logvar.shape}")
    print(f"   Z: {z.shape}")
    print(f"   Вихід: {reconstructed.shape}")
    
    # Тест loss
    loss, recon_loss, kl_loss = vae_loss(reconstructed, test_input, mu, logvar)
    print(f"   Loss: {loss.item():.4f} (Recon: {recon_loss.item():.4f}, KL: {kl_loss.item():.4f})")
    print(f"   ✅ Працює!")
    
    print("\n✅ Всі тести пройдено успішно!")

