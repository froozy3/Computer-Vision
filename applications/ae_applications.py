"""
Застосування Autoencoder:
1. Детекція аномалій
2. Візуалізація латентного простору
3. Деноїзінг зображень
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from PIL import Image
import torchvision.transforms as transforms

sys.path.append(str(Path(__file__).parent.parent))

from models.autoencoder import ConvAutoencoder, VariationalAutoencoder
from data_loader import get_data_loaders


def load_autoencoder(checkpoint_path, device, model_type="autoencoder"):
    """Завантажує навчений autoencoder."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    latent_dim = checkpoint.get("latent_dim", 128)
    model_type = checkpoint.get("model_type", model_type)
    
    if model_type == "vae":
        model = VariationalAutoencoder(latent_dim=latent_dim)
    else:
        model = ConvAutoencoder(latent_dim=latent_dim)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint


def detect_anomalies(model, data_loader, device, threshold_percentile=95):
    """
    Детекція аномалій на основі reconstruction error.
    
    Args:
        model: Навчений autoencoder
        data_loader: DataLoader з датасетом
        device: CUDA device
        threshold_percentile: Перцентиль для визначення threshold
    
    Returns:
        anomalies: Список індексів аномальних зображень
        reconstruction_errors: Масив помилок реконструкції
    """
    model.eval()
    reconstruction_errors = []
    all_images = []
    all_labels = []
    
    print("🔍 Аналіз зображень для детекції аномалій...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(data_loader):
            images = images.to(device)
            
            # Реконструкція
            if isinstance(model, VariationalAutoencoder):
                reconstructed, _, _, _ = model(images)
            else:
                reconstructed, _ = model(images)
            
            # Обчислення помилки реконструкції
            errors = F.mse_loss(reconstructed, images, reduction='none')
            errors = errors.view(errors.size(0), -1).mean(dim=1)  # Середня помилка на зображення
            
            reconstruction_errors.extend(errors.cpu().numpy())
            all_images.extend(images.cpu())
            all_labels.extend(labels.cpu().numpy())
    
    reconstruction_errors = np.array(reconstruction_errors)
    
    # Визначення threshold
    threshold = np.percentile(reconstruction_errors, threshold_percentile)
    
    # Знаходження аномалій
    anomalies = np.where(reconstruction_errors > threshold)[0]
    
    print(f"✅ Знайдено {len(anomalies)} аномальних зображень з {len(reconstruction_errors)}")
    print(f"   Threshold: {threshold:.4f} (перцентиль {threshold_percentile}%)")
    
    return anomalies, reconstruction_errors, all_images, all_labels, threshold


def visualize_latent_space(model, data_loader, device, method="tsne", n_samples=1000):
    """
    Візуалізація латентного простору за допомогою t-SNE або PCA.
    
    Args:
        model: Навчений autoencoder
        data_loader: DataLoader з датасетом
        device: CUDA device
        method: "tsne" або "pca"
        n_samples: Кількість зразків для візуалізації
    
    Returns:
        latent_vectors: Латентні вектори
        labels: Мітки класів
    """
    model.eval()
    latent_vectors = []
    labels = []
    
    print(f"📊 Візуалізація латентного простору ({method})...")
    
    with torch.no_grad():
        count = 0
        for images, batch_labels in data_loader:
            if count >= n_samples:
                break
            
            images = images.to(device)
            
            # Кодування в латентний простір
            if isinstance(model, VariationalAutoencoder):
                mu, logvar = model.encode(images)
                z = model.reparameterize(mu, logvar)
            else:
                z = model.encode(images)
            
            latent_vectors.extend(z.cpu().numpy())
            labels.extend(batch_labels.numpy())
            count += len(batch_labels)
    
    latent_vectors = np.array(latent_vectors[:n_samples])
    labels = np.array(labels[:n_samples])
    
    # Зменшення розмірності
    if method.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        print("   Використовується t-SNE...")
    else:
        reducer = PCA(n_components=2)
        print("   Використовується PCA...")
    
    latent_2d = reducer.fit_transform(latent_vectors)
    
    # Візуалізація
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], c=labels, cmap='tab10', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(f'Візуалізація латентного простору ({method.upper()})')
    plt.xlabel('Компонента 1')
    plt.ylabel('Компонента 2')
    
    save_path = Path("results") / f"latent_space_{method}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Графік збережено: {save_path}")
    plt.close()
    
    return latent_2d, labels


def denoise_images(model, noisy_images, device, noise_level=0.1):
    """
    Деноїзінг зображень за допомогою autoencoder.
    
    Args:
        model: Навчений autoencoder
        noisy_images: Зашумлені зображення [batch, C, H, W]
        device: CUDA device
        noise_level: Рівень шуму (0.0 - 1.0)
    
    Returns:
        denoised: Очищені зображення
    """
    model.eval()
    
    # Додавання шуму
    noise = torch.randn_like(noisy_images) * noise_level
    noisy = torch.clamp(noisy_images + noise, 0, 1)
    
    with torch.no_grad():
        noisy = noisy.to(device)
        
        # Реконструкція (денойзинг)
        if isinstance(model, VariationalAutoencoder):
            denoised, _, _, _ = model(noisy)
        else:
            denoised, _ = model(noisy)
        
        denoised = denoised.cpu()
    
    return noisy.cpu(), denoised


def visualize_reconstruction(model, data_loader, device, n_samples=8, save_path="results/ae_reconstruction.png"):
    """
    Візуалізація реконструкції зображень.
    
    Args:
        model: Навчений autoencoder
        data_loader: DataLoader
        device: CUDA device
        n_samples: Кількість зразків для візуалізації
        save_path: Шлях для збереження
    """
    model.eval()
    
    # Отримуємо батч зображень
    images, labels = next(iter(data_loader))
    images = images[:n_samples].to(device)
    
    with torch.no_grad():
        if isinstance(model, VariationalAutoencoder):
            reconstructed, _, _, _ = model(images)
        else:
            reconstructed, _ = model(images)
        
        images = images.cpu()
        reconstructed = reconstructed.cpu()
    
    # Візуалізація
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 2, 4))
    
    for i in range(n_samples):
        # Оригінал
        img_orig = images[i].permute(1, 2, 0).numpy()
        img_orig = np.clip(img_orig, 0, 1)
        axes[0, i].imshow(img_orig)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Оригінал', fontsize=10)
        
        # Реконструкція
        img_recon = reconstructed[i].permute(1, 2, 0).numpy()
        img_recon = np.clip(img_recon, 0, 1)
        axes[1, i].imshow(img_recon)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Реконструкція', fontsize=10)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Візуалізація збережена: {save_path}")
    plt.close()


if __name__ == "__main__":
    # Тест функцій
    print("Тестування застосувань Autoencoder...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Завантаження моделі (якщо є)
    checkpoint_path = Path("checkpoints/autoencoder_best.pth")
    if checkpoint_path.exists():
        model, _ = load_autoencoder(checkpoint_path, device)
        print("✅ Модель завантажена")
    else:
        print("⚠️ Checkpoint не знайдено. Спочатку навчіть модель:")
        print("   python training/train_autoencoder.py --model autoencoder --epochs 20")
    
    print("\n✅ Функції готові до використання!")

