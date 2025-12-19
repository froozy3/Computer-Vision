"""
Скрипт для навчання Autoencoder моделей.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
from tqdm import tqdm
import json

sys.path.append(str(Path(__file__).parent.parent))

from models.autoencoder import ConvAutoencoder, VariationalAutoencoder, vae_loss
from data_loader import ImageClassificationDataset, AugmentedDatasetNested
from torch.utils.data import random_split
from utils import plot_learning_curves


def train_epoch_ae(model, train_loader, criterion, optimizer, device, is_vae=False):
    """Навчання Autoencoder на одній епосі."""
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, _ in pbar:
        images = images.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        if is_vae:
            reconstructed, mu, logvar, _ = model(images)
            loss, recon_loss, kl_loss = vae_loss(reconstructed, images, mu, logvar)
        else:
            reconstructed, _ = model(images)
            loss = criterion(reconstructed, images)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    epoch_loss = running_loss / len(train_loader)
    return epoch_loss


def validate_epoch_ae(model, val_loader, criterion, device, is_vae=False):
    """Валідація Autoencoder на одній епосі."""
    model.eval()
    running_loss = 0.0
    
    with torch.no_grad():
        for images, _ in tqdm(val_loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            
            if is_vae:
                reconstructed, mu, logvar, _ = model(images)
                loss, _, _ = vae_loss(reconstructed, images, mu, logvar)
            else:
                reconstructed, _ = model(images)
                loss = criterion(reconstructed, images)
            
            running_loss += loss.item()
    
    epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    return epoch_loss


def train_autoencoder(
    model_type="autoencoder",  # "autoencoder" або "vae"
    data_dir="data/seg_train",
    image_size=224,
    batch_size=32,
    latent_dim=128,
    num_epochs=20,
    learning_rate=0.001,
    num_workers=4,
    device=None,
):
    """
    Навчання Autoencoder моделі.
    
    Args:
        model_type: Тип моделі ("autoencoder" або "vae")
        data_dir: Шлях до датасету
        image_size: Розмір зображення
        batch_size: Розмір батчу
        latent_dim: Розмірність латентного простору
        num_epochs: Кількість епох
        learning_rate: Learning rate
        num_workers: Кількість воркерів
        device: CUDA device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")
    
    is_vae = model_type.lower() == "vae"
    
    # Завантаження даних
    print("\n📁 Завантаження датасету...")
    from data_loader import get_transforms
    
    data_path = Path(data_dir)
    if (data_path / "seg_train").exists():
        if (data_path / "seg_train" / "seg_train").exists():
            full_dataset = ImageClassificationDataset(
                str(data_path), transform=None, mode="train"
            )
        else:
            full_dataset = ImageClassificationDataset(
                str(data_path / "seg_train"), transform=None, mode="train"
            )
    else:
        full_dataset = ImageClassificationDataset(
            str(data_path), transform=None, mode="train"
        )
    
    # Розділяємо на train/val
    total_size = len(full_dataset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size
    
    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    # Трансформації (без augmentation для autoencoder)
    transform = get_transforms(image_size, augment=False)
    
    train_dataset = AugmentedDatasetNested(train_subset, transform, full_dataset)
    val_dataset = AugmentedDatasetNested(val_subset, transform, full_dataset)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    
    print(f"   Train: {len(train_dataset)} зображень")
    print(f"   Val: {len(val_dataset)} зображень")
    
    # Створення моделі
    print(f"\n🏗️  Створення моделі: {model_type}")
    if is_vae:
        model = VariationalAutoencoder(latent_dim=latent_dim, input_channels=3)
    else:
        model = ConvAutoencoder(latent_dim=latent_dim, input_channels=3)
    
    model = model.to(device)
    
    # Loss та Optimizer
    if is_vae:
        criterion = None  # Використовуємо vae_loss
    else:
        criterion = nn.MSELoss()
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    
    # Навчання
    print(f"\n🚀 Початок навчання...")
    print(f"   Epochs: {num_epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Latent dim: {latent_dim}")
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*60}")
        
        # Навчання
        train_loss = train_epoch_ae(model, train_loader, criterion, optimizer, device, is_vae)
        
        # Валідація
        val_loss = validate_epoch_ae(model, val_loader, criterion, device, is_vae)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        
        # Збереження найкращої моделі
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
    
    training_time = time.time() - start_time
    
    # Завантаження найкращої моделі
    model.load_state_dict(best_model_state)
    
    # Збереження
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    
    checkpoint_path = checkpoint_dir / f"{model_type}_best.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": model_type,
            "latent_dim": latent_dim,
            "best_val_loss": best_val_loss,
            "num_epochs": num_epochs,
        },
        checkpoint_path,
    )
    
    # Результати
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    results = {
        "model_type": model_type,
        "latent_dim": latent_dim,
        "image_size": image_size,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "best_val_loss": best_val_loss,
        "training_time": training_time,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    
    result_path = results_dir / f"{model_type}_results.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Графіки
    plot_path = results_dir / f"{model_type}_curves.png"
    plot_learning_curves(
        train_losses,
        val_losses,
        [],
        [],
        save_path=str(plot_path),
    )
    
    print(f"\n✅ Навчання завершено!")
    print(f"   Checkpoint: {checkpoint_path}")
    print(f"   Результати: {result_path}")
    print(f"   Графіки: {plot_path}")
    print(f"   Best Val Loss: {best_val_loss:.4f}")
    print(f"   Час навчання: {training_time/60:.2f} хв")
    
    return model, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Навчання Autoencoder")
    parser.add_argument("--model", type=str, default="autoencoder", choices=["autoencoder", "vae"], help="Тип моделі")
    parser.add_argument("--latent_dim", type=int, default=128, help="Розмірність латентного простору")
    parser.add_argument("--epochs", type=int, default=20, help="Кількість епох")
    parser.add_argument("--batch_size", type=int, default=32, help="Розмір батчу")
    
    args = parser.parse_args()
    
    train_autoencoder(
        model_type=args.model,
        latent_dim=args.latent_dim,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )

