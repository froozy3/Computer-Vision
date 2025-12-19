"""
Скрипт для навчання transfer learning моделей.
Підтримує feature extraction та fine-tuning режими.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import json
import time
from tqdm import tqdm
import sys

# Додаємо кореневу директорію до шляху
sys.path.append(str(Path(__file__).parent.parent))

from models.transfer_models import create_transfer_model
from data_loader import get_data_loaders
from utils import plot_learning_curves, save_training_results


class EarlyStopping:
    """Early stopping для зупинки навчання, якщо модель не покращується."""

    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Навчання на одній епосі."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Оновлення progress bar
        current_loss = running_loss / len(train_loader)
        current_acc = 100.0 * correct / total
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{current_acc:.2f}%"})

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    """Валідація на одній епосі."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    epoch_acc = 100.0 * correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def train_transfer_model(config):
    """
    Навчання transfer learning моделі.
    
    Args:
        config: Словник з конфігурацією навчання
        
    Returns:
        model: Навчена модель
        results: Словник з результатами
    """
    # Налаштування пристрою
    device = torch.device(f"cuda:{config['gpu_id']}" if torch.cuda.is_available() else "cpu")
    print(f"\nВикористовується пристрій: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(config['gpu_id'])}")
        print(f"CUDA версія: {torch.version.cuda}")

    # Завантаження датасету
    print("\nЗавантаження датасету...")
    train_loader, val_loader, test_loader, num_classes, class_names = get_data_loaders(
        data_dir=config["data_dir"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
    )

    # Створення моделі
    print(f"\nСтворення моделі: {config['model_name']} ({config['mode']})...")
    model = create_transfer_model(
        model_name=config["model_name"],
        num_classes=num_classes,
        mode=config["mode"],
        dropout_rate=config.get("dropout_rate", 0.5),
    )
    model = model.to(device)

    # Виведення інформації про модель
    total_params = model.get_total_params_count()
    trainable_params = model.get_trainable_params_count()
    print(f"\n{'='*60}")
    print("ОПИС МОДЕЛІ")
    print(f"{'='*60}")
    print(f"Модель: {config['model_name']}")
    print(f"Режим: {config['mode']}")
    print(f"Загальна кількість параметрів: {total_params:,}")
    print(f"Тренованих параметрів: {trainable_params:,}")
    print(f"Розмір моделі: {model.get_model_size():.2f} MB")
    print(f"Вхідний розмір: (3, {config['image_size']}, {config['image_size']})")
    print(f"{'='*60}\n")

    # Loss та Optimizer
    criterion = nn.CrossEntropyLoss()

    # Налаштування learning rates для різних частин моделі
    if config.get("use_different_lr", False):
        # Різні LR для backbone та classifier
        backbone_lr = config.get("backbone_lr", config["learning_rate"] * 0.1)
        classifier_lr = config.get("classifier_lr", config["learning_rate"])
        param_groups = model.get_parameter_groups(backbone_lr, classifier_lr)
        optimizer = optim.Adam(
            param_groups,
            weight_decay=config.get("weight_decay", 1e-4),
        )
        print(f"Використовуються різні learning rates:")
        print(f"  Backbone LR: {backbone_lr}")
        print(f"  Classifier LR: {classifier_lr}\n")
    else:
        # Один LR для всіх параметрів
        optimizer = optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config.get("weight_decay", 1e-4),
        )
        print(f"Learning rate: {config['learning_rate']}\n")

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.get("early_stopping_patience", 7),
        min_delta=0.001,
    )

    # Навчання
    print("Початок навчання...")
    print(f"Максимальна кількість епох: {config['num_epochs']}")
    print(f"Early stopping patience: {config.get('early_stopping_patience', 7)}")
    print("-" * 60)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0

    start_time = time.time()

    for epoch in range(1, config["num_epochs"] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 60)

        # Навчання
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Валідація
        if len(val_loader) > 0:
            val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        else:
            print("⚠ УВАГА: Validation датасет порожній! Пропускаємо валідацію.")
            val_loss, val_acc = 0.0, 0.0

        # Оновлення learning rate
        if val_acc > 0:
            scheduler.step(val_acc)
        else:
            scheduler.step(train_acc)

        # Збереження історії
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # Виведення результатів
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")

        # Збереження найкращої моделі
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_dir = Path(config["checkpoint_path"]).parent
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "train_acc": train_acc,
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "model_name": config["model_name"],
                    "mode": config["mode"],
                },
                config["checkpoint_path"],
            )
            print(f"  ✓ Найкраща модель збережена! (Val Acc: {val_acc:.2f}%)")

        # Early stopping
        if val_acc > 0:
            if early_stopping(val_acc, model):
                print(f"\nEarly stopping на епосі {epoch}")
                print(f"Найкраща валідаційна accuracy: {best_val_acc:.2f}%")
                break

    training_time = (time.time() - start_time) / 60

    # Побудова learning curves
    print("\nПобудова learning curves...")
    curves_path = Path(config["learning_curves_path"])
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        save_path=str(curves_path),
    )

    # Збереження результатів
    results = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_val_acc": best_val_acc,
        "final_train_acc": train_accs[-1] if train_accs else 0.0,
        "final_val_acc": val_accs[-1] if val_accs else 0.0,
        "num_epochs_trained": epoch,
        "training_time_minutes": training_time,
        "num_classes": num_classes,
        "class_names": class_names,
        "model_name": config["model_name"],
        "mode": config["mode"],
        "config": config,
    }

    results_path = Path(config["results_path"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    save_training_results(results, str(results_path))

    print(f"\n{'='*60}")
    print("НАВЧАННЯ ЗАВЕРШЕНО")
    print(f"{'='*60}")
    print(f"Навчано епох: {epoch}")
    print(f"Найкраща Val Accuracy: {best_val_acc:.2f}%")
    print(f"Фінальна Train Accuracy: {train_accs[-1]:.2f}%")
    print(f"Фінальна Val Accuracy: {val_accs[-1]:.2f}%")
    print(f"Час навчання: {training_time:.2f} хвилин")
    print(f"Модель збережена: {config['checkpoint_path']}")
    print(f"Результати збережені: {config['results_path']}")
    print(f"Learning curves: {config['learning_curves_path']}")

    return model, results


if __name__ == "__main__":
    # Конфігурація навчання
    config = {
        "data_dir": "data/seg_train",
        "image_size": 224,  # Для pretrained моделей використовуємо 224
        "batch_size": 24,  # Менший batch для більших моделей
        "num_epochs": 10,  # Менше епох для transfer learning
        "learning_rate": 0.001,
        "weight_decay": 1e-4,
        "dropout_rate": 0.5,
        "early_stopping_patience": 5,
        "min_val_accuracy": 60.0,
        "num_workers": 4,
        "gpu_id": 0,
        # Transfer learning налаштування
        "model_name": "resnet34",  # resnet18, resnet34, resnet50, efficientnet_b0, efficientnet_b1
        "mode": "fine_tuning",  # feature_extraction або fine_tuning
        "use_different_lr": True,  # Використовувати різні LR для backbone та classifier
        "backbone_lr": 0.0001,  # Менший LR для pretrained частини
        "classifier_lr": 0.001,  # Більший LR для нового classifier
        "checkpoint_path": "checkpoints/transfer_resnet34_fine_tuning_results.pth",
        "learning_curves_path": "results/transfer_resnet34_fine_tuning_results.png",
        "results_path": "results/transfer_resnet34_fine_tuning_results.json",
    }

    # Запуск навчання
    model, results = train_transfer_model(config)

