"""
Скрипт для навчання моделей з різними augmentation та regularization техніками.
Підтримує порівняння baseline vs advanced augmentation та різні типи regularization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import json
import time
import random
from tqdm import tqdm
import sys

# Додаємо кореневу директорію до шляху
sys.path.append(str(Path(__file__).parent.parent))

from models.transfer_models import create_transfer_model
from augmentation.advanced_aug import (
    get_baseline_transforms,
    get_advanced_transforms,
    get_augmentation_config,
    LabelSmoothingLoss,
    MixUp,
    CutMix,
)
from utils import plot_learning_curves


class EarlyStopping:
    """Early stopping для зупинки навчання, якщо модель не покращується."""

    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_weights = None

    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.best_weights = model.state_dict().copy()
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                model.load_state_dict(self.best_weights)
        else:
            self.best_score = val_score
            self.counter = 0
            self.best_weights = model.state_dict().copy()
        return self.early_stop


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    use_mixup=False,
    use_cutmix=False,
    mixup_alpha=0.2,
    cutmix_alpha=1.0,
):
    """Навчання на одній епосі з підтримкою MixUp/CutMix."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # MixUp або CutMix
        if use_cutmix and random.random() < 0.5:
            cutmix = CutMix(alpha=cutmix_alpha)
            images, (labels_a, labels_b, lam) = cutmix(images, labels)
            optimizer.zero_grad()
            outputs = model(images)
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(
                outputs, labels_b
            )
        elif use_mixup and random.random() < 0.5:
            mixup = MixUp(alpha=mixup_alpha)
            images, (labels_a, labels_b, lam) = mixup(images, labels)
            optimizer.zero_grad()
            outputs = model(images)
            loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(
                outputs, labels_b
            )
        else:
            # Стандартне навчання
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        # Для MixUp/CutMix використовуємо labels_a для обчислення accuracy
        if use_mixup or use_cutmix:
            correct += (
                lam * (predicted == labels_a).sum().item()
                + (1 - lam) * (predicted == labels_b).sum().item()
            )
        else:
            correct += (predicted == labels).sum().item()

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


def train_with_augmentation(
    model_name="resnet18",
    augmentation_config="baseline",
    use_label_smoothing=False,
    label_smoothing=0.1,
    use_l2_regularization=False,
    weight_decay=1e-4,
    use_mixup=False,
    use_cutmix=False,
    mixup_alpha=0.2,
    cutmix_alpha=1.0,
    data_dir="data/seg_train",
    image_size=224,
    batch_size=32,
    num_epochs=10,
    learning_rate=0.001,
    early_stopping_patience=5,
    num_workers=4,
    device=None,
):
    """
    Навчання моделі з різними augmentation та regularization техніками.

    Args:
        model_name: Назва моделі ('resnet18', 'resnet34', тощо)
        augmentation_config: Конфігурація augmentation ('baseline', 'advanced', 'randaugment', 'autoaugment', 'cutout', 'full')
        use_label_smoothing: Використовувати Label Smoothing
        label_smoothing: Коефіцієнт згладжування для Label Smoothing
        use_l2_regularization: Використовувати L2 regularization (weight decay)
        weight_decay: Коефіцієнт weight decay для L2 regularization
        use_mixup: Використовувати MixUp augmentation
        use_cutmix: Використовувати CutMix augmentation
        mixup_alpha: Alpha для MixUp
        cutmix_alpha: Alpha для CutMix
        data_dir: Шлях до датасету
        image_size: Розмір зображення
        batch_size: Розмір батчу
        num_epochs: Кількість епох
        learning_rate: Learning rate
        early_stopping_patience: Patience для early stopping
        num_workers: Кількість воркерів для DataLoader
        device: CUDA device (None = auto)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")

    # Отримуємо конфігурацію augmentation
    aug_config = get_augmentation_config(augmentation_config)

    # Створюємо трансформації
    if augmentation_config == "baseline":
        train_transform = get_baseline_transforms(image_size, augment=True)
    else:
        train_transform = get_advanced_transforms(
            image_size=image_size,
            augment=True,
            **aug_config,
        )

    val_transform = get_baseline_transforms(image_size, augment=False)

    # Завантажуємо дані з базовими трансформаціями
    print("\n📁 Завантаження датасету...")
    from data_loader import ImageClassificationDataset, AugmentedDatasetNested
    from torch.utils.data import DataLoader, random_split

    # Створюємо базовий датасет без трансформацій
    data_path = Path(data_dir)
    if (data_path / "seg_train").exists():
        # Intel Image Classification структура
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

    num_classes = len(full_dataset.class_to_idx)

    # Розділяємо на train/val
    total_size = len(full_dataset)
    train_size = int(0.85 * total_size)
    val_size = total_size - train_size

    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Застосовуємо augmentation до train
    train_dataset = AugmentedDatasetNested(train_subset, train_transform, full_dataset)
    val_dataset = AugmentedDatasetNested(val_subset, val_transform, full_dataset)

    # Test датасет
    test_path = data_path.parent / "seg_test" / "seg_test"
    if test_path.exists():
        test_dataset = ImageClassificationDataset(
            str(data_path.parent), transform=val_transform, mode="test"
        )
    else:
        # Якщо немає окремого test, використовуємо частину val
        test_dataset = val_dataset

    # Створюємо DataLoaders
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    # Створюємо модель
    print(f"\n🏗️  Створення моделі: {model_name}")
    model = create_transfer_model(
        model_name=model_name,
        num_classes=num_classes,
        mode="fine_tuning",  # Fine-tuning для кращих результатів
        dropout_rate=0.5,
    )
    model = model.to(device)

    # Loss function
    if use_label_smoothing:
        criterion = LabelSmoothingLoss(
            num_classes=num_classes, smoothing=label_smoothing
        )
        print(f"   Використовується Label Smoothing (smoothing={label_smoothing})")
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer з L2 regularization
    weight_decay_value = weight_decay if use_l2_regularization else 0.0
    optimizer = optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay_value
    )
    if use_l2_regularization:
        print(f"   Використовується L2 regularization (weight_decay={weight_decay})")

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    # Early stopping
    early_stopping = EarlyStopping(patience=early_stopping_patience, min_delta=0.001)

    # Навчання
    print("\n🚀 Початок навчання...")
    print(f"   Augmentation: {augmentation_config}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Learning rate: {learning_rate}")

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*60}")

        # Навчання
        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_mixup=use_mixup,
            use_cutmix=use_cutmix,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
        )

        # Валідація
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        # Збереження метрик
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Scheduler
        scheduler.step(val_acc)

        # Виведення результатів
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Збереження найкращої моделі
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

        # Early stopping
        if early_stopping(val_acc, model):
            print(f"\n⏹️  Early stopping на епосі {epoch+1}")
            break

    training_time = time.time() - start_time

    # Завантаження найкращої моделі
    model.load_state_dict(best_model_state)

    # Формуємо назви файлів
    aug_name = augmentation_config
    reg_name = []
    if use_label_smoothing:
        reg_name.append(f"ls{label_smoothing}")
    if use_l2_regularization:
        reg_name.append(f"l2{weight_decay}")
    if use_mixup:
        reg_name.append(f"mixup{mixup_alpha}")
    if use_cutmix:
        reg_name.append(f"cutmix{cutmix_alpha}")
    reg_suffix = "_".join(reg_name) if reg_name else "none"

    # Збереження checkpoint
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    checkpoint_filename = f"aug_{model_name}_{aug_name}_{reg_suffix}.pth"
    checkpoint_path = checkpoint_dir / checkpoint_filename

    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "test_acc": 0.0,  # Буде оновлено після тестування
            "num_classes": num_classes,
            "model_name": model_name,
            "augmentation_config": augmentation_config,
        },
        checkpoint_path,
    )
    print(f"   Checkpoint збережено: {checkpoint_path}")

    # Тестування
    print("\n🧪 Тестування на test set...")
    test_loss, test_acc = validate_epoch(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    # Оновлюємо checkpoint з test accuracy
    checkpoint_data = torch.load(checkpoint_path)
    checkpoint_data["test_acc"] = test_acc
    torch.save(checkpoint_data, checkpoint_path)

    # Збереження результатів
    results = {
        "model_name": model_name,
        "augmentation_config": augmentation_config,
        "use_label_smoothing": use_label_smoothing,
        "label_smoothing": label_smoothing if use_label_smoothing else None,
        "use_l2_regularization": use_l2_regularization,
        "weight_decay": weight_decay if use_l2_regularization else None,
        "use_mixup": use_mixup,
        "use_cutmix": use_cutmix,
        "mixup_alpha": mixup_alpha if use_mixup else None,
        "cutmix_alpha": cutmix_alpha if use_cutmix else None,
        "image_size": image_size,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "training_time": training_time,
        "train_losses": train_losses,
        "train_accs": train_accs,
        "val_losses": val_losses,
        "val_accs": val_accs,
    }

    # Збереження
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    result_filename = f"aug_{model_name}_{aug_name}_{reg_suffix}_results.json"
    result_path = results_dir / result_filename

    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)

    # Графіки
    plot_filename = f"aug_{model_name}_{aug_name}_{reg_suffix}_curves.png"
    plot_path = results_dir / plot_filename
    plot_learning_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        save_path=str(plot_path),
    )

    print("\n✅ Навчання завершено!")
    print(f"   Результати: {result_path}")
    print(f"   Графіки: {plot_path}")
    print(f"   Best Val Acc: {best_val_acc:.2f}%")
    print(f"   Test Acc: {test_acc:.2f}%")
    print(f"   Час навчання: {training_time/60:.2f} хв")

    return results


if __name__ == "__main__":
    # Конфігурація для швидкого тесту
    import argparse

    parser = argparse.ArgumentParser(
        description="Навчання з augmentation та regularization"
    )
    parser.add_argument("--model", type=str, default="resnet18", help="Назва моделі")
    parser.add_argument(
        "--aug", type=str, default="baseline", help="Конфігурація augmentation"
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Label smoothing (0.0 = вимкнено)",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="Weight decay (0.0 = вимкнено)"
    )
    parser.add_argument("--mixup", action="store_true", help="Використовувати MixUp")
    parser.add_argument("--cutmix", action="store_true", help="Використовувати CutMix")
    parser.add_argument("--epochs", type=int, default=10, help="Кількість епох")
    parser.add_argument("--batch_size", type=int, default=32, help="Розмір батчу")

    args = parser.parse_args()

    train_with_augmentation(
        model_name=args.model,
        augmentation_config=args.aug,
        use_label_smoothing=args.label_smoothing > 0,
        label_smoothing=args.label_smoothing,
        use_l2_regularization=args.weight_decay > 0,
        weight_decay=args.weight_decay,
        use_mixup=args.mixup,
        use_cutmix=args.cutmix,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )
