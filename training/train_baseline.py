"""
Скрипт для навчання baseline CNN моделі.
Включає early stopping, збереження найкращої моделі та побудову learning curves.
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
from tqdm import tqdm
from pathlib import Path

# Додаємо кореневу директорію до шляху
sys.path.append(str(Path(__file__).parent.parent))

from models.custom_cnn import CustomCNN
from data_loader import get_data_loaders
from utils import (
    plot_learning_curves,
    save_training_results,
    print_model_summary,
    create_results_directory,
)


class EarlyStopping:
    """Реалізація early stopping для зупинки навчання при відсутності покращення."""

    def __init__(self, patience=7, min_delta=0.0, restore_best_weights=True):
        """
        Args:
            patience: Кількість епох без покращення перед зупинкою
            min_delta: Мінімальна зміна для вважати покращенням
            restore_best_weights: Чи відновлювати найкращі ваги після зупинки
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        self.early_stop = False

    def __call__(self, val_score, model):
        """
        Перевіряє, чи потрібно зупинити навчання.

        Args:
            val_score: Поточний валідаційний score (вищий = краще)
            model: Модель для збереження ваг

        Returns:
            True якщо потрібно зупинити навчання
        """
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
        else:
            self.best_score = val_score
            self.counter = 0
            self.save_checkpoint(model)

        return self.early_stop

    def save_checkpoint(self, model):
        """Зберігає найкращі ваги моделі."""
        self.best_weights = model.state_dict().copy()


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Навчання моделі на одній епосі."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Статистика
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Оновлення progress bar
        pbar.set_postfix(
            {"loss": f"{running_loss/total:.4f}", "acc": f"{100*correct/total:.2f}%"}
        )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Валідація моделі."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # Перевірка на порожній val_loader
    if len(val_loader) == 0:
        print("  ⚠ УВАГА: Validation датасет порожній! Пропускаємо валідацію.")
        return 0.0, 0.0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation", leave=False):
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # Захист від ділення на нуль
    if len(val_loader) > 0 and total > 0:
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100 * correct / total
    else:
        epoch_loss = 0.0
        epoch_acc = 0.0

    return epoch_loss, epoch_acc


def train_model(config):
    """
    Основна функція навчання моделі.

    Args:
        config: Словник з конфігурацією навчання
    """
    # Створюємо директорії
    create_results_directory()
    Path("checkpoints").mkdir(exist_ok=True)

    # Налаштування пристрою з підтримкою вибору GPU
    if torch.cuda.is_available():
        gpu_id = config.get("gpu_id", 0)
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(gpu_id)
        # Оптимізація для швидшої роботи на GPU
        torch.backends.cudnn.benchmark = True
        print(f"Використовується GPU: {torch.cuda.get_device_name(gpu_id)}")
        print(f"CUDA версія: {torch.version.cuda}")
    else:
        device = torch.device("cpu")
        print("Використовується CPU (GPU не знайдено)")
    print(f"Пристрій: {device}")

    # Завантаження даних
    print("\nЗавантаження датасету...")
    # Оптимізація num_workers для швидшого завантаження
    import platform
    import multiprocessing

    if platform.system() == "Windows":
        # На Windows можна використовувати 2-4 workers
        num_workers = config.get("num_workers", 2)
        # Обмежуємо кількість workers кількістю ядер CPU
        max_workers = min(num_workers, multiprocessing.cpu_count() - 1, 4)
        num_workers = max(0, max_workers)  # Мінімум 0
    else:
        num_workers = config.get("num_workers", min(4, multiprocessing.cpu_count() - 1))

    print(f"Використовується {num_workers} workers для завантаження даних")

    train_loader, val_loader, test_loader, num_classes, class_names = get_data_loaders(
        data_dir=config["data_dir"],
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=num_workers,
    )

    # Створення моделі
    print("\nСтворення моделі...")
    model = CustomCNN(
        num_classes=num_classes,
        input_channels=3,
        dropout_rate=config.get("dropout_rate", 0.5),
    ).to(device)

    print_model_summary(
        model, input_size=(3, config["image_size"], config["image_size"])
    )

    # Loss та Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 1e-4),
    )

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.get("early_stopping_patience", 7),
        min_delta=0.001,
        restore_best_weights=True,
    )

    # Змінні для збереження історії
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0

    print("\nПочаток навчання...")
    print(f"Максимальна кількість епох: {config['num_epochs']}")
    print(f"Early stopping patience: {config.get('early_stopping_patience', 7)}")
    print("-" * 60)

    start_time = time.time()

    for epoch in range(1, config["num_epochs"] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 60)

        # Тренування
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Валідація
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Оновлення learning rate (тільки якщо є val датасет)
        if val_acc > 0:
            scheduler.step(val_acc)
        else:
            scheduler.step(train_acc)  # Використовуємо train_acc якщо val порожній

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
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "train_acc": train_acc,
                    "num_classes": num_classes,
                    "class_names": class_names,
                },
                config["checkpoint_path"],
            )
            print(f"  ✓ Найкраща модель збережена! (Val Acc: {val_acc:.2f}%)")

        # Перевірка early stopping (тільки якщо є val датасет)
        if val_acc > 0:
            if early_stopping(val_acc, model):
                print(f"\nEarly stopping на епосі {epoch}")
                print(f"Найкраща валідаційна accuracy: {best_val_acc:.2f}%")
                break

            # Перевірка мінімальної accuracy
            if val_acc >= config.get("min_val_accuracy", 60.0):
                print(
                    f"\n✓ Досягнуто мінімальну accuracy ({val_acc:.2f}% >= {config.get('min_val_accuracy', 60.0)}%)"
                )
        else:
            # Якщо val порожній, використовуємо train_acc для early stopping
            if early_stopping(train_acc, model):
                print(
                    f"\nEarly stopping на епосі {epoch} (використовується train accuracy)"
                )
                print(f"Найкраща train accuracy: {best_val_acc:.2f}%")
                break

    training_time = time.time() - start_time
    print(f"\n{'='*60}")
    print("Навчання завершено!")
    print(f"Час навчання: {training_time/60:.2f} хвилин")
    print(f"Найкраща валідаційна accuracy: {best_val_acc:.2f}%")
    print(f"{'='*60}\n")

    # Побудова learning curves
    print("Побудова learning curves...")
    plot_learning_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        save_path=config["learning_curves_path"],
    )

    # Збереження результатів
    results = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_val_acc": best_val_acc,
        "final_train_acc": train_accs[-1],
        "final_val_acc": val_accs[-1],
        "num_epochs_trained": len(train_losses),
        "training_time_minutes": training_time / 60,
        "num_classes": num_classes,
        "class_names": class_names,
        "config": config,
    }

    save_training_results(results, config["results_path"])

    return model, results


if __name__ == "__main__":
    # Конфігурація навчання
    config = {
        "data_dir": "data/seg_train",  # Шлях до датасету (підтримує data/seg_train/seg_train/)
        "image_size": 128,  # Оптимально для GTX 1650 (4GB VRAM)
        "batch_size": 64,  # Для GTX 1650 можна 64-128 (залежить від доступної VRAM)
        "num_epochs": 20,  # Тестування: 5 епох (потім можна змінити на 20)
        "learning_rate": 0.001,
        "weight_decay": 1e-4,
        "dropout_rate": 0.5,
        "early_stopping_patience": 7,
        "min_val_accuracy": 60.0,  # Мінімум з ТЗ
        "num_workers": 4,  # Збільшено для швидшого завантаження даних на GPU (можна 4-8)
        "gpu_id": 0,  # ID GPU (0 для першої відеокарти)
        "checkpoint_path": "models/baseline_cnn_best.pth",
        "learning_curves_path": "results/baseline_learning_curves.png",
        "results_path": "results/baseline_results.json",
    }

    # Запуск навчання
    model, results = train_model(config)
