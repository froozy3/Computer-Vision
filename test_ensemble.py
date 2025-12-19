"""
Скрипт для тестування ensemble моделей.
Створює ensemble з найкращих моделей та оцінює його на test set.
"""

import sys
from pathlib import Path
import torch

# Додаємо кореневу директорію до шляху
sys.path.append(str(Path(__file__).parent))

from models.ensemble import create_ensemble_from_results
from data_loader import get_data_loaders


def test_ensemble(
    results_dir="results",
    model_name="resnet18",
    strategy="averaging",
    data_dir="data/seg_train",
    image_size=224,
    batch_size=32,
):
    """
    Тестує ensemble моделей на test set.
    
    Args:
        results_dir: Директорія з результатами
        model_name: Назва моделі
        strategy: Стратегія ensemble ('averaging', 'weighted_averaging', 'voting')
        data_dir: Шлях до датасету
        image_size: Розмір зображення
        batch_size: Розмір батчу
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")
    print(f"Стратегія ensemble: {strategy}")
    print("-" * 60)

    try:
        # Створюємо ensemble
        print("\n📦 Створення ensemble...")
        ensemble = create_ensemble_from_results(
            results_dir=results_dir,
            model_name=model_name,
            strategy=strategy,
            device=device,
        )
        print(f"✅ Ensemble створено з {len(ensemble.models)} моделей")

        # Завантажуємо дані
        print("\n📁 Завантаження датасету...")
        train_loader, val_loader, test_loader, num_classes, class_names = (
            get_data_loaders(
                data_dir=data_dir,
                image_size=image_size,
                batch_size=batch_size,
                num_workers=4,
            )
        )
        print(f"✅ Датасет завантажено")
        print(f"   Test зображень: {len(test_loader.dataset)}")

        # Оцінка ensemble на test set
        print("\n🧪 Тестування ensemble на test set...")
        ensemble.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = ensemble(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        ensemble_acc = 100 * correct / total

        # Виведення результатів
        print("\n" + "=" * 60)
        print("РЕЗУЛЬТАТИ ENSEMBLE")
        print("=" * 60)
        print(f"Test Accuracy: {ensemble_acc:.2f}%")
        print(f"Правильних: {correct}/{total}")
        print(f"Кількість моделей в ensemble: {len(ensemble.models)}")
        print("=" * 60)

        # Порівняння з окремими моделями
        print("\n📊 Порівняння з окремими моделями:")
        print("   (Перевірте results/augmentation_summary.csv для деталей)")
        print(f"   Ensemble: {ensemble_acc:.2f}%")
        print(f"   Очікуване покращення: +0.5-2% від найкращої окремої моделі")

        return ensemble_acc

    except FileNotFoundError as e:
        print(f"\n❌ Помилка: {e}")
        print("\n💡 Рішення:")
        print("   1. Переконайтеся, що виконано мінімум 3 експерименти")
        print("   2. Перевірте, що checkpoint файли збережені в checkpoints/")
        print("   3. Перевірте, що JSON файли збережені в results/")
        return None

    except Exception as e:
        print(f"\n❌ Помилка: {e}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Тестування ensemble моделей")
    parser.add_argument(
        "--model", type=str, default="resnet18", help="Назва моделі"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="averaging",
        choices=["averaging", "weighted_averaging", "voting"],
        help="Стратегія ensemble",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data/seg_train", help="Шлях до датасету"
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Розмір батчу")

    args = parser.parse_args()

    test_ensemble(
        model_name=args.model,
        strategy=args.strategy,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )

