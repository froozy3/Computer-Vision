"""
Ensemble моделей для покращення точності класифікації.
Підтримує різні стратегії об'єднання: voting, averaging, weighted averaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from pathlib import Path


class EnsembleModel(nn.Module):
    """
    Ensemble з кількох моделей для покращення точності.
    """

    def __init__(
        self,
        models: List[nn.Module],
        strategy: str = "averaging",
        weights: Optional[List[float]] = None,
    ):
        """
        Args:
            models: Список навчених моделей
            strategy: Стратегія об'єднання ('voting', 'averaging', 'weighted_averaging')
            weights: Ваги для weighted averaging (None = рівні ваги)
        """
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models)
        self.strategy = strategy
        self.weights = weights

        if strategy == "weighted_averaging" and weights is None:
            # Рівні ваги за замовчуванням
            self.weights = [1.0 / len(models)] * len(models)
        elif strategy == "weighted_averaging" and len(weights) != len(models):
            raise ValueError(
                f"Кількість ваг ({len(weights)}) має відповідати кількості моделей ({len(models)})"
            )

        # Нормалізація ваг
        if self.weights:
            total_weight = sum(self.weights)
            self.weights = [w / total_weight for w in self.weights]

    def forward(self, x):
        """
        Forward pass через всі моделі та об'єднання результатів.
        
        Args:
            x: Вхідні зображення [batch_size, C, H, W]
        Returns:
            Об'єднані логіти [batch_size, num_classes]
        """
        outputs = []
        for model in self.models:
            model.eval()  # Всі моделі в eval режимі
            with torch.no_grad():
                output = model(x)
                outputs.append(output)

        # Об'єднання результатів
        if self.strategy == "voting":
            # Hard voting: більшість голосів
            predictions = [torch.argmax(out, dim=1) for out in outputs]
            # Знаходимо найчастіший клас для кожного зображення
            stacked = torch.stack(predictions, dim=0)  # [num_models, batch_size]
            final_pred = torch.mode(stacked, dim=0)[0]  # [batch_size]
            # Конвертуємо назад в логіти (one-hot)
            num_classes = outputs[0].shape[1]
            final_logits = F.one_hot(final_pred, num_classes).float()
            return final_logits

        elif self.strategy == "averaging":
            # Soft voting: середнє арифметичне логітів
            stacked = torch.stack(outputs, dim=0)  # [num_models, batch_size, num_classes]
            averaged = torch.mean(stacked, dim=0)  # [batch_size, num_classes]
            return averaged

        elif self.strategy == "weighted_averaging":
            # Weighted averaging: зважене середнє
            weighted_sum = torch.zeros_like(outputs[0])
            for i, output in enumerate(outputs):
                weighted_sum += self.weights[i] * output
            return weighted_sum

        else:
            raise ValueError(
                f"Невідома стратегія: {self.strategy}. "
                f"Доступні: 'voting', 'averaging', 'weighted_averaging'"
            )

    def predict(self, x):
        """
        Передбачення класів для вхідних зображень.
        
        Args:
            x: Вхідні зображення [batch_size, C, H, W]
        Returns:
            Індекси передбачених класів [batch_size]
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

    def predict_proba(self, x):
        """
        Передбачення ймовірностей для вхідних зображень.
        
        Args:
            x: Вхідні зображення [batch_size, C, H, W]
        Returns:
            Ймовірності класів [batch_size, num_classes]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


def load_ensemble_from_checkpoints(
    checkpoint_paths: List[str],
    model_creator_fn,
    strategy: str = "averaging",
    weights: Optional[List[float]] = None,
    device: Optional[torch.device] = None,
):
    """
    Завантажує ensemble з checkpoint файлів.
    
    Args:
        checkpoint_paths: Список шляхів до checkpoint файлів
        model_creator_fn: Функція для створення моделі (приймає checkpoint)
        strategy: Стратегія об'єднання
        weights: Ваги для weighted averaging
        device: CUDA device
    Returns:
        EnsembleModel
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model = model_creator_fn(checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        models.append(model)

    ensemble = EnsembleModel(models, strategy=strategy, weights=weights)
    return ensemble


def create_ensemble_from_results(
    results_dir: str = "results",
    model_name: str = "resnet18",
    strategy: str = "averaging",
    weights: Optional[List[float]] = None,
    device: Optional[torch.device] = None,
):
    """
    Створює ensemble з найкращих моделей на основі результатів навчання.
    
    Args:
        results_dir: Директорія з результатами
        model_name: Назва моделі для фільтрації
        strategy: Стратегія об'єднання
        weights: Ваги для weighted averaging
        device: CUDA device
    Returns:
        EnsembleModel
    """
    from models.transfer_models import create_transfer_model
    import json

    results_path = Path(results_dir)
    checkpoint_path = Path("checkpoints")

    # Знаходимо всі JSON файли з результатами
    json_files = list(results_path.glob(f"*{model_name}*results.json"))

    if len(json_files) == 0:
        raise ValueError(f"Не знайдено результатів для моделі {model_name}")

    # Сортуємо за validation accuracy
    results_data = []
    for json_file in json_files:
        with open(json_file, "r") as f:
            data = json.load(f)
            results_data.append((data.get("best_val_acc", 0), json_file))

    # Сортуємо за accuracy (найкращі спочатку)
    results_data.sort(key=lambda x: x[0], reverse=True)

    # Беремо топ-3 моделі
    top_models = results_data[:3]

    print(f"Створення ensemble з {len(top_models)} моделей:")
    for i, (acc, json_file) in enumerate(top_models):
        print(f"  {i+1}. {json_file.name}: Val Acc = {acc:.2f}%")

    # Завантажуємо моделі
    models = []
    for acc, json_file in top_models:
        # Знаходимо відповідний checkpoint
        checkpoint_name = json_file.stem.replace("_results", "") + ".pth"
        checkpoint_path_full = checkpoint_path / checkpoint_name

        if not checkpoint_path_full.exists():
            print(f"⚠️  Checkpoint не знайдено: {checkpoint_path_full}")
            continue

        # Завантажуємо модель
        checkpoint = torch.load(checkpoint_path_full, map_location=device)
        num_classes = checkpoint.get("num_classes", 6)

        model = create_transfer_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=False,  # Ваги вже завантажені
            freeze_backbone=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        models.append(model)

    if len(models) == 0:
        raise ValueError("Не вдалося завантажити жодної моделі")

    ensemble = EnsembleModel(models, strategy=strategy, weights=weights)
    return ensemble


if __name__ == "__main__":
    # Тест ensemble
    print("Тестування Ensemble моделей...")

    # Створюємо тестові моделі
    from models.transfer_models import create_transfer_model

    num_classes = 6
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model1 = create_transfer_model("resnet18", num_classes=num_classes)
    model2 = create_transfer_model("resnet18", num_classes=num_classes)
    model3 = create_transfer_model("resnet18", num_classes=num_classes)

    models = [model1, model2, model3]

    # Тест різних стратегій
    print("\n1. Тест Averaging:")
    ensemble_avg = EnsembleModel(models, strategy="averaging")
    x = torch.randn(4, 3, 224, 224)
    output = ensemble_avg(x)
    print(f"   ✓ Output shape: {output.shape}")

    print("\n2. Тест Weighted Averaging:")
    ensemble_weighted = EnsembleModel(
        models, strategy="weighted_averaging", weights=[0.5, 0.3, 0.2]
    )
    output = ensemble_weighted(x)
    print(f"   ✓ Output shape: {output.shape}")

    print("\n3. Тест Voting:")
    ensemble_voting = EnsembleModel(models, strategy="voting")
    output = ensemble_voting(x)
    print(f"   ✓ Output shape: {output.shape}")

    print("\n4. Тест Predict:")
    predictions = ensemble_avg.predict(x)
    print(f"   ✓ Predictions shape: {predictions.shape}")

    print("\n5. Тест Predict Proba:")
    proba = ensemble_avg.predict_proba(x)
    print(f"   ✓ Probabilities shape: {proba.shape}")
    print(f"   ✓ Sum per sample: {proba.sum(dim=1)}")

    print("\n✅ Всі тести пройдено успішно!")

