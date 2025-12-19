"""
Transfer Learning моделі для класифікації зображень.
Підтримує різні pretrained архітектури та режими (feature extraction / fine-tuning).
"""

import torch
import torch.nn as nn
import torchvision.models as models


class TransferLearningModel(nn.Module):
    """
    Універсальна обгортка для pretrained моделей з transfer learning.

    Підтримує:
    - ResNet18, ResNet34, ResNet50
    - EfficientNet-B0, EfficientNet-B1
    - Feature extraction (заморожені ваги)
    - Fine-tuning (треновані ваги)
    - Різні learning rates для різних частин моделі
    """

    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 6,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout_rate: float = 0.5,
    ):
        """
        Args:
            model_name: Назва pretrained моделі ('resnet18', 'resnet34', 'resnet50', 'efficientnet_b0', 'efficientnet_b1')
            num_classes: Кількість класів для класифікації
            pretrained: Використовувати pretrained ваги
            freeze_backbone: Заморозити backbone (feature extraction режим)
            dropout_rate: Коефіцієнт dropout для classifier
        """
        super(TransferLearningModel, self).__init__()

        self.model_name = model_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone

        # Завантаження pretrained моделі
        self.backbone = self._create_backbone(model_name, pretrained)

        # Заміна classifier
        self.classifier = self._create_classifier(model_name, num_classes, dropout_rate)

        # Заморожуємо backbone якщо потрібно
        if freeze_backbone:
            self._freeze_backbone()

    def _create_backbone(self, model_name: str, pretrained: bool):
        """Створює backbone з pretrained моделі."""
        if model_name.startswith("resnet"):
            if model_name == "resnet18":
                model = models.resnet18(weights="DEFAULT" if pretrained else None)
                # Видаляємо останній fully connected layer
                backbone = nn.Sequential(*list(model.children())[:-1])
                self.feature_dim = model.fc.in_features
            elif model_name == "resnet34":
                model = models.resnet34(weights="DEFAULT" if pretrained else None)
                backbone = nn.Sequential(*list(model.children())[:-1])
                self.feature_dim = model.fc.in_features
            elif model_name == "resnet50":
                model = models.resnet50(weights="DEFAULT" if pretrained else None)
                backbone = nn.Sequential(*list(model.children())[:-1])
                self.feature_dim = model.fc.in_features
            else:
                raise ValueError(f"Невідома ResNet модель: {model_name}")

        elif model_name.startswith("efficientnet"):
            try:
                from torchvision.models import efficientnet_b0, efficientnet_b1
            except ImportError:
                raise ImportError(
                    "EfficientNet потребує torchvision >= 0.13.0. "
                    "Встановіть: pip install torchvision --upgrade"
                )

            if model_name == "efficientnet_b0":
                model = efficientnet_b0(weights="DEFAULT" if pretrained else None)
                # Для EfficientNet використовуємо features + avgpool
                backbone = nn.Sequential(model.features, model.avgpool)
                # EfficientNet-B0 має 1280 features після avgpool
                self.feature_dim = 1280
            elif model_name == "efficientnet_b1":
                model = efficientnet_b1(weights="DEFAULT" if pretrained else None)
                backbone = nn.Sequential(model.features, model.avgpool)
                # EfficientNet-B1 має 1280 features після avgpool
                self.feature_dim = 1280
            else:
                raise ValueError(f"Невідома EfficientNet модель: {model_name}")

        else:
            raise ValueError(
                f"Невідома модель: {model_name}. "
                f"Підтримувані: resnet18, resnet34, resnet50, efficientnet_b0, efficientnet_b1"
            )

        return backbone

    def _create_classifier(
        self, model_name: str, num_classes: int, dropout_rate: float
    ):
        """Створює новий classifier для нашої задачі."""
        return nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, num_classes),
        )

    def _freeze_backbone(self):
        """Заморожує ваги backbone (feature extraction режим)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Розморожує ваги backbone (fine-tuning режим)."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        """Forward pass."""
        # Backbone (feature extraction)
        x = self.backbone(x)

        # Flatten
        if isinstance(x, torch.Tensor):
            x = x.view(x.size(0), -1)
        else:
            # Для EfficientNet може бути tuple
            x = x.view(x.size(0), -1)

        # Classifier
        x = self.classifier(x)
        return x

    def get_parameter_groups(self, backbone_lr: float, classifier_lr: float):
        """
        Повертає групи параметрів з різними learning rates.

        Args:
            backbone_lr: Learning rate для backbone
            classifier_lr: Learning rate для classifier

        Returns:
            List of dicts з параметрами для optimizer
        """
        backbone_params = []
        classifier_params = []

        for name, param in self.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)
            elif "classifier" in name:
                classifier_params.append(param)

        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": classifier_params, "lr": classifier_lr},
        ]

    def get_model_size(self):
        """Повертає розмір моделі в MB."""
        param_size = 0
        buffer_size = 0

        for param in self.parameters():
            param_size += param.nelement() * param.element_size()

        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        size_all_mb = (param_size + buffer_size) / 1024**2
        return size_all_mb

    def get_trainable_params_count(self):
        """Повертає кількість тренованих параметрів."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params_count(self):
        """Повертає загальну кількість параметрів."""
        return sum(p.numel() for p in self.parameters())


def create_transfer_model(
    model_name: str = "resnet18",
    num_classes: int = 6,
    mode: str = "fine_tuning",
    dropout_rate: float = 0.5,
) -> TransferLearningModel:
    """
    Зручна функція для створення transfer learning моделі.

    Args:
        model_name: Назва моделі ('resnet18', 'resnet34', 'resnet50', 'efficientnet_b0', 'efficientnet_b1')
        num_classes: Кількість класів
        mode: 'feature_extraction' (заморожені ваги) або 'fine_tuning' (треновані ваги)
        dropout_rate: Коефіцієнт dropout

    Returns:
        TransferLearningModel instance
    """
    freeze_backbone = mode == "feature_extraction"

    model = TransferLearningModel(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
    )

    return model


if __name__ == "__main__":
    # Тест моделей
    print("Тестування Transfer Learning моделей...\n")

    test_input = torch.randn(2, 3, 224, 224)
    num_classes = 6

    models_to_test = ["resnet18", "resnet34", "efficientnet_b0"]

    for model_name in models_to_test:
        print(f"\n{'='*60}")
        print(f"Модель: {model_name}")
        print(f"{'='*60}")

        try:
            # Feature extraction
            model_fe = create_transfer_model(
                model_name=model_name,
                num_classes=num_classes,
                mode="feature_extraction",
            )
            model_fe.eval()

            with torch.no_grad():
                output = model_fe(test_input)

            print(f"✓ Feature Extraction режим:")
            print(f"  Вхідний розмір: {test_input.shape}")
            print(f"  Вихідний розмір: {output.shape}")
            print(f"  Розмір моделі: {model_fe.get_model_size():.2f} MB")
            print(f"  Тренованих параметрів: {model_fe.get_trainable_params_count():,}")
            print(
                f"  Загальна кількість параметрів: {model_fe.get_total_params_count():,}"
            )

            # Fine-tuning
            model_ft = create_transfer_model(
                model_name=model_name,
                num_classes=num_classes,
                mode="fine_tuning",
            )
            model_ft.eval()

            with torch.no_grad():
                output = model_ft(test_input)

            print(f"\n✓ Fine-tuning режим:")
            print(f"  Тренованих параметрів: {model_ft.get_trainable_params_count():,}")
            print(
                f"  Загальна кількість параметрів: {model_ft.get_total_params_count():,}"
            )

        except Exception as e:
            print(f"✗ Помилка: {e}")
