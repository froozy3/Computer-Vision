"""
Кастомна CNN архітектура для класифікації зображень.
Створена з нуля без використання pretrained моделей.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomCNN(nn.Module):
    """
    Кастомна CNN архітектура для класифікації зображень.

    Архітектура:
    - Conv блоки з BatchNorm та ReLU
    - MaxPooling для зменшення розміру
    - Dropout для регуляризації
    - Fully Connected layers для класифікації
    """

    def __init__(self, num_classes=6, input_channels=3, dropout_rate=0.5):
        """
        Args:
            num_classes: Кількість класів для класифікації
            input_channels: Кількість каналів вхідного зображення (3 для RGB)
            dropout_rate: Коефіцієнт dropout для регуляризації
        """
        super(CustomCNN, self).__init__()

        self.num_classes = num_classes

        # Перший блок: 3 -> 32 канали
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(p=0.25)

        # Другий блок: 32 -> 64 канали
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(p=0.25)

        # Третій блок: 64 -> 128 каналів
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(p=0.25)

        # Глобальний Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully Connected layers (спрощено до мінімуму)
        self.fc1 = nn.Linear(128, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.dropout_fc1 = nn.Dropout(p=dropout_rate)

        self.fc2 = nn.Linear(256, num_classes)

        # Ініціалізація ваг
        self._initialize_weights()

    def _initialize_weights(self):
        """Ініціалізація ваг з використанням Kaiming нормалізації."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """Forward pass через мережу."""
        # Перший блок
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # Другий блок
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # Третій блок
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.dropout3(x)

        # Глобальний Average Pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)  # Flatten

        # Fully Connected layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc1(x)

        x = self.fc2(x)

        return x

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


if __name__ == "__main__":
    # Тест моделі
    model = CustomCNN(num_classes=6, input_channels=3)

    # Тестовий forward pass
    x = torch.randn(1, 3, 224, 224)
    output = model(x)

    print(f"Модель успішно створена!")
    print(f"Вхідний розмір: {x.shape}")
    print(f"Вихідний розмір: {output.shape}")
    print(f"Розмір моделі: {model.get_model_size():.2f} MB")

    # Підрахунок параметрів
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Загальна кількість параметрів: {total_params:,}")
    print(f"Тренованих параметрів: {trainable_params:,}")
