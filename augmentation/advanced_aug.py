"""
Розширені техніки data augmentation для покращення узагальнення моделей.
Включає: RandAugment, AutoAugment, Cutout, MixUp, CutMix, та інші.
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np


class Cutout:
    """
    Cutout augmentation - випадкове видалення прямокутних областей зображення.
    Допомагає моделі бути більш стійкою до часткового закриття об'єктів.
    Працює з Tensor (після ToTensor).
    """

    def __init__(self, n_holes=1, length=16):
        """
        Args:
            n_holes: Кількість вирізаних областей
            length: Розмір вирізаної області (в пікселях)
        """
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img: Tensor [C, H, W] (після ToTensor)
        Returns:
            Augmented Tensor [C, H, W]
        """
        if not isinstance(img, torch.Tensor):
            raise TypeError(f"Cutout очікує Tensor, отримано {type(img)}")

        h = img.shape[-2]
        w = img.shape[-1]

        mask = np.ones((h, w), np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1:y2, x1:x2] = 0.0

        mask = torch.from_numpy(mask).float()
        # Розширюємо mask для каналів: [H, W] -> [1, H, W] або [C, H, W]
        if len(img.shape) == 3:
            mask = mask.unsqueeze(0)  # [1, H, W]
        else:
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        img = img * mask
        return img


class MixUp:
    """
    MixUp augmentation - змішування двох зображень та їх міток.
    Покращує узагальнення та стійкість до overfitting.
    """

    def __init__(self, alpha=0.2):
        """
        Args:
            alpha: Параметр Beta розподілу для змішування (alpha > 0)
        """
        self.alpha = alpha

    def __call__(self, batch_images, batch_labels):
        """
        Args:
            batch_images: Tensor зображень [batch_size, C, H, W]
            batch_labels: Tensor міток [batch_size]
        Returns:
            Mixed images та labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = batch_images.size(0)
        index = torch.randperm(batch_size).to(batch_images.device)

        mixed_images = lam * batch_images + (1 - lam) * batch_images[index, :]
        mixed_labels = (batch_labels, batch_labels[index], lam)

        return mixed_images, mixed_labels


class CutMix:
    """
    CutMix augmentation - вирізання та вставка частини одного зображення в інше.
    Комбінує переваги Cutout та MixUp.
    """

    def __init__(self, alpha=1.0):
        """
        Args:
            alpha: Параметр Beta розподілу для визначення розміру вирізаної області
        """
        self.alpha = alpha

    def __call__(self, batch_images, batch_labels):
        """
        Args:
            batch_images: Tensor зображень [batch_size, C, H, W]
            batch_labels: Tensor міток [batch_size]
        Returns:
            Mixed images та labels
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = batch_images.size(0)
        index = torch.randperm(batch_size).to(batch_images.device)

        # Розміри зображення
        _, _, h, w = batch_images.size()

        # Координати вирізаної області
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)

        cx = np.random.randint(w)
        cy = np.random.randint(h)

        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)

        # Вирізання та вставка
        batch_images[:, :, bby1:bby2, bbx1:bbx2] = batch_images[
            index, :, bby1:bby2, bbx1:bbx2
        ]

        # Оновлення lambda для правильного змішування міток
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        mixed_labels = (batch_labels, batch_labels[index], lam)

        return batch_images, mixed_labels


def get_baseline_transforms(image_size=224, augment=False):
    """
    Базові трансформації (з data_loader.py).

    Args:
        image_size: Розмір зображення
        augment: Чи застосовувати augmentation
    """
    if augment:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


def get_advanced_transforms(
    image_size=224,
    augment=False,
    use_randaugment=False,
    use_autoaugment=False,
    use_cutout=False,
    cutout_length=16,
):
    """
    Розширені трансформації з додатковими augmentation техніками.

    Args:
        image_size: Розмір зображення
        augment: Чи застосовувати augmentation
        use_randaugment: Використовувати RandAugment
        use_autoaugment: Використовувати AutoAugment
        use_cutout: Використовувати Cutout
        cutout_length: Розмір вирізаної області для Cutout
    """
    if not augment:
        # Без augmentation - тільки базові трансформації
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    # Базові augmentation
    transform_list = [
        transforms.Resize((image_size, image_size)),
    ]

    # RandAugment (випадковий вибір augmentation операцій)
    if use_randaugment:
        try:
            from torchvision.transforms import RandAugment

            transform_list.append(
                RandAugment(num_ops=2, magnitude=9)  # 2 операції, magnitude 9
            )
        except ImportError:
            print(
                "⚠️  RandAugment потребує torchvision >= 0.13.0. Використовуємо базові augmentation."
            )
            transform_list.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2
                    ),
                ]
            )
    # AutoAugment (оптимальні augmentation політики)
    elif use_autoaugment:
        try:
            from torchvision.transforms import AutoAugment, AutoAugmentPolicy

            transform_list.append(AutoAugment(policy=AutoAugmentPolicy.IMAGENET))
        except ImportError:
            print(
                "⚠️  AutoAugment потребує torchvision >= 0.13.0. Використовуємо базові augmentation."
            )
            transform_list.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2
                    ),
                ]
            )
    else:
        # Стандартні augmentation
        transform_list.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                # Додаткові augmentation
                transforms.RandomAffine(
                    degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
                ),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            ]
        )

    # Конвертація в Tensor
    transform_list.append(transforms.ToTensor())

    # Cutout (після ToTensor, але перед Normalize)
    if use_cutout:
        transform_list.append(Cutout(n_holes=1, length=cutout_length))

    # Normalize
    transform_list.append(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )

    return transforms.Compose(transform_list)


def get_augmentation_config(config_name="baseline"):
    """
    Повертає конфігурацію augmentation за назвою.

    Args:
        config_name: Назва конфігурації ('baseline', 'advanced', 'randaugment', 'autoaugment', 'cutout')
    """
    configs = {
        "baseline": {
            "use_randaugment": False,
            "use_autoaugment": False,
            "use_cutout": False,
        },
        "advanced": {
            "use_randaugment": False,
            "use_autoaugment": False,
            "use_cutout": True,
            "cutout_length": 32,
        },
        "randaugment": {
            "use_randaugment": True,
            "use_autoaugment": False,
            "use_cutout": False,
        },
        "autoaugment": {
            "use_randaugment": False,
            "use_autoaugment": True,
            "use_cutout": False,
        },
        "cutout": {
            "use_randaugment": False,
            "use_autoaugment": False,
            "use_cutout": True,
            "cutout_length": 32,
        },
        "full": {
            "use_randaugment": True,
            "use_autoaugment": False,
            "use_cutout": True,
            "cutout_length": 32,
        },
    }

    if config_name not in configs:
        raise ValueError(
            f"Невідома конфігурація: {config_name}. "
            f"Доступні: {list(configs.keys())}"
        )

    return configs[config_name]


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss.
    Допомагає моделі бути більш стійкою до overfitting та покращує узагальнення.
    """

    def __init__(self, num_classes, smoothing=0.1):
        """
        Args:
            num_classes: Кількість класів
            smoothing: Коефіцієнт згладжування (0.0 = стандартний CE, 0.1 = рекомендований)
        """
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        """
        Args:
            pred: Логіти моделі [batch_size, num_classes]
            target: Індекси класів [batch_size]
        Returns:
            Loss
        """
        log_probs = nn.functional.log_softmax(pred, dim=1)
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(self.smoothing / (self.num_classes - 1))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))


if __name__ == "__main__":
    # Тест augmentation
    print("Тестування augmentation технік...")

    # Тест Cutout
    print("\n1. Тест Cutout:")
    img_tensor = torch.randn(3, 224, 224)  # Tensor після ToTensor
    cutout = Cutout(n_holes=2, length=32)
    augmented = cutout(img_tensor)
    print(f"   ✓ Cutout працює: {type(augmented)}, shape: {augmented.shape}")

    # Тест трансформацій
    print("\n2. Тест трансформацій:")
    baseline = get_baseline_transforms(image_size=224, augment=True)
    advanced = get_advanced_transforms(
        image_size=224, augment=True, use_cutout=True, cutout_length=32
    )
    print(f"   ✓ Baseline transforms: {len(baseline.transforms)} операцій")
    print(f"   ✓ Advanced transforms: {len(advanced.transforms)} операцій")

    # Тест Label Smoothing
    print("\n3. Тест Label Smoothing:")
    criterion = LabelSmoothingLoss(num_classes=6, smoothing=0.1)
    pred = torch.randn(4, 6)
    target = torch.randint(0, 6, (4,))
    loss = criterion(pred, target)
    print(f"   ✓ Label Smoothing Loss: {loss.item():.4f}")

    print("\n✅ Всі тести пройдено успішно!")
