"""
Модуль для завантаження та підготовки датасету для класифікації зображень.
Підтримує Intel Image Classification та інші датасети з Kaggle.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from pathlib import Path


class AugmentedDatasetNested(Dataset):
    """Обгортка для застосування augmentation до Subset датасетів."""

    def __init__(self, base_dataset, transform, original_dataset=None):
        self.base_dataset = base_dataset
        self.transform = transform
        # Зберігаємо посилання на оригінальний датасет для доступу до class_to_idx
        if original_dataset is None:
            # Якщо base_dataset це Subset, отримуємо оригінальний датасет
            if hasattr(base_dataset, "dataset"):
                self.original_dataset = base_dataset.dataset
            else:
                self.original_dataset = base_dataset
        else:
            self.original_dataset = original_dataset

        # Зберігаємо class_to_idx та idx_to_class для зручності
        if hasattr(self.original_dataset, "class_to_idx"):
            self.class_to_idx = self.original_dataset.class_to_idx
            self.idx_to_class = self.original_dataset.idx_to_class

    def __len__(self):
        # Правильна обробка Subset
        if hasattr(self.base_dataset, "__len__"):
            return len(self.base_dataset)
        return 0

    def __getitem__(self, idx):
        # Правильна обробка Subset (результат random_split)
        if hasattr(self.base_dataset, "indices"):
            # Це Subset - використовуємо індекси
            actual_idx = self.base_dataset.indices[idx]
            image, label = self.base_dataset.dataset[actual_idx]
        else:
            # Це звичайний Dataset
            image, label = self.base_dataset[idx]

        # Застосовуємо трансформації (image має бути PIL Image, оскільки full_dataset створюється без transform)
        if self.transform:
            image = self.transform(image)
        return image, label


class ImageClassificationDataset(Dataset):
    """Кастомний Dataset для класифікації зображень."""

    def __init__(self, root_dir, transform=None, mode="train"):
        """
        Args:
            root_dir: Коренева директорія датасету
            transform: Трансформації для зображень
            mode: 'train', 'val', або 'test'
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.mode = mode

        # Шляхи до даних залежно від структури датасету
        if (self.root_dir / "seg_train").exists():
            # Intel Image Classification структура
            # Перевірка на подвійну вкладеність (seg_train/seg_train/)
            if (self.root_dir / "seg_train" / "seg_train").exists() and mode == "train":
                # Для train використовуємо подвійну вкладеність
                self.data_dir = self.root_dir / "seg_train" / "seg_train"
            elif (self.root_dir / "seg_test" / "seg_test").exists() and mode == "test":
                # Для test використовуємо подвійну вкладеність
                self.data_dir = self.root_dir / "seg_test" / "seg_test"
            else:
                # Стандартна структура seg_train/seg_test
                self.data_dir = self.root_dir / f"seg_{mode}"
        elif (self.root_dir / "train").exists():
            # Стандартна структура train/val/test
            self.data_dir = self.root_dir / mode
        else:
            # Всі дані в одній директорії
            self.data_dir = self.root_dir

        self.images = []
        self.labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        self._load_data()

    def _load_data(self):
        """Завантажує шляхи до зображень та мітки."""
        if self.data_dir.exists():
            # Структура: data_dir/class_name/image.jpg
            classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])

            self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
            self.idx_to_class = {
                idx: cls_name for cls_name, idx in self.class_to_idx.items()
            }

            for class_name in classes:
                class_dir = self.data_dir / class_name
                for img_path in class_dir.glob("*.jpg"):
                    self.images.append(str(img_path))
                    self.labels.append(self.class_to_idx[class_name])
                for img_path in class_dir.glob("*.png"):
                    self.images.append(str(img_path))
                    self.labels.append(self.class_to_idx[class_name])

        print(
            f"Завантажено {len(self.images)} зображень з {len(self.class_to_idx)} класів для {self.mode}"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Завантаження зображення
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Помилка завантаження {img_path}: {e}")
            # Повертаємо чорне зображення як fallback
            image = Image.new("RGB", (224, 224), color="black")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(image_size=224, augment=False):
    """
    Повертає трансформації для зображень.

    Args:
        image_size: Розмір зображення після resize
        augment: Чи застосовувати augmentation (для тренування)
    """
    if augment:
        # Augmentation для тренування
        train_transform = transforms.Compose(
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
        return train_transform
    else:
        # Базові трансформації для валідації/тестування
        val_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        return val_transform


def get_data_loaders(
    data_dir,
    image_size=224,
    batch_size=32,
    train_split=0.7,
    val_split=0.15,
    test_split=0.15,
    num_workers=4,
):
    """
    Створює DataLoaders для train, val та test.

    Args:
        data_dir: Шлях до датасету
        image_size: Розмір зображення
        batch_size: Розмір батчу
        train_split: Частка тренувальних даних
        val_split: Частка валідаційних даних
        test_split: Частка тестових даних
        num_workers: Кількість воркерів для DataLoader

    Returns:
        train_loader, val_loader, test_loader, num_classes, class_names

    Raises:
        ValueError: Якщо датасет не знайдено або порожній
    """
    data_path = Path(data_dir)

    # Перевірка наявності директорії датасету
    if not data_path.exists():
        error_msg = (
            f"\n{'='*70}\n"
            f"ПОМИЛКА: Датасет не знайдено\n"
            f"{'='*70}\n"
            f"Шлях: {data_path.absolute()}\n\n"
            f"ЩО РОБИТИ:\n"
            f"1. Завантажте датасет через Kaggle API:\n"
            f"   python download_dataset.py\n\n"
            f"2. АБО завантажте вручну:\n"
            f"   - Перейдіть: https://www.kaggle.com/datasets/puneet6060/intel-image-classification\n"
            f"   - Завантажте та розпакуйте в: {data_path.absolute()}\n\n"
            f"3. Перевірте датасет:\n"
            f"   python check_dataset.py\n\n"
            f"Детальні інструкції: див. DATASET_INSTRUCTIONS.md\n"
            f"{'='*70}\n"
        )
        raise ValueError(error_msg)

    # Створюємо датасети
    # Перевірка на подвійну вкладеність (data/seg_train/seg_train/)
    # data_path може бути data/seg_train, тому перевіряємо data_path/seg_train
    if (data_path / "seg_train").exists():
        # Подвійна вкладена структура - використовуємо внутрішню папку

        # Перевірка, чи є окремий seg_test
        # data_path може бути data/seg_train, тому перевіряємо data_path.parent/seg_test
        test_path = data_path.parent / "seg_test" / "seg_test"
        has_separate_test = test_path.exists()

        print("\n🔍 Діагностика структури датасету:")
        print(f"  data_path: {data_path}")
        print(f"  data_path.parent: {data_path.parent}")
        print(f"  Перевірка seg_test: {test_path}")
        print(f"  has_separate_test: {has_separate_test}")

        if has_separate_test:
            # Використовуємо seg_test як окремий test датасет
            print("\n📁 Виявлено окремий test датасет: seg_test/seg_test/")

            # Завантажуємо train датасет (розділимо на train/val)
            # Передаємо data_path, щоб ImageClassificationDataset знайшов seg_train/seg_train/
            # НЕ застосовуємо трансформації тут - вони будуть застосовані в AugmentedDatasetNested
            full_dataset = ImageClassificationDataset(
                str(
                    data_path
                ),  # Передаємо data/seg_train, щоб знайти seg_train/seg_train/
                transform=None,  # Без трансформацій - застосуємо в AugmentedDatasetNested
                mode="train",
            )

            # Завантажуємо test датасет окремо
            # Передаємо data_path.parent (data/) як root_dir, щоб ImageClassificationDataset знайшов seg_test/seg_test/
            test_dataset = ImageClassificationDataset(
                str(data_path.parent),  # Передаємо data/, щоб знайти seg_test/seg_test/
                transform=get_transforms(image_size, augment=False),
                mode="test",
            )

            # Зберігаємо інформацію про класи
            num_classes = len(full_dataset.class_to_idx)
            class_names = list(full_dataset.class_to_idx.keys())

            # Розділяємо train на train/val (без test)
            total_size = len(full_dataset)
            # Перераховуємо пропорції: train+val = 100% (без test)
            train_val_ratio = train_split / (train_split + val_split)
            train_size = int(train_val_ratio * total_size)
            val_size = total_size - train_size

            # Перевірка на мінімальний розмір
            if val_size == 0:
                val_size = max(1, int(0.15 * total_size))  # Мінімум 15%
                train_size = total_size - val_size

            print("\nРозділення датасету:")
            print(
                f"  Train: {train_size} зображень з seg_train ({train_size/total_size*100:.1f}%)"
            )
            print(
                f"  Val: {val_size} зображень з seg_train ({val_size/total_size*100:.1f}%)"
            )
            print(f"  Test: {len(test_dataset)} зображень з seg_test (окремий датасет)")

        else:
            # Немає окремого test - розділяємо seg_train на train/val/test
            # НЕ застосовуємо трансформації тут - вони будуть застосовані в AugmentedDatasetNested
            full_dataset = ImageClassificationDataset(
                str(
                    data_path
                ),  # Передаємо data/seg_train, щоб знайти seg_train/seg_train/
                transform=None,  # Без трансформацій - застосуємо в AugmentedDatasetNested
                mode="train",
            )

            # Зберігаємо інформацію про класи перед розділенням
            num_classes = len(full_dataset.class_to_idx)
            class_names = list(full_dataset.class_to_idx.keys())

            # Розділяємо датасет вручну
            total_size = len(full_dataset)
            train_size = int(train_split * total_size)
            val_size = int(val_split * total_size)
            test_size = total_size - train_size - val_size

            # Перевірка на мінімальний розмір (щоб не було порожніх датасетів)
            if val_size == 0 and val_split > 0:
                val_size = max(1, int(0.1 * total_size))  # Мінімум 10% або 1 зображення
                train_size = total_size - val_size - test_size
            if test_size == 0 and test_split > 0:
                test_size = max(1, int(0.1 * total_size))
                train_size = total_size - val_size - test_size

            print("\nРозділення датасету:")
            print(f"  Train: {train_size} зображень ({train_size/total_size*100:.1f}%)")
            print(f"  Val: {val_size} зображень ({val_size/total_size*100:.1f}%)")
            print(f"  Test: {test_size} зображень ({test_size/total_size*100:.1f}%)")

            # Розділяємо train на train/val/test
            train_dataset, val_dataset, test_dataset = random_split(
                full_dataset,
                [train_size, val_size, test_size],
                generator=torch.Generator().manual_seed(42),
            )

            # Діагностика перед обгортанням
            print("\nПісля random_split (до обгортання):")
            print(f"  Train Subset: {len(train_dataset)} зображень")
            print(f"  Val Subset: {len(val_dataset)} зображень")
            print(f"  Test Subset: {len(test_dataset)} зображень")
            print(f"  Val має indices: {hasattr(val_dataset, 'indices')}")
            if hasattr(val_dataset, "indices"):
                print(
                    f"  Val indices length: {len(val_dataset.indices) if val_dataset.indices is not None else 'None'}"
                )

        # Якщо є окремий test - розділяємо тільки train на train/val
        if has_separate_test:
            train_dataset, val_dataset = random_split(
                full_dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )

            # Діагностика перед обгортанням
            print("\nПісля random_split (до обгортання):")
            print(f"  Train Subset: {len(train_dataset)} зображень")
            print(f"  Val Subset: {len(val_dataset)} зображень")
            print(f"  Test Dataset: {len(test_dataset)} зображень (окремий)")
            print(f"  Val має indices: {hasattr(val_dataset, 'indices')}")
            if hasattr(val_dataset, "indices"):
                print(
                    f"  Val indices length: {len(val_dataset.indices) if val_dataset.indices is not None else 'None'}"
                )

        # Застосовуємо augmentation до тренувального датасету
        train_dataset = AugmentedDatasetNested(
            train_dataset, get_transforms(image_size, augment=True), full_dataset
        )
        val_dataset = AugmentedDatasetNested(
            val_dataset, get_transforms(image_size, augment=False), full_dataset
        )

        # Обгортаємо test тільки якщо це Subset (не окремий датасет)
        if not has_separate_test:
            # test_dataset це Subset - обгортаємо
            test_dataset = AugmentedDatasetNested(
                test_dataset, get_transforms(image_size, augment=False), full_dataset
            )
        # Якщо has_separate_test=True, test_dataset вже є ImageClassificationDataset з трансформаціями

        # Перевірка після обгортання
        print("\nПісля обгортання:")
        print(f"  Train: {len(train_dataset)} зображень")
        print(f"  Val: {len(val_dataset)} зображень")
        print(f"  Test: {len(test_dataset)} зображень")

    elif (data_path / "seg_train").exists() or (data_path / "train").exists():
        # Датасет вже розділений на train/val/test
        train_dataset = ImageClassificationDataset(
            data_dir, transform=get_transforms(image_size, augment=True), mode="train"
        )
        val_dataset = ImageClassificationDataset(
            data_dir, transform=get_transforms(image_size, augment=False), mode="val"
        )
        test_dataset = ImageClassificationDataset(
            data_dir, transform=get_transforms(image_size, augment=False), mode="test"
        )

        num_classes = len(train_dataset.class_to_idx)
        class_names = list(train_dataset.class_to_idx.keys())

        # Перевірка, чи знайдено дані
        if len(train_dataset) == 0:
            raise ValueError(
                f"Тренувальний датасет порожній!\n"
                f"Перевірте структуру датасету в {data_path.absolute()}\n"
                f"Очікувана структура:\n"
                f"  {data_path}/seg_train/class1/\n"
                f"  {data_path}/seg_train/class2/\n"
                f"  ..."
            )
    else:
        # Об'єднуємо всі дані та розділяємо вручну
        full_dataset = ImageClassificationDataset(
            data_dir, transform=get_transforms(image_size, augment=False), mode="train"
        )

        num_classes = len(full_dataset.class_to_idx)
        class_names = list(full_dataset.class_to_idx.keys())

        # Перевірка, чи знайдено дані
        if len(full_dataset) == 0:
            raise ValueError(
                f"Датасет порожній!\n"
                f"Перевірте структуру датасету в {data_path.absolute()}\n"
                f"Очікувана структура:\n"
                f"  {data_path}/class1/\n"
                f"  {data_path}/class2/\n"
                f"  ..."
            )

        # Розділяємо датасет
        total_size = len(full_dataset)
        train_size = int(train_split * total_size)
        val_size = int(val_split * total_size)
        test_size = total_size - train_size - val_size

        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42),
        )

        # Діагностика перед обгортанням
        print("\nДіагностика після random_split:")
        print(f"  Train Subset: {len(train_dataset)} зображень")
        print(f"  Val Subset: {len(val_dataset)} зображень")
        print(f"  Test Subset: {len(test_dataset)} зображень")
        print(f"  Val тип: {type(val_dataset).__name__}")
        print(f"  Val має indices: {hasattr(val_dataset, 'indices')}")
        if hasattr(val_dataset, "indices") and val_dataset.indices is not None:
            print(f"  Val indices length: {len(val_dataset.indices)}")

        # Застосовуємо augmentation до тренувального датасету
        # Створюємо новий датасет з augmentation
        class AugmentedDataset(Dataset):
            def __init__(self, base_dataset, transform):
                self.base_dataset = base_dataset
                self.transform = transform

            def __len__(self):
                return len(self.base_dataset)

            def __getitem__(self, idx):
                image, label = self.base_dataset[idx]
                if self.transform:
                    image = self.transform(image)
                return image, label

        train_dataset = AugmentedDataset(
            train_dataset, get_transforms(image_size, augment=True)
        )

    # Створюємо DataLoaders з оптимізацією для GPU
    # pin_memory=True прискорює передачу даних на GPU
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

    print("\nСтворено DataLoaders:")
    print(f"  Train: {len(train_dataset)} зображень, {len(train_loader)} батчів")
    print(f"  Val: {len(val_dataset)} зображень, {len(val_loader)} батчів")
    print(f"  Test: {len(test_dataset)} зображень, {len(test_loader)} батчів")
    print(f"  Класів: {num_classes}")
    print(f"  Класи: {class_names}")

    return train_loader, val_loader, test_loader, num_classes, class_names


if __name__ == "__main__":
    # Тестовий запуск
    data_dir = "data/intel-image-classification"
    try:
        train_loader, val_loader, test_loader, num_classes, class_names = (
            get_data_loaders(data_dir, image_size=224, batch_size=32)
        )
        print("\n✓ Тест успішний! Датасет готовий до використання.")
    except ValueError as e:
        print(e)
        print("\nДля детальних інструкцій див. DATASET_INSTRUCTIONS.md")
    except Exception as e:
        print(f"\n✗ Помилка: {e}")
        print("\nДля детальних інструкцій див. DATASET_INSTRUCTIONS.md")
