"""
Скрипт для перевірки наявності та структури датасету.
"""

from pathlib import Path


def check_dataset_structure(data_dir="data/intel-image-classification"):
    """
    Перевіряє структуру датасету та виводить інформацію.
    
    Args:
        data_dir: Шлях до датасету
    """
    print("=" * 70)
    print("ПЕРЕВІРКА ДАТАСЕТУ")
    print("=" * 70)
    
    data_path = Path(data_dir)
    
    # Перевірка наявності директорії
    if not data_path.exists():
        print(f"\n✗ Директорія не знайдена: {data_path.absolute()}")
        print("\nЩо потрібно зробити:")
        print("1. Завантажте датасет з Kaggle:")
        print("   python download_dataset.py")
        print("\n2. Або завантажте вручну:")
        print("   - Перейдіть на https://www.kaggle.com/datasets/puneet6060/intel-image-classification")
        print(f"   - Завантажте та розпакуйте в {data_path.absolute()}")
        print("\n3. Очікувана структура:")
        print(f"   {data_path}/")
        print("   ├── seg_train/")
        print("   │   ├── buildings/")
        print("   │   ├── forest/")
        print("   │   ├── glacier/")
        print("   │   ├── mountain/")
        print("   │   ├── sea/")
        print("   │   └── street/")
        print("   ├── seg_test/")
        print("   └── seg_pred/")
        return False
    
    print(f"\n✓ Директорія знайдена: {data_path.absolute()}")
    
    # Перевірка структури Intel Image Classification
    seg_train = data_path / "seg_train"
    seg_test = data_path / "seg_test"
    train_dir = data_path / "train"
    
    has_seg_structure = seg_train.exists()
    has_train_structure = train_dir.exists()
    
    if has_seg_structure:
        print(f"\n✓ Знайдено структуру Intel Image Classification")
        print(f"  Train: {seg_train}")
        print(f"  Test: {seg_test if seg_test.exists() else 'не знайдено'}")
        
        # Перевірка класів
        if seg_train.exists():
            classes = sorted([d.name for d in seg_train.iterdir() if d.is_dir()])
            print(f"\n  Знайдено класів: {len(classes)}")
            print(f"  Класи: {', '.join(classes)}")
            
            # Підрахунок зображень
            total_images = 0
            for class_name in classes:
                class_dir = seg_train / class_name
                images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
                count = len(images)
                total_images += count
                print(f"    {class_name}: {count} зображень")
            
            print(f"\n  Всього зображень у train: {total_images}")
            
            if total_images == 0:
                print("\n  ✗ УВАГА: Зображення не знайдено!")
                print("     Перевірте, чи правильно розпаковано датасет")
                return False
            elif total_images < 1000:
                print(f"\n  ⚠ УВАГА: Менше 1000 зображень ({total_images} < 1000)")
                print("     Рекомендовано мінімум 1000 зображень")
            else:
                print(f"\n  ✓ Достатньо зображень для навчання ({total_images} >= 1000)")
    
    elif has_train_structure:
        print(f"\n✓ Знайдено стандартну структуру train/")
        classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        print(f"  Знайдено класів: {len(classes)}")
        print(f"  Класи: {', '.join(classes)}")
    else:
        # Перевірка альтернативної структури
        subdirs = [d for d in data_path.iterdir() if d.is_dir()]
        if subdirs:
            print(f"\n✓ Знайдено альтернативну структуру")
            print(f"  Знайдено піддиректорій: {len(subdirs)}")
            classes = [d.name for d in subdirs]
            print(f"  Класи: {', '.join(classes)}")
        else:
            print(f"\n✗ Структура датасету не розпізнана")
            print("\nОчікувані структури:")
            print("1. Intel Image Classification:")
            print("   data/intel-image-classification/seg_train/class1/")
            print("2. Стандартна:")
            print("   data/dataset/train/class1/")
            print("3. Альтернативна:")
            print("   data/dataset/class1/")
            return False
    
    print("\n" + "=" * 70)
    print("✓ ДАТАСЕТ ГОТОВИЙ ДО ВИКОРИСТАННЯ")
    print("=" * 70)
    print("\nМожна запускати навчання:")
    print("  python training/train_baseline.py")
    
    return True


if __name__ == "__main__":
    import sys
    
    # Можна передати шлях до датасету як аргумент
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "data/intel-image-classification"
    
    success = check_dataset_structure(data_dir)
    sys.exit(0 if success else 1)

