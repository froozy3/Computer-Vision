"""
Етап 6: Фінальне порівняння всіх моделей та створення звіту.
"""

import sys
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    USE_SEABORN = True
except ImportError:
    USE_SEABORN = False
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

sys.path.append(str(Path(__file__).parent))

from models.transfer_models import create_transfer_model
from data_loader import get_data_loaders
# plot_confusion_matrix не використовується, визначено локально


def load_all_results(results_dir="results"):
    """Завантажує всі результати навчання."""
    results_path = Path(results_dir)
    
    all_results = []
    
    # Baseline results
    baseline_file = results_path / "baseline_results.json"
    if baseline_file.exists():
        with open(baseline_file, 'r') as f:
            data = json.load(f)
            data['model_type'] = 'Baseline CNN'
            data['model_name'] = 'CustomCNN'
            all_results.append(data)
    
    # Transfer learning results
    transfer_files = list(results_path.glob("transfer_*results.json"))
    for file in transfer_files:
        with open(file, 'r') as f:
            data = json.load(f)
            model_name = data.get('model_name', 'unknown')
            mode = data.get('mode', 'unknown')
            data['model_type'] = f"Transfer ({model_name}, {mode})"
            all_results.append(data)
    
    # Augmentation results
    aug_files = list(results_path.glob("aug_*results.json"))
    for file in aug_files:
        with open(file, 'r') as f:
            data = json.load(f)
            model_name = data.get('model_name', 'unknown')
            aug_config = data.get('augmentation_config', 'unknown')
            data['model_type'] = f"Aug ({model_name}, {aug_config})"
            all_results.append(data)
    
    return pd.DataFrame(all_results)


def get_model_size(checkpoint_path):
    """Отримує розмір моделі в MB."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        total_size = 0
        for param in state_dict.values():
            total_size += param.numel() * param.element_size()
        
        return total_size / (1024 ** 2)  # MB
    except:
        return None


def create_comparison_table(df):
    """Створює таблицю порівняння всіх моделей."""
    comparison_data = []
    
    for idx, row in df.iterrows():
        model_type = row.get('model_type', 'Unknown')
        
        # Метрики
        val_acc = row.get('best_val_acc', row.get('val_acc', None))
        test_acc = row.get('test_acc', None)
        train_time = row.get('training_time', None)
        
        # Розмір моделі
        model_size = None
        if 'model_name' in row:
            model_name = row['model_name']
            # Шукаємо checkpoint
            checkpoint_dir = Path("checkpoints")
            checkpoints = list(checkpoint_dir.glob(f"*{model_name}*.pth"))
            if len(checkpoints) == 0:
                # Спробуємо знайти за model_type
                if 'aug' in model_type.lower():
                    checkpoints = list(checkpoint_dir.glob("aug_*.pth"))
                elif 'transfer' in model_type.lower():
                    checkpoints = list(checkpoint_dir.glob("transfer_*.pth"))
                elif 'baseline' in model_type.lower():
                    checkpoints = list(checkpoint_dir.glob("baseline_*.pth"))
            
            if len(checkpoints) > 0:
                model_size = get_model_size(checkpoints[0])
        
        comparison_data.append({
            'Model': model_type,
            'Val Accuracy (%)': round(val_acc, 2) if val_acc else None,
            'Test Accuracy (%)': round(test_acc, 2) if test_acc else None,
            'Training Time (min)': round(train_time / 60, 2) if train_time else None,
            'Model Size (MB)': round(model_size, 2) if model_size else None,
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    # Сортування з обробкою NaN (NaN завжди в кінці)
    comparison_df = comparison_df.sort_values('Test Accuracy (%)', ascending=False, na_position='last')
    
    return comparison_df


def create_confusion_matrix_for_best_model(model_path, data_loader, device, class_names):
    """Створює confusion matrix для найкращої моделі."""
    # Завантаження моделі
    checkpoint = torch.load(model_path, map_location=device)
    
    model_name = checkpoint.get('model_name', 'resnet18')
    num_classes = checkpoint.get('num_classes', len(class_names))
    
    model = create_transfer_model(
        model_name=model_name,
        num_classes=num_classes,
        mode='fine_tuning',
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Передбачення
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Візуалізація
    plt.figure(figsize=(10, 8))
    if USE_SEABORN:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
    else:
        # Простий heatmap без seaborn
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    save_path = Path("results") / "confusion_matrix_best_model.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix збережено: {save_path}")
    plt.close()
    
    # Classification report
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("\n📊 Classification Report:")
    print(report)
    
    return cm, report


def main():
    """Головна функція для створення фінального звіту."""
    print("=" * 60)
    print("ФІНАЛЬНЕ ПОРІВНЯННЯ ВСІХ МОДЕЛЕЙ")
    print("=" * 60)
    
    # Завантаження результатів
    print("\n1. Завантаження результатів...")
    df = load_all_results()
    print(f"✅ Завантажено {len(df)} результатів")
    
    # Створення таблиці порівняння
    print("\n2. Створення таблиці порівняння...")
    comparison_df = create_comparison_table(df)
    
    print("\n📊 Таблиця порівняння:")
    print(comparison_df.to_string(index=False))
    
    # Збереження таблиці
    csv_path = Path("results") / "final_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"\n✅ Таблиця збережена: {csv_path}")
    
    # Візуалізація порівняння
    print("\n3. Створення візуалізацій...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Test Accuracy
    comparison_df_clean = comparison_df.dropna(subset=['Test Accuracy (%)'])
    if len(comparison_df_clean) > 0:
        comparison_df_clean.plot(x='Model', y='Test Accuracy (%)', kind='barh', ax=axes[0, 0], legend=False)
        axes[0, 0].set_title('Test Accuracy по моделях', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Accuracy (%)')
        axes[0, 0].tick_params(axis='y', labelsize=8)
    
    # Val Accuracy
    comparison_df_clean = comparison_df.dropna(subset=['Val Accuracy (%)'])
    if len(comparison_df_clean) > 0:
        comparison_df_clean.plot(x='Model', y='Val Accuracy (%)', kind='barh', ax=axes[0, 1], legend=False, color='orange')
        axes[0, 1].set_title('Validation Accuracy по моделях', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Accuracy (%)')
        axes[0, 1].tick_params(axis='y', labelsize=8)
    
    # Training Time
    comparison_df_clean = comparison_df.dropna(subset=['Training Time (min)'])
    if len(comparison_df_clean) > 0:
        comparison_df_clean.plot(x='Model', y='Training Time (min)', kind='barh', ax=axes[1, 0], legend=False, color='green')
        axes[1, 0].set_title('Час навчання по моделях', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Час (хвилини)')
        axes[1, 0].tick_params(axis='y', labelsize=8)
    
    # Model Size
    comparison_df_clean = comparison_df.dropna(subset=['Model Size (MB)'])
    if len(comparison_df_clean) > 0:
        comparison_df_clean.plot(x='Model', y='Model Size (MB)', kind='barh', ax=axes[1, 1], legend=False, color='red')
        axes[1, 1].set_title('Розмір моделі по моделях', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Розмір (MB)')
        axes[1, 1].tick_params(axis='y', labelsize=8)
    
    plt.tight_layout()
    plot_path = Path("results") / "final_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✅ Графік збережено: {plot_path}")
    plt.close()
    
    # Confusion matrix для найкращої моделі
    print("\n4. Створення Confusion Matrix для найкращої моделі...")
    
    best_model_row = comparison_df.iloc[0]
    best_model_name = best_model_row['Model']
    
    print(f"   Найкраща модель: {best_model_name}")
    
    # Знаходимо checkpoint
    checkpoint_dir = Path("checkpoints")
    checkpoints = list(checkpoint_dir.glob("*.pth"))
    
    if len(checkpoints) > 0:
        # Беремо найкращий checkpoint (найвища accuracy)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Завантажуємо дані
        train_loader, val_loader, test_loader, num_classes, class_names = get_data_loaders(
            data_dir="data/seg_train",
            image_size=224,
            batch_size=32,
            num_workers=4
        )
        
        # Шукаємо checkpoint для найкращої моделі
        best_checkpoint = None
        for cp in checkpoints:
            try:
                cp_data = torch.load(cp, map_location='cpu')
                if 'test_acc' in cp_data:
                    if best_checkpoint is None or cp_data['test_acc'] > torch.load(best_checkpoint, map_location='cpu').get('test_acc', 0):
                        best_checkpoint = cp
            except:
                continue
        
        if best_checkpoint is None:
            # Беремо останній checkpoint
            best_checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
        
        print(f"   Використовується checkpoint: {best_checkpoint.name}")
        
        create_confusion_matrix_for_best_model(
            best_checkpoint,
            test_loader,
            device,
            class_names
        )
    else:
        print("⚠️ Checkpoint файли не знайдено")
    
    print("\n" + "=" * 60)
    print("✅ Фінальне порівняння завершено!")
    print("=" * 60)
    print(f"\n📁 Файли:")
    print(f"   - {csv_path}")
    print(f"   - {plot_path}")
    print(f"   - results/confusion_matrix_best_model.png")


if __name__ == "__main__":
    main()

