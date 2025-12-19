"""
Допоміжні функції для візуалізації, збереження результатів та інших утиліт.
"""

import os
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    USE_SEABORN = True
except ImportError:
    USE_SEABORN = False
import numpy as np
import torch
from pathlib import Path


def plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_path=None):
    """
    Побудова графіків learning curves.
    
    Args:
        train_losses: Список тренувальних втрат
        val_losses: Список валідаційних втрат
        train_accs: Список тренувальних accuracy
        val_accs: Список валідаційних accuracy
        save_path: Шлях для збереження графіка
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Графік втрат
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_title('Learning Curves - Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Графік accuracy
    axes[1].plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=2)
    axes[1].plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Learning Curves - Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Графік збережено: {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Побудова confusion matrix.
    
    Args:
        y_true: Справжні мітки
        y_pred: Передбачені мітки
        class_names: Назви класів
        save_path: Шлях для збереження графіка
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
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
    
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix збережено: {save_path}")
    
    plt.show()


def save_training_results(results_dict, save_path):
    """
    Збереження результатів навчання у файл.
    
    Args:
        results_dict: Словник з результатами
        save_path: Шлях для збереження
    """
    import json
    
    # Конвертуємо numpy arrays та tensors в списки
    serializable_dict = {}
    for key, value in results_dict.items():
        if isinstance(value, (np.ndarray, torch.Tensor)):
            serializable_dict[key] = value.tolist() if hasattr(value, 'tolist') else str(value)
        elif isinstance(value, (np.integer, np.floating)):
            serializable_dict[key] = float(value)
        else:
            serializable_dict[key] = value
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_dict, f, indent=4, ensure_ascii=False)
    
    print(f"Результати збережено: {save_path}")


def print_model_summary(model, input_size=(3, 224, 224)):
    """
    Виводить короткий опис моделі.
    
    Args:
        model: PyTorch модель
        input_size: Розмір вхідного зображення (C, H, W)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size = model.get_model_size() if hasattr(model, 'get_model_size') else 0
    
    print("\n" + "="*50)
    print("ОПИС МОДЕЛІ")
    print("="*50)
    print(f"Загальна кількість параметрів: {total_params:,}")
    print(f"Тренованих параметрів: {trainable_params:,}")
    if model_size > 0:
        print(f"Розмір моделі: {model_size:.2f} MB")
    print(f"Вхідний розмір: {input_size}")
    print("="*50 + "\n")


def create_results_directory(base_dir="results"):
    """
    Створює директорію для результатів, якщо вона не існує.
    
    Args:
        base_dir: Базова директорія для результатів
    """
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    return base_dir

