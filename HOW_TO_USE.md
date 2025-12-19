# 🚀 Як використовувати проект?

## 🎯 Швидкий старт (3 кроки):

### 1️⃣ Тестування на своїх зображеннях

```bash
python test_my_image.py path/to/your/photo.jpg
```

**Що покаже:**
- Який клас (buildings, forest, glacier, mountain, sea, street)
- Впевненість моделі (%)
- Топ-3 передбачення

---

### 2️⃣ Перегляд результатів

**Таблиця порівняння:**
```bash
# Відкрити CSV
notepad results/final_comparison.csv

# Або в Excel/Python
import pandas as pd
df = pd.read_csv('results/final_comparison.csv')
print(df)
```

**Графіки:**
- `results/final_comparison.png` - порівняння всіх моделей
- `results/confusion_matrix_best_model.png` - confusion matrix

---

### 3️⃣ Навчання нової моделі (якщо потрібно)

```bash
# Найпростіше - Baseline
python training/train_baseline.py

# Найкраще - Transfer Learning з augmentation
python training/train_augmentation.py --model resnet18 --aug baseline --label_smoothing 0.1 --weight_decay 0.0001 --epochs 10
```

---

## 📖 Детальні інструкції:

### Тестування моделей:

#### На одному зображенні:
```bash
python test_my_image.py photo.jpg
```

#### На кількох зображеннях:
```python
from test_my_image import test_my_image

images = ["photo1.jpg", "photo2.jpg", "photo3.jpg"]
for img in images:
    test_my_image(img)
```

#### З конкретною моделлю:
```bash
python test_my_image.py photo.jpg --checkpoint checkpoints/aug_resnet18_baseline_ls0.1_l20.0001.pth
```

---

### Навчання моделей:

#### Baseline CNN:
```bash
python training/train_baseline.py
```

#### Transfer Learning:
```bash
# ResNet18 Feature Extraction
python training/train_transfer.py

# Або з параметрами
python training/train_transfer.py --model resnet18 --mode feature_extraction --epochs 10
```

#### З Augmentation:
```bash
# Baseline augmentation
python training/train_augmentation.py --model resnet18 --aug baseline --epochs 10

# Advanced augmentation
python training/train_augmentation.py --model resnet18 --aug advanced --epochs 10

# З regularization
python training/train_augmentation.py --model resnet18 --aug baseline --label_smoothing 0.1 --weight_decay 0.0001 --epochs 10
```

#### Autoencoder:
```bash
python training/train_autoencoder.py --model autoencoder --epochs 20
```

---

### Порівняння результатів:

#### Фінальне порівняння:
```bash
python final_comparison.py
```

#### Відкрити notebooks:
- `experiments/transfer_comparison.ipynb` - Transfer Learning
- `experiments/augmentation_study.ipynb` - Augmentation
- `applications/ae_applications.ipynb` - Autoencoder

---

### Ensemble моделей:

```bash
# Створення та тестування ensemble
python test_ensemble.py --model resnet18 --strategy averaging
```

---

## 📊 Де знайти результати?

### Таблиці:
- `results/final_comparison.csv` - порівняння всіх моделей
- `results/augmentation_summary.csv` - підсумок augmentation

### Графіки:
- `results/final_comparison.png` - порівняння моделей
- `results/confusion_matrix_best_model.png` - confusion matrix
- `results/*_curves.png` - learning curves
- `results/augmentation_comparison.png` - порівняння augmentation

### JSON результати:
- `results/*_results.json` - детальні метрики кожної моделі

---

## 🎯 Найкраща модель:

**Файл:** `checkpoints/aug_resnet18_baseline_ls0.1_l20.0001.pth`

**Характеристики:**
- Test Accuracy: 90.73%
- Val Accuracy: 91.50%
- Розмір: 43.69 MB
- Час навчання: 11.19 хв

**Як використати:**
```bash
python test_my_image.py your_photo.jpg --checkpoint checkpoints/aug_resnet18_baseline_ls0.1_l20.0001.pth
```

---

## 💡 Поради:

1. **Для швидкого тесту:** використовуйте `test_my_image.py`
2. **Для навчання:** почніть з Baseline, потім Transfer Learning
3. **Для аналізу:** відкрийте notebooks в `experiments/`
4. **Для порівняння:** запустіть `final_comparison.py`

---

## ❓ Часті питання:

**Q: Як навчити модель з нуля?**  
A: `python training/train_baseline.py`

**Q: Яка модель найкраща?**  
A: ResNet18 + Baseline Augmentation + Regularization (90.73%)

**Q: Де знайти результати?**  
A: Всі в `results/` - CSV, PNG, JSON

**Q: Як протестувати на своїх фото?**  
A: `python test_my_image.py your_photo.jpg`

**Q: Що робити далі?**  
A: Див. `PROJECT_SUMMARY.md` для ідей

---

**Детальніше:** `HOW_TO_USE_MODELS.md` та `README.md`

