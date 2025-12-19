"""
Скрипт для тестування моделей на ваших власних зображеннях.
Показує передбачення моделі для будь-якого зображення.
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

sys.path.append(str(Path(__file__).parent))

from models.transfer_models import create_transfer_model


def load_model(checkpoint_path, device):
    """Завантажує модель з checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    num_classes = checkpoint.get("num_classes", 6)
    model_name = checkpoint.get("model_name", "resnet18")
    
    model = create_transfer_model(
        model_name=model_name,
        num_classes=num_classes,
        mode="fine_tuning",
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint


def preprocess_image(image_path, image_size=224):
    """Підготовка зображення для моделі."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)  # Додаємо batch dimension
    
    return image_tensor, image


def predict_image(model, image_tensor, device, class_names):
    """Передбачення класу для зображення."""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_percent = confidence.item() * 100
    
    # Отримуємо топ-3 передбачення
    top3_probs, top3_indices = torch.topk(probabilities, 3)
    top3_predictions = [
        (class_names[idx], prob.item() * 100)
        for idx, prob in zip(top3_indices[0], top3_probs[0])
    ]
    
    return predicted_class, confidence_percent, top3_predictions


def test_my_image(image_path, checkpoint_path=None, model_name="resnet18"):
    """
    Тестує модель на вашому зображенні.
    
    Args:
        image_path: Шлях до вашого зображення
        checkpoint_path: Шлях до checkpoint (None = автоматичний вибір найкращого)
        model_name: Назва моделі
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Використовується пристрій: {device}")
    
    # Класи датасету
    class_names = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    
    # Вибір checkpoint
    if checkpoint_path is None:
        checkpoint_dir = Path("checkpoints")
        # Шукаємо найкращий checkpoint
        checkpoints = list(checkpoint_dir.glob(f"aug_{model_name}_*.pth"))
        if len(checkpoints) == 0:
            checkpoints = list(checkpoint_dir.glob(f"*{model_name}*.pth"))
        
        if len(checkpoints) == 0:
            print("❌ Не знайдено checkpoint файлів!")
            print(f"   Шукаю в: {checkpoint_dir.absolute()}")
            return
        
        # Беремо останній (найновіший)
        checkpoint_path = max(checkpoints, key=lambda p: p.stat().st_mtime)
        print(f"📦 Використовується checkpoint: {checkpoint_path.name}")
    
    # Завантаження моделі
    print(f"\n🔄 Завантаження моделі...")
    model, checkpoint = load_model(checkpoint_path, device)
    
    # Інформація про модель
    if "best_val_acc" in checkpoint:
        print(f"   Validation Accuracy: {checkpoint['best_val_acc']:.2f}%")
    if "test_acc" in checkpoint:
        print(f"   Test Accuracy: {checkpoint['test_acc']:.2f}%")
    
    # Підготовка зображення
    print(f"\n🖼️  Завантаження зображення: {image_path}")
    try:
        image_tensor, original_image = preprocess_image(image_path)
    except Exception as e:
        print(f"❌ Помилка завантаження зображення: {e}")
        return
    
    # Передбачення
    print(f"\n🔮 Передбачення...")
    predicted_class, confidence, top3 = predict_image(model, image_tensor, device, class_names)
    
    # Результати
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТИ ПЕРЕДБАЧЕННЯ")
    print("=" * 60)
    print(f"📸 Зображення: {Path(image_path).name}")
    print(f"🎯 Передбачений клас: {predicted_class}")
    print(f"📊 Впевненість: {confidence:.2f}%")
    print("\n🏆 Топ-3 передбачення:")
    for i, (cls, prob) in enumerate(top3, 1):
        bar = "█" * int(prob / 2)
        print(f"   {i}. {cls:12s} {prob:5.2f}% {bar}")
    print("=" * 60)
    
    return predicted_class, confidence, top3


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Тестування моделі на вашому зображенні")
    parser.add_argument("image", type=str, help="Шлях до вашого зображення")
    parser.add_argument("--checkpoint", type=str, default=None, help="Шлях до checkpoint (опціонально)")
    parser.add_argument("--model", type=str, default="resnet18", help="Назва моделі")
    
    args = parser.parse_args()
    
    test_my_image(args.image, args.checkpoint, args.model)

