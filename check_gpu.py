"""
Скрипт для перевірки доступності GPU та їх характеристик.
"""

import torch


def check_gpu():
    """Перевіряє доступність GPU та виводить інформацію."""
    print("=" * 60)
    print("ПЕРЕВІРКА GPU")
    print("=" * 60)
    
    if torch.cuda.is_available():
        print(f"✓ CUDA доступна!")
        print(f"  Версія CUDA: {torch.version.cuda}")
        print(f"  Версія cuDNN: {torch.backends.cudnn.version()}")
        print(f"  Кількість GPU: {torch.cuda.device_count()}")
        print()
        
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Пам'ять: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
            print(f"  Compute Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
            print()
        
        # Тест швидкості
        print("Тестування швидкості...")
        device = torch.device('cuda:0')
        x = torch.randn(1000, 1000).to(device)
        y = torch.randn(1000, 1000).to(device)
        
        import time
        start = time.time()
        for _ in range(100):
            z = torch.matmul(x, y)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        print(f"  Час множення матриць (100 ітерацій): {elapsed:.4f} сек")
        print()
        
        print("✓ GPU готовий до використання!")
        print(f"\nРекомендація: використовуйте gpu_id=0 в конфігурації")
        
    else:
        print("✗ CUDA не доступна")
        print("  Навчання буде виконуватися на CPU (повільніше)")
        print("\nПеревірте:")
        print("  1. Чи встановлено CUDA-сумісну версію PyTorch")
        print("  2. Чи встановлено драйвери NVIDIA")
        print("  3. Чи підтримує ваша відеокарта CUDA")
    
    print("=" * 60)


if __name__ == "__main__":
    check_gpu()

