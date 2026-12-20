# Описание датасетов

В этом файле описаны 5 датасетов для лабораторной работы. Все датасеты содержат изображения, представленные как векторы пикселей, и 10 классов. Каждый раздел содержит описание задачи, характеристики данных и **проверенный код загрузки**.

---

## 1. MNIST

**Задача:** Распознавание рукописных цифр (0–9).  
**Источник:** [torchvision.datasets.MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) / [sklearn fetch_openml](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_openml.html)  
**Классы (10):** Цифры 0, 1, 2, 3, 4, 5, 6, 7, 8, 9  
**Размер:** 60 000 train + 10 000 test, 784 признака (28×28 пикселей, grayscale)  
**Диапазон значений пикселей:** 0–255

**Целевая переменная:** Метка цифры (0–9)

**Код загрузки (вариант 1 — sklearn, рекомендуется):**
```python
from sklearn.datasets import fetch_openml
import numpy as np

mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X, y = mnist.data.astype(np.float64), mnist.target.astype(np.int64)

# Нормализация в [0, 1]
X = X / 255.0

# Разделение на train/test (стандартное)
X_train, y_train = X[:60000], y[:60000]
X_test, y_test = X[60000:], y[60000:]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")
```

**Код загрузки (вариант 2 — torchvision):**
```python
from torchvision import datasets
import numpy as np

train_data = datasets.MNIST(root='./data', train=True, download=True)
test_data = datasets.MNIST(root='./data', train=False, download=True)

X_train = train_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_train = train_data.targets.numpy()
X_test = test_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_test = test_data.targets.numpy()
```

**Порог качества:** accuracy ≥ 95%

---

## 2. Fashion-MNIST

**Задача:** Классификация предметов одежды и аксессуаров по изображениям.  
**Источник:** [torchvision.datasets.FashionMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html)  
**Классы (10):** T-shirt/top (0), Trouser (1), Pullover (2), Dress (3), Coat (4), Sandal (5), Shirt (6), Sneaker (7), Bag (8), Ankle boot (9)  
**Размер:** 60 000 train + 10 000 test, 784 признака (28×28 пикселей, grayscale)  
**Диапазон значений пикселей:** 0–255

**Целевая переменная:** Метка класса (0–9)

**Код загрузки (вариант 1 — sklearn):**
```python
from sklearn.datasets import fetch_openml
import numpy as np

fmnist = fetch_openml('Fashion-MNIST', version=1, as_frame=False, parser='auto')
X, y = fmnist.data.astype(np.float64), fmnist.target.astype(np.int64)

X = X / 255.0

X_train, y_train = X[:60000], y[:60000]
X_test, y_test = X[60000:], y[60000:]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")
```

**Код загрузки (вариант 2 — torchvision):**
```python
from torchvision import datasets
import numpy as np

train_data = datasets.FashionMNIST(root='./data', train=True, download=True)
test_data = datasets.FashionMNIST(root='./data', train=False, download=True)

X_train = train_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_train = train_data.targets.numpy()
X_test = test_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_test = test_data.targets.numpy()
```

**Порог качества:** accuracy ≥ 83%

---

## 3. KMNIST (Kuzushiji-MNIST)

**Задача:** Распознавание японских иероглифов кудзусидзи (10 символов из системы хираганы).  
**Источник:** [torchvision.datasets.KMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.KMNIST.html)  
**Классы (10):** 10 символов кудзусидзи (お, き, す, つ, な, は, ま, や, れ, を)  
**Размер:** 60 000 train + 10 000 test, 784 признака (28×28 пикселей, grayscale)  
**Диапазон значений пикселей:** 0–255

**Целевая переменная:** Метка класса (0–9)

**Код загрузки (torchvision):**
```python
from torchvision import datasets
import numpy as np

train_data = datasets.KMNIST(root='./data', train=True, download=True)
test_data = datasets.KMNIST(root='./data', train=False, download=True)

X_train = train_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_train = train_data.targets.numpy()
X_test = test_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_test = test_data.targets.numpy()

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")
```

**Порог качества:** accuracy ≥ 85%

---

## 4. USPS

**Задача:** Распознавание рукописных цифр (0–9) с почтовых конвертов.  
**Источник:** [sklearn.datasets.fetch_openml('usps')](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_openml.html)  
**Классы (10):** Цифры 0, 1, 2, 3, 4, 5, 6, 7, 8, 9  
**Размер:** 7 291 train + 2 007 test, 256 признаков (16×16 пикселей, grayscale)  
**Диапазон значений пикселей:** -1 до 1 (уже нормализовано)

⚠️ **Примечание:** Размер датасета значительно меньше, чем у MNIST. Размерность изображений — 16×16 (256 признаков), а не 28×28 (784). Значения пикселей уже нормализованы в диапазоне [-1, 1]; для единообразия рекомендуется перенормировать в [0, 1].

**Целевая переменная:** Метка цифры (0–9)

**Код загрузки:**
```python
from sklearn.datasets import fetch_openml
import numpy as np

usps = fetch_openml('usps', version=2, as_frame=False, parser='auto')
X, y = usps.data.astype(np.float64), usps.target.astype(np.int64)

# Перенормировка из [-1, 1] в [0, 1]
X = (X + 1) / 2.0

# Стандартное разделение
X_train, y_train = X[:7291], y[:7291]
X_test, y_test = X[7291:], y[7291:]

# Коррекция меток: в некоторых версиях метки 1-10 вместо 0-9
if y_train.min() == 1:
    y_train = y_train - 1
    y_test = y_test - 1

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")
```

**Порог качества:** accuracy ≥ 90%

---

## 5. EMNIST-Letters (A–J)

**Задача:** Распознавание рукописных латинских букв (первые 10: A, B, C, D, E, F, G, H, I, J).  
**Источник:** [torchvision.datasets.EMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.EMNIST.html) (split='letters')  
**Классы (10):** Буквы A (0), B (1), C (2), D (3), E (4), F (5), G (6), H (7), I (8), J (9)  
**Размер:** ~40 000 train + ~6 600 test (после фильтрации первых 10 букв), 784 признака (28×28 пикселей, grayscale)  
**Диапазон значений пикселей:** 0–255

⚠️ **Примечание:** В EMNIST-Letters метки начинаются с 1 (A=1, B=2, ..., Z=26). В коде загрузки ниже выполняется фильтрация первых 10 букв и переиндексация меток в 0–9. Буквы визуально более разнообразны, чем цифры, и некоторые пары (B/D, E/F, I/J) могут быть похожи — это даёт интересный материал для анализа ошибок.

**Целевая переменная:** Метка буквы (0–9, соответствует A–J)

**Код загрузки:**
```python
from torchvision import datasets
import numpy as np

train_data = datasets.EMNIST(root='./data', split='letters', train=True, download=True)
test_data = datasets.EMNIST(root='./data', split='letters', train=False, download=True)
dataset_name = 'EMNIST-Letters'

# Полные данные
X_train_all = train_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_train_all = train_data.targets.numpy()
X_test_all = test_data.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
y_test_all = test_data.targets.numpy()

# Фильтрация: оставляем только буквы A–J (метки 1–10 в EMNIST)
train_mask = y_train_all <= 10
test_mask = y_test_all <= 10

X_train = X_train_all[train_mask]
y_train = y_train_all[train_mask] - 1  # Переиндексация: A=0, B=1, ..., J=9
X_test = X_test_all[test_mask]
y_test = y_test_all[test_mask] - 1

# Названия классов (для визуализации)
class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Классы: {np.unique(y_train)}")
print(f"Распределение (train): {np.bincount(y_train)}")
```

**Порог качества:** accuracy ≥ 88%

---

## Общие рекомендации

### Установка зависимостей

Для загрузки датасетов через `torchvision`:
```bash
pip install torch torchvision
```

Для загрузки через `sklearn`:
```bash
pip install scikit-learn
```

### После загрузки датасета

**Всегда выполняйте:**
```python
# Проверка структуры
print(f"X_train: {X_train.shape}, dtype: {X_train.dtype}")
print(f"y_train: {y_train.shape}, dtype: {y_train.dtype}")
print(f"Диапазон значений X: [{X_train.min():.2f}, {X_train.max():.2f}]")
print(f"Классы: {np.unique(y_train)}")
print(f"Распределение классов: {np.bincount(y_train)}")
```

### Визуализация примеров

```python
import matplotlib.pyplot as plt

# Определите размер изображения в зависимости от датасета
img_size = int(np.sqrt(X_train.shape[1]))  # 28 для MNIST/Fashion/KMNIST/EMNIST, 16 для USPS

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    img = X_train[i].reshape(img_size, img_size) # преобразование вектора-строки в матрицу
    try: 
        if dataset_name and dataset_name == 'EMNIST-Letters':
            # Пиксели хранятся по столбцам, а не по строкам. Нужно исправить ориентацию
            img = img.T
    except NameError:
        pass  # dataset_name не объявлена - для остальных датасетов ничего не делаем
    ax.imshow(img, cmap='gray')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')
plt.suptitle('Примеры из датасета')
plt.tight_layout()
plt.show()
```

### Подготовка данных для обучения MLP

Все датасеты уже представлены в виде плоских векторов (784 или 256 признаков), что подходит для MLP. Убедитесь, что:
1. Значения нормализованы в [0, 1]
2. Метки — целые числа от 0 до 9
3. Выделена валидационная выборка из train (рекомендуется 10–15%)

```python
# Выделение валидационной выборки
from sklearn.model_selection import train_test_split

X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)
```

### Подготовка one-hot encoding для меток

```python
def one_hot_encode(y, num_classes=10):
    """Преобразование меток в one-hot вектора."""
    one_hot = np.zeros((len(y), num_classes))
    one_hot[np.arange(len(y)), y] = 1
    return one_hot

y_train_oh = one_hot_encode(y_train_split)
y_val_oh = one_hot_encode(y_val)
y_test_oh = one_hot_encode(y_test)
```

<!-- ---

## Сравнение датасетов

| # | Датасет | Размер изображения | Признаков | Train | Test | Сложность | Порог accuracy |
|---|---------|-------------------|-----------|-------|------|-----------|----------------|
| 1 | MNIST | 28×28 | 784 | 60 000 | 10 000 | ★★☆☆ | ≥ 95% |
| 2 | Fashion-MNIST | 28×28 | 784 | 60 000 | 10 000 | ★★★☆ | ≥ 83% |
| 3 | KMNIST | 28×28 | 784 | 60 000 | 10 000 | ★★★☆ | ≥ 85% |
| 4 | USPS | 16×16 | 256 | 7 291 | 2 007 | ★★☆☆ | ≥ 90% |
| 5 | EMNIST-Letters (A–J) | 28×28 | 784 | ~40 000 | ~6 600 | ★★★☆ | ≥ 88% | -->

---

## Частые проблемы и их решения

**Проблема:** `ModuleNotFoundError: No module named 'torchvision'`  
**Решение:** `pip install torch torchvision`

**Проблема:** Загрузка EMNIST занимает много времени  
**Решение:** Файлы кэшируются в `./data`. Первый запуск скачивает ~500MB, последующие используют кэш.

**Проблема:** EMNIST-Letters: после фильтрации A–J получается ~40K train — это нормально?  
**Решение:** Да, это достаточный объём для обучения MLP. Каждая буква представлена ~4000 примерами.

**Проблема:** Загрузка MNIST через sklearn занимает много времени  
**Решение:** `fetch_openml` кэширует данные. Первый запуск может занять 1–2 минуты.

**Проблема:** USPS: метки начинаются с 1, а не с 0  
**Решение:** В коде загрузки уже предусмотрена коррекция `y = y - 1`.

**Проблема:** Обучение слишком медленное на полном датасете  
**Решение:** Используйте подвыборку для отладки (например, первые 10 000 примеров), а финальный эксперимент проводите на полном наборе.
