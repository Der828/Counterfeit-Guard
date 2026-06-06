"""
数据增强模块。
"""
import random

import cv2
import numpy as np


def random_horizontal_flip(image: np.ndarray, prob: float = 0.5) -> np.ndarray:
    """随机水平翻转。"""
    if random.random() < prob:
        return cv2.flip(image, 1)
    return image


def color_jitter(
    image: np.ndarray,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.1,
    hue: float = 0.05,
) -> np.ndarray:
    """随机颜色抖动（在 HSV 空间操作以加速）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)

    # Brightness
    delta = random.uniform(-brightness, brightness) * 255
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + delta, 0, 255)

    # Saturation
    factor = 1.0 + random.uniform(-saturation, saturation)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)

    # Hue
    delta = random.uniform(-hue, hue) * 180
    hsv[:, :, 0] = np.clip(hsv[:, :, 0] + delta, 0, 180)

    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def random_resized_crop(
    image: np.ndarray,
    target_size: tuple = (224, 224),
    scale: tuple = (0.8, 1.0),
    ratio: tuple = (0.9, 1.1),
) -> np.ndarray:
    """随机缩放裁剪（TorchVision 风格的 NumPy 实现）。"""
    h, w = image.shape[:2]
    area = h * w

    for _ in range(10):
        target_area = area * random.uniform(*scale)
        aspect_ratio = random.uniform(*ratio)

        new_w = int(round(np.sqrt(target_area * aspect_ratio)))
        new_h = int(round(np.sqrt(target_area / aspect_ratio)))

        if new_w <= w and new_h <= h:
            x = random.randint(0, w - new_w)
            y = random.randint(0, h - new_h)
            crop = image[y:y + new_h, x:x + new_w]
            return cv2.resize(crop, (target_size[1], target_size[0]))

    # 回退：中心裁剪
    return center_crop(image, target_size)


def center_crop(image: np.ndarray, target_size: tuple = (224, 224)) -> np.ndarray:
    """中心裁剪。"""
    h, w = image.shape[:2]
    th, tw = target_size
    x = (w - tw) // 2
    y = (h - th) // 2
    return image[y:y + th, x:x + tw]


def apply_train_augmentation(image: np.ndarray, input_size: tuple = (224, 224)) -> np.ndarray:
    """应用训练增强管线。"""
    image = random_horizontal_flip(image)
    image = color_jitter(image)
    image = random_resized_crop(image, input_size)
    return image
