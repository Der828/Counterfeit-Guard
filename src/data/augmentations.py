"""
数据增强模块。

包含基础增强（翻转、颜色抖动、裁剪）
和压缩退化增强（JPEG 压缩、高斯模糊）用于提升跨域泛化能力。
"""
import random

import cv2
import numpy as np


# ═══════════════════════════════════════════════════════════════
# 基础增强
# ═══════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════
# 压缩退化增强（跨域泛化）
# ═══════════════════════════════════════════════════════════════

def jpeg_compress(
    image: np.ndarray,
    quality_range: tuple = (30, 90),
) -> np.ndarray:
    """随机 JPEG 压缩退化。

    模拟不同社交平台转码造成的 JPEG 伪影,
    迫使模型依赖人脸伪造痕迹而非压缩特征。

    Args:
        image: (H, W, 3) RGB uint8 图像
        quality_range: JPEG 质量因子范围 (min, max)

    Returns:
        (H, W, 3) RGB uint8 图像
    """
    q = random.randint(*quality_range)
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def gaussian_blur(
    image: np.ndarray,
    sigma_range: tuple = (0, 3),
    kernel_size: int = 5,
) -> np.ndarray:
    """随机高斯模糊。

    模拟低分辨率/失焦摄像头采集的退化效果。

    Args:
        image: (H, W, 3) RGB uint8 图像
        sigma_range: 高斯核 sigma 范围 (min, max)
        kernel_size: 高斯核尺寸 (奇数)

    Returns:
        (H, W, 3) RGB uint8 图像
    """
    sigma = random.uniform(*sigma_range)
    if sigma < 0.5:
        return image
    # 确保 kernel_size 为奇数
    ksize = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma)


def apply_compression_augmentation(
    image: np.ndarray,
    prob: float = 0.5,
    jpeg_quality_range: tuple = (30, 90),
    blur_sigma_range: tuple = (0, 3),
) -> np.ndarray:
    """以 prob 概率施加压缩退化增强（JPEG + 模糊串联）。

    设计理由（FSBI 论文 + 实践）:
      - 仅对 fake 样本施加（由 dataset.py 控制调用时机）
      - real 样本永远不做压缩退化，防止模型将"无压缩"当作真伪判据
      - JPEG 和模糊串联施加（模拟真实转发链的累积退化）

    Args:
        image: (H, W, 3) RGB uint8 图像
        prob: 施加概率
        jpeg_quality_range: JPEG 质量因子范围
        blur_sigma_range: 模糊 sigma 范围

    Returns:
        (H, W, 3) RGB uint8 图像
    """
    if random.random() < prob:
        image = jpeg_compress(image, jpeg_quality_range)
        image = gaussian_blur(image, blur_sigma_range)
    return image


# ═══════════════════════════════════════════════════════════════
# 训练增强管线
# ═══════════════════════════════════════════════════════════════

def apply_train_augmentation(
    image: np.ndarray,
    input_size: tuple = (224, 224),
    use_compression: bool = False,
) -> np.ndarray:
    """应用训练增强管线。

    增强顺序: Flip → Color Jitter → [Compression] → Crop
    压缩增强放在裁剪之前，确保退化作用于全图而非裁剪后的局部。

    Args:
        image: (H, W, 3) RGB uint8 图像
        input_size: 模型输入尺寸
        use_compression: 是否启用压缩退化增强（仅 fake 样本）

    Returns:
        (H, W, 3) RGB uint8 图像
    """
    image = random_horizontal_flip(image)
    image = color_jitter(image)
    if use_compression:
        image = apply_compression_augmentation(image)
    image = random_resized_crop(image, input_size)
    return image
