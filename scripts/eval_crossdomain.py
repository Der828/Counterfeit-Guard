#!/usr/bin/env python
"""
跨域评估脚本 (v2 — CLI + TTA + 报告输出)。

用法:
    # 标准评估
    python scripts/eval_crossdomain.py --checkpoint checkpoints/best.pt

    # TTA 增强评估
    python scripts/eval_crossdomain.py --checkpoint checkpoints/best.pt --tta

    # 指定测试集
    python scripts/eval_crossdomain.py --checkpoint checkpoints/best.pt --test_dir data/processed/celeb_df
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import rotate as tv_rotate
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import create_model

# ImageNet 标准化参数
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="跨域评估 (v2)")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="模型 checkpoint 路径"
    )
    parser.add_argument(
        "--test_dir", type=str, default="data/processed/celeb_df",
        help="测试集目录 (含 real/ 和 fake/ 子目录)"
    )
    parser.add_argument(
        "--tta", action="store_true",
        help="启用 TTA (4-view: 原图 + 水平翻转 + +/-5°旋转)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="experiments/eval",
        help="评估报告输出目录"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="推理批次大小"
    )
    parser.add_argument(
        "--backbone", type=str, default="mobilenet_v2",
        help="模型骨干 (mobilenet_v2 / mobilenet_v3_small)"
    )
    parser.add_argument(
        "--arcface_s", type=float, default=30.0,
        help="ArcFace scale (需与训练时一致)"
    )
    return parser.parse_args()


def load_model(ckpt_path: str, backbone: str, arcface_s: float, device: torch.device):
    """加载训练好的模型。"""
    model_cfg = {
        "backbone": backbone,
        "pretrained": False,           # 从 checkpoint 恢复，不需要预训练权重
        "num_classes": 2,
        "dropout": 0.3,
        "use_mixstyle": False,         # 推理时 MixStyle 自动失效
        "arcface_s": arcface_s,
    }
    model = create_model(model_cfg, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """预处理单张图像: RGB uint8 → float32 [0,1] → ImageNet 标准化。

    Returns:
        (1, 3, 224, 224) float32 numpy array
    """
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))                # (3, 224, 224)
    img = (img - _MEAN.squeeze(0)) / _STD.squeeze(0)
    return img[np.newaxis, ...]                        # (1, 3, 224, 224)


def predict_batch(model, images_tensor, tta=False):
    """批量推理，可选 TTA。

    Args:
        model: nn.Module in eval mode
        images_tensor: (B, 3, 224, 224) on device
        tta: 是否启用 4-view TTA

    Returns:
        (B,) fake-class probabilities on CPU
    """
    if not tta:
        with torch.no_grad():
            logits = model(images_tensor)
            probs = torch.softmax(logits, dim=1)[:, 1]
        return probs.cpu()

    # TTA: 4-view ensemble
    B = images_tensor.size(0)
    all_probs = torch.zeros(B, device="cpu")

    with torch.no_grad():
        # View 1: 原图
        p1 = torch.softmax(model(images_tensor), dim=1)[:, 1]
        all_probs += p1.cpu()

        # View 2: 水平翻转
        flipped = torch.flip(images_tensor, dims=[3])
        p2 = torch.softmax(model(flipped), dim=1)[:, 1]
        all_probs += p2.cpu()

        # View 3: +5° 旋转
        rot_p5 = tv_rotate(images_tensor, angle=5.0)
        p3 = torch.softmax(model(rot_p5), dim=1)[:, 1]
        all_probs += p3.cpu()

        # View 4: -5° 旋转
        rot_m5 = tv_rotate(images_tensor, angle=-5.0)
        p4 = torch.softmax(model(rot_m5), dim=1)[:, 1]
        all_probs += p4.cpu()

    return all_probs / 4.0


def evaluate_directory(
    model, img_dir: str, label: int, device, batch_size: int, tta: bool,
):
    """评估单个目录下所有图像。

    Returns:
        (probs_array, labels_array)
    """
    img_dir = Path(img_dir)
    if not img_dir.exists():
        print(f"  [WARN] 目录不存在, 跳过: {img_dir}")
        return np.array([]), np.array([])

    paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not paths:
        print(f"  [WARN] 目录无图像, 跳过: {img_dir}")
        return np.array([]), np.array([])

    all_probs = []
    all_labels = []
    batch_imgs = []

    for p in paths:
        img_array = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (224, 224))
        processed = preprocess_image(img)  # (1, 3, 224, 224)
        batch_imgs.append(processed)
        all_labels.append(label)

        if len(batch_imgs) >= batch_size:
            t = torch.from_numpy(np.concatenate(batch_imgs)).to(device)
            probs = predict_batch(model, t, tta=tta)
            all_probs.append(probs.numpy())
            batch_imgs = []

    # 处理剩余批次
    if batch_imgs:
        t = torch.from_numpy(np.concatenate(batch_imgs)).to(device)
        probs = predict_batch(model, t, tta=tta)
        all_probs.append(probs.numpy())

    if not all_probs:
        return np.array([]), np.array([])
    return np.concatenate(all_probs), np.array(all_labels)


def compute_metrics(labels, probs):
    """计算分类指标。"""
    if len(labels) < 2:
        return {}
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "auc": float(roc_auc_score(labels, probs)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "n_samples": len(labels),
        "n_real": int((labels == 0).sum()),
        "n_fake": int((labels == 1).sum()),
    }


def save_report(metrics, output_dir: Path, tta: bool):
    """保存评估报告。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "tta": tta,
        "metrics": metrics,
    }
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存: {report_path}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"测试集:    {args.test_dir}")
    print(f"TTA:       {args.tta}")
    print()

    # 加载模型
    print("加载模型...")
    model = load_model(args.checkpoint, args.backbone, args.arcface_s, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,}")

    # 评估 real 和 fake
    test_dir = Path(args.test_dir)

    print("\n评估 real 样本...")
    real_probs, real_labels = evaluate_directory(
        model, str(test_dir / "real"), label=0,
        device=device, batch_size=args.batch_size, tta=args.tta,
    )
    print(f"  real 样本数: {len(real_probs)}")

    print("评估 fake 样本...")
    fake_probs, fake_labels = evaluate_directory(
        model, str(test_dir / "fake"), label=1,
        device=device, batch_size=args.batch_size, tta=args.tta,
    )
    print(f"  fake 样本数: {len(fake_probs)}")

    # 合并并计算指标
    all_probs = np.concatenate([real_probs, fake_probs]) if len(real_probs) > 0 else fake_probs
    all_labels = np.concatenate([real_labels, fake_labels]) if len(real_labels) > 0 else fake_labels

    if len(all_labels) == 0:
        print("[ERROR] 测试集为空!")
        sys.exit(1)

    metrics = compute_metrics(all_labels, all_probs)

    # 打印结果
    print("\n" + "=" * 50)
    print("跨域评估结果")
    print("=" * 50)
    print(f"测试样本: {metrics['n_samples']} (real={metrics['n_real']}, fake={metrics['n_fake']})")
    print(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"AUC:       {metrics['auc']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")

    # 里程碑判定
    thresholds = {
        "M2_baseline": 0.70,
        "M4_improved": 0.78,
        "M6_target":   0.84,
    }
    print()
    for name, th in thresholds.items():
        status = "PASS" if metrics["auc"] > th else "FAIL"
        print(f"  {name} (AUC > {th:.2f}): {status} ({metrics['auc']:.4f})")

    # 保存报告
    save_report(metrics, Path(args.output_dir), args.tta)


if __name__ == "__main__":
    main()
