#!/usr/bin/env python
"""
无监督训练入口 —— DCT 频域先验 + K-Means 伪标签 + 迭代精炼。

用法:
    # 阶段 1: DCT 特征提取 + 伪标签生成
    python scripts/train_unsupervised.py --config configs/training/unsupervised.yaml --stage pseudo_label

    # 阶段 2: 无监督训练 (使用伪标签)
    python scripts/train_unsupervised.py --config configs/training/unsupervised.yaml --stage train

    # 完整流程
    python scripts/train_unsupervised.py --config configs/training/unsupervised.yaml --stage all
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import setup_logging, set_seed
from src.models import create_model, build_loss
from src.features import DCTFeatureExtractor, create_dct_extractor
from src.training import PseudoLabeler, create_pseudo_labeler
from src.data.dataset import DeepfakeDataset
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="无监督训练")
    parser.add_argument("--config", type=str, default="configs/training/unsupervised.yaml")
    parser.add_argument("--stage", type=str, default="all",
                        choices=["pseudo_label", "train", "all"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    config_path = Path(config_path)
    if not config_path.exists():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_dct_features(
    data_root: str, dct_extractor: DCTFeatureExtractor,
    max_samples: Optional[int] = None, device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, list]:
    """从所有预处理人脸中提取 DCT 特征。

    Returns:
        features: (N, D) DCT 高频特征
        labels: (N,) 真值标签 (仅用于评估, 训练时不使用)
        paths: (N,) 文件路径列表
    """
    real_dir = Path(data_root) / "real"
    fake_dir = Path(data_root) / "fake"

    all_paths = []
    all_labels = []

    for f in sorted(real_dir.glob("*.jpg")):
        all_paths.append(str(f))
        all_labels.append(0)
    for f in sorted(fake_dir.glob("*.jpg")):
        all_paths.append(str(f))
        all_labels.append(1)

    if max_samples:
        n = min(max_samples, len(all_paths))
        indices = np.random.RandomState(42).choice(len(all_paths), n, replace=False)
        all_paths = [all_paths[i] for i in indices]
        all_labels = [all_labels[i] for i in indices]

    logger = setup_logging()
    logger.info(f"Extracting DCT features from {len(all_paths)} faces...")

    import cv2
    batch_size = 64
    all_features = []

    dct_extractor = dct_extractor.to(device)
    dct_extractor.eval()

    for i in tqdm(range(0, len(all_paths), batch_size), desc="DCT"):
        batch_paths = all_paths[i:i + batch_size]
        batch_imgs = []
        for p in batch_paths:
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            batch_imgs.append(img)

        batch = np.stack(batch_imgs)  # (B, H, W, C)
        with torch.no_grad():
            feats = dct_extractor.extract_numpy(batch)
        all_features.append(feats)

    features = np.concatenate(all_features, axis=0)
    return features, np.array(all_labels), all_paths


def save_pseudo_labels(
    paths: list, pseudo_labels: np.ndarray, confidences: np.ndarray,
    output_dir: str,
) -> dict:
    """保存伪标签结果。"""
    output_dir = Path(output_dir) / "pseudo_labels"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存为 JSON (与 train.json 同格式)
    data = {"real": [], "fake": [], "low_confidence": []}
    for path, label, conf in zip(paths, pseudo_labels, confidences):
        entry = {"path": path, "confidence": float(conf)}
        if label == -1:
            data["low_confidence"].append(entry)
        elif label == 0:
            data["real"].append(entry)
        else:
            data["fake"].append(entry)

    with open(output_dir / "pseudo_labels.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return data


def stage_pseudo_label(args, config, logger, device) -> dict:
    """阶段 1: DCT 特征提取 + K-Means 伪标签生成。"""
    data_root = args.data_root or "data/processed"

    # DCT 特征提取
    dct_extractor = create_dct_extractor(config)
    logger.info(f"DCT extractor: block={dct_extractor.block_size}, "
                f"high_freq_ratio={dct_extractor.high_freq_ratio}, "
                f"norm={dct_extractor.norm}")

    features, true_labels, paths = extract_dct_features(
        data_root, dct_extractor, device=str(device),
    )
    logger.info(f"DCT features: {features.shape}")

    # K-Means 伪标签
    labeler = create_pseudo_labeler(config)
    logger.info(f"PseudoLabeler: n_clusters={labeler.n_clusters}, "
                f"threshold={labeler.confidence_threshold}, "
                f"strategy={labeler.strategy}")

    labeler.fit(features)
    pseudo_labels, confidences = labeler.predict(features)
    stats = labeler.get_statistics()

    # 统计
    n_total = len(pseudo_labels)
    n_high = int((pseudo_labels >= 0).sum())
    n_low = int((pseudo_labels == -1).sum())
    n_real = int((pseudo_labels == 0).sum())
    n_fake = int((pseudo_labels == 1).sum())

    logger.info(f"Pseudo-label results:")
    logger.info(f"  Total samples:    {n_total}")
    logger.info(f"  High-confidence:  {n_high} ({100*n_high/n_total:.1f}%)")
    logger.info(f"    - Real:          {n_real}")
    logger.info(f"    - Fake:          {n_fake}")
    logger.info(f"  Low-confidence:   {n_low} ({100*n_low/n_total:.1f}%)")
    logger.info(f"  Mean confidence:  {confidences.mean():.4f}")
    logger.info(f"  Cluster inertia:  {stats['inertia']:.2f}")

    # 与真值对比 (仅用于诊断)
    mask = pseudo_labels >= 0
    if mask.sum() > 0:
        acc = (pseudo_labels[mask] == true_labels[mask]).mean()
        logger.info(f"  Accuracy (vs GT, high-conf): {acc:.4f} ({acc*100:.1f}%)")

    # 保存伪标签
    result = save_pseudo_labels(paths, pseudo_labels, confidences, args.output_dir)
    logger.info(f"Pseudo labels saved to {args.output_dir}/pseudo_labels/")

    return result


def stage_train(args, config, logger, device):
    """阶段 2: 使用伪标签训练 MobileNetV3。"""
    data_root = args.data_root or "data/processed"
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})

    # 创建数据集 (使用伪标签)
    pseudo_label_file = Path(args.output_dir) / "pseudo_labels" / "pseudo_labels.json"
    if not pseudo_label_file.exists():
        logger.error(f"伪标签文件不存在: {pseudo_label_file}")
        logger.error("请先运行 --stage pseudo_label")
        sys.exit(1)

    with open(pseudo_label_file, "r") as f:
        pl_data = json.load(f)

    # 构建样本列表
    samples = []
    for entry in pl_data.get("real", []):
        samples.append((entry["path"], 0))
    for entry in pl_data.get("fake", []):
        samples.append((entry["path"], 1))
    # 低置信度样本: 以低权重加入 (或用 -1 跳过)
    low_conf_samples = pl_data.get("low_confidence", [])
    if low_conf_samples:
        logger.info(f"Adding {len(low_conf_samples)} low-confidence samples with label=-1 (skipped in loss)")

    logger.info(f"Training samples: {len(samples)}")

    # 划分 train/val
    np.random.RandomState(42).shuffle(samples)
    n_val = int(len(samples) * 0.15)
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    # 创建 DataLoader
    train_set = DeepfakeDataset(
        root=data_root, mode="train",
        input_size=tuple(model_cfg.get("input_size", [224, 224])),
        is_train=True,
    )
    train_set.samples = train_samples

    val_set = DeepfakeDataset(
        root=data_root, mode="val",
        input_size=tuple(model_cfg.get("input_size", [224, 224])),
        is_train=False,
    )
    val_set.samples = val_samples

    batch_size = train_cfg.get("batch_size", 16)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    logger.info(f"Train: {len(train_set)}, Val: {len(val_set)}")

    # 模型
    model = create_model(model_cfg, device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model params: {total_params:,}")

    # 损失函数 (Focal Loss)
    criterion = build_loss(train_cfg.get("loss", {"name": "focal"}))

    # 优化器
    opt_cfg = train_cfg.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 5e-5),
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
    )

    # 学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg.get("epochs", 30),
        eta_min=1e-6,
    )

    # 训练
    from src.training.trainer import Trainer

    trainer = Trainer(
        model=model,
        device=device,
        config=train_cfg,
        log_dir="./logs/unsupervised",
        checkpoint_dir="./checkpoints/unsupervised",
    )

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
    )

    logger.info("Unsupervised training complete")
    return {"status": "ok"}


def main():
    args = parse_args()
    config = load_config(args.config)

    logger = setup_logging(level="INFO")
    logger.info(f"Config: {args.config} | Stage: {args.stage}")

    set_seed(config.get("project", {}).get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    if args.stage in ("pseudo_label", "all"):
        result = stage_pseudo_label(args, config, logger, device)

    if args.stage in ("train", "all"):
        stage_train(args, config, logger, device)

    logger.info("Done")


if __name__ == "__main__":
    main()
