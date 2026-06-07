#!/usr/bin/env python
"""
无监督训练入口 —— 方案 A: 监督模型特征 + K-Means 伪标签 + 迭代精炼。

两阶段流程:
  Stage 1 (pseudo_label): 用 Week 1 训练的监督模型提取深度特征
                          + K-Means 聚类生成伪标签
  Stage 2 (train):        用伪标签训练 MobileNetV3 + Focal Loss

用法:
    # 阶段 1: 生成伪标签
    python scripts/train_unsupervised.py --stage pseudo_label

    # 阶段 2: 训练
    python scripts/train_unsupervised.py --stage train

    # 完整流程
    python scripts/train_unsupervised.py --stage all

特性:
    - 可选特征类型: --feature_type model (方案A) 或 dct (纯无监督备份)
    - 真值标签仅用于诊断，不参与伪标签生成
    - 低置信度样本自动过滤 (默认阈值 0.7)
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
from src.features import ModelFeatureExtractor
from src.training import PseudoLabeler, create_pseudo_labeler, IterativeRefiner
from src.data.dataset import DeepfakeDataset
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="无监督训练 (方案A: 模型特征 + 伪标签)")
    parser.add_argument(
        "--config", type=str, default="configs/training/unsupervised.yaml"
    )
    parser.add_argument(
        "--stage", type=str, default="all",
        choices=["pseudo_label", "train", "refine", "all"]
    )
    parser.add_argument("--data_root", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--feature_type", type=str, default="model",
                        choices=["model", "dct"])
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    config_path = Path(config_path)
    if not config_path.exists():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stage_pseudo_label(args, config, logger, device) -> dict:
    """阶段 1: 模型特征提取 + K-Means 伪标签生成。"""
    data_root = args.data_root
    pl_cfg = config.get("pseudo_label", {})

    # --- 特征提取 ---
    logger.info(f"Feature type: {args.feature_type}")

    if args.feature_type == "model":
        extractor = ModelFeatureExtractor(
            checkpoint_path=args.checkpoint, device=str(device)
        )
        logger.info(f"Model checkpoint: {args.checkpoint}")
        features, true_labels, paths = extractor.extract_from_directory(
            data_root, max_per_class=None, batch_size=64,
        )
    else:
        from src.features import create_dct_extractor
        dct = create_dct_extractor(config).to(device)
        dct.eval()
        # DCT path: read images and extract
        import cv2
        real_dir = Path(data_root) / "real"
        fake_dir = Path(data_root) / "fake"
        paths = []; true_labels_list = []; batch_imgs = []
        for label, d in [(0, real_dir), (1, fake_dir)]:
            for f in sorted(d.glob("*.jpg")):
                img = cv2.imread(str(f))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                batch_imgs.append(img)
                paths.append(str(f))
                true_labels_list.append(label)
                if len(batch_imgs) >= 64:
                    features_batch = dct.extract_numpy(np.stack(batch_imgs))
                    if 'all_features' not in dir():
                        all_features = [features_batch]
                    else:
                        all_features.append(features_batch)
                    batch_imgs = []
        if batch_imgs:
            features_batch = dct.extract_numpy(np.stack(batch_imgs))
            if 'all_features' in dir():
                all_features.append(features_batch)
            else:
                all_features = [features_batch]
        features = np.concatenate(all_features, axis=0)
        true_labels = np.array(true_labels_list)

    logger.info(f"Features: {features.shape}, range=[{features.min():.3f}, {features.max():.3f}]")

    # --- K-Means 伪标签 ---
    labeler = create_pseudo_labeler(config)
    logger.info(
        f"PseudoLabeler: n_clusters={labeler.n_clusters}, "
        f"threshold={labeler.confidence_threshold}, "
        f"strategy={labeler.strategy}"
    )
    labeler.fit(features)
    pseudo_labels, confidences = labeler.predict(features)
    stats = labeler.get_statistics()

    # --- 统计 ---
    n_total = len(pseudo_labels)
    n_real = int((pseudo_labels == 0).sum())
    n_fake = int((pseudo_labels == 1).sum())
    n_low = int((pseudo_labels == -1).sum())

    logger.info("Pseudo-label results:")
    logger.info(f"  Total samples:    {n_total}")
    logger.info(f"  Pseudo-real:      {n_real} ({100*n_real/n_total:.1f}%)")
    logger.info(f"  Pseudo-fake:      {n_fake} ({100*n_fake/n_total:.1f}%)")
    logger.info(f"  Low-confidence:   {n_low} ({100*n_low/n_total:.1f}%)")
    logger.info(f"  Mean confidence:  {confidences.mean():.4f}")
    logger.info(f"  Cluster inertia:  {stats['inertia']:.2f}")

    # 与真值对比 (仅诊断)
    mask = pseudo_labels >= 0
    if mask.sum() > 0:
        gt_acc = (pseudo_labels[mask] == true_labels[mask]).mean()
        logger.info(f"  Accuracy (vs GT): {gt_acc*100:.1f}%")
    else:
        gt_acc = float("nan")
        logger.warning("  All samples filtered as low-confidence!")

    # --- 保存伪标签 ---
    output_dir = Path(args.output_dir) / "pseudo_labels"
    output_dir.mkdir(parents=True, exist_ok=True)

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

    # 保存统计
    summary = {
        "feature_type": args.feature_type,
        "n_total": n_total, "n_real": n_real, "n_fake": n_fake,
        "n_low_confidence": n_low,
        "mean_confidence": float(confidences.mean()),
        "accuracy_vs_gt": float(gt_acc) if not np.isnan(gt_acc) else None,
        "cluster_inertia": stats["inertia"],
        "cluster_assignments": stats["cluster_assignments"],
    }
    with open(output_dir / "pseudo_label_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Pseudo labels saved to {output_dir}")
    return data


def stage_train(args, config, logger, device):
    """阶段 2: 使用伪标签训练。"""
    data_root = args.data_root
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})

    # 加载伪标签
    pl_file = Path(args.output_dir) / "pseudo_labels" / "pseudo_labels.json"
    if not pl_file.exists():
        logger.error(f"Pseudo-label file not found: {pl_file}")
        logger.error("Run --stage pseudo_label first.")
        sys.exit(1)

    with open(pl_file, "r") as f:
        pl_data = json.load(f)

    samples = []
    for entry in pl_data.get("real", []):
        samples.append((entry["path"], 0))
    for entry in pl_data.get("fake", []):
        samples.append((entry["path"], 1))

    n_low = len(pl_data.get("low_confidence", []))
    logger.info(
        f"Training samples: {len(samples)} "
        f"({len(pl_data.get('real',[]))} real + {len(pl_data.get('fake',[]))} fake), "
        f"{n_low} low-confidence skipped"
    )

    # 划分 train/val (分层采样)
    np.random.RandomState(42).shuffle(samples)
    n_val = int(len(samples) * 0.15)
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    input_size = tuple(model_cfg.get("input_size", [224, 224]))
    batch_size = train_cfg.get("batch_size", 16)

    train_set = DeepfakeDataset(
        root=data_root, mode="train", input_size=input_size, is_train=True,
    )
    train_set.samples = train_samples

    val_set = DeepfakeDataset(
        root=data_root, mode="val", input_size=input_size, is_train=False,
    )
    val_set.samples = val_samples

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

    # Focal Loss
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
        optimizer, T_max=train_cfg.get("epochs", 30), eta_min=1e-6,
    )

    # 训练
    from src.training.trainer import Trainer

    trainer = Trainer(
        model=model, device=device, config=train_cfg,
        log_dir="./logs/unsupervised",
        checkpoint_dir="./checkpoints/unsupervised",
    )

    trainer.train(
        train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, scheduler=scheduler, criterion=criterion,
    )

    logger.info("Unsupervised training complete")



def stage_refine(args, config, logger, device):
    data_root = args.data_root
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})

    pl_file = Path(args.output_dir) / "pseudo_labels" / "pseudo_labels.json"
    if not pl_file.exists():
        logger.error(f"Pseudo-label file not found: {pl_file}")
        logger.error("Run --stage pseudo_label first.")
        sys.exit(1)

    with open(pl_file, "r") as f:
        pl_data = json.load(f)

    real_dir = Path(data_root) / "real"
    fake_dir = Path(data_root) / "fake"
    all_paths = sorted([str(p) for p in real_dir.glob("*.jpg")]) + sorted([str(p) for p in fake_dir.glob("*.jpg")])
    all_true_labels = np.array([0]*len(sorted(real_dir.glob("*.jpg"))) + [1]*len(sorted(fake_dir.glob("*.jpg"))))
    logger.info(f"All samples: {len(all_paths)} (for scoring/filtering)")

    def model_factory():
        return create_model(model_cfg, device)

    criterion = build_loss(train_cfg.get("loss", {"name": "focal"}))

    refiner = IterativeRefiner(
        model_factory=model_factory,
        config=config,
        device=device,
        log_dir="./logs/refinement",
        checkpoint_dir="./checkpoints/refinement",
    )

    result = refiner.run(
        data_root=data_root,
        initial_pseudo_labels=pl_data,
        train_cfg=train_cfg,
        criterion=criterion,
        all_paths=all_paths,
        all_true_labels=all_true_labels,
    )

    logger.info("Refinement complete.")
    return result


def main():
    args = parse_args()
    config = load_config(args.config)

    logger = setup_logging(level="INFO")
    logger.info(f"Config: {args.config} | Stage: {args.stage} | Feature: {args.feature_type}")

    set_seed(config.get("project", {}).get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    if args.stage in ("pseudo_label", "all"):
        stage_pseudo_label(args, config, logger, device)

    if args.stage in ("train", "all"):
        stage_train(args, config, logger, device)

    if args.stage in ("refine", "all"):
        stage_refine(args, config, logger, device)

    logger.info("Done.")


if __name__ == "__main__":
    main()
