#!/usr/bin/env python
"""
有监督基线训练入口。

用法:
    python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

# 将项目根目录加入 Python 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import setup_logging, set_seed
from src.models import create_model, build_loss
from src.data.dataset import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="有监督基线训练")
    parser.add_argument(
        "--config", type=str, default="configs/training/supervised_baseline.yaml",
        help="训练配置文件路径"
    )
    parser.add_argument(
        "--data_root", type=str, default=None,
        help="预处理后数据根目录（覆盖配置文件）"
    )
    parser.add_argument(
        "--split_file", type=str, default=None,
        help="数据集划分 JSON 文件"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="训练轮数（覆盖配置文件）"
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="批次大小（覆盖配置文件）"
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件。"""
    config_path = Path(config_path)
    if not config_path.exists():
        # 尝试相对于项目根目录
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main():
    args = parse_args()
    config = load_config(args.config)

    logger = setup_logging(level="INFO")
    logger.info(f"配置文件: {args.config}")

    # 随机种子
    seed = config.get("seed", 42)
    set_seed(seed)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"计算设备: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # 超参覆盖
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    if args.epochs:
        train_cfg["epochs"] = args.epochs
    if args.batch_size:
        train_cfg["batch_size"] = args.batch_size

    # 数据
    data_root = args.data_root or config.get("paths", {}).get("processed_dir", "data/processed")
    train_split = args.split_file or "data/splits/train.json"
    val_split = "data/splits/val.json"
    train_loader, val_loader = create_dataloaders(
        root=data_root,
        split_file=train_split,
        val_split_file=val_split,
        batch_size=train_cfg.get("batch_size", 16),
        num_workers=config.get("device", {}).get("num_workers", 4),
    )
    logger.info(f"训练样本数: {len(train_loader.dataset)}")
    logger.info(f"验证样本数: {len(val_loader.dataset)}")

    # 模型
    model = create_model(model_cfg, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # 损失函数
    criterion = build_loss(train_cfg.get("loss", {"name": "cross_entropy"}))

    # 优化器
    opt_cfg = train_cfg.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 1e-4),
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
        betas=opt_cfg.get("betas", [0.9, 0.999]),
    )

    # 学习率调度
    sched_cfg = train_cfg.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=sched_cfg.get("T_max", train_cfg.get("epochs", 30)),
        eta_min=sched_cfg.get("eta_min", 1e-6),
    )

    # 训练
    from src.training.trainer import Trainer

    trainer = Trainer(
        model=model,
        device=device,
        config=train_cfg,
        log_dir=config.get("paths", {}).get("log_dir", "./logs"),
        checkpoint_dir=config.get("paths", {}).get("checkpoint_dir", "./checkpoints"),
    )

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
    )

    logger.info("训练完成")


if __name__ == "__main__":
    main()
