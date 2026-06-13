#!/usr/bin/env python
"""
有监督训练入口 (v2 — SBI/FSBI/ArcFace/MixStyle/压缩增强支持)。

用法:
    # CE 基线
    python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml

    # SBI + FSBI + ArcFace + MixStyle + 压缩增强 (全开)
    python scripts/train_supervised.py --config configs/training/sbi_fsbi_v2.yaml

    # 覆盖 CLI 开关 (任何 YAML 均可叠加)
    python scripts/train_supervised.py --config ... --use_arcface --use_mixstyle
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
    parser = argparse.ArgumentParser(description="有监督训练 (v2)")

    # ── 配置文件 ──
    parser.add_argument(
        "--config", type=str, default="configs/training/supervised_baseline.yaml",
        help="训练配置文件路径"
    )

    # ── 数据 ──
    parser.add_argument(
        "--data_root", type=str, default=None,
        help="预处理后数据根目录（覆盖配置文件）"
    )
    parser.add_argument(
        "--split_file", type=str, default=None,
        help="训练集划分 JSON 文件"
    )
    parser.add_argument(
        "--val_split_file", type=str, default=None,
        help="验证集划分 JSON 文件（覆盖默认 data/splits/val.json）"
    )

    # ── 模型 ──
    parser.add_argument(
        "--backbone", type=str, default=None,
        choices=["mobilenet_v2", "mobilenet_v3_small", "efficientnet_b2"],
        help="骨干网络（覆盖配置文件）"
    )

    # ── 方法开关 (None=跟随YAML, store_true=覆盖开启) ──
    parser.add_argument("--use_sbi", action="store_true", default=None,
                        help="启用 SBI 伪造样本")
    parser.add_argument("--use_fsbi", action="store_true", default=None,
                        help="启用 FSBI/DWT 频域增强伪造样本")
    parser.add_argument("--use_arcface", action="store_true", default=None,
                        help="启用 ArcFace 损失")
    parser.add_argument("--use_mixstyle", action="store_true", default=None,
                        help="启用 MixStyle 域泛化")
    parser.add_argument("--use_compression", action="store_true", default=None,
                        help="启用压缩退化增强（仅对 fake 样本）")

    # ── 训练超参覆盖 ──
    parser.add_argument("--epochs", type=int, default=None,
                        help="训练轮数（覆盖配置文件）")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="批次大小（覆盖配置文件）")
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率（覆盖配置文件）")

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件。"""
    config_path = Path(config_path)
    if not config_path.exists():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def _override_if_set(cfg: dict, key: str, value):
    """仅当 value 不为 None 时覆盖配置项。"""
    if value is not None:
        cfg[key] = value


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

    # ── 配置提取 + CLI 覆盖 ──
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    aug_cfg = train_cfg.get("augmentation", {})

    # 模型覆盖
    _override_if_set(model_cfg, "backbone", args.backbone)
    _override_if_set(model_cfg, "use_mixstyle", args.use_mixstyle)
    _override_if_set(model_cfg, "use_arcface", args.use_arcface)

    # 训练覆盖
    _override_if_set(train_cfg, "epochs", args.epochs)
    _override_if_set(train_cfg, "batch_size", args.batch_size)
    if args.lr is not None:
        train_cfg.setdefault("optimizer", {})["lr"] = args.lr

    # 数据增强覆盖
    _override_if_set(aug_cfg, "compression", args.use_compression)
    _override_if_set(aug_cfg, "use_sbi", args.use_sbi)
    _override_if_set(aug_cfg, "use_fsbi", args.use_fsbi)
    train_cfg["augmentation"] = aug_cfg

    # 方法开关汇总
    use_arcface = model_cfg.get("use_arcface", False)
    use_mixstyle = model_cfg.get("use_mixstyle", False)
    use_compression = aug_cfg.get("compression", False)
    use_sbi = aug_cfg.get("use_sbi", False)
    use_fsbi = aug_cfg.get("use_fsbi", False)

    logger.info(
        f"方法开关: ArcFace={use_arcface} MixStyle={use_mixstyle} "
        f"压缩={use_compression} SBI={use_sbi} FSBI={use_fsbi}"
    )

    # ── 数据 ──
    data_root = args.data_root or config.get("paths", {}).get("processed_dir", "data/processed")
    train_split = args.split_file or "data/splits/train.json"
    val_split = args.val_split_file or "data/splits/val.json"

    train_loader, val_loader = create_dataloaders(
        root=data_root,
        split_file=train_split,
        val_split_file=val_split,
        batch_size=train_cfg.get("batch_size", 16),
        num_workers=config.get("device", {}).get("num_workers", 4),
        use_compression=use_compression,
    )
    logger.info(f"训练样本数: {len(train_loader.dataset)}")
    logger.info(f"验证样本数: {len(val_loader.dataset)}")

    # ── 模型 ──
    # 如果 use_arcface 为 True 但 model_cfg 未配置, 自动补充 ArcFace 参数
    if use_arcface:
        model_cfg.setdefault("arcface_s", 30.0)
        model_cfg.setdefault("use_mixstyle", use_mixstyle)
        if use_mixstyle:
            model_cfg.setdefault("mixstyle_p", 0.5)
            model_cfg.setdefault("mixstyle_alpha", 0.3)

    model = create_model(model_cfg, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # ── 损失函数 ──
    criterion = build_loss(train_cfg.get("loss", {"name": "cross_entropy"}))
    val_criterion = None
    if use_arcface:
        # ArcFace 模式下验证用 CE (模型 eval 时已输出 s*cosine → CE 直接可用)
        import torch.nn as nn
        val_criterion = nn.CrossEntropyLoss()
        logger.info("验证损失: CrossEntropyLoss (ArcFace 双模式)")
    logger.info(f"训练损失: {type(criterion).__name__}")

    # ── 优化器 ──
    opt_cfg = train_cfg.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg.get("lr", 1e-4),
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
        betas=opt_cfg.get("betas", [0.9, 0.999]),
    )

    # ── 学习率调度 (支持 warmup) ──
    sched_cfg = train_cfg.get("scheduler", {})
    warmup_epochs = sched_cfg.get("warmup_epochs", 0)
    total_epochs = train_cfg.get("epochs", 30)

    if warmup_epochs > 0:
        # Warmup → Cosine: SequentialLR(LinearLR, CosineAnnealingLR)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
        logger.info(
            f"学习率调度: Warmup({warmup_epochs}ep, start=0.1) → "
            f"Cosine(T_max={total_epochs - warmup_epochs})"
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.get("T_max", total_epochs),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
        logger.info(f"学习率调度: CosineAnnealingLR(T_max={total_epochs})")

    # ── 训练 ──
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
        val_criterion=val_criterion,
    )

    logger.info("训练完成")


if __name__ == "__main__":
    main()
