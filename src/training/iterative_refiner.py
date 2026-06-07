"""
迭代精炼引擎 —— "训练→筛选→重训练"动态样本迭代机制。

每轮流程:
  1. 用当前伪标签训练模型
  2. 用训练好的模型对所有样本打分
  3. 按置信度保留 top K% 样本
  4. 用筛选后的样本作为下一轮伪标签
  5. 重复 N 轮

配置 (来自 unsupervised.yaml iterative_refinement):
    num_iterations: 3
    retention_ratios: [0.6, 0.7, 0.8]
    confidence_thresholds: [0.7, 0.75, 0.8]
    teacher_momentum: 0.999
    reinit_optimizer: true
"""
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import DeepfakeDataset


class IterativeRefiner:
    """动态样本迭代精炼器。

    Args:
        model_factory: 创建新模型的工厂函数 (callable → nn.Module)
        config: 训练配置字典 (含 iterative_refinement 段)
        device: 计算设备
        log_dir: 日志输出目录
        checkpoint_dir: 模型保存目录
    """

    def __init__(
        self,
        model_factory,
        config: dict,
        device: torch.device,
        log_dir: str = "./logs/refinement",
        checkpoint_dir: str = "./checkpoints/refinement",
    ):
        self.model_factory = model_factory
        self.config = config
        self.device = device

        refine_cfg = config.get("iterative_refinement", {})
        self.num_iterations = refine_cfg.get("num_iterations", 3)
        self.retention_ratios = refine_cfg.get("retention_ratios", [0.6, 0.7, 0.8])
        self.confidence_thresholds = refine_cfg.get(
            "confidence_thresholds", [0.7, 0.75, 0.8]
        )
        self.teacher_momentum = refine_cfg.get("teacher_momentum", 0.999)
        self.reinit_optimizer = refine_cfg.get("reinit_optimizer", True)

        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # 记录每轮历史
        self.history: List[dict] = []

    def run(
        self,
        data_root: str,
        initial_pseudo_labels: Dict[str, list],
        train_cfg: dict,
        criterion: nn.Module,
        all_paths: Optional[List[str]] = None,
        all_true_labels: Optional[np.ndarray] = None,
    ) -> dict:
        """运行完整迭代精炼流程。

        Args:
            data_root: 预处理数据根目录
            initial_pseudo_labels: 初始伪标签 {"real": [...], "fake": [...]}
            train_cfg: 训练超参
            criterion: 损失函数
            all_paths: 全部样本路径 (用于筛选)
            all_true_labels: 全部样本真值 (仅用于指标记录)

        Returns:
            最终结果字典
        """
        # 从初始伪标签构建样本列表
        samples = self._build_samples(initial_pseudo_labels)
        print(f"\n{'='*55}")
        print(f"Iterative Refinement: {self.num_iterations} rounds")
        print(f"Initial samples: {len(samples)}")
        print(f"Schedule: {self.retention_ratios}")
        print(f"{'='*55}")

        for round_idx in range(self.num_iterations):
            print(f"\n--- Round {round_idx + 1}/{self.num_iterations} ---")

            retention = self.retention_ratios[round_idx]

            # 1. 训练
            model = self.model_factory()
            model = model.to(self.device)

            train_loader, val_loader, train_size, val_size = self._make_loaders(
                data_root, samples, train_cfg.get("batch_size", 16)
            )
            print(f"  Train: {train_size}, Val: {val_size}")

            optimizer = self._make_optimizer(model, train_cfg)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=train_cfg.get("epochs", 30), eta_min=1e-6
            )

            trainer = self._make_trainer(model, train_cfg, round_idx)
            train_start = time.time()

            result = trainer.train(
                train_loader, val_loader, optimizer, scheduler, criterion
            )
            train_time = time.time() - train_start

            # 2. 用模型对全部样本打分
            if all_paths and all_paths is not None:
                model.eval()
                scores = self._score_all_samples(model, data_root, all_paths)
                # 按置信度排序，保留 top retention%
                samples = self._filter_samples(
                    all_paths, scores, retention, round_idx,
                )

                # 记录与真值的对比
                if all_true_labels is not None:
                    retained_labels = []
                    for path, _ in samples:
                        idx = all_paths.index(path)
                        retained_labels.append(all_true_labels[idx])
                    retained_labels = np.array(retained_labels)
                    # 伪标签准确率 (用模型预测作为伪标签)
                    pseudo_acc = self._compute_pseudo_accuracy(samples, all_paths, all_true_labels)
                else:
                    pseudo_acc = None
            else:
                pseudo_acc = None

            # 记录
            round_log = {
                "round": round_idx + 1,
                "retention_ratio": retention,
                "train_size": train_size,
                "val_size": val_size,
                "filtered_size": len(samples),
                "train_time_s": round(train_time, 1),
                "val_auc": round(result.get("val_auc", 0), 4),
                "val_acc": round(result.get("val_acc", 0), 4),
                "pseudo_label_accuracy": (
                    round(pseudo_acc, 4) if pseudo_acc is not None else None
                ),
            }
            self.history.append(round_log)
            print(f"  Filtered: {len(samples)} samples -> retention {retention}")
            if pseudo_acc is not None:
                print(f"  Pseudo-label accuracy: {pseudo_acc*100:.1f}%")
            print(f"  Val AUC: {result.get('val_auc', 0):.4f}")

            # 保存本轮模型
            torch.save(
                {
                    "round": round_idx + 1,
                    "model_state_dict": model.state_dict(),
                    "retention_ratio": retention,
                    "val_auc": result.get("val_auc", 0),
                },
                self.checkpoint_dir / f"round_{round_idx + 1}.pt",
            )

        # 汇总
        print(f"\n{'='*55}")
        print("Refinement History:")
        for h in self.history:
            pa = f"{h['pseudo_label_accuracy']*100:.1f}%" if h['pseudo_label_accuracy'] is not None else "N/A"
            print(
                f"  R{h['round']}: {h['filtered_size']} samples, "
                f"AUC={h['val_auc']:.4f}, Acc={h['val_acc']:.4f}, "
                f"PseudoAcc={pa}"
            )

        # 保存历史
        with open(self.log_dir / "refinement_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return {"history": self.history, "final_samples": len(samples)}

    @torch.no_grad()
    def _score_all_samples(
        self, model: nn.Module, data_root: str, all_paths: List[str],
    ) -> np.ndarray:
        """用模型对所有样本打分，返回置信度数组。"""
        import cv2

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        all_scores = []
        batch_size = 64
        batch_imgs = []

        for path in all_paths:
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img = (img - mean) / std
            batch_imgs.append(img)

            if len(batch_imgs) >= batch_size:
                t = torch.from_numpy(np.stack(batch_imgs)).to(self.device)
                logits = model(t)
                probs = torch.softmax(logits, dim=1)
                # 置信度 = max(P(real), P(fake))
                scores = probs.max(dim=1).values.cpu().numpy()
                all_scores.append(scores)
                batch_imgs = []

        if batch_imgs:
            t = torch.from_numpy(np.stack(batch_imgs)).to(self.device)
            logits = model(t)
            probs = torch.softmax(logits, dim=1)
            scores = probs.max(dim=1).values.cpu().numpy()
            all_scores.append(scores)

        return np.concatenate(all_scores)

    def _filter_samples(
        self,
        all_paths: List[str],
        scores: np.ndarray,
        retention: float,
        round_idx: int,
    ) -> List[Tuple[str, int]]:
        """按置信度保留 top K% 样本并生成新的伪标签。

        分层采样: 在每个预测类别内部按比例保留。
        """
        import cv2

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        # 获取模型对所有样本的预测类别
        model = self.model_factory().to(self.device)
        ckpt_path = self.checkpoint_dir / f"round_{round_idx + 1}.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        batch_size = 64
        all_preds = []
        for i in range(0, len(all_paths), batch_size):
            batch_paths = all_paths[i:i + batch_size]
            batch_imgs = []
            for path in batch_paths:
                img = cv2.imread(path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                img = np.transpose(img, (2, 0, 1))
                img = (img - mean) / std
                batch_imgs.append(img)
            t = torch.from_numpy(np.stack(batch_imgs)).to(self.device)
            with torch.no_grad():
                preds = model(t).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
        all_preds = np.concatenate(all_preds)

        # 分层筛选: 每个预测类别分别保留 top K%
        kept_indices = []
        for label in [0, 1]:
            label_mask = all_preds == label
            label_indices = np.where(label_mask)[0]
            if len(label_indices) == 0:
                continue
            label_scores = scores[label_indices]
            n_keep = max(1, int(len(label_indices) * retention))
            top_k = np.argsort(label_scores)[-n_keep:]
            kept_indices.extend(label_indices[top_k].tolist())

        kept_indices = sorted(kept_indices)

        # 构建新样本列表
        samples = []
        for idx in kept_indices:
            path = all_paths[idx]
            label = int(all_preds[idx])
            samples.append((path, label))

        return samples

    def _make_loaders(self, data_root, samples, batch_size):
        """从样本列表创建 train/val DataLoader。"""
        np.random.RandomState(42).shuffle(samples)
        n_val = max(1, int(len(samples) * 0.15))
        val_samples = samples[:n_val]
        train_samples = samples[n_val:]

        train_set = DeepfakeDataset(
            root=data_root, mode="train",
            input_size=(224, 224), is_train=True,
        )
        train_set.samples = train_samples

        val_set = DeepfakeDataset(
            root=data_root, mode="val",
            input_size=(224, 224), is_train=False,
        )
        val_set.samples = val_samples

        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_set, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )

        return train_loader, val_loader, len(train_set), len(val_set)

    def _make_optimizer(self, model, train_cfg):
        opt_cfg = train_cfg.get("optimizer", {})
        return torch.optim.AdamW(
            model.parameters(),
            lr=opt_cfg.get("lr", 5e-5),
            weight_decay=opt_cfg.get("weight_decay", 1e-4),
        )

    def _make_trainer(self, model, train_cfg, round_idx):
        from src.training.trainer import Trainer

        return Trainer(
            model=model,
            device=self.device,
            config=train_cfg,
            log_dir=str(self.log_dir / f"round_{round_idx + 1}"),
            checkpoint_dir=str(self.checkpoint_dir),
        )

    def _build_samples(self, pseudo_labels: dict) -> List[Tuple[str, int]]:
        samples = []
        for entry in pseudo_labels.get("real", []):
            samples.append((entry["path"], 0))
        for entry in pseudo_labels.get("fake", []):
            samples.append((entry["path"], 1))
        return samples

    def _compute_pseudo_accuracy(
        self, samples, all_paths, all_true_labels,
    ) -> float:
        """计算筛选后伪标签 vs 真值的准确率。"""
        correct = 0
        for path, pseudo_label in samples:
            idx = all_paths.index(path)
            if pseudo_label == all_true_labels[idx]:
                correct += 1
        return correct / len(samples) if samples else 0.0
