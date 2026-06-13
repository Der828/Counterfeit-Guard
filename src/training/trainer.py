"""
训练引擎 — 纯 PyTorch 训练循环（不依赖 Lightning）。

适配 RTX 4060 Laptop 8GB VRAM:
- FP16 混合精度 (torch.amp)
- 梯度累积
- 梯度裁剪
- ArcFace 双模式: 训练用 ArcFaceLoss(cosine), 验证用 CE(scaled logits)
"""
import os
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class Trainer:
    """轻量级训练器。

    支持 ArcFace 双模式:
      - 训练: model 返回 cosine → criterion (ArcFaceLoss) 内部处理 scale+m
      - 验证: model 返回 s*cosine → val_criterion (CE) 直接计算, softmax 可用

    Args:
        model: PyTorch 模型
        device: 计算设备
        config: 训练配置字典
        log_dir: TensorBoard 日志目录
        checkpoint_dir: 模型保存目录
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: Dict[str, Any],
        log_dir: str = "./logs",
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model
        self.device = device
        self.config = config

        self.epochs = config.get("epochs", 30)
        self.batch_size = config.get("batch_size", 16)
        self.accumulate_steps = config.get("accumulate_grad_batches", 2)
        self.gradient_clip_val = config.get("gradient_clip_val", 1.0)
        self.use_amp = config.get("precision", "16-mixed") == "16-mixed"

        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        self.best_metric = 0.0
        self.patience_counter = 0
        self.current_epoch = 0

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        criterion: Optional[nn.Module] = None,
        val_criterion: Optional[nn.Module] = None,
    ) -> Dict[str, float]:
        """运行完整训练流程。

        Args:
            criterion: 训练损失 (ArcFaceLoss 需接收 cosine logits)
            val_criterion: 验证损失 (默认 CE, 接收模型推理输出的 scaled logits)

        Returns:
            最佳验证指标字典
        """
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        if val_criterion is None:
            # ArcFace 模式下验证用 CE: 模型 eval 时已输出 s*cosine
            val_criterion = nn.CrossEntropyLoss()

        patience = self.config.get("early_stopping", {}).get("patience", 8)

        for epoch in range(self.epochs):
            self.current_epoch = epoch
            epoch_start = time.time()

            train_loss, train_acc = self._train_epoch(
                train_loader, optimizer, criterion
            )
            val_loss, val_acc, val_auc = self._validate(
                val_loader, val_criterion
            )

            if scheduler:
                scheduler.step()

            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - epoch_start

            # 日志输出
            print(
                f"Epoch {epoch+1:3d}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%} AUC: {val_auc:.4f} | "
                f"LR: {lr:.2e} | {elapsed:.1f}s"
            )

            # TensorBoard
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("Acc/train", train_acc, epoch)
            self.writer.add_scalar("Acc/val", val_acc, epoch)
            self.writer.add_scalar("AUC/val", val_auc, epoch)
            self.writer.add_scalar("LR", lr, epoch)

            # 早停
            if val_auc > self.best_metric:
                self.best_metric = val_auc
                self.patience_counter = 0
                self._save_checkpoint("best.pt", val_auc)
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    print(f"早停触发于 epoch {epoch+1}")
                    break

        self._save_checkpoint("last.pt", self.best_metric)
        self.writer.close()

        return {"val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc}

    def _train_epoch(self, loader, optimizer, criterion):
        """训练一个 epoch。

        ArcFace 兼容: model.train() → forward 返回 cosine → ArcFaceLoss 处理。
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        optimizer.zero_grad()

        for step, (images, labels) in enumerate(loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss = loss / self.accumulate_steps

            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % self.accumulate_steps == 0:
                if self.scaler:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                    optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * self.accumulate_steps * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / total, correct / total

    @torch.no_grad()
    def _validate(self, loader, criterion):
        """验证。

        ArcFace 兼容: model.eval() → forward 返回 s*cosine → CE loss + softmax 正确。
        使用独立 val_criterion (默认 CE) 避免 ArcFaceLoss 双重 scale。
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_probs = []
        all_labels = []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

        # 计算 AUC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(
                torch.cat(all_labels).numpy(),
                torch.cat(all_probs).numpy(),
            )
        except Exception:
            auc = 0.5

        return total_loss / total, correct / total, auc

    def _save_checkpoint(self, filename: str, metric: float):
        path = self.checkpoint_dir / filename
        torch.save({
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "best_metric": metric,
        }, path)
