'''
Temporal detector training script.

Trains TemporalDetector (MobileNetV3-Small + LSTM) on video clips
for video-level deepfake detection.

Usage:
    python scripts/train_temporal.py

VRAM budget (batch=8, clip=8, FP16): ~5 GB
'''
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import DeepfakeDetector
from src.models.temporal import TemporalDetector
from src.data.clip_dataset import create_temporal_dataloaders


def parse_args():
    p = argparse.ArgumentParser(description='Train TemporalDetector')
    p.add_argument('--data_root', default='data/processed')
    p.add_argument('--mapping_path', default='data/processed/video_frames.json')
    p.add_argument('--backbone_ckpt', default='checkpoints/best.pt')
    p.add_argument('--output_dir', default='checkpoints/temporal')
    p.add_argument('--log_dir', default='logs/temporal')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--frames_per_clip', type=int, default=8)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--freeze_backbone', action='store_true', default=True)
    p.add_argument('--accumulate_steps', type=int, default=2)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device: %s' % device)

    # Output dirs
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    # Load pre-trained backbone
    print('Loading backbone from %s ...' % args.backbone_ckpt)
    backbone = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load(args.backbone_ckpt, map_location=device, weights_only=True)
    backbone.load_state_dict(ckpt['model_state_dict'], strict=False)
    print('  Backbone AUC at checkpoint: %.4f' % ckpt.get('best_metric', 0.0))

    # Create TemporalDetector
    model = TemporalDetector(
        backbone=backbone,
        feature_dim=576,
        hidden_dim=args.hidden_dim,
        num_layers=1,
        dropout=args.dropout,
        bidirectional=False,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Model: %d params (%d trainable)' % (n_total, n_trainable))

    # Data
    train_loader, val_loader = create_temporal_dataloaders(
        data_root=args.data_root,
        mapping_path=args.mapping_path,
        batch_size=args.batch_size,
        frames_per_clip=args.frames_per_clip,
        num_workers=args.num_workers,
    )
    print('Train: %d batched clips, Val: %d batched clips' %
          (len(train_loader), len(val_loader)))

    # Optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')

    best_auc = 0.0
    patience_counter = 0

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        optimizer.zero_grad()

        for step, (clips, labels) in enumerate(train_loader):
            clips = clips.to(device, non_blocking=True)    # (B, T, C, H, W)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                logits = model(clips)
                loss = criterion(logits, labels) / args.accumulate_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.accumulate_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * args.accumulate_steps * clips.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for clips, labels in val_loader:
                clips = clips.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast('cuda'):
                    logits = model(clips)
                    loss = criterion(logits, labels)

                val_loss += loss.item() * clips.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                probs = torch.softmax(logits, dim=1)[:, 1]
                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        val_loss /= val_total
        val_acc = val_correct / val_total
        val_auc = roc_auc_score(
            np.concatenate(all_labels), np.concatenate(all_probs)
        )

        scheduler.step()
        elapsed = time.time() - epoch_start

        print('Epoch %3d/%d | Train Loss %.4f Acc %.2f%% | '
              'Val Loss %.4f Acc %.2f%% AUC %.4f | LR %.2e | %.1fs' % (
            epoch + 1, args.epochs, train_loss, train_acc * 100,
            val_loss, val_acc * 100, val_auc,
            optimizer.param_groups[0]['lr'], elapsed,
        ))

        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('AUC/val', val_auc, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_auc': best_auc,
                'config': vars(args),
            }, str(Path(args.output_dir) / 'best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print('Early stopping at epoch %d' % (epoch + 1))
                break

    writer.close()
    print('\nBest AUC: %.4f' % best_auc)
    print('Checkpoint: %s' % (Path(args.output_dir) / 'best.pt'))
    return best_auc


if __name__ == '__main__':
    args = parse_args()
    train(args)
