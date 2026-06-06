"""
评估指标模块。
"""
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """计算全套评估指标。

    Args:
        y_true: 真实标签 (0=real, 1=fake)
        y_prob: 预测概率 [0, 1]
        threshold: 分类阈值

    Returns:
        包含所有指标的字典
    """
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # EER 计算：寻找 FAR == FRR 的点
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0

    return {
        "auc": roc_auc_score(y_true, y_prob),
        "ap": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "far": far,
        "frr": frr,
        "eer_approx": (far + frr) / 2,  # 近似 EER
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def compute_eer(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    """精确计算 EER（等错误率）。

    Returns:
        (eer, threshold) — EER 值和对应阈值
    """
    from scipy.interpolate import interp1d
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    fnr = 1 - tpr

    # 寻找 FAR 和 FRR 交点
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    return float(eer), float(thresholds[eer_idx])
