import sys
sys.path.insert(0, '.')
from src.utils import setup_logging, set_seed
from src.models import DeepfakeDetector, create_model, FocalLoss, build_loss, LabelSmoothingCrossEntropy
from src.data.dataset import DeepfakeDataset
from src.data.augmentations import apply_train_augmentation, center_crop
from src.data.preprocessing import list_video_files, count_dataset
from src.evaluation import compute_metrics, compute_eer
import torch
import numpy as np

logger = setup_logging(level='INFO')
set_seed(42)
logger.info('Import test passed')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = create_model({'pretrained': False, 'num_classes': 2}, device)
logger.info(f'Model created: {sum(p.numel() for p in model.parameters()):,} params')

x = torch.randn(4, 3, 224, 224).to(device)
with torch.no_grad():
    out = model(x)
logger.info(f'Forward pass: input {list(x.shape)} -> output {list(out.shape)}')

focal = FocalLoss()
ce = build_loss({'name': 'cross_entropy', 'label_smoothing': 0.1})
labels = torch.randint(0, 2, (4,)).to(device)
logger.info(f'Focal loss: {focal(out, labels).item():.4f}')
logger.info(f'LabelSmoothing loss: {ce(out, labels).item():.4f}')

y_true = np.array([0, 1, 0, 1, 1, 0])
y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])
metrics = compute_metrics(y_true, y_prob)
logger.info(f"Metrics: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}")

logger.info('=== All imports and tests passed ===')
