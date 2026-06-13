"""Project structure audit for Counterfeit Guard."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_core_imports():
    """Verify all core modules import cleanly."""
    from src.models import create_model, build_loss
    from src.data.dataset import create_dataloaders
    from src.training.trainer import Trainer
    from src.evaluation.metrics import compute_metrics
    from src.utils import setup_logging, set_seed
    assert True

def test_serving_imports():
    """Verify serving layer imports."""
    from serving.app import app
    from serving.inference import InferenceService
    assert True

def test_model_creation():
    """Verify model can be created with correct backbone."""
    from src.models import create_model
    import torch
    cfg = {'backbone': 'mobilenet_v2', 'pretrained': False, 'num_classes': 2}
    device = torch.device('cpu')
    model = create_model(cfg, device)
    total = sum(p.numel() for p in model.parameters())
    assert total == 2387968, f'Expected 2,387,968 params, got {total}'
