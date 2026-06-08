'''
PyTorch → ONNX model export for Counterfeit Guard.

Exports both frame-level (DeepfakeDetector) and temporal
(TemporalDetector) models to ONNX format for deployment.

Usage:
    python deployment/export/to_onnx.py
'''
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from src.models.backbone import DeepfakeDetector
from src.models.temporal import TemporalDetector


def export_frame_model(output_dir: str = None):
    '''Export frame-level DeepfakeDetector to ONNX.

    Input:  (B, 3, 224, 224) float32, normalized
    Output: (B, 2) float32 logits
    '''
    if output_dir is None:
        output_dir = str(PROJECT_ROOT / 'deployment' / 'export')
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device('cpu')

    # Load trained model
    print('Loading frame-level model...')
    model = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load(
        str(PROJECT_ROOT / 'checkpoints' / 'best.pt'),
        map_location=device, weights_only=True
    )
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.to(device).eval()

    # Dummy input
    dummy = torch.randn(1, 3, 224, 224, device=device)

    # Verify PyTorch output
    with torch.no_grad():
        pt_out = model(dummy)
    print('  PyTorch output shape: %s' % list(pt_out.shape))
    print('  PyTorch logits: %s' % pt_out.numpy()[0])

    # Export
    onnx_path = str(Path(output_dir) / 'deepfake_detector.onnx')
    print('  Exporting to %s ...' % onnx_path)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={
            'input': {0: 'batch'},
            'logits': {0: 'batch'},
        },
    )

    # Verify exported model loads in onnxruntime
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_inputs = {'input': dummy.numpy()}
    ort_out = session.run(None, ort_inputs)[0]

    diff = np.abs(pt_out.numpy() - ort_out).max()
    print('  ONNX output shape: %s' % list(ort_out.shape))
    print('  Max PyTorch-ONNX diff: %.2e' % diff)

    # Check model size
    size_mb = Path(onnx_path).stat().st_size / 1e6
    print('  Model size: %.1f MB' % size_mb)

    success = diff < 1e-4
    print('  Export: %s' % ('SUCCESS' if success else 'FAILED — large discrepancy!'))
    return onnx_path, success


def export_temporal_model(output_dir: str = None):
    '''Export temporal TemporalDetector to ONNX.

    Input:  (B, T, C, H, W) float32 — T must be fixed for ONNX (default: 8)
    Output: (B, 2) float32 logits
    '''
    if output_dir is None:
        output_dir = str(PROJECT_ROOT / 'deployment' / 'export')
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device('cpu')

    # Load models
    print()
    print('Loading temporal model...')
    backbone = DeepfakeDetector(pretrained=False, num_classes=2)
    bb_ckpt = torch.load(
        str(PROJECT_ROOT / 'checkpoints' / 'best.pt'),
        map_location=device, weights_only=True
    )
    backbone.load_state_dict(bb_ckpt['model_state_dict'], strict=False)
    backbone.to(device).eval()

    model = TemporalDetector(
        backbone=backbone,
        feature_dim=576,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3,
        bidirectional=False,
        freeze_backbone=True,
    ).to(device)
    t_ckpt = torch.load(
        str(PROJECT_ROOT / 'checkpoints' / 'temporal' / 'best.pt'),
        map_location=device, weights_only=True
    )
    model.load_state_dict(t_ckpt['model_state_dict'])
    model.eval()

    # Dummy input: fixed T=8 clips
    dummy = torch.randn(1, 8, 3, 224, 224, device=device)

    # Verify PyTorch output
    with torch.no_grad():
        pt_out = model(dummy)
    print('  PyTorch output shape: %s' % list(pt_out.shape))
    print('  PyTorch logits: %s' % pt_out.numpy()[0])

    # Export with dynamic batch but fixed T
    onnx_path = str(Path(output_dir) / 'deepfake_temporal.onnx')
    print('  Exporting to %s ...' % onnx_path)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['clip'],
        output_names=['logits'],
        dynamic_axes={
            'clip': {0: 'batch'},
            'logits': {0: 'batch'},
        },
    )

    # Verify
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_inputs = {'clip': dummy.numpy()}
    ort_out = session.run(None, ort_inputs)[0]

    diff = np.abs(pt_out.numpy() - ort_out).max()
    print('  ONNX output shape: %s' % list(ort_out.shape))
    print('  Max PyTorch-ONNX diff: %.2e' % diff)

    size_mb = Path(onnx_path).stat().st_size / 1e6
    print('  Model size: %.1f MB' % size_mb)

    success = diff < 1e-4
    print('  Export: %s' % ('SUCCESS' if success else 'FAILED — large discrepancy!'))
    return onnx_path, success


def verify_onnx_structure():
    '''Print ONNX model structure summary.'''
    import onnx

    for name in ['deepfake_detector.onnx', 'deepfake_temporal.onnx']:
        path = str(PROJECT_ROOT / 'deployment' / 'export' / name)
        if not Path(path).exists():
            continue
        model = onnx.load(path)
        print()
        print('── %s ──' % name)
        print('  IR version: %d' % model.ir_version)
        print('  Opset: %s' % model.opset_import[0].version)
        print('  Producer: %s' % model.producer_name)
        print('  Inputs:')
        for inp in model.graph.input:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            print('    %s: %s' % (inp.name, shape))
        print('  Outputs:')
        for out in model.graph.output:
            shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print('    %s: %s' % (out.name, shape))
        node_types = set(n.op_type for n in model.graph.node)
        print('  Op types: %d unique' % len(node_types))
        print('  Total nodes: %d' % len(model.graph.node))


if __name__ == '__main__':
    print('=' * 55)
    print('Counterfeit Guard — ONNX Export')
    print('=' * 55)

    ok1 = export_frame_model()
    ok2 = export_temporal_model()

    print()
    print('Structure verification:')
    verify_onnx_structure()

    print()
    print('=' * 55)
    all_ok = ok1[1] and ok2[1]
    if all_ok:
        print('Both models exported successfully. Max diff < 1e-4.')
    else:
        print('WARNING: Some exports had large discrepancies.')
    print('=' * 55)
