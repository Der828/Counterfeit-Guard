'''
ONNX model quantization for Counterfeit Guard.

Applies INT8 dynamic quantization to exported ONNX models
using onnxruntime's built-in quantization tools.

Dynamic quantization: weights → INT8, activations → FP32
Result: ~4x model size reduction with minimal accuracy loss.

Usage:
    python deployment/quantization/quantize.py
'''
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType


def quantize_model(
    model_path: str,
    output_path: str,
    weight_type: QuantType = QuantType.QInt8,
) -> str:
    '''Quantize an ONNX model using dynamic INT8 quantization.

    Args:
        model_path: path to FP32 ONNX model
        output_path: path for quantized model
        weight_type: QuantType.QInt8 (signed) or QuantType.QUInt8 (unsigned)

    Returns:
        path to quantized model
    '''
    print('  Quantizing: %s' % Path(model_path).name)

    quantize_dynamic(
        model_input=model_path,
        model_output=output_path,
        weight_type=weight_type,
        # Optimize the model during quantization
        extra_options={
            'EnableCuda': '0',  # CPU-only quantization is more portable
        },
    )

    # Verify quantized model is valid
    onnx.checker.check_model(output_path)

    size_orig = Path(model_path).stat().st_size / 1e6
    size_quant = Path(output_path).stat().st_size / 1e6
    reduction = (1 - size_quant / size_orig) * 100

    print('    Size: %.1f MB → %.1f MB (%.0f%% reduction)' %
          (size_orig, size_quant, reduction))

    return output_path


def compare_models(
    fp32_path: str,
    int8_path: str,
    test_inputs: list,
    input_name: str,
    rtol: float = 0.01,
) -> dict:
    '''Compare FP32 vs INT8 model outputs.

    Args:
        fp32_path, int8_path: model paths
        test_inputs: list of numpy arrays as test inputs
        input_name: ONNX input node name
        rtol: relative tolerance for logit comparison

    Returns:
        dict with max_diff, mean_diff, pass/fail
    '''
    fp32_session = ort.InferenceSession(fp32_path, providers=['CPUExecutionProvider'])
    int8_session = ort.InferenceSession(int8_path, providers=['CPUExecutionProvider'])

    all_max_diff = []
    all_mean_diff = []

    for inp in test_inputs:
        fp32_out = fp32_session.run(None, {input_name: inp})[0]
        int8_out = int8_session.run(None, {input_name: inp})[0]
        diff = np.abs(fp32_out - int8_out)
        all_max_diff.append(diff.max())
        all_mean_diff.append(diff.mean())

    results = {
        'max_diff': float(np.max(all_max_diff)),
        'mean_diff': float(np.mean(all_mean_diff)),
        'passed': float(np.max(all_max_diff)) < rtol * 10,  # 10x margin for logits
    }
    return results


def main():
    export_dir = PROJECT_ROOT / 'deployment' / 'export'
    quant_dir = PROJECT_ROOT / 'deployment' / 'quantization'
    quant_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 55)
    print('ONNX Dynamic Quantization — INT8')
    print('=' * 55)

    # ── Frame model ─────────────────────────────────────────
    print()
    print('[1] Frame model quantization')
    fp32_frame = str(export_dir / 'deepfake_detector.onnx')
    int8_frame = str(quant_dir / 'deepfake_detector_int8.onnx')

    quantize_model(fp32_frame, int8_frame, QuantType.QInt8)

    # Quick accuracy test
    test_inputs = [np.random.randn(b, 3, 224, 224).astype(np.float32)
                   for b in [1, 4]]
    frame_result = compare_models(fp32_frame, int8_frame, test_inputs, 'input')
    print('    Max logit diff: %.4f' % frame_result['max_diff'])
    print('    Mean logit diff: %.4f' % frame_result['mean_diff'])
    print('    Quick test: %s' % ('PASSED' if frame_result['passed'] else 'MARGINAL'))

    # ── Temporal model ──────────────────────────────────────
    print()
    print('[2] Temporal model quantization')
    fp32_temp = str(export_dir / 'deepfake_temporal.onnx')
    int8_temp = str(quant_dir / 'deepfake_temporal_int8.onnx')

    quantize_model(fp32_temp, int8_temp, QuantType.QInt8)

    test_inputs_t = [np.random.randn(b, 8, 3, 224, 224).astype(np.float32)
                     for b in [1]]
    temp_result = compare_models(fp32_temp, int8_temp, test_inputs_t, 'clip')
    print('    Max logit diff: %.4f' % temp_result['max_diff'])
    print('    Mean logit diff: %.4f' % temp_result['mean_diff'])
    print('    Quick test: %s' % ('PASSED' if temp_result['passed'] else 'MARGINAL'))

    # ── Size summary ────────────────────────────────────────
    print()
    print('=' * 55)
    print('SIZE SUMMARY')
    print('=' * 55)

    total_fp32 = 0
    total_int8 = 0
    for name in ['deepfake_detector', 'deepfake_temporal']:
        fp32_sz = (export_dir / (name + '.onnx')).stat().st_size / 1e6
        int8_sz = (quant_dir / (name + '_int8.onnx')).stat().st_size / 1e6
        total_fp32 += fp32_sz
        total_int8 += int8_sz
        print('  %-25s FP32: %5.1f MB → INT8: %5.1f MB (%d%% reduction)' %
              (name, fp32_sz, int8_sz, int((1-int8_sz/fp32_sz)*100)))

    print('  %-25s FP32: %5.1f MB → INT8: %5.1f MB' %
          ('TOTAL', total_fp32, total_int8))
    print('  Target: < 10 MB — %s' %
          ('MET' if total_int8 < 10 else 'EXCEEDED'))

    print()
    print('Quantized models saved to: %s' % quant_dir)


if __name__ == '__main__':
    main()
