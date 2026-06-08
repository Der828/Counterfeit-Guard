'''
Grad-CAM heatmap generation for deepfake detection explainability.

Generates activation heatmaps showing which facial regions
contribute most to the model's classification decision.

Target layer: MobileNetV3-Small features[12] (last conv, 576ch, 7x7)

Reference: Selvaraju et al., Grad-CAM, ICCV 2017
'''
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


class GradCAM:
    '''Grad-CAM for the backbone's last convolutional layer.

    Args:
        model: DeepfakeDetector (frame-level) or a model with a .backbone attr
        target_layer_name: attribute path to the target conv layer
            Default: 'features.12' (last Conv2dNormActivation in MobileNetV3)
    '''

    def __init__(self, model, target_layer_name: str = 'features.12'):
        self.model = model
        self.target_layer_name = target_layer_name

        # Resolve target layer
        self.backbone = getattr(model, 'backbone', model)
        self.target_layer = self._resolve_layer(self.backbone, target_layer_name)

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._register_hooks()

    def _resolve_layer(self, model, name: str):
        '''Resolve dotted path like 'features.12' to actual nn.Module.'''
        parts = name.split('.')
        obj = model
        for part in parts:
            if part.isdigit():
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)
        return obj

    def _register_hooks(self):
        '''Register forward and backward hooks on target layer.'''
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 1,
        interpolation: str = 'bilinear',
    ) -> np.ndarray:
        '''Generate Grad-CAM heatmap.

        Args:
            input_tensor: (1, C, H, W) normalized image tensor
            target_class: class index for gradient (1=fake, 0=real)
            interpolation: upsampling method

        Returns:
            (H, W) float32 heatmap in [0, 1]
        '''
        # Ensure backbone is in eval mode (affects BatchNorm)
        was_training = self.backbone.training
        self.backbone.eval()

        # Temporarily enable gradients on backbone params (needed for frozen backbones)
        grad_states = {}
        for name, param in self.backbone.named_parameters():
            grad_states[name] = param.requires_grad
            param.requires_grad = True

        # Forward pass through the backbone (not full model for temporal case)
        logits = self.backbone(input_tensor)

        # Backward pass on target class
        self.backbone.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot)

        # Safety check: ensure gradients were captured
        if self.gradients is None:
            raise RuntimeError(
                'Grad-CAM: gradients not captured. Ensure the target layer '
                '(%s) is part of the forward computation graph.' % self.target_layer_name
            )

        # Compute Grad-CAM weights: global average pool the gradients
        # gradients: (1, C, H', W')
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        # activations: (1, C, H', W')
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)  # only positive contributions

        # Normalize to [0, 1]
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # Upsample to input size
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(
            cam, size=(H, W), mode=interpolation, align_corners=False
        )

        # Restore original requires_grad states
        for name, param in self.backbone.named_parameters():
            param.requires_grad = grad_states.get(name, True)

        # Restore original training state
        if was_training:
            self.backbone.train()

        # Clean up gradients (Grad-CAM backward pollutes model params)
        self.backbone.zero_grad()

        return cam.squeeze().cpu().numpy()

    def overlay(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.4,
    ) -> np.ndarray:
        '''Overlay heatmap on original image.

        Args:
            image: (H, W, 3) uint8 BGR image
            heatmap: (H, W) float32 in [0, 1]
            colormap: OpenCV colormap constant
            alpha: blend weight for heatmap

        Returns:
            (H, W, 3) uint8 BGR overlay image
        '''
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
        return overlay

    def generate_overlay(
        self,
        image: np.ndarray,
        input_tensor: torch.Tensor,
        target_class: int = 1,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        '''Generate heatmap and overlay in one call.

        Args:
            image: (H, W, 3) uint8 BGR original image
            input_tensor: (1, C, H, W) normalized tensor
            target_class: class for Grad-CAM
            alpha: blend weight

        Returns:
            (H, W, 3) uint8 BGR overlay image
        '''
        heatmap = self.generate(input_tensor, target_class=target_class)
        return self.overlay(image, heatmap, colormap=colormap, alpha=alpha)


def prepare_input(image: np.ndarray) -> torch.Tensor:
    '''Prepare a BGR image for model input.

    Args:
        image: (H, W, 3) uint8 BGR image (any size)

    Returns:
        (1, 3, 224, 224) float32 normalized tensor
    '''
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0)


# Self-test
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

    from src.models.backbone import DeepfakeDetector

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # Load model
    model = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load('checkpoints/best.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.to(device).eval()

    # Create Grad-CAM
    gradcam = GradCAM(model, target_layer_name='features.12')

    # Test on a real frame
    real_dir = Path('data/processed/real')
    real_files = sorted(real_dir.glob('*.jpg'))
    img = cv2.imread(str(real_files[0]))
    img_resized = cv2.resize(img, (224, 224))
    tensor = prepare_input(img_resized).to(device)

    heatmap = gradcam.generate(tensor, target_class=1)
    overlay = gradcam.overlay(img_resized, heatmap)

    print('Input:', img_resized.shape, img_resized.dtype)
    print('Heatmap:', heatmap.shape, 'range [%.4f, %.4f]' % (heatmap.min(), heatmap.max()))
    print('Overlay:', overlay.shape, overlay.dtype)

    # Also test on temporal model's backbone
    from src.models.temporal import TemporalDetector
    tmodel = TemporalDetector(
        backbone=DeepfakeDetector(pretrained=False, num_classes=2),
        feature_dim=576, hidden_dim=128, freeze_backbone=True,
    ).to(device)
    t_ckpt = torch.load('checkpoints/temporal/best.pt', map_location=device, weights_only=True)
    tmodel.load_state_dict(t_ckpt['model_state_dict'])
    tmodel.eval()

    gradcam_t = GradCAM(tmodel, target_layer_name='features.12')
    heatmap_t = gradcam_t.generate(tensor, target_class=1)
    print()
    print('Temporal model backbone Grad-CAM: OK')
    print('Heatmap shape:', heatmap_t.shape, 'range [%.4f, %.4f]' % (heatmap_t.min(), heatmap_t.max()))

    print()
    print('Grad-CAM functional.')
