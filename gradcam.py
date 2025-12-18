import torch
import torch.nn.functional as F


class GradCAM:
    """
    Grad-CAM implementation for 3D CNN on EIT data.
    """

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):

        """
        Register forward and backward hooks on target layer.
        """

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap.
        Args:
            input_tensor: model input tensor
            class_idx: target class index (if None, use predicted class)
        Returns:
            numpy array: normalized 2D Grad-CAM heatmap
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
        loss = output[:, class_idx]
        loss.backward()
        weights = torch.mean(self.gradients, dim=(2, 3, 4))
        cam = torch.sum(weights[:, :, None, None, None] * self.activations, dim=1)

        cam = torch.relu(cam)
        cam = F.interpolate(cam, size=(32, 32), mode='bilinear', align_corners=False)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)  # Avoid division by zero
        return cam[0].cpu().numpy()
