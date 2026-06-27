import numpy as np
import cv2
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

class XAIGenerator:
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.target_layers = [model.backbone.layer4[-1]]
        # FIXED: Removed 'use_cuda' parameter
        self.cam = GradCAM(model=model, target_layers=self.target_layers)
        self.dr_classes = ['No DR', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'Proliferative DR']
    
    def generate_heatmap(self, input_tensor, target_class=None):
        if target_class is None:
            self.model.eval()
            with torch.no_grad():
                output = self.model(input_tensor)
                target_class = torch.argmax(output, dim=1).item()
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0], target_class
    
    def create_visualization(self, image, heatmap, alpha=0.5):
        if image.shape[0] != 512 or image.shape[1] != 512:
            image = cv2.resize(image, (512, 512))
        
        # Normalize image to 0-1 range
        img_normalized = image.astype(float) / 255.0
        
        # FIXED: Removed alpha parameter - show_cam_on_image doesn't accept it
        # Instead, we'll manually blend the heatmap with the image
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        heatmap_color = heatmap_color.astype(float) / 255.0
        
        # Manual blending with alpha
        blended = cv2.addWeighted(img_normalized, 1-alpha, heatmap_color, alpha, 0)
        blended = np.uint8(255 * blended)
        
        return blended
    
    def generate_explanation(self, image, input_tensor):
        heatmap, predicted_class = self.generate_heatmap(input_tensor)
        vis_image = self.create_visualization(image, heatmap)
        return {
            'heatmap': heatmap,
            'visualization': vis_image,
            'predicted_class': predicted_class,
            'class_name': self.dr_classes[predicted_class]
        }
    
    def __del__(self):
        if hasattr(self, 'cam'):
            try:
                self.cam.release()
            except:
                pass
