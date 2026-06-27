import torch
import torch.nn as nn
from torchvision import models

class DRClassifier(nn.Module):
    """Simplified DR Classifier using ResNet"""
    
    def __init__(self, num_classes=5, pretrained=True):
        super(DRClassifier, self).__init__()
        
        # Use pretrained ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Replace final layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, num_classes)
        )
        
        self.dr_classes = ['No DR', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'Proliferative DR']
    
    def forward(self, x):
        return self.backbone(x)
    
    def predict(self, x):
        """Make prediction with confidence"""
        self.eval()
        with torch.no_grad():
            outputs = self(x)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            return predicted.item(), confidence.item(), probs.squeeze().cpu().numpy()