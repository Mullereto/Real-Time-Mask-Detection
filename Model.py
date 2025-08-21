import torch
import torch.nn as nn
import torchvision.models as models


class FaceMaskModel(nn.Module):
    def __init__(self, num_classes=3, freeze_backbone=False):
        super(FaceMaskModel, self).__init__()
        self.backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        
        self.features = nn.Sequential(*list(self.backbone.children())[:-1])  
        
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
        
        self.in_features = self.backbone.fc.in_features # 512
        
        self.fc = nn.Sequential(
            nn.Linear(self.in_features, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        
        x = self.features(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)
        return x
