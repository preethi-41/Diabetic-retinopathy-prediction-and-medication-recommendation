import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class DiabeticRetinopathyCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(DiabeticRetinopathyCNN, self).__init__()
        
        # Use pretrained ResNet50 as backbone
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Modify the final fully connected layer for our 5 classes
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

class SeverityClassifier:
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = DiabeticRetinopathyCNN()
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.severity_labels = {
            0: "No DR",
            1: "Mild", 
            2: "Moderate",
            3: "Severe",
            4: "Proliferative DR"
        }
    
    def predict(self, image_tensor):
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.unsqueeze(0)
            
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
            
            return predicted_class, confidence, probabilities[0].cpu().numpy()
