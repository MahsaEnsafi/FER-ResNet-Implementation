from torchvision.models import resnet18,ResNet18_Weights
import torch.nn as nn

def get_model(num_classes=7):
    # Load pretrained ResNet18 model
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    # Get number of input features of the original fully connected layer
    num_features = model.fc.in_features
    # Replace the final classifier with a custom fully connected network
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),  # helps reduce overfitting
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes)
    )
    return model

if __name__ == "__main__":
    # Simple test to verify the model architecture
    model = get_model(num_classes=7)
    print(model)
    print("Model loaded successfully.")