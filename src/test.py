import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
# Import modules from the project structure
from model import get_model
from utils import transform,save_prediction_collage

# Define device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def evaluate_model(model_path="../models/best_model.pth"):
    # Load model
    model = get_model(num_classes=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load test data
    test_dataset = datasets.ImageFolder("../data/test", transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    all_real = []
    all_pred = []

    print("Evaluating model...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_real.extend(labels.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())

    # Calculate metrics
    acc = accuracy_score(all_real, all_pred)
    prec = precision_score(all_real, all_pred, average='weighted')
    rec = recall_score(all_real, all_pred, average='weighted')
    f1 = f1_score(all_real, all_pred, average='weighted')

    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall: {rec*100:.2f}%")
    print(f"F1-Score: {f1*100:.2f}%")

    # Save confusion matrix
    cm = confusion_matrix(all_real, all_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    plt.savefig("../results/confusion_matrix.png")
    print("Confusion matrix saved in 'results/' directory.")

    class_names = test_dataset.classes  

    # Generate and save a prediction collage using sample test images
    save_prediction_collage(
    model=model,
    dataloader=test_loader,
    class_names=class_names,
    device=device,
    save_path="../results/sample_predictions.png",
    num_images=16
    )

if __name__ == "__main__":
    evaluate_model()
    