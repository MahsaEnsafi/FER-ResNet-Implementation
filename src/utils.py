import torch
import os
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torchvision.utils import make_grid
import numpy as np

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),  # Convert 1 channel to 3
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def plot_loss_curves(train_losses, val_losses, save_path="../results/loss_curve.png"):
    plt.figure(figsize=(8,5))

    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

    print(f"Loss curve saved to {save_path}")

#-----------------------------------------------------------------

def save_prediction_collage(model, dataloader, class_names, device,
                            save_path="../results/sample_predictions.png",
                            num_images=16):
    """
    Saves a collage of sample test images with
    Ground Truth and Predicted labels.
    """

    model.eval()
    images_collected = []
    titles = []

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            for i in range(images.size(0)):
                img = images[i].cpu()
                gt = class_names[labels[i].item()]
                pred = class_names[preds[i].item()]

                images_collected.append(img)
                titles.append((gt, pred))

                if len(images_collected) == num_images:
                    break

            if len(images_collected) == num_images:
                break

    # Create grid
    fig = plt.figure(figsize=(12, 12))

    grid = make_grid(images_collected, nrow=4, normalize=True)
    npimg = grid.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")

    # Add titles manually
    for idx, (gt, pred) in enumerate(titles):
        row = idx // 4
        col = idx % 4

        x = col * (npimg.shape[2] / 4) + 10
        y = row * (npimg.shape[1] / 4) + 20

        color = "green" if gt == pred else "red"

        plt.text(
            x, y,
            f"GT: {gt}\nPred: {pred}",
            color=color,
            fontsize=8,
            bbox=dict(facecolor='white', alpha=0.7)
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"✅ Prediction collage saved to {save_path}")
