import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from model import get_model          
from utils import transform, plot_loss_curves  
# -----------------------
# Device configuration
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


def train_model(
    data_dir="../data",
    num_classes=7,
    batch_size=64,
    num_epochs=20,
    learning_rate=1e-3,
    model_save_path="../models/best_model.pth"
):
    # -----------------------
    # Datasets and Dataloaders
    # -----------------------
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "valid")

    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print("Classes:", train_dataset.classes)

    # -----------------------
    # Model, Loss, Optimizer
    # -----------------------
    model = get_model(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # -----------------------
    # Training loop
    # -----------------------
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    for epoch in range(num_epochs):
        # ---- Train phase ----
        model.train()
        running_train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()

        epoch_train_loss = running_train_loss / len(train_loader)
        train_losses.append(epoch_train_loss)

        # ---- Validation phase ----
        model.eval()
        running_val_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()

        epoch_val_loss = running_val_loss / len(val_loader)
        val_losses.append(epoch_val_loss)

        # Print progress
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {epoch_train_loss:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}")

        # Save best model (based on validation loss)
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"--> Best model updated and saved to {model_save_path}")

    # -----------------------
    # Plot loss curves
    # -----------------------
    plot_loss_curves(train_losses, val_losses, save_path="../results/loss_curve.png")


if __name__ == "__main__":
    train_model()
