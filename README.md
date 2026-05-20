# Facial Emotion Recognition using ResNet18 (FER-2013)

This project implements a Deep Learning model for **Facial Emotion Recognition** using the **FER-2013** dataset.  
The model is built using **Transfer Learning with a pre-trained ResNet18** architecture in PyTorch.

The goal is to classify facial images into the following 7 emotion categories:

- Angry  
- Disgust  
- Fear  
- Happy  
- Sad  
- Surprise  
- Neutral  

---

## 📂 Project Structure

The repository is organized in a clean and modular way:
```text
emotion_detection/
├── data/               # Dataset (train / valid / test)
│   ├── train/          # 70% of data
│   ├── valid/          # 15% of data
│   └── test/           # 15% of data
│
├── models/             # Saved model weights (best_model.pth)
├── results/            # Generated outputs (plots, confusion matrix, collage)
│
├── src/
│   ├── model.py        # Model architecture (ResNet18 customization)
│   ├── utils.py        # Helper functions (metrics, plotting, visualization)
│   ├── train.py        # Training pipeline
│   └── test.py         # Evaluation pipeline
│
├── requirements.txt    # Project dependencies
├── .gitignore
└── README.md

📊 Dataset: FER-2013
This project uses the FER-2013 dataset:

48×48 grayscale facial images
7 emotion classes
Relatively imbalanced class distribution
Data Split
The dataset was manually split into:

✅ 70% Training Set
✅ 15% Validation Set
✅ 15% Test Set
The validation set is used for:
Monitoring overfitting
Hyperparameter tuning
Model selection
The test set remains completely unseen until final evaluation.

🧠 Model Architecture
Base Model: ResNet18 (Pretrained on ImageNet)
Transfer Learning approach
Final fully connected layer replaced with a custom classifier.

📈 Evaluation Metrics
Since this is a multi-class classification problem, multiple metrics are used:

✅ Accuracy
✅ Precision (Weighted)
✅ Recall (Weighted)
✅ F1-Score (Weighted)
✅ Confusion Matrix
✅ Sample Prediction Collage (Ground Truth vs Prediction)

🖼 Visual Outputs
All visual results are saved inside the results/ directory:

📉 Training & Validation Loss Curves
📊 Confusion Matrix
🖼 Prediction Collage (GT vs Predicted labels)
The collage highlights:

Correct predictions in green
Incorrect predictions in red
This helps visually analyze model performance.

🚀 How to Run
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Train the model
python src/train.py
Trains the model using training & validation sets
Saves the best model to:
models/best_model.pth

3️⃣ Evaluate the model
python src/test.py
Loads the trained model
Evaluates on the test set
Saves metrics and visualizations in results/

📌 Example Performance
Facial emotion recognition on FER-2013 is challenging due to:

Low-resolution images (48×48)
Class imbalance
High intra-class variability
Typical performance for this architecture is around:

~60–70% Accuracy
Accuracy alone does not fully reflect performance, which is why additional metrics and visual analysis are included.