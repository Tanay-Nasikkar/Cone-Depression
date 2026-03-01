import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import seaborn as sns
import pandas as pd
import os

# Parameters
DATASET_DIR = "data_main"
BATCH_SIZE = 16
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
SAVE_PATH = "model_refined.pth"

class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
    def __len__(self):
        return len(self.subset)

def evaluate():
    # Transforms
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Dataset Preparation (Exact same split as training)
    full_dataset = datasets.ImageFolder(DATASET_DIR)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_subset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    val_data = TransformSubset(val_subset, val_transform)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    # Load Model
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    misclassified = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            for i in range(len(labels)):
                idx = len(all_labels)
                all_preds.append(preds[i].item())
                all_labels.append(labels[i].item())
                all_probs.append(probs[i].cpu().numpy())

                if preds[i] != labels[i]:
                    misclassified.append({
                        'index': idx,
                        'true': class_names[labels[i]],
                        'pred': class_names[preds[i]],
                        'prob': probs[i][preds[i]].item()
                    })

    # Metrics
    print("\n" + "="*30)
    print("      MODEL PERFORMANCE      ")
    print("="*30)
    print(classification_report(all_labels, all_preds, target_names=class_names))

    f1 = f1_score(all_labels, all_preds, average='weighted')
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    
    # AUC-ROC
    all_labels_bin = label_binarize(all_labels, classes=list(range(num_classes)))
    all_probs_np = np.array(all_probs)
    
    # Handle single class case if necessary (though we have 3)
    roc_auc = roc_auc_score(all_labels_bin, all_probs_np, multi_class='ovr', average='weighted')
    
    print(f"Weighted F1: {f1:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall: {recall:.4f}")
    print(f"Weighted AUC-ROC: {roc_auc:.4f}")

    # Plot Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')

    # Plot AUC-ROC Curves
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(all_labels_bin[:, i], all_probs_np[:, i])
        roc_auc_class = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc_class:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.savefig('roc_curves.png')

    # Analysis of failures
    print("\n" + "="*30)
    print("      FAILURE ANALYSIS       ")
    print("="*30)
    if len(misclassified) == 0:
        print("Perfect classification on validation set!")
    else:
        print(f"Found {len(misclassified)} misclassified samples.")
        for item in misclassified:
            print(f"True: {item['true']}, Pred: {item['pred']}, Confidence: {item['prob']:.4f}")

    # Visualizing misclassified if any
    if len(misclassified) > 0:
        num_to_show = min(len(misclassified), 4)
        plt.figure(figsize=(15, 5))
        for i in range(num_to_show):
            idx_in_val = misclassified[i]['index']
            # Get from val_subset directly
            img, _ = val_subset[idx_in_val]
            plt.subplot(1, num_to_show, i+1)
            plt.imshow(img)
            plt.title(f"True: {misclassified[i]['true']}\nPred: {misclassified[i]['pred']}")
            plt.axis('off')
        plt.savefig('failure_examples.png')

if __name__ == "__main__":
    evaluate()
