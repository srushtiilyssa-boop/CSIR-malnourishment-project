"""
Training and evaluation utilities.
"""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix
)


def compute_metrics(y_true, y_pred, y_proba):
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities.
    
    Returns:
        dict: Dictionary of metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    return {
        'accuracy': acc, 'balanced_accuracy': bal_acc,
        'precision': prec, 'recall': rec, 'f1': f1, 'macro_f1': macro_f1,
        'sensitivity': sensitivity, 'specificity': specificity,
        'roc_auc': roc_auc, 'pr_auc': pr_auc, 'confusion_matrix': cm.tolist()
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model.
        loader: DataLoader for training.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device (cpu/cuda).
    
    Returns:
        float: Average training loss.
    """
    model.train()
    running_loss = 0.0
    for images, mask, tabular, labels in loader:
        images, mask, tabular, labels = (
            images.to(device), mask.to(device),
            tabular.to(device), labels.to(device).unsqueeze(1)
        )
        optimizer.zero_grad()
        logits = model(images, mask, tabular)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def predict_proba(model, loader, device):
    """
    Get predictions and probabilities on a dataset.
    
    Args:
        model: PyTorch model.
        loader: DataLoader.
        device: Device (cpu/cuda).
    
    Returns:
        tuple: (probabilities, labels) as numpy arrays.
    """
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for images, mask, tabular, labels in loader:
            images, mask, tabular, labels = (
                images.to(device), mask.to(device),
                tabular.to(device), labels.to(device)
            )
            logits = model(images, mask, tabular)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_probs), np.array(all_labels)


def evaluate(model, loader, device):
    """
    Evaluate model on a dataset, computing all metrics.
    
    Args:
        model: PyTorch model.
        loader: DataLoader.
        device: Device (cpu/cuda).
    
    Returns:
        dict: Metrics dictionary including y_true, y_pred, y_proba.
    """
    probs, labels = predict_proba(model, loader, device)
    preds = (probs >= 0.5).astype(int)
    metrics = compute_metrics(labels, preds, probs)
    metrics['y_true'] = labels
    metrics['y_pred'] = preds
    metrics['y_proba'] = probs
    return metrics
