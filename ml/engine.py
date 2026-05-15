import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_step(model, dataloader, loss_fn, optimizer, device=device):
    model.train()
    train_loss, train_acc = 0, 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y)

    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc


def val_step(model, dataloader, loss_fn, device=device):
    model.eval()
    val_loss, val_acc = 0, 0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            val_pred_logits = model(X)
            loss = loss_fn(val_pred_logits, y)
            val_loss += loss.item()

            val_pred_labels = val_pred_logits.argmax(dim=1)
            val_acc += (val_pred_labels == y).sum().item() / len(y)

    val_loss = val_loss / len(dataloader)
    val_acc = val_acc / len(dataloader)
    return val_loss, val_acc


def train(model, train_dataloader, val_dataloader, optimizer,
          loss_fn=nn.CrossEntropyLoss(), epochs=5, device=device, scheduler=None):

    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_state = None

    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model, dataloader=train_dataloader,
                                           loss_fn=loss_fn, optimizer=optimizer, device=device)

        val_loss, val_acc = 0.0, 0.0
        if val_dataloader is not None:
            val_loss, val_acc = val_step(model=model, dataloader=val_dataloader,
                                         loss_fn=loss_fn, device=device)

        if scheduler is not None:
            scheduler.step(val_loss if val_dataloader else train_loss)

        current_metric = val_acc if val_dataloader else train_acc
        if current_metric > best_val_acc:
            best_val_acc = current_metric
            best_model_state = model.state_dict().copy()

        print(f"Epoch: {epoch+1}/{epochs} | Train loss: {train_loss:.4f} | Train acc: {train_acc*100:.2f}% | Val loss: {val_loss:.4f} | Val acc: {val_acc*100:.2f}%")

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return results


def evaluate(model, dataloader, class_names, device=device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()

    per_class = {}
    for i, cls in enumerate(class_names):
        tp = ((all_preds == i) & (all_labels == i)).sum()
        fp = ((all_preds == i) & (all_labels != i)).sum()
        fn = ((all_preds != i) & (all_labels == i)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[cls] = {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}

    confusion_matrix = [[int(((all_labels == i) & (all_preds == j)).sum())
                          for j in range(len(class_names))] for i in range(len(class_names))]

    return {
        'accuracy': float(accuracy),
        'macro_precision': float(np.mean([v['precision'] for v in per_class.values()])),
        'macro_recall': float(np.mean([v['recall'] for v in per_class.values()])),
        'macro_f1': float(np.mean([v['f1'] for v in per_class.values()])),
        'per_class': per_class,
        'confusion_matrix': confusion_matrix,
    }
