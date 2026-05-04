# 训练、评估、可视化工具箱
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.adam import Adam
from torch.optim.optimizer import Optimizer
from tqdm import tqdm


@dataclass
class EpochStats:
    loss: float
    acc: float


@dataclass
class TrainOutputs:
    history: Dict[str, List[float]]
    best_val_acc: float
    best_epoch: int

# 固定随机种子，保证结果更可复现。
def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 自动选择 GPU 或 CPU
def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

# 单轮训练:跑一轮训练，完成前向传播、反向传播、参数更新，并统计 loss 和 acc。
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> EpochStats:
    model.train()
    total_loss = 0.0
    num_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = int(x.size(0))
        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size
        preds = torch.argmax(logits, dim=1)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    loss_avg = total_loss / max(num_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    return EpochStats(loss=loss_avg, acc=acc)

# 单轮验证：跑一轮验证，不更新参数，只计算 loss 和 acc
@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochStats:
    model.eval()
    total_loss = 0.0
    num_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        batch_size = int(x.size(0))
        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size
        preds = torch.argmax(logits, dim=1)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    loss_avg = total_loss / max(num_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    return EpochStats(loss=loss_avg, acc=acc)

# 训练主循环:它内部用了 CrossEntropyLoss 和 Adam，每轮都记录 train/val 的 loss 和 acc；如果验证集准确率变好，就保存模型；如果连续若干轮不提升，就触发 early stopping
def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    save_path: str | Path,
) -> TrainOutputs:
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_epoch = -1
    wait = 0
    save_path = Path(save_path)

    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_stats = eval_one_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_stats.loss)
        history["train_acc"].append(train_stats.acc)
        history["val_loss"].append(val_stats.loss)
        history["val_acc"].append(val_stats.acc)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_stats.loss:.4f}, train_acc={train_stats.acc:.4f}, "
            f"val_loss={val_stats.loss:.4f}, val_acc={val_stats.acc:.4f}"
        )

        if val_stats.acc > best_val_acc:
            best_val_acc = val_stats.acc
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), save_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}. Best epoch = {best_epoch}")
                break

    return TrainOutputs(history=history, best_val_acc=best_val_acc, best_epoch=best_epoch)

# 在测试集上输出 y_true、y_pred、以及每类概率 probs
@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    all_probs: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.tolist())
        all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0, 0))
    return np.asarray(y_true), np.asarray(y_pred), probs_np

# 画训练/验证 loss 曲线和 accuracy 曲线
def save_history_plot(history: Dict[str, List[float]], path: str | Path) -> None:
    path = Path(path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="train_loss")
    axes[0].plot(epochs, history["val_loss"], label="val_loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train_acc")
    axes[1].plot(epochs, history["val_acc"], label="val_acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

# 画测试集混淆矩阵
def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    path: str | Path,
) -> None:
    path = Path(path)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, values_format="d", colorbar=False)
    ax.set_title("Test Confusion Matrix")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

# 把每个测试文件的真实标签、预测标签、各类概率保存成 CSV
def save_predictions_csv(
    paths: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    id_to_label: Dict[int, str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    prob_headers = [f"prob_{id_to_label[i]}" for i in range(probs.shape[1])]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "y_true", "y_pred"] + prob_headers)
        for i in range(len(paths)):
            writer.writerow(
                [paths[i], id_to_label[int(y_true[i])], id_to_label[int(y_pred[i])]]
                + [float(x) for x in probs[i].tolist()]
            )

# 计算 accuracy、macro F1、classification report，并保存成 metrics.json
def evaluate_and_save(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_json: str | Path,
) -> Dict:
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "report": report,
    }
    Path(output_json).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics
