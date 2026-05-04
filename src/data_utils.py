from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from common import LABEL_COLUMN, SENSOR_COLUMNS, TIME_COLUMN


@dataclass
# 保存每个样本文件的路径、标签名、标签 id
class SampleRecord:
    path: str
    label_name: str
    label_id: int
    window_start: int | None = None
    window_end: int | None = None

# 把 numpy 的序列和标签包装成 PyTorch 的 Dataset
class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.sequences[index], self.labels[index]

# 递归扫描目录下所有 .csv 文件
def find_csv_files(data_dir: str | Path) -> List[Path]:
    data_dir = Path(data_dir)
    files = sorted(data_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"在 {data_dir} 下没有找到 CSV 文件")
    return files

# 把传感器列强制转成数值
def _safe_numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = df.loc[:, columns].copy()
    for c in columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].interpolate(limit_direction="both")
        out[c] = out[c].bfill().ffill().fillna(0.0)
    return out

def _read_csv_features_and_label(csv_path: str | Path) -> Tuple[np.ndarray, str]:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    missing = [c for c in SENSOR_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path.name} 缺少列: {missing}")

    label_name = str(df[LABEL_COLUMN].iloc[0])
    features = _safe_numeric_frame(df, SENSOR_COLUMNS).to_numpy(dtype=np.float32)
    if features.shape[0] < 2:
        raise ValueError(f"{csv_path.name} 序列长度太短，至少需要 2 行")
    return features, label_name


def get_label_name(csv_path: str | Path) -> str:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, usecols=[LABEL_COLUMN])
    return str(df[LABEL_COLUMN].iloc[0])


def sliding_window_sequence(
    values: np.ndarray,
    window_size: int,
    stride: int,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    if window_size <= 0:
        raise ValueError("window_size 必须 > 0")
    if stride <= 0:
        raise ValueError("stride 必须 > 0")

    total_len, num_channels = values.shape
    if total_len < window_size:
        return np.empty((0, window_size, num_channels), dtype=np.float32), []

    windows: List[np.ndarray] = []
    spans: List[Tuple[int, int]] = []

    for start in range(0, total_len - window_size + 1, stride):
        end = start + window_size
        windows.append(values[start:end])
        spans.append((start, end))

    return np.stack(windows, axis=0).astype(np.float32), spans


def load_single_csv_windows(
    csv_path: str | Path,
    window_size: int,
    stride: int,
) -> Tuple[np.ndarray, str, List[Tuple[int, int]]]:
    features, label_name = _read_csv_features_and_label(csv_path)
    windows, spans = sliding_window_sequence(
        features,
        window_size=window_size,
        stride=stride,
    )
    if len(spans) == 0:
        raise ValueError(
            f"{Path(csv_path).name} 长度为 {features.shape[0]}，小于 window_size={window_size}"
        )
    return windows, label_name, spans


def load_dataset_from_files(
    csv_files: Sequence[str | Path],
    window_size: int,
    stride: int,
    label_to_id: Dict[str, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[SampleRecord], Dict[str, int], Dict[int, str]]:
    csv_files = [Path(p) for p in csv_files]
    if not csv_files:
        raise ValueError("csv_files 不能为空")

    raw_labels = [get_label_name(p) for p in csv_files]
    if label_to_id is None:
        label_names = sorted(set(raw_labels))
        label_to_id = {name: idx for idx, name in enumerate(label_names)}

    id_to_label = {idx: name for name, idx in label_to_id.items()}

    all_windows: List[np.ndarray] = []
    all_labels: List[int] = []
    records: List[SampleRecord] = []

    for csv_path, label_name in zip(csv_files, raw_labels):
        if label_name not in label_to_id:
            raise ValueError(f"发现未知标签 {label_name}，不在训练标签映射中")

        windows, _, spans = load_single_csv_windows(
            csv_path,
            window_size=window_size,
            stride=stride,
        )
        label_id = label_to_id[label_name]

        for window, (start, end) in zip(windows, spans):
            all_windows.append(window)
            all_labels.append(label_id)
            records.append(
                SampleRecord(
                    path=str(csv_path),
                    label_name=label_name,
                    label_id=label_id,
                    window_start=start,
                    window_end=end,
                )
            )

    sequences = np.stack(all_windows, axis=0).astype(np.float32)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    return sequences, labels_np, records, label_to_id, id_to_label


def split_train_val_files(
    train_val_dir: str | Path,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[List[Path], List[Path]]:
    csv_files = find_csv_files(train_val_dir)
    label_names = [get_label_name(p) for p in csv_files]

    try:
        train_files, val_files = train_test_split(
            csv_files,
            test_size=val_ratio,
            random_state=random_state,
            stratify=label_names,
        )
    except ValueError:
        train_files, val_files = train_test_split(
            csv_files,
            test_size=val_ratio,
            random_state=random_state,
            shuffle=True,
            stratify=None,
        )

    return list(train_files), list(val_files)


# 把每个 CSV 原本长短不一的时间序列，统一插值成固定长度 seq_len
def resample_sequence(values: np.ndarray, seq_len: int) -> np.ndarray:
    # values: [T, C]
    time_old = np.linspace(0.0, 1.0, num=values.shape[0], dtype=np.float64)
    time_new = np.linspace(0.0, 1.0, num=seq_len, dtype=np.float64)
    out = np.zeros((seq_len, values.shape[1]), dtype=np.float32)
    for i in range(values.shape[1]):
        out[:, i] = np.interp(time_new, time_old, values[:, i]).astype(np.float32)
    return out

def load_single_csv(csv_path: str | Path, seq_len: int) -> Tuple[np.ndarray, str]:
    features, label_name = _read_csv_features_and_label(csv_path)
    features = resample_sequence(features, seq_len=seq_len)
    return features, label_name

# 读取一个 CSV，检查是否包含全部传感器列和标签列
# def load_single_csv(csv_path: str | Path, seq_len: int) -> Tuple[np.ndarray, str]:
#     csv_path = Path(csv_path)
#     df = pd.read_csv(csv_path)
    
#     missing = [c for c in SENSOR_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
#     if missing:
#         raise ValueError(f"{csv_path.name} 缺少列: {missing}")

#     label_name = str(df[LABEL_COLUMN].iloc[0])

#     features = _safe_numeric_frame(df, SENSOR_COLUMNS).to_numpy(dtype=np.float32)
#     if features.shape[0] < 2:
#         raise ValueError(f"{csv_path.name} 序列长度太短，至少需要 2 行")

#     features = resample_sequence(features, seq_len=seq_len)
#     return features, label_name

# 全数据集读取
def load_dataset(
    data_dir: str | Path,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray, List[SampleRecord], Dict[str, int], Dict[int, str]]:
    csv_files = find_csv_files(data_dir)

    raw_labels: List[str] = []
    temp_sequences: List[np.ndarray] = []

    for csv_path in csv_files:
        sequence, label_name = load_single_csv(csv_path, seq_len=seq_len)
        temp_sequences.append(sequence)
        raw_labels.append(label_name)

    label_names = sorted(set(raw_labels))
    label_to_id = {name: idx for idx, name in enumerate(label_names)}
    id_to_label = {idx: name for name, idx in label_to_id.items()}

    records: List[SampleRecord] = []
    labels: List[int] = []
    for csv_path, label_name in zip(csv_files, raw_labels):
        label_id = label_to_id[label_name]
        labels.append(label_id)
        records.append(
            SampleRecord(
                path=str(csv_path),
                label_name=label_name,
                label_id=label_id,
            )
        )

    sequences = np.stack(temp_sequences, axis=0).astype(np.float32)
    labels_np = np.asarray(labels, dtype=np.int64)
    return sequences, labels_np, records, label_to_id, id_to_label

# 把样本划成 train / val / test
def split_indices(
    labels: np.ndarray,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    try:
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=random_state,
            stratify=labels,
        )
    except ValueError:
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=random_state,
            shuffle=True,
            stratify=None,
        )

    val_ratio_adjusted = val_ratio / (1.0 - test_ratio)
    train_val_labels = labels[train_val_idx]
    try:
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_ratio_adjusted,
            random_state=random_state,
            stratify=train_val_labels,
        )
    except ValueError:
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_ratio_adjusted,
            random_state=random_state,
            shuffle=True,
            stratify=None,
        )
    return train_idx, val_idx, test_idx

# 只用训练集拟合 StandardScaler
def fit_standardizer(train_sequences: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    flat = train_sequences.reshape(-1, train_sequences.shape[-1])
    scaler.fit(flat)
    return scaler

# 把 scaler 应用到 train/val/test
def apply_standardizer(sequences: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    n, t, c = sequences.shape
    flat = sequences.reshape(-1, c)
    flat_scaled = scaler.transform(flat)
    return flat_scaled.reshape(n, t, c).astype(np.float32)
# 把 scaler 参数保存成 .npz
def save_scaler(scaler: StandardScaler, path: str | Path) -> None:
    path = Path(path)

    mean_ = scaler.mean_
    scale_ = scaler.scale_
    var_ = scaler.var_
    n_features_in = getattr(scaler, "n_features_in_", None)

    if mean_ is None or scale_ is None or var_ is None or n_features_in is None:
        raise ValueError("StandardScaler 尚未 fit，不能保存。")

    np.savez(
        path,
        mean_=np.asarray(mean_, dtype=np.float64),
        scale_=np.asarray(scale_, dtype=np.float64),
        var_=np.asarray(var_, dtype=np.float64),
        n_features_in_=np.asarray(n_features_in, dtype=np.int64),
    )



# def save_scaler(scaler: StandardScaler, path: str | Path) -> None:
#     path = Path(path)
#     np.savez(
#         path,
#         mean_=scaler.mean_,
#         scale_=scaler.scale_,
#         var_=scaler.var_,
#         n_features_in_=scaler.n_features_in_,
#     )


def load_scaler(path: str | Path) -> StandardScaler:
    data = np.load(path, allow_pickle=False)
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(data["mean_"], dtype=np.float64)
    scaler.scale_ = np.asarray(data["scale_"], dtype=np.float64)
    scaler.var_ = np.asarray(data["var_"], dtype=np.float64)
    scaler.n_features_in_ = int(np.asarray(data["n_features_in_"]).item())
    return scaler


# 保存和读取类别映射
def save_label_map(label_to_id: Dict[str, int], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(label_to_id, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_label_map(path: str | Path) -> Dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
