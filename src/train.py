from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import SENSOR_COLUMNS
from data_utils import (
    SequenceDataset,
    apply_standardizer,
    find_csv_files,
    fit_standardizer,
    load_dataset_from_files,
    save_label_map,
    save_scaler,
    split_train_val_files,
)
from models import build_model
from train_utils import (
    evaluate_and_save,
    fit_model,
    get_device,
    predict,
    save_confusion_matrix_plot,
    save_history_plot,
    save_predictions_csv,
    set_seed,
)

# from common import SENSOR_COLUMNS
# from data_utils import (
#     SequenceDataset,
#     apply_standardizer,
#     fit_standardizer,
#     load_dataset,
#     save_label_map,
#     save_scaler,
#     split_indices,
# )
# from models import build_model
# from train_utils import (
#     evaluate_and_save,
#     fit_model,
#     get_device,
#     predict,
#     save_confusion_matrix_plot,
#     save_history_plot,
#     set_seed,
# )


# def parse_args():
#     parser = argparse.ArgumentParser(description="Train surface classification model.")
#     parser.add_argument("--data-dir", type=str, required=True, help="Directory containing CSV files.")
#     parser.add_argument("--model", type=str, choices=["cnn", "lstm", "cnn_lstm"], required=True)
#     parser.add_argument("--epochs", type=int, default=80)
#     parser.add_argument("--batch-size", type=int, default=32)
#     parser.add_argument("--seq-len", type=int, default=128)
#     parser.add_argument("--lr", type=float, default=1e-3)
#     parser.add_argument("--weight-decay", type=float, default=1e-4)
#     parser.add_argument("--patience", type=int, default=12)
#     parser.add_argument("--num-workers", type=int, default=0)
#     parser.add_argument("--test-ratio", type=float, default=0.15)
#     parser.add_argument("--val-ratio", type=float, default=0.15)
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--save-dir", type=str, required=True)
#     parser.add_argument("--force-cpu", action="store_true")
#     return parser.parse_args()

def parse_args():
    parser = argparse.ArgumentParser(description="Train surface classification model with sliding windows.")
    parser.add_argument("--train-val-dir", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["cnn", "lstm", "cnn_lstm"], required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--force-cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1) 先按文件切 train / val，避免同一 CSV 的窗口泄露到两个集合
    train_files, val_files = split_train_val_files(
        args.train_val_dir,
        val_ratio=args.val_ratio,
        random_state=args.seed,
    )
    test_files = find_csv_files(args.test_dir)
    
        # 2) 再分别对 train / val / test 做滑动窗口
    x_train_raw, y_train, train_records, label_to_id, id_to_label = load_dataset_from_files(
        train_files,
        window_size=args.window_size,
        stride=args.stride,
    )
    x_val_raw, y_val, val_records, _, _ = load_dataset_from_files(
        val_files,
        window_size=args.window_size,
        stride=args.stride,
        label_to_id=label_to_id,
    )
    x_test_raw, y_test, test_records, _, _ = load_dataset_from_files(
        test_files,
        window_size=args.window_size,
        stride=args.stride,
        label_to_id=label_to_id,
    )

    print(f"Classes: {label_to_id}")
    print(f"Train files={len(train_files)}, Val files={len(val_files)}, Test files={len(test_files)}")
    print(
        f"Train windows={len(train_records)}, "
        f"Val windows={len(val_records)}, "
        f"Test windows={len(test_records)}"
    )
    
    
     # 3) 标准化只用训练窗口拟合
    scaler = fit_standardizer(x_train_raw)
    x_train = apply_standardizer(x_train_raw, scaler)
    x_val = apply_standardizer(x_val_raw, scaler)
    x_test = apply_standardizer(x_test_raw, scaler)

    train_ds = SequenceDataset(x_train, y_train)
    val_ds = SequenceDataset(x_val, y_val)
    test_ds = SequenceDataset(x_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = get_device(force_cpu=args.force_cpu)
    print(f"Using device: {device}")

    model = build_model(
        model_name=args.model,
        input_dim=len(SENSOR_COLUMNS),
        num_classes=len(label_to_id),
    ).to(device)

    best_model_path = save_dir / "best_model.pt"
    train_outputs = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        save_path=best_model_path,
    )

    # model.load_state_dict(torch.load(best_model_path, map_location=device))
    state_dict = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)


    # sequences, labels, records, label_to_id, id_to_label = load_dataset(
    #     data_dir=args.data_dir,
    #     seq_len=args.seq_len,
    # )
    # print(f"Loaded {len(records)} files, classes = {label_to_id}")

    # train_idx, val_idx, test_idx = split_indices(
    #     labels=labels,
    #     test_ratio=args.test_ratio,
    #     val_ratio=args.val_ratio,
    #     random_state=args.seed,
    # )

    # x_train_raw = sequences[train_idx]
    # x_val_raw = sequences[val_idx]
    # x_test_raw = sequences[test_idx]

    # scaler = fit_standardizer(x_train_raw)
    # x_train = apply_standardizer(x_train_raw, scaler)
    # x_val = apply_standardizer(x_val_raw, scaler)
    # x_test = apply_standardizer(x_test_raw, scaler)

    # y_train = labels[train_idx]
    # y_val = labels[val_idx]
    # y_test = labels[test_idx]

    # train_ds = SequenceDataset(x_train, y_train)
    # val_ds = SequenceDataset(x_val, y_val)
    # test_ds = SequenceDataset(x_test, y_test)

    # train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    # val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    # test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # device = get_device(force_cpu=args.force_cpu)
    # print(f"Using device: {device}")

    # model = build_model(
    #     model_name=args.model,
    #     input_dim=len(SENSOR_COLUMNS),
    #     num_classes=len(label_to_id),
    # ).to(device)

    # best_model_path = save_dir / "best_model.pt"
    # train_outputs = fit_model(
    #     model=model,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     device=device,
    #     epochs=args.epochs,
    #     lr=args.lr,
    #     weight_decay=args.weight_decay,
    #     patience=args.patience,
    #     save_path=best_model_path,
    # )

    # # reload best weights
    # model.load_state_dict(torch.load(best_model_path, map_location=device))

    # y_true, y_pred, probs = predict(model, test_loader, device=device)
    # class_names = [id_to_label[i] for i in range(len(id_to_label))]

    # save_history_plot(train_outputs.history, save_dir / "history.png")
    # save_confusion_matrix_plot(y_true, y_pred, class_names, save_dir / "confusion_matrix.png")

    # test_paths = [records[i].path for i in test_idx]
    # from train_utils import save_predictions_csv  # local import to keep top clean
    # save_predictions_csv(
    #     paths=test_paths,
    #     y_true=y_true,
    #     y_pred=y_pred,
    #     probs=probs,
    #     id_to_label=id_to_label,
    #     output_path=save_dir / "predictions.csv",
    # )
    
     # 4) 先做窗口级预测
    y_true, y_pred, probs = predict(model, test_loader, device=device)
    class_names = [id_to_label[i] for i in range(len(id_to_label))]

    # 5) 再把同一文件的窗口结果聚合成“文件级”预测
    file_probs_sum = defaultdict(lambda: np.zeros(len(class_names), dtype=np.float64))
    file_counts = defaultdict(int)
    file_true = {}

    for rec, true_id, prob in zip(test_records, y_true, probs):
        file_probs_sum[rec.path] += prob
        file_counts[rec.path] += 1
        file_true[rec.path] = int(true_id)

    file_paths = sorted(file_probs_sum.keys())
    file_probs = np.stack([file_probs_sum[p] / file_counts[p] for p in file_paths], axis=0)
    file_y_true = np.asarray([file_true[p] for p in file_paths], dtype=np.int64)
    file_y_pred = np.argmax(file_probs, axis=1)

    save_history_plot(train_outputs.history, save_dir / "history.png")
    save_confusion_matrix_plot(file_y_true, file_y_pred, class_names, save_dir / "confusion_matrix.png")
    save_predictions_csv(
        paths=file_paths,
        y_true=file_y_true,
        y_pred=file_y_pred,
        probs=file_probs,
        id_to_label=id_to_label,
        output_path=save_dir / "predictions.csv",
    )

    metrics = evaluate_and_save(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        output_json=save_dir / "metrics.json",
    )

    save_scaler(scaler, save_dir / "scaler.npz")
    save_label_map(label_to_id, save_dir / "label_map.json")

    model_meta: Dict = {
        "model_name": args.model,
        "input_dim": len(SENSOR_COLUMNS),
        "num_classes": len(label_to_id),
        # "seq_len": args.seq_len,
        "seq_len": args.window_size,   # 兼容 export_onnx.py / infer_openvino.py
        "window_size": args.window_size,
        "stride": args.stride,
        "label_to_id": label_to_id,
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
        "sensor_columns": SENSOR_COLUMNS,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "seed": args.seed,
        },
        "split_sizes": {
            "train_files": int(len(train_files)),
            "val_files": int(len(val_files)),
            "test_files": int(len(test_files)),
            "train_windows": int(len(train_records)),
            "val_windows": int(len(val_records)),
            "test_windows": int(len(test_records)),
        },
        "best_val_acc": train_outputs.best_val_acc,
        "best_epoch": train_outputs.best_epoch,
        "test_metrics": metrics,
    }
    (save_dir / "model_meta.json").write_text(
        json.dumps(model_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print(f"Done. Outputs saved to: {save_dir.resolve()}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
