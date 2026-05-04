from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


# def parse_args():
#     parser = argparse.ArgumentParser(description="Run cnn / lstm / cnn_lstm experiments.")
#     parser.add_argument("--data-dir", type=str, required=True)
#     parser.add_argument("--epochs", type=int, default=80)
#     parser.add_argument("--batch-size", type=int, default=32)
#     parser.add_argument("--seq-len", type=int, default=128)
#     parser.add_argument("--root-save-dir", type=str, default="outputs")
#     parser.add_argument("--force-cpu", action="store_true")
#     return parser.parse_args()


def parse_args():
    parser = argparse.ArgumentParser(description="Run cnn / lstm / cnn_lstm experiments.")
    parser.add_argument("--train-val-dir", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--root-save-dir", type=str, default="outputs")
    parser.add_argument("--force-cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root_save_dir)
    root.mkdir(parents=True, exist_ok=True)

    models = ["cnn", "lstm", "cnn_lstm"]
    summary_rows = []

    for model_name in models:
        save_dir = root / model_name
        # cmd = [
        #     sys.executable,
        #     str(Path(__file__).parent / "train.py"),
        #     "--data-dir", args.data_dir,
        #     "--model", model_name,
        #     "--epochs", str(args.epochs),
        #     "--batch-size", str(args.batch_size),
        #     "--seq-len", str(args.seq_len),
        #     "--save-dir", str(save_dir),
        # ]
        
        cmd = [
            sys.executable,
            str(Path(__file__).parent / "train.py"),
            "--train-val-dir", args.train_val_dir,
            "--test-dir", args.test_dir,
            "--model", model_name,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--window-size", str(args.window_size),
            "--stride", str(args.stride),
            "--save-dir", str(save_dir),
        ]
        
        if args.force_cpu:
            cmd.append("--force-cpu")

        print(f"\n=== Running: {model_name} ===")
        subprocess.run(cmd, check=True)

        metrics = json.loads((save_dir / "metrics.json").read_text(encoding="utf-8"))
        summary_rows.append({
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "save_dir": str(save_dir),
        })

    summary_path = root / "summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "macro_f1", "save_dir"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== Summary ===")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
