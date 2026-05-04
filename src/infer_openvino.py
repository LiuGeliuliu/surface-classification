# 部署阶段的单文件推理
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openvino as ov

from data_utils import apply_standardizer, load_scaler, load_single_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Run OpenVINO inference on a single CSV.")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory containing model_meta.json and scaler.npz")
    parser.add_argument("--ir-xml", type=str, required=True, help="Path to OpenVINO IR xml file")
    parser.add_argument("--csv-path", type=str, required=True, help="Path to single CSV file")
    parser.add_argument("--device", type=str, default="CPU")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)

    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    scaler = load_scaler(model_dir / "scaler.npz")
    seq_len = int(meta["seq_len"])
    id_to_label = {int(k): v for k, v in meta["id_to_label"].items()}

    sequence, true_label = load_single_csv(args.csv_path, seq_len=seq_len)
    x = sequence[None, :, :]  # [1, T, C]
    x = apply_standardizer(x, scaler)

    core = ov.Core()
    compiled_model = core.compile_model(args.ir_xml, args.device)
    output = compiled_model([x.astype(np.float32)])[0]

    probs = np.exp(output - output.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)

    pred_id = int(np.argmax(probs, axis=1)[0])
    pred_label = id_to_label[pred_id]

    print("=" * 80)
    print(f"CSV Path   : {args.csv_path}")
    print(f"True Label : {true_label}")
    print(f"Pred Label : {pred_label}")
    print("Probabilities:")
    for i in range(probs.shape[1]):
        print(f"  {id_to_label[i]:<12s}: {float(probs[0, i]):.6f}")


if __name__ == "__main__":
    main()
