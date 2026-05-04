# 测 OpenVINO 推理延迟

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov

from data_utils import apply_standardizer, load_scaler, load_single_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark OpenVINO latency on a single CSV.")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--ir-xml", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="CPU")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    return parser.parse_args()

# 读取 model_meta.json 和 scaler.npz
def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    scaler = load_scaler(model_dir / "scaler.npz")
    seq_len = int(meta["seq_len"])
# 用 load_single_csv() 读取一个 CSV，并按训练时相同方式做标准化
    sequence, _ = load_single_csv(args.csv_path, seq_len=seq_len)
    x = apply_standardizer(sequence[None, :, :], scaler).astype(np.float32)
# 加载 OpenVINO IR 模型
    core = ov.Core()
    compiled_model = core.compile_model(args.ir_xml, args.device)
# 先跑 warmup 轮热身
    for _ in range(args.warmup):
        _ = compiled_model([x])[0]
# 再正式跑 runs 轮推理，统计平均每个样本耗时多少毫秒
    t0 = time.perf_counter()
    for _ in range(args.runs):
        _ = compiled_model([x])[0]
    t1 = time.perf_counter()

    avg_ms = (t1 - t0) * 1000.0 / args.runs
    print(f"Average latency: {avg_ms:.3f} ms / sample on {args.device}")


if __name__ == "__main__":
    main()
