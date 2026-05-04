# 把训练好的 PyTorch 模型导出成 ONNX
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Export trained PyTorch model to ONNX.")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory containing best_model.pt and model_meta.json")
    parser.add_argument("--onnx-path", type=str, required=True, help="Output ONNX path")
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    onnx_path = Path(args.onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
# 读取 model_meta.json，拿到模型名称、输入维度、类别数、序列长度
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    model_name = meta["model_name"]
    input_dim = int(meta["input_dim"])
    num_classes = int(meta["num_classes"])
    seq_len = int(meta["seq_len"])
# 通过 build_model() 重建同样结构的网络
# 从 best_model.pt 加载训练好的权重
    model = build_model(model_name=model_name, input_dim=input_dim, num_classes=num_classes)
    state_dict = torch.load(model_dir / "best_model.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
# 构造一个形状为 [1, seq_len, input_dim] 的假输入
    dummy_input = torch.randn(1, seq_len, input_dim, dtype=torch.float32)
# 调 torch.onnx.export() 导出成 ONNX 文件
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )

    print(f"ONNX exported to: {onnx_path.resolve()}")


if __name__ == "__main__":
    main()
