# 把 ONNX 转成 OpenVINO IR
from __future__ import annotations

import argparse
from pathlib import Path

import openvino as ov

# 读取 --onnx-path
def parse_args():
    parser = argparse.ArgumentParser(description="Convert ONNX model to OpenVINO IR.")
    parser.add_argument("--onnx-path", type=str, required=True)
    parser.add_argument("--ir-dir", type=str, required=True)
    return parser.parse_args()

# 用 ov.convert_model() 把 ONNX 转成 OpenVINO 模型
def main():
    args = parse_args()
    onnx_path = Path(args.onnx_path)
    ir_dir = Path(args.ir_dir)
    ir_dir.mkdir(parents=True, exist_ok=True)
# 保存成 IR 格式，输出 model.xml
    ov_model = ov.convert_model(onnx_path.as_posix())
    output_xml = ir_dir / "model.xml"
    ov.save_model(ov_model, output_xml.as_posix())
    print(f"OpenVINO IR saved to: {output_xml.resolve()}")


if __name__ == "__main__":
    main()
