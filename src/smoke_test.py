# # 快速检查数据是否正常
# from __future__ import annotations

# import argparse
# from pathlib import Path

# from data_utils import load_dataset


# def parse_args():
#     parser = argparse.ArgumentParser(description="Quick data sanity check.")
#     parser.add_argument("--data-dir", type=str, required=True)
#     parser.add_argument("--seq-len", type=int, default=128)
#     return parser.parse_args()


# def main():
#     args = parse_args()
#     sequences, labels, records, label_to_id, id_to_label = load_dataset(args.data_dir, args.seq_len)
#     print(f"Loaded sequences shape: {sequences.shape}")
#     print(f"Loaded labels shape   : {labels.shape}")
#     print(f"Classes               : {label_to_id}")
#     print(f"First file            : {records[0].path}")


# if __name__ == "__main__":
#     main()


from __future__ import annotations

import argparse

from data_utils import find_csv_files, load_dataset_from_files


def parse_args():
    parser = argparse.ArgumentParser(description="Quick data sanity check for sliding windows.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    csv_files = find_csv_files(args.data_dir)
    sequences, labels, records, label_to_id, _ = load_dataset_from_files(
        csv_files,
        window_size=args.window_size,
        stride=args.stride,
    )
    print(f"Loaded windows shape: {sequences.shape}")
    print(f"Loaded labels shape : {labels.shape}")
    print(f"Classes             : {label_to_id}")
    print(f"First window path   : {records[0].path}")
    print(f"First window span   : [{records[0].window_start}, {records[0].window_end})")


if __name__ == "__main__":
    main()
