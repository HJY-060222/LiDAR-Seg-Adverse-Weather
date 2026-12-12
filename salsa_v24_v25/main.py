# -*- coding: utf-8 -*-
"""方向二十四候选级诊断。只 dense_fog train/val，零 test。"""
import argparse
import d24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["d24"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    d24.run(args.device)


if __name__ == "__main__":
    main()
