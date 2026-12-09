# -*- coding: utf-8 -*-
"""方向二十四/二十五统一入口。只 dense_fog train/val，零 test。"""
import argparse
import d24
import d25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["d24", "d25", "all"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.command in ("d24", "all"):
        d24.run(args.device)
    if args.command in ("d25", "all"):
        d25.run(args.device)


if __name__ == "__main__":
    main()
