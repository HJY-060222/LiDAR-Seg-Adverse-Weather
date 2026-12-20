#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reassemble chunked point-wise score caches and verify SHA-256.

Usage:  python REASSEMBLE.py
Requires no third-party packages. Run from anywhere; it resolves its own path.
"""
import os, glob, hashlib, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "frozen")


def reassemble():
    parts = sorted(glob.glob(os.path.join(FROZEN, "*.npz.part*of*")))
    groups = {}
    for p in parts:
        m = re.match(r"(.+\.npz)\.part(\d+)of(\d+)$", os.path.basename(p))
        if m:
            groups.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), p))
    if not groups:
        print("No *.npz.part* chunks found (already reassembled?).")
        return
    for name, items in groups.items():
        items.sort()
        total = items[0][1]
        assert len(items) == total, "%s: got %d parts, expected %d" % (name, len(items), total)
        assert [x[0] for x in items] == list(range(1, total + 1)), "%s: part index gap/duplicate" % name
        assert all(x[1] == total for x in items), "%s: inconsistent 'of N'" % name
        out = os.path.join(FROZEN, name)
        h = hashlib.sha256()
        with open(out, "wb") as fo:
            for _, _, p in items:
                with open(p, "rb") as fi:
                    while True:
                        b = fi.read(1 << 22)
                        if not b:
                            break
                        fo.write(b)
                        h.update(b)
        print("reassembled %-24s %d bytes  sha256=%s" % (name, os.path.getsize(out), h.hexdigest()))


def verify():
    mf = os.path.join(HERE, "SHA256SUMS.txt")
    if not os.path.exists(mf):
        print("SHA256SUMS.txt not found; skipping verification.")
        return True
    ok = True
    for line in open(mf, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "  " not in line:
            continue
        expect, rel = line.split("  ", 1)
        p = os.path.join(HERE, rel.replace("/", os.sep))
        if not os.path.exists(p):
            print("MISSING  %s" % rel)
            ok = False
            continue
        h = hashlib.sha256()
        with open(p, "rb") as fi:
            while True:
                b = fi.read(1 << 22)
                if not b:
                    break
                h.update(b)
        good = h.hexdigest() == expect
        print("%s  %s" % ("OK  " if good else "FAIL", rel))
        ok = ok and good
    return ok


if __name__ == "__main__":
    reassemble()
    print("--- SHA-256 verification against SHA256SUMS.txt ---")
    sys.exit(0 if verify() else 1)
