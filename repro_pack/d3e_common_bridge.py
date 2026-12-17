# -*- coding: utf-8 -*-
"""复现包公共桥接：路径、冻结器、JSON落盘、源清单。不依赖 d3e_closure 的内部状态。"""
import os, json, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT") or r"E:\大三\论文\Scratch_Experiment"
FIN = os.path.join(ROOT, "05_results", "final")
D3E = os.path.join(FIN, "d3e")
ENH = os.path.join(FIN, "d3_enhanced")
POINTWISE = os.path.join(D3E, "pointwise")
OUT_REPRO = os.path.join(D3E, "repro_pack_out")

# 权威源文件（重算 Table 3/4/5 与 Figure 4 的输入）
SOURCE_FILES = [
    os.path.join(ENH, "s78_miouof_summary.json"),
    os.path.join(ENH, "s79_zero_train_baselines.json"),
    os.path.join(D3E, "d3e_s2_native_dsor_full156.json"),
    os.path.join(D3E, "d3e_s1_pair_seed.json"),
    os.path.join(D3E, "d3e_s6_eval.json"),
    os.path.join(D3E, "d3e_e1.json"),
    os.path.join(D3E, "recompute_74seq.json"),
    os.path.join(D3E, "recompute_74seq_fast.json"),
    os.path.join(D3E, "reanalysis_seqmap_verify.json"),
    os.path.join(POINTWISE, "frozen_output_ledger.npz"),
    os.path.join(ROOT, "03_code（2）", "d3_enhanced_directions", "outputs", "s78", "test_points.npz"),
]


def freeze(name, rules):
    """写预注册冻结记录到 out，返回 (id, sha)。"""
    os.makedirs(OUT_REPRO, exist_ok=True)
    obj = dict(task=name, rules=rules, created=datetime.datetime.now().isoformat(timespec="seconds"))
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    obj["sha256"] = sha
    with open(os.path.join(OUT_REPRO, "prereg_%s.json" % name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return sha, obj


def jdump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def source_manifest():
    """权威源文件的相对路径+SHA，第三方据此核对冻结文件未变。"""
    out = []
    for p in SOURCE_FILES:
        if not os.path.exists(p):
            out.append(dict(path=os.path.relpath(p, ROOT), exists=False)); continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        out.append(dict(path=os.path.relpath(p, ROOT), exists=True,
                        size=os.path.getsize(p), sha256=h.hexdigest()))
    return out
