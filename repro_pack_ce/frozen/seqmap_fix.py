# -*- coding: utf-8 -*-
"""修复 s78 缓存的 seqname 错误：从 split 顺序 + 每帧点数恢复逐点真实序列（74个）。

根因：points.py:70 在 chunk 内循环用 fids[fi]（chunk首帧）给 chunk 内4帧赋同一序列，
导致 test_points.npz 的 seqname 只有24个错误块、seq=39个batch chunk；真实是156帧→74序列。

恢复原理：collect() 按 split.json 的 test 帧顺序逐帧 append，每帧点数 = |M=valid∪invalid|，
三 seed 拼接。据此可把每个点精确映射回帧，再用 seq_of(fid)=日期_时分 映射到真实序列块。

零训练、零前向、不重跑模型。所有下游重算脚本 import 本模块。
"""
import os, json, hashlib
import numpy as np
import d3e_common as E

C = E.C; ROOT = E.ROOT
TEST_IDS = [str(x) for x in json.load(open(os.path.join(ROOT, "02_processed", "splits", "snow_split.json"), encoding="utf-8"))["test"]]
N_SEED = 3


def frame_point_counts():
    """156帧各自的评价点数 M=valid∪invalid（按split顺序）。"""
    counts = []
    for fid in TEST_IDS:
        z = np.load(os.path.join(ROOT, "02_processed", "rangeview", "snow", fid + ".npz"))
        seg_t, inv, val, miss = C.targets_from_rv(z)
        counts.append(int((val | inv).sum()))
    return np.array(counts, dtype=np.int64)


def recover_point_sequence(seed_idx, counts=None):
    """返回该 seed 段内每个点所属的 (真实序列名 str, 序列id int, 帧idx int)。"""
    if counts is None: counts = frame_point_counts()
    seq_names = [C.seq_of(f) for f in TEST_IDS]
    uniq = sorted(set(seq_names)); sid_of = {s: i for i, s in enumerate(uniq)}
    n = int(counts.sum())
    seq_str = np.empty(n, dtype=object); seq_id = np.empty(n, dtype=np.int64)
    frame_id = np.empty(n, dtype=np.int64)
    p = 0
    for i, (fid, c) in enumerate(zip(TEST_IDS, counts)):
        seq_str[p:p+c] = seq_names[i]; seq_id[p:p+c] = sid_of[seq_names[i]]
        frame_id[p:p+c] = i; p += c
    assert p == n
    return seq_str, seq_id, frame_id, uniq


def verify_recovery(d=None):
    """验证恢复：三seed点数、chunk顺序、74序列、每帧点数逐段匹配。"""
    if d is None: d = E.load_points("test")
    counts = frame_point_counts()
    per_seed = int(counts.sum())
    assert per_seed * N_SEED == len(d["score"]), "点数不匹配"
    # 逐seed验证：旧seq(chunk)与按counts重建的chunk一致
    for mi in range(N_SEED):
        sl = slice(mi * per_seed, (mi + 1) * per_seed)
        old_seq = d["seq"][sl]
        # 39个chunk，每chunk含连续4帧；chunk c 的点数=counts[4c:4c+4].sum()
        rebuild_chunk = np.concatenate([np.full(int(counts[4*c:4*c+4].sum()), c, np.int16)
                                        for c in range(len(counts) // 4)])
        assert np.array_equal(old_seq, rebuild_chunk), "chunk顺序不一致 seed%d" % mi
        # 旧seqname应等于 fids[ci] 的序列hash（bug：chunk号ci被当帧索引，不是4*ci）
        for ci in range(len(counts) // 4):        # ci=chunk号 0..38
            fid = TEST_IDS[ci]                    # bug 实际取第ci帧
            h = int(hashlib.md5(C.seq_of(fid).encode()).hexdigest()[:8], 16) % 100000
            mask = old_seq == ci
            assert np.all(d["seqname"][sl][mask] == h), "旧seqname复现失败 chunk%d" % ci
    seq_str, seq_id, frame_id, uniq = recover_point_sequence(0, counts)
    assert len(uniq) == 74, "真实序列数应为74,实为%d" % len(uniq)
    return dict(n_frames=len(TEST_IDS), n_points_per_seed=per_seed,
                n_sequences=len(uniq), chunk_order_consistent=True)


if __name__ == "__main__":
    prereg = E.freeze_prereg("seqmap_fix", [
        "从snow_split test顺序+每帧M点数恢复逐点真实序列(74个),替代points.py错误的24 seqname/39 chunk",
        "验证:三seed点数/chunk顺序/旧seqname hash复现/74序列全部通过",
        "零训练零前向;所有下游区间重算统一用本模块恢复的序列",
    ])
    r = verify_recovery()
    E.jdump("reanalysis_seqmap_verify.json", dict(experiment="seqmap_fix", prereg_sha=prereg[1],
            **r, bug_source="points.py:70 fids[fi] used inside per-frame loop fi=chunk index",
            note="恢复的74序列为真实帧级序列,替换污染的24 seqname"))
    print("序列映射恢复验证通过:", r)
