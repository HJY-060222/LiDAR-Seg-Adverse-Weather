# -*- coding: utf-8 -*-
"""方向二十七 阶段2（基线与模型训练）：s64b_void_train.py

训练轻量 2D CNN（32x64 窗口、参数量 <= 0.5M）与两条基线：
  rule      : 冻结的几何启发式银标规则本身（不训练，直接输出银标）
  intensity : 全局强度阈值规则（阈值只在 train 单元上按银标宏 F1 网格搜索）
种子 42/123/2024；早停只用 val_sel（val 去掉金标池），金标池全程不参与任何选择。

红线：只读 train/val；test 入口在 common.frame_ids 处直接抛异常。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import void as V             # noqa: E402

D27 = C.CFG["d27"]
PH, PW = [int(x) for x in D27["model"]["patch"]]
CIN = int(D27["model"]["in_channels"])
GOLD_FIELDS = ("weather", "frame_id", "unit_id")


# --------------------------------------------------------------------------- #
# 数据装配
# --------------------------------------------------------------------------- #
def _group_by_frame(rows):
    g = {}
    for i, r in enumerate(rows):
        g.setdefault((r["weather"], r["frame_id"]), []).append(i)
    return g


def build_patches(rows, path, tag):
    """把 (frame -> 选中 unit) 的窗口写到 .npy memmap（float16），返回标签数组。"""
    n = len(rows)
    shape = (n, CIN, PH, PW)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    y = np.full(n, -1, dtype=np.int64)
    groups = _group_by_frame(rows)
    done = 0
    for (weather, fid), idxs in groups.items():
        rv = C.read_rv(weather, fid)
        units = V.frame_units(rv["range"], rv["intensity"], rv["mask"], D27)
        for i in idxs:
            uid = int(rows[i]["unit_id"])
            if uid < 0 or uid >= len(units):
                raise RuntimeError("unit_id %d 越界：%s/%s（单元表与当前协议不一致，请重跑 s64a）"
                                   % (uid, weather, fid))
            u = units[uid]
            mm[i] = V.patch(rv["range"], rv["intensity"], rv["mask"],
                            u["row"], u["col_start"], u["width"], (PH, PW)).astype(np.float16)
            y[i] = V.LABEL_TO_INT[u["heuristic_label"]]
            done += 1
    mm.flush()
    del mm
    C.log("  %-10s patches=%d -> %s" % (tag, done, os.path.basename(path)))
    return y


def keys_of(rows):
    return np.array(["%s|%s|%d" % (r["weather"], r["frame_id"], int(r["unit_id"])) for r in rows])


def sub_idx(rows, predicate):
    return np.array([i for i, r in enumerate(rows) if predicate(r)], dtype=np.int64)


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_model():
    import torch.nn as nn

    class VoidCNN(nn.Module):
        def __init__(self, cin=CIN, base=24):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(cin, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.BatchNorm2d(base * 4), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(base * 4 * (PH // 8) * (PW // 8), 64), nn.ReLU(inplace=True),
                nn.Dropout(0.2), nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.head(self.features(x))

    return VoidCNN()


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def batch_iter(idx, batch, rng=None, shuffle=False):
    idx = np.asarray(idx)
    if shuffle and rng is not None:
        idx = rng.permutation(idx)
    for s in range(0, len(idx), batch):
        yield idx[s:s + batch]


def predict(model, patches, idx, dev, batch=128):
    import torch
    model.eval()
    out = np.zeros(len(idx), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            x = torch.as_tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            out[s:s + len(b)] = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
    return out


def macro_f1_from_scores(y, score, thr=0.5):
    pred = (np.asarray(score) >= thr).astype(np.int64)
    return C.macro_f1(C.cm2(y, pred, 2))


def fit_intensity_threshold(rows):
    """全局强度阈值基线：只用 it_shoulder 一个标量，阈值在 train 上按银标宏 F1 搜索。"""
    xs, ys = [], []
    for r in rows:
        lab = V.LABEL_TO_INT.get(r["heuristic_label"], -1)
        if lab < 0:
            continue
        v = r.get("it_shoulder")
        try:
            v = float(v)
        except Exception:
            v = float("nan")
        if not np.isfinite(v):
            continue
        xs.append(v)
        ys.append(lab)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.int64)
    if len(xs) < 20 or len(np.unique(ys)) < 2:
        return 0.5, float("nan")
    grid = np.quantile(xs, np.linspace(0.05, 0.95, 37))
    best, best_f1 = float(np.median(xs)), -1.0
    for t in grid:
        pred = (xs >= t).astype(np.int64)  # 强度高 -> 不是衰减 -> shadow
        f1 = C.macro_f1(C.cm2(ys, pred, 2))
        if np.isfinite(f1) and f1 > best_f1:
            best_f1, best = float(f1), float(t)
    return best, float(best_f1)


def main():
    ap = argparse.ArgumentParser(description="方向二十七 阶段2：轻量分类头训练")
    ap.add_argument("--root", default=None)
    ap.add_argument("--force", action="store_true", help="跳过 manifest SHA 一致性检查（不建议）")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    root = C.exp_root(args.root)
    C.stage_banner("方向二十七 阶段2：空洞类型分类头训练", {"root": root, "device": C.device_report()["device"]})

    man_p = C.out_path("d27", "manifest.json")
    # 校验 config 指纹与阶段1冻结一致：防止 rule/void 改动后按 unit_id 索引错位而不报错
    C.assert_config_frozen("v27")
    man = C.jload(man_p)
    p_tr = C.out_path("d27", "cells_train.csv")
    p_va = C.out_path("d27", "cells_val.csv")
    p_kt = C.out_path("d27", "cells_kitti.csv")
    for p in (p_tr, p_va, p_kt):
        got = C.sha256(p)
        want = man["files"].get(os.path.basename(p))
        if want and got != want and not args.force:
            raise RuntimeError("%s 与 manifest 记录的 SHA 不一致（单元表已变），请重跑 s64a 或加 --force"
                               % os.path.basename(p))

    tr_rows = C.read_csv(p_tr)
    va_rows = C.read_csv(p_va)
    kt_rows = C.read_csv(p_kt)
    C.log("单元表：train=%d val=%d kitti=%d" % (len(tr_rows), len(va_rows), len(kt_rows)))

    gold_p = C.out_path("d27", "gold_template.csv")
    gold = C.read_csv(gold_p) if os.path.exists(gold_p) else []
    gold_keys = set("%s|%s|%s" % (g["weather"], g["frame_id"], g["unit_id"]) for g in gold)
    C.log("金标池：%d 条（不参与训练/早停）" % len(gold_keys))

    d = C.out_path("d27")
    y_tr = build_patches(tr_rows, os.path.join(d, "patches_train.npy"), "train")
    y_va = build_patches(va_rows, os.path.join(d, "patches_val.npy"), "val")
    y_kt = build_patches(kt_rows, os.path.join(d, "patches_kitti.npy"), "kitti")

    patches_tr = np.load(os.path.join(d, "patches_train.npy"), mmap_mode="r")
    patches_va = np.load(os.path.join(d, "patches_val.npy"), mmap_mode="r")
    patches_kt = np.load(os.path.join(d, "patches_kitti.npy"), mmap_mode="r")

    va_keys = keys_of(va_rows)
    kt_keys = keys_of(kt_rows)
    is_gold = np.array([k in gold_keys for k in va_keys], dtype=bool)
    sel_idx = np.nonzero(~is_gold)[0]
    gold_idx = np.nonzero(is_gold)[0]
    C.log("val_sel=%d gold=%d kitti=%d" % (len(sel_idx), len(gold_idx), len(kt_keys)))

    tr_idx = np.nonzero((y_tr == 0) | (y_tr == 1))[0]
    C.log("train 有效监督单元=%d（shadow %d / attenuation %d），ambiguous 不进监督" %
          (len(tr_idx), int((y_tr == 0).sum()), int((y_tr == 1).sum())))
    if len(np.unique(y_tr[tr_idx])) < 2:
        raise RuntimeError("训练集只有单一类别，无法训练；检查银标规则")

    # 基线1：冻结规则本身（= 银标），在 val/kitti 上原样输出
    rule_va = np.array([V.LABEL_TO_INT.get(r["heuristic_label"], -1) for r in va_rows], dtype=np.int64)
    rule_kt = np.array([V.LABEL_TO_INT.get(r["heuristic_label"], -1) for r in kt_rows], dtype=np.int64)
    # 基线2：全局强度阈值
    thr_it, f1_it_train = fit_intensity_threshold(tr_rows)
    C.log("强度阈值基线：tau=%.4f（train 银标宏F1=%.4f）" % (thr_it, f1_it_train))

    def intensity_scores(rows):
        out = np.full(len(rows), np.nan, dtype=np.float32)
        for i, r in enumerate(rows):
            try:
                v = float(r["it_shoulder"])
            except Exception:
                continue
            out[i] = v
        pred = np.where(np.isfinite(out), (out >= thr_it).astype(np.int64), -1)
        return pred

    int_va = intensity_scores(va_rows)
    int_kt = intensity_scores(kt_rows)

    import torch
    import torch.nn as nn
    dev = C.device()
    epochs = int(args.epochs or D27["model"]["epochs"])
    batch = int(D27["model"]["batch"])
    lr = float(D27["model"]["lr"])
    wd = float(D27["model"]["weight_decay"])
    patience = int(D27["model"]["patience"])

    cnt = np.bincount(y_tr[tr_idx], minlength=2).astype(np.float64)
    w_cls = (cnt.sum() / (2.0 * np.maximum(cnt, 1.0)))
    C.log("类别权重：%s" % np.round(w_cls, 4).tolist())

    results = []
    for seed in C.SEEDS:
        C.seed_everything(seed)
        t0 = time.time()
        model = build_model().to(dev)
        nparam = count_params(model)
        if nparam > int(D27["model"]["params_max"]):
            raise RuntimeError("参数量 %d 超过预注册上限 %d" % (nparam, D27["model"]["params_max"]))
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        w = torch.as_tensor(w_cls, dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=w)
        rng = np.random.default_rng(seed)
        best = {"f1": -1.0, "epoch": -1, "state": None}
        log_rows = []
        for ep in range(1, epochs + 1):
            model.train()
            tot, nb = 0.0, 0
            for b in batch_iter(tr_idx, batch, rng, shuffle=True):
                x = torch.as_tensor(np.asarray(patches_tr[b], dtype=np.float32), device=dev)
                t = torch.as_tensor(y_tr[b], dtype=torch.long, device=dev)
                opt.zero_grad(set_to_none=True)
                out = model(x)
                loss = lossf(out, t)
                loss.backward()
                opt.step()
                tot += float(loss.detach().cpu())
                nb += 1
            sc = predict(model, patches_va, sel_idx, dev)
            f1 = macro_f1_from_scores(y_va[sel_idx], sc)
            log_rows.append({"seed": seed, "epoch": ep, "train_loss": tot / max(nb, 1),
                             "val_sel_macro_f1": f1})
            if np.isfinite(f1) and f1 > best["f1"]:
                best = {"f1": float(f1), "epoch": ep,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if ep - best["epoch"] >= patience:
                break
        if best["state"] is None:
            raise RuntimeError("seed %d 未能选出任何有效 epoch" % seed)
        model.load_state_dict(best["state"])
        C.write_csv(os.path.join(d, "train_log_s%d.csv" % seed), log_rows,
                    ["seed", "epoch", "train_loss", "val_sel_macro_f1"])
        torch.save(model.state_dict(), os.path.join(d, "model_s%d.pt" % seed))

        s_va = predict(model, patches_va, np.arange(len(va_rows)), dev)
        s_kt = predict(model, patches_kt, np.arange(len(kt_rows)), dev)
        np.savez_compressed(
            os.path.join(d, "preds_s%d.npz" % seed),
            score_val=s_va, score_kitti=s_kt,
            key_val=va_keys, key_kitti=kt_keys,
            rule_val=rule_va, rule_kitti=rule_kt,
            intensity_val=int_va, intensity_kitti=int_kt,
            y_val_silver=y_va, y_kitti_silver=y_kt,
            gold_mask=is_gold, thr_intensity=np.float64(thr_it),
        )
        res = {"seed": seed, "params": nparam, "best_epoch": best["epoch"],
               "val_sel_macro_f1": best["f1"], "epochs_run": len(log_rows),
               "seconds": round(time.time() - t0, 1)}
        results.append(res)
        C.log("  seed %4d: best_epoch=%3d val_sel_macroF1=%.4f params=%d (%.0fs)" %
              (seed, best["epoch"], best["f1"], nparam, res["seconds"]))

    summary = {
        "direction": "27", "stage": "stage2_train",
        "per_seed": results,
        "params": results[0]["params"],
        "params_max": int(D27["model"]["params_max"]),
        "val_sel_macro_f1": C.mean_pm_sd([r["val_sel_macro_f1"] for r in results]),
        "intensity_baseline": {"tau": thr_it, "train_silver_macro_f1": f1_it_train},
        "note": "val_sel 已剔除金标池；银标由规则生成，故 rule 基线在银标上的宏F1恒为1，不作比较依据",
        "test_access": "forbidden",
        "files": C.db_sha(os.path.join(d, "patches_train.npy"), os.path.join(d, "patches_val.npy"),
                          os.path.join(d, "patches_kitti.npy"), p_tr, p_va, p_kt),
        "device": C.device_report(),
    }
    C.jdump(os.path.join(d, "train_summary.json"), summary)
    C.log("完成。下一步：python s64c_void_eval.py")


if __name__ == "__main__":
    main()
