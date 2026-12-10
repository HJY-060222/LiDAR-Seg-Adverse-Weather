# -*- coding: utf-8 -*-
"""V4 跨束证据验证主入口：smoke/parity/extract/probe/fit-verifier/val-report/pack。

红线：v1 只 dense_fog train/val；任何 test 路径在读取任何帧前被拒。
"""
import os
import sys
import json
import csv
import time
import argparse
import hashlib
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import adapter as A
import metrics as M
import regions as R
import intervene as I
import verifier as V
import review as Q

H, W, NC = 64, 2048, 20


def out_root(args):
    cfg = A.load_config(getattr(args, "config", None))
    env = os.environ.get("V4_OUT")
    base = os.path.abspath(env) if env else os.path.join(HERE, "outputs")
    ch = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    d = os.path.join(base, "v4_beam", ch, "s42")
    os.makedirs(d, exist_ok=True)
    return d, cfg, ch


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(os.path.abspath(path)), delete=False) as f:
        tmp = f.name
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_device(args):
    import torch
    d = getattr(args, "device", "cpu")
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but unavailable")
    return d


def check_split_only(splits):
    for s in splits:
        if s not in ("train", "val"):
            raise ValueError(f"V4 v1 forbids split={s!r}; only train/val allowed")


# ---------------------------------------------------------------- smoke
def cmd_smoke(args):
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    tr = A.frame_ids(root, "dense_fog", "train", cfg["split"]["sha256"])
    va = A.frame_ids(root, "dense_fog", "val", cfg["split"]["sha256"])
    if set(tr)&set(va) or len(tr)!=cfg["split"]["n_train"] or len(va)!=cfg["split"]["n_val"]:
        raise ValueError("Unexpected split population")
    ring_checks=[A.check_ring_contract(root,"dense_fog",fid) for fid in (tr[0],va[0])]
    res = {
        "ring_checks": ring_checks,
        "part": "V4 smoke", "config_hash": ch, "device": dev,
        "n_train": len(tr), "n_val": len(va),
        "frame_overlap_train_val": sorted(set(tr) & set(va)),
        "seq_overlap_train_val": sorted({A.seq_of(x) for x in tr} & {A.seq_of(x) for x in va}),
        "clean_val_frames": sorted(x for x in va if A.seq_of(x) not in {A.seq_of(t) for t in tr}),
        "test_access": "forbidden",
    }
    jdump(os.path.join(d, "smoke.json"), res)
    print(json.dumps({"smoke": "OK", "n_train": len(tr), "n_val": len(va),
                      "seq_overlap": len(res["seq_overlap_train_val"])}, ensure_ascii=False))
    return res


# ---------------------------------------------------------------- parity
def cmd_parity(args):
    check_split_only([args.split])
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    ids = A.frame_ids(root, "dense_fog", args.split, cfg["split"]["sha256"])
    ids = ids[:getattr(args, "limit", len(ids))]
    model, wsha = A.load_model(root, cfg, dev)
    cms = []
    for fid in ids:
        x, y, m, ring = A.read_frame(root, "dense_fog", fid)
        lg = A.forward_logits(model, x, dev)
        pred = lg.argmax(0).astype(np.int64)
        cms.append(A.valid_cm(A.raw_cm(pred, y, m)))
    cms = np.stack(cms)
    if args.split == "val" and len(ids) == cfg["split"]["n_val"]:
        np.savez_compressed(os.path.join(d, "val_cm.npz"), cm=cms, ids=np.asarray(ids),
                            seq=np.asarray([A.seq_of(i) for i in ids]))
    f2 = M.f2_frame(cms).mean()
    gm = M.global_miou(cms.sum(0))
    bl = M.blank_fp_from_cm_stack(cms, 19)
    is_full_val = args.split == "val" and len(ids) == 78
    rec = {"part": "V4 parity", "split": args.split, "n_frames": len(ids),
           "seed": cfg["seed"], "weight_sha256": wsha,
           "F2": float(f2), "global": gm, "blank_sign_fp": bl,
           "expected_F2": cfg["parity"]["f2_seed42"] if is_full_val else None,
           "expected_global": cfg["parity"]["global_seed42"] if is_full_val else None,
           "expected_blank_sign_fp": cfg["parity"]["blank_sign_fp_32_frames"] if is_full_val else None,
           "tol": cfg["parity"]["tol"], "test_access": "forbidden"}
    if is_full_val:
        rec["parity_ok"] = bool(
            abs(f2 - rec["expected_F2"]) <= cfg["parity"]["tol"] and
            abs(gm - rec["expected_global"]) <= cfg["parity"]["tol"] and
            bl["fp_pixels"] == rec["expected_blank_sign_fp"] and
            bl["n_absent_frames"] == 32 and bl["frames_with_fp"] == 23
        )
    else:
        rec["parity_ok"] = None
    jdump(os.path.join(d, "parity.json"), rec)
    print(json.dumps({k: rec[k] for k in ("n_frames", "F2", "global", "parity_ok") if k in rec}, ensure_ascii=False))
    if rec["parity_ok"] is False:
        raise RuntimeError("V4 Gate0 parity failed; refusing to continue")
    return rec


def _v2b_out():
    return os.path.join(HERE, os.pardir, "salsa_v2", "outputs")


# ---------------------------------------------------------------- extract
def cmd_extract(args):
    check_split_only(args.splits)
    if set(args.splits)!={"train","val"} or args.limit is not None:
        raise ValueError("Corrected extract requires the full train/val population")
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    model, wsha = A.load_model(root, cfg, dev)
    records = []
    for split in args.splits:
        ids = A.frame_ids(root, "dense_fog", split, cfg["split"]["sha256"])
        ids = ids[:getattr(args, "limit", len(ids))]
        for fid in ids:
            x, y, m, ring = A.read_frame(root, "dense_fog", fid)
            lg = A.forward_logits(model, x, dev)
            pred = lg.argmax(0).astype(np.int64)
            recs = R.extract_candidates(fid, pred, y, m, ring, cfg)
            for r in recs:
                r["split"] = split
                win = r.pop("window")   # 存线性索引，避免 probe 重算错位
                r["window_lin"] = np.flatnonzero(win.ravel()).tolist()
                # verifier.FEATURES 使用 dist_median；旧名 range_median 会使该特征恒为 0。
                ix = np.asarray(r["region_lin"], dtype=np.int64)
                rr, cc = np.unravel_index(ix, (H,W))
                orig = lg.reshape(NC,-1)[:,ix]
                other = orig[:19].argmax(0)
                margin = orig[19] - orig[other, np.arange(len(ix))]
                r["margin_mean"] = float(margin.mean())
                r["margin_max"] = float(margin.max())
                r["dist_median"] = float(np.median(x[0].ravel()[ix]))
                r["row_span"] = int(np.ptp(rr))
                cols = np.unique(cc)
                r["col_span"] = int(W - np.diff(np.r_[cols, cols[0]+W]).max())
                r["log_area"] = float(np.log1p(r["n_echo"]))
                target = y.ravel()[ix]
                valid = (target > 0) & (target < NC)
                r["fallback_cm"] = np.bincount(other[valid]*NC+target[valid], minlength=NC*NC).reshape(NC,NC).tolist()
            records.extend(recs)
    cov = {}
    for split in args.splits:
        sub = [r for r in records if r["split"] == split]
        cov[split] = {
            "n_regions": len(sub),
            "n_pixels": sum(r["n_pixels"] for r in sub),
            "tp_sign": sum(r["tp_sign"] for r in sub),
            "fp_sign": sum(r["fp_sign"] for r in sub),
            "n_supported": sum(1 for r in sub if r["both_sides_supported"]),
        }
    jdump(os.path.join(d, "coverage.json"), {"part": "V4 coverage", "config_hash": ch,
          "weight_sha256": wsha, "by_split": cov, "test_access": "forbidden"})
    slim = [{k: v for k, v in r.items() if k != "window"} for r in records]
    jdump(os.path.join(d, "regions.json"), {"n": len(slim), "records": slim, "weight_sha256": wsha, "config_hash": ch})
    print(json.dumps({"regions": len(records), "coverage": cov}, ensure_ascii=False))
    return records


def _load_regions(d):
    return jload(os.path.join(d, "regions.json"))["records"]


# ---------------------------------------------------------------- probe
def cmd_audit_floor(args):
    d, cfg, ch = out_root(args)
    src = os.path.abspath(args.input_dir) if args.input_dir else d
    # Legacy audit always writes to corrected output directory, never to source.
    if args.input_dir and src == os.path.abspath(d):
        raise ValueError("Audit input and output must differ")
    root = A.exp_root(args.exp_root)
    ids_ref = A.frame_ids(root, "dense_fog", "val", cfg["split"]["sha256"])
    rec = jload(os.path.join(src, "regions.json"))
    parity = jload(os.path.join(src, "parity.json"))
    if not parity["parity_ok"] or parity["weight_sha256"] != cfg["model"]["sha256"]:
        raise ValueError("Wrong input checkpoint or parity not passed")
    if rec.get("weight_sha256", parity["weight_sha256"]) != cfg["model"]["sha256"]:
        raise ValueError("Candidate checkpoint mismatch")
    with np.load(os.path.join(src,"val_cm.npz"), allow_pickle=False) as z:
        ids, cms = z["ids"], z["cm"]
        if set(ids) != set(ids_ref):
            raise ValueError("Validation split mismatch")
        valid = M._valid_stack(cms)
        if (abs(float(M.f2_frame(valid).mean())-parity["F2"])>cfg["parity"]["tol"] or
                abs(M.global_miou(valid.sum(0))-parity["global"])>cfg["parity"]["tol"]):
            raise ValueError("Validation CM does not reproduce parity scores")
    result, rows = Q.audit_floor(rec["records"], cms, ids, cfg["gates"]["blank_fp_pixels_max"],
                                expected_blank=32, expected_fp=808, expected_triggers=23)
    result["input_dir"] = src
    result["input_sha256"] = {f:A.sha256(os.path.join(src,f)) for f in ("regions.json","val_cm.npz","parity.json")}
    result["config_hash"] = ch
    if src != d:
        result["legacy_source_without_region_provenance"] = "weight_sha256" not in rec
    jdump(os.path.join(d, "gate0.json"), result)
    with open(os.path.join(d, "floor_by_frame.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    jdump(os.path.join(d,"decision.md"), dict(status=result["status"] if result["status"]=="COVERAGE_LIMIT" else "INCONCLUSIVE",test_access="forbidden"))
    print(json.dumps(dict(output_dir=d, **result), ensure_ascii=False))
    return result


def require_gate(d):
    gate = jload(os.path.join(d,"gate0.json"))
    if gate["status"] != "CONTINUE" or os.path.abspath(gate["input_dir"]) != os.path.abspath(d):
        raise ValueError("Current corrected run has no passing coverage gate")
    for f, h in gate["input_sha256"].items():
        if A.sha256(os.path.join(d,f)) != h:
            raise ValueError(f"Gate source changed: {f}")
    return gate


def cmd_probe(args):
    if args.phase == "coverage":
        return cmd_audit_floor(args)
    if args.phase != "interventions":
        raise ValueError(f"unknown phase {args.phase}")
    check_split_only(args.splits)
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    require_gate(d)
    if set(args.splits)!={"train","val"} or args.limit is not None:
        raise ValueError("Corrected interventions require full train/val")
    root = A.exp_root(args.exp_root)
    model, wsha = A.load_model(root, cfg, dev)
    regions = _load_regions(d)
    bins = cfg["intervention"]["distance_bins"]
    salt = cfg["intervention"]["random_seed_salt"]
    out = []
    frame_cache = {}   # 同一帧的 x/y/m/ring/logits 只读一次、只前向一次
    t0 = time.time()
    n_skipped = 0
    lim = getattr(args, "limit", None)
    n_done = 0
    for idx, r in enumerate(regions):
        if lim is not None and n_done >= int(lim):
            break
        if r["split"] not in args.splits:
            continue
        # 无双侧支持的区域回退原预测、不产生机制证据；跳过昂贵前向并如实计数
        if not r.get("both_sides_supported", False):
            n_skipped += 1
            continue
        n_done += 1
        fid = r["frame_id"]
        if fid not in frame_cache:
            fx, fy, fm, fring = A.read_frame(root, "dense_fog", fid)
            flg = A.forward_logits(model, fx, dev)
            frame_cache.clear()
            frame_cache[fid] = (fx, fy, fm, fring, flg)
        x, y, m, ring, lg0 = frame_cache[fid]
        # 直接用 extract 落盘的线性索引还原，避免重算连通域导致候选错位
        reg_mask = np.zeros((H, W), dtype=bool)
        reg_mask.ravel()[np.asarray(r["region_lin"], dtype=np.int64)] = True
        win = np.zeros((H, W), dtype=bool)
        win.ravel()[np.asarray(r["window_lin"], dtype=np.int64)] = True
        views = I.make_views(x, m, ring, win, reg_mask)
        if views is None:
            raise ValueError(f"Supported candidate has no two views: {fid}/{r['region_id']}")
        buckets = I.distance_buckets(x[0], bins)
        row = {"region_id": r["region_id"], "frame_id": fid, "seq": A.seq_of(fid),
               "status": "ok", "split": r["split"], "supported": True,
               "region_lin": r["region_lin"], "window_lin": r["window_lin"]}
        for direction, key in (("odd_deleted", "a"), ("even_deleted", "b")):
            vx, vm = views[f"view_{key}"]
            lgv = A.forward_logits(model, vx, dev)
            q = views[f"Q_{key}"]
            row[f"{direction}_orig_margin"] = I.margin_stats(lg0, q, 19)
            row[f"{direction}_interv_margin"] = I.margin_stats(lgv, q, 19)
            row[f"{direction}_n_delete"] = int(views[f"del_{key}"].sum())
            n_rep = int(cfg["intervention"]["n_random_repeats"])
            rep_margins, rep_win, rep_ov, rep_deg, rep_n = [], [], [], [], []
            for rep in range(n_rep):
                rnd_d, ov, deg = I.matched_random_delete(
                    x[0], m, q, views[f"del_{key}"], buckets,
                    I.stable_seed(fid, r["region_id"], direction, rep, salt), win, region_mask=reg_mask)
                vxr = np.asarray(x, dtype=np.float32).copy()
                vxr[:, rnd_d] = 0.0
                # 随机对照读出同一 Q：Q 未被删；W 外不变
                lgr = A.forward_logits(model, vxr, dev)
                sm = I.margin_stats(lgr, q, 19)
                if sm is None:
                    raise ValueError("Missing anchors in random control")
                rep_margins.append(sm["mean"])
                rep_win.append(sm["win_frac"])
                rep_ov.append(ov); rep_deg.append(deg); rep_n.append(int(rnd_d.sum()))
            # 重复均值；不可挑最差的一次
            row[f"{direction}_random_margin"] = {"mean": float(np.mean(rep_margins)),
                                                  "win_frac": float(np.mean(rep_win)), "n": int(q.sum())}
            row[f"{direction}_random_overlap"] = float(np.mean(rep_ov))
            row[f"{direction}_random_degenerate"] = any(rep_deg)
            row[f"{direction}_n_random_delete"] = float(np.mean(rep_n))
            row[f"{direction}_n_random_repeats"] = n_rep
            row[f"{direction}_random_degenerate_repeats"] = [bool(x) for x in rep_deg]
            row[f"{direction}_random_replicates"] = [dict(mean=float(v),win_frac=float(w),overlap=int(o),degenerate=bool(g),n_delete=int(n)) for v,w,o,g,n in zip(rep_margins,rep_win,rep_ov,rep_deg,rep_n)]
        out.append(row)
    jdump(os.path.join(d, "interventions.json"), {"part": "V4 interventions",
          "n": len(out), "n_skipped_unsupported": n_skipped,
          "seconds": float(time.time() - t0), "weight_sha256": wsha,
          "regions_sha256": A.sha256(os.path.join(d,"regions.json")),
          "control_version": "joint_region_distance_v2", "rows": out})
    print(json.dumps({"interventions": len(out), "skipped_unsupported": n_skipped,
                      "seconds": round(time.time() - t0, 2)}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- fit-verifier
def load_verified_features(d,cfg):
    regions = _load_regions(d)
    inter = jload(os.path.join(d,"interventions.json"))
    if (inter["control_version"] != "joint_region_distance_v2" or
        inter["weight_sha256"] != cfg["model"]["sha256"] or
        inter["regions_sha256"] != A.sha256(os.path.join(d,"regions.json"))):
        raise ValueError("Unsupported/stale intervention cache")
    return regions, Q.add_features(regions, inter["rows"])


def cmd_fit_verifier(args):
    if args.split != "train":
        raise ValueError("Verifier only fits train")
    d,cfg,_ = out_root(args)
    require_gate(d)
    regions, rows = load_verified_features(d,cfg)
    # Any degenerate comparison must retain its original prediction in all arms.
    scored_keys={Q.key(r) for r in rows}
    with np.load(os.path.join(d,"val_cm.npz"),allow_pickle=False) as z:
        effective, _ = Q.audit_floor([dict(r,both_sides_supported=Q.key(r) in scored_keys) for r in regions],
                                     z["cm"],z["ids"],cfg["gates"]["blank_fp_pixels_max"],
                                     expected_blank=32,expected_fp=808,expected_triggers=23)
    effective["n_comparable_regions"] = len(rows)
    jdump(os.path.join(d,"effective_floor.json"),effective)
    if effective["status"]=="COVERAGE_LIMIT":
        jdump(os.path.join(d,"calibration.json"),dict(status="COVERAGE_LIMIT",test_access="forbidden"))
        return
    tr = [r for r in rows if r["split"]=="train" and r["n_valid_sup"]>0]
    for r in tr:
        r["seq"] = A.seq_of(r["frame_id"])
    total = sum(r["tp_sign"] for r in regions if r["split"]=="train")
    tp = np.asarray([r["tp_sign"] for r in tr])
    fallback = total - int(tp.sum())
    try:
        folds = V.choose_folds(tr)
        states = {}
        scores = {}
        for name in V.FEATURES:
            oof = V.group_oof(tr,name,folds)
            threshold = V.threshold_for_recall(oof,tp,cfg["gates"]["sign_recall_floor_ratio"],fallback)
            states[name] = dict(model=V.fit(tr,name),threshold=threshold,
                                oof_retention=float((fallback+tp[oof>=threshold].sum())/total))
            scores[name] = oof.tolist()
    except ValueError as error:
        jdump(os.path.join(d,"calibration.json"),dict(status="CALIBRATION_UNSUPPORTED",reason=str(error),
                                                     test_access="forbidden"))
        return
    jdump(os.path.join(d,"calibration.json"),dict(status="OK",n_fit_rows=len(tr),total_train_tp=total,
               fallback_tp=fallback,scored_tp=int(tp.sum()),models=states,
               rng_note="verifier OOF; backbone train-in",folds=[
                   dict(train=sorted({tr[i]["seq"] for i in a}),held_out=sorted({tr[i]["seq"] for i in b}),
                        n_held=len(b)) for a,b in folds],
               keys=[Q.key(r) for r in tr],oof_scores=scores,
               regions_sha256=A.sha256(os.path.join(d,"regions.json")),
               interventions_sha256=A.sha256(os.path.join(d,"interventions.json")),
               test_access="forbidden"))


def cmd_val_report(args):
    if args.split != "val":
        raise ValueError("Only val report supported")
    d,cfg,_ = out_root(args)
    require_gate(d)
    cal = jload(os.path.join(d,"calibration.json"))
    if cal["status"] != "OK":
        jdump(os.path.join(d,"val_report.json"),dict(status=cal["status"],test_access="forbidden"))
        return
    regions, rows = load_verified_features(d,cfg)
    for name in ("regions","interventions"):
        if cal[name+"_sha256"] != A.sha256(os.path.join(d,name+".json")):
            raise ValueError("Calibration inputs changed")
    rows = [r for r in rows if r["split"]=="val"]
    with np.load(os.path.join(d,"val_cm.npz"),allow_pickle=False) as z:
        base,ids,seq=z["cm"].astype(np.int64),z["ids"],z["seq"]
    baseline=Q.measure(base)
    points={}
    cm_arms={"V2b":base}
    scores={}
    for name,entry in cal["models"].items():
        score=V.predict(entry["model"],rows)
        scores[name]=score
        cm=Q.apply_rejections(base,ids,rows,score,entry["threshold"])
        cm_arms[name]=cm
        points[name]=dict(threshold=entry["threshold"],**Q.measure(cm))
    beam=points["Beam"]
    gates=cfg["gates"]
    target=beam["sign_recall"]
    # Descriptive frontier: exact attainable thresholds using candidate TP/FP counts.
    # No val threshold is used for the deployed frozen operating point.
    original_tp=int(base[:,19,19].sum())
    blank={str(fid) for fid,cm in zip(ids,base) if cm[:,19].sum()==0}
    frontier={}
    for name,score in scores.items():
        order=np.argsort(score)
        tp=original_tp
        fp=baseline["blank_sign_fp"]["fp_pixels"]
        best=dict(fp_pixels=fp,recall=baseline["sign_recall"],threshold=0.0)
        j=0
        gt=int(base[:,:,19].sum())
        while j<len(order):
            k=j+1
            while k<len(order) and score[order[k]]==score[order[j]]:
                k+=1
            for i in order[j:k]:
                r=rows[i]
                tp-=r["tp_sign"]
                if r["frame_id"] in blank:
                    fp-=r["fp_sign"]
            recall=tp/gt
            if recall>=target and fp<=best["fp_pixels"]:
                best=dict(fp_pixels=int(fp),recall=recall,threshold=float(np.nextafter(score[order[j]],np.inf)))
            j=k
        frontier[name]=best
    ci={name:Q.sequence_ci(cm_arms["Beam"],cm_arms[name],seq) for name in ("Base","Random")}
    good=(beam["sign_recall"] >= gates["sign_recall_floor_ratio"]*baseline["sign_recall"]
          and beam["blank_sign_fp"]["fp_pixels"] <= gates["blank_fp_pixels_max"]
          and all(beam[k]>=baseline[k]-gates["miou_drop_tolerance"] for k in ("F2","global_miou")))
    better=all(beam["blank_sign_fp"]["fp_pixels"]<frontier[n]["fp_pixels"] for n in ("Base","Random"))
    # LOSO: check absolute FP-rate advantage on the same remaining blank frames.
    loso={}
    for n in ("Base","Random"):
        loo=[]
        for group in sorted(set(seq)):
            keep=seq!=group
            bb=Q.measure(cm_arms["Beam"][keep])
            cc=Q.measure(cm_arms[n][keep])
            if bb["blank_sign_fp"]["n_absent_frames"]:
                loo.append(dict(seq=str(group),fp_delta=bb["blank_sign_fp"]["fp_pixels"]-cc["blank_sign_fp"]["fp_pixels"],
                                recall_delta=bb["sign_recall"]-cc["sign_recall"] if bb["sign_recall"] is not None else None))
        loso[n]=loo
    stable=all(ci[n]["fp_per_blank_frame"]["ci95"] is not None and
               ci[n]["fp_per_blank_frame"]["ci95"][1]<0 and
               points[n]["sign_recall"]<=beam["sign_recall"]+1e-12 and
               all(row["fp_delta"]<=0 for row in loso[n]) for n in ("Base","Random"))
    status="NO_GO" if not(good and better) else ("GO_TO_FROZEN_REPLICATION" if stable else "INCONCLUSIVE")
    np.savez_compressed(os.path.join(d,"val_cm_by_arm.npz"),ids=ids,seq=seq,**cm_arms)
    jdump(os.path.join(d,"val_report.json"),dict(status=status,baseline=baseline,operating_points=points,
             frontier_at_beam_recall=frontier,sequence_CI=ci,loso=loso,all_hard_gates=bool(good),
             strict_better_frontier=bool(better),seq_stable=bool(stable),test_access="forbidden"))


# ---------------------------------------------------------------- pack
def cmd_pack(args):
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    wsha = cfg["model"]["sha256"]
    code_files = ["tests/test_v4_repairs.py", "review.py", "main.py", "adapter.py", "regions.py", "intervene.py",
                  "verifier.py", "metrics.py", "config.json",
                  "seal_directions21_22.py", "tests/test_v4.py", "run_v4_all.ps1"]
    code_sha = {f: A.sha256(os.path.join(HERE, f)) for f in code_files}
    mf = {"part": "V4 manifest", "config_hash": ch, "config": cfg,
          "weight_sha256": wsha, "exp_root": root,
          "code_sha256": code_sha,
          "dependencies": {"python": sys.version.split()[0]},
          "test_access": "forbidden",
          "files": sorted(os.listdir(d))}
    jdump(os.path.join(d, "manifest.json"), mf)
    gate=jload(os.path.join(d,"gate0.json"))
    status=gate["status"]
    if status=="CONTINUE":
        report_path=os.path.join(d,"val_report.json")
        status=jload(report_path)["status"] if os.path.isfile(report_path) else "INCONCLUSIVE"
    decision=dict(part="V4 decision", status=status, test_access="forbidden",
                  note="No automatic student training or test.")
    jdump(os.path.join(d, "decision.md"), decision)
    print(json.dumps({"packed": d, "status": decision["status"]}, ensure_ascii=False))


COMMANDS = {
    "smoke": cmd_smoke, "parity": cmd_parity, "extract": cmd_extract,
    "audit-floor": cmd_audit_floor,
    "probe": cmd_probe, "fit-verifier": cmd_fit_verifier,
    "val-report": cmd_val_report, "pack": cmd_pack,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--config", default=None)
    ap.add_argument("--exp-root", default=None)
    ap.add_argument("--input-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="val")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--phase", default="coverage")
    args = ap.parse_args(argv)
    if args.seed != 42:
        raise ValueError("V4 v1 only seed 42")
    check_split_only([args.split, *args.splits])
    try:
        COMMANDS[args.command](args)
    except (ValueError, KeyError, OSError) as error:
        if args.command == "audit-floor":
            d, _, _ = out_root(args)
            result = dict(status="AUDIT_BLOCKED", reason=str(error), test_access="forbidden")
            jdump(os.path.join(d,"gate0.json"),result)
            jdump(os.path.join(d,"decision.md"),result)
        raise


if __name__ == "__main__":
    main()
