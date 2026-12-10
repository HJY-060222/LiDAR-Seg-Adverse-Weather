"""CPU-only coverage and exact candidate-level confusion accounting."""
import numpy as np
import metrics as M


def audit_floor(records, cms, ids, max_fp=150, expected_blank=None, expected_fp=None,
                expected_triggers=None):
    cms = np.asarray(cms)
    ids = [str(i) for i in ids]
    if cms.shape != (len(ids), 20, 20) or len(set(ids)) != len(ids):
        raise ValueError("Unaligned or duplicate validation frames")
    if not np.isfinite(cms).all() or np.any(cms < 0) or np.any(cms != np.floor(cms)):
        raise ValueError("Invalid confusion counts")
    cms = M._valid_stack(cms).astype(np.int64)
    if any(r["split"] not in ("train","val") for r in records):
        raise ValueError("Unexpected split in candidate records")
    grouped = {fid: [] for fid in ids}
    keys = set()
    for r in records:
        if r["split"] != "val":
            continue
        fid = r["frame_id"]
        key = (fid, r["region_id"])
        if fid not in grouped or key in keys:
            raise ValueError(f"Unknown or duplicate val candidate: {key}")
        keys.add(key)
        grouped[fid].append(r)
    rows = []
    for fid, cm in zip(ids, cms):
        gt, tp = int(cm[:, 19].sum()), int(cm[19, 19])
        fp = int(cm[19].sum()) - tp
        rr = grouped[fid]
        used = set()
        for r in rr:
            ix = r["region_lin"]
            if len(set(ix)) != len(ix) or used.intersection(ix) or any(i < 0 or i >= 64*2048 for i in ix):
                raise ValueError(f"Invalid candidate indices in {fid}")
            used.update(ix)
            if len(ix) != r["n_pixels"] or r["tp_sign"] + r["fp_sign"] != r["n_valid_sup"]:
                raise ValueError(f"Invalid candidate counts in {fid}")
        if sum(r["tp_sign"] for r in rr) != tp or sum(r["fp_sign"] for r in rr) != fp:
            raise ValueError(f"Candidate/CM TP or FP mismatch in {fid}")
        u = sum(r["fp_sign"] for r in rr if not r["both_sides_supported"])
        rows.append(dict(frame_id=fid, gt_sign=gt, tp_sign=tp, fp_sign=fp,
                         absent=gt == 0, unsupported_fp=u, supported_fp=fp-u))
    blank = [r for r in rows if r["absent"]]
    totals = (len(blank), sum(r["fp_sign"] for r in blank), sum(r["fp_sign"] > 0 for r in blank))
    for got, want in zip(totals, (expected_blank, expected_fp, expected_triggers)):
        if want is not None and got != want:
            raise ValueError(f"Baseline population mismatch: {got} != {want}")
    u = sum(r["unsupported_fp"] for r in blank)
    supported = totals[1] - u
    return dict(status="COVERAGE_LIMIT" if u > max_fp else "CONTINUE",
                max_fp=max_fp, n_absent_frames=totals[0], blank_fp_pixels=totals[1],
                frames_with_fp=totals[2], unsupported_fp_pixels=u,
                supported_fp_pixels=supported,
                required_fraction_removed=(max(0, totals[1]-max_fp)/supported if supported else None),
                test_access="forbidden"), rows


def key(r):
    return r["split"], r["frame_id"], r["region_id"]


def add_features(regions, interventions):
    """Only complete, actually supported candidates get verifier features."""
    imap = {}
    for it in interventions:
        k = key(it)
        if k in imap:
            raise ValueError(f"Duplicate intervention {k}")
        imap[k] = it
    eligible = []
    for original in regions:
        r = dict(original)
        it = imap.get(key(r))
        if not r["both_sides_supported"]:
            continue
        if it is None or it["status"] != "ok":
            raise ValueError(f"Missing supported intervention: {key(r)}")
        if it.get("region_lin") != r["region_lin"] or it.get("window_lin") != r["window_lin"]:
            raise ValueError(f"Intervention geometry mismatch: {key(r)}")
        # At least one nonidentical random draw in each direction is required
        # for comparing genuine ring structure with random deletion.
        if any(all(it[f"{d}_random_degenerate_repeats"]) for d in ("odd_deleted", "even_deleted")):
            continue
        for kind, tag in (("interv", "beam"), ("random", "rnd")):
            delta = [it[f"{d}_{kind}_margin"]["mean"] - it[f"{d}_orig_margin"]["mean"]
                     for d in ("odd_deleted", "even_deleted")]
            r[f"{tag}_delta_mean"] = sum(delta)/2
            r[f"{tag}_delta_min"] = min(delta)
            r[f"{tag}_absdiff"] = abs(delta[0]-delta[1])
        eligible.append(r)
    return eligible


def apply_rejections(base, ids, rows, scores, threshold):
    """Exact CM change using precomputed histograms of each candidate's runner-up."""
    cm = np.asarray(base, dtype=np.int64).copy()
    idx = {str(fid): i for i, fid in enumerate(ids)}
    for r, score in zip(rows, scores, strict=True):
        if score >= threshold:
            continue
        c = cm[idx[r["frame_id"]]]
        replacement = np.asarray(r["fallback_cm"], dtype=np.int64)
        if replacement.shape != (20,20) or replacement[19].any() or replacement[:,0].any():
            raise ValueError("Invalid fallback confusion matrix")
        if (replacement[ :,19].sum() != r["tp_sign"] or
            replacement.sum() - replacement[:,19].sum() != r["fp_sign"]):
            raise ValueError("Fallback support disagrees with region counts")
        c[19] -= replacement.sum(0)
        c += replacement
        if np.any(c < 0):
            raise ValueError("Overlapping candidates or inconsistent fallback counts")
    if not np.array_equal(cm.sum(1), np.asarray(base).sum(1)):
        raise ValueError("Ground truth support changed")
    return cm


def measure(cm):
    total=cm.sum(0)
    ious=M.per_class_iou(total)
    return dict(F2=float(M.f2_frame(cm).mean()), global_miou=M.global_miou(cm.sum(0)),
                sign_recall=M.sign_recall_from_cm_stack(cm)["recall"],
                blank_sign_fp=M.blank_fp_from_cm_stack(cm, 19),
                truck_iou=M.per_class_iou(cm.sum(0))[4],
                trunk_iou=ious[16], per_class_iou=ious,
                per_class_counts={c:dict(tp=int(total[c,c]),fp=int(total[c].sum()-total[c,c]),
                                       fn=int(total[:,c].sum()-total[c,c])) for c in range(1,20)})


def sequence_ci(a, b, groups):
    """Beam minus control FP per blank frame; recall gap per sign true point."""
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    gt = a[:,:,19].sum(1)
    if not np.array_equal(gt,b[:,:,19].sum(1)):
        raise ValueError("GT mismatch")
    blank = gt == 0
    fp_change = (a[:,19,:].sum(1)-b[:,19,:].sum(1))*blank
    tp_change = a[:,19,19]-b[:,19,19]
    rng = np.random.default_rng(20261209)
    picks = rng.integers(inv.max()+1,size=(10000,inv.max()+1))
    def ci(numer,denom):
        n = np.bincount(inv,weights=numer)[picks].sum(1)
        d = np.bincount(inv,weights=denom)[picks].sum(1)
        valid=d>0
        return dict(ci95=np.quantile(n[valid]/d[valid],[.025,.975]).tolist() if valid.any() else None,
                    zero_denominator_fraction=float((~valid).mean()))
    return dict(fp_per_blank_frame=ci(fp_change,blank), recall=ci(tp_change,gt))
