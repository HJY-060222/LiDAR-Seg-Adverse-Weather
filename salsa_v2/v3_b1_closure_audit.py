# -*- coding: utf-8 -*-
"""Direction 22 closure audit: read-only consistency and red-line checks.

This script never trains, never infers, and never touches test data.
It validates that the existing dense_fog train/val artifacts are mutually
consistent and that the recipe stopped at the pre-registered NO_GO gate.
"""
import os
import sys
import json
import argparse
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
V3ROOT = os.path.join(OUT, "v3_pilot_s42")
FTROOT = os.path.join(OUT, "v2b_final_test")
TOL = 1e-8


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def split_path(weather="dense_fog"):
    root = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
    return os.path.join(root, "02_processed", "splits", f"{weather}_split.json")


def cm_path(arm, seed=42):
    if arm == "full_lovasz_v2b":
        return os.path.join(OUT, f"v2b_seed{seed}", f"val_cm_full_lovasz_v2b_s{seed}.npz")
    if arm == "full_lovasz_all_s42":
        return os.path.join(V3ROOT, "val_cm_full_lovasz_all_s42.npz")
    if arm in ("undiluted_maxp", "denom_only", "volume_only", "B1_full"):
        return os.path.join(B1ROOT, f"val_cm_{arm}_s{seed}.npz")
    return os.path.join(OUT, f"val_cm_{arm}_s{seed}.npz")


def required_sources():
    return {
        "summary": os.path.join(B1ROOT, "summary.json"),
        "equal_recall": os.path.join(B1ROOT, "equal_recall_val.json"),
        "extras": os.path.join(B1ROOT, "v3_b1_extras.json"),
        "step0": os.path.join(B1ROOT, "step0_calibration.json"),
        "timing": os.path.join(B1ROOT, "timing", "timing_B1_full_s42.json"),
        "fit_undiluted": os.path.join(B1ROOT, "undiluted_maxp_s42", "fit_undiluted_maxp_s42_s42.json"),
        "fit_b1": os.path.join(B1ROOT, "B1_full_s42", "fit_B1_full_s42_s42.json"),
        "eval_undiluted": os.path.join(B1ROOT, "eval_undiluted_maxp_s42.json"),
        "eval_b1": os.path.join(B1ROOT, "eval_B1_full_s42.json"),
        "v3_compare": os.path.join(V3ROOT, "v3_pilot_s42_compare.json"),
        "khs": os.path.join(V3ROOT, "khs_decomposition_val.json"),
        "b2": os.path.join(V3ROOT, "b2_label20_prereq.json"),
        "pareto": os.path.join(V3ROOT, "equal_recall_pareto_val.json"),
        "v2b_final": os.path.join(FTROOT, "v2b_final_test_summary.json"),
    }


def find_forbidden_paths():
    """B1 recipe expansion and CENet must not have been started."""
    forbidden = []
    b1_tokens = ("seed123", "seed2024", "denom_only", "volume_only")
    # Seed expansion / decomposition arms are forbidden only inside the B1 pilot tree.
    # Earlier V2/V2b seed123/2024 artifacts are legitimate prior evidence and must not be flagged.
    if os.path.isdir(B1ROOT):
        for root, dirs, files in os.walk(B1ROOT):
            for name in dirs + files:
                low = name.lower()
                if any(tok in low for tok in b1_tokens):
                    forbidden.append(os.path.relpath(os.path.join(root, name), OUT))
    # CENet must not have been started anywhere under the shared outputs tree.
    if os.path.isdir(OUT):
        for name in os.listdir(OUT):
            if "cenet" in name.lower():
                forbidden.append(os.path.relpath(os.path.join(OUT, name), OUT))
    return sorted(set(forbidden))


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def audit_sources(src=None):
    """Return audit dict. src maps logical names to file paths."""
    src = dict(src or required_sources())
    missing = [k for k, p in src.items() if not os.path.isfile(p)]
    forbidden = find_forbidden_paths()
    checks = {}

    if missing:
        checks["required_files"] = False
        return dict(
            part="方向二十二闭环审计",
            all_pass=False,
            missing=missing,
            forbidden_paths=forbidden,
            checks=checks,
            hashes={},
            numeric={},
            decisions={},
        )

    checks["required_files"] = True
    data = {k: load_json(p) for k, p in src.items()}
    summary = data["summary"]
    eq = data["equal_recall"]
    extras = data["extras"]
    step0 = data["step0"]
    v2b_final = data["v2b_final"]

    decisions = {
        "b1_decision": summary.get("overall"),
        "b1_strict_all_pass": bool(summary.get("strict", {}).get("all_pass")),
        "v2b_decision": v2b_final.get("verdict", {}).get("decision"),
        "v2b_all_passed": bool(v2b_final.get("verdict", {}).get("all_passed")),
        "b2_status": extras.get("notes", {}).get("b2", {}).get("status"),
        "simple_control_pass": bool(eq.get("comparisons", {})
                                    .get("B1_full_raw_vs_simple_frontier", {})
                                    .get("pass_simple_control")),
        "three_seed_status": summary.get("three_seed_status"),
        "cross_backbone_status": summary.get("cross_backbone_status"),
        "test_access": summary.get("test_access"),
    }

    checks["b1_no_go"] = (
        decisions["b1_decision"] == "NO_GO_SEED42" and
        decisions["b1_strict_all_pass"] is False
    )
    checks["v2b_pass"] = (
        decisions["v2b_decision"] == "PASS_BEYOND_SALSA_V2B" and
        decisions["v2b_all_passed"] is True
    )
    checks["simple_control_failed"] = decisions["simple_control_pass"] is False
    checks["b2_no_go"] = decisions["b2_status"] == "NO-GO"
    checks["no_seed_expansion"] = (
        str(decisions["three_seed_status"]).startswith("NOT_STARTED")
    )
    checks["no_cross_backbone"] = (
        str(decisions["cross_backbone_status"]).startswith("NOT_STARTED")
    )
    checks["no_test_access"] = (
        str(decisions["test_access"]).lower().startswith("forbidden")
    )
    checks["no_forbidden_artifacts"] = len(forbidden) == 0

    cfg_sha = sha256_file(src["step0"])
    eq_sha = sha256_file(src["equal_recall"])
    split = split_path()
    split_sha = sha256_file(split) if os.path.isfile(split) else None
    hashes = {
        "step0_sha256": cfg_sha,
        "equal_recall_sha256": eq_sha,
        "split_sha256": split_sha,
        "source_sha256": {k: sha256_file(p) for k, p in src.items()},
    }

    hash_checks = {
        "summary_eq_hash": summary.get("provenance", {}).get("equal_recall_sha256") == eq_sha,
        "extras_eq_hash": extras.get("provenance", {}).get("equal_recall_sha256") == eq_sha,
        "summary_split_hash": summary.get("provenance", {}).get("split_sha256") == split_sha,
        "extras_split_hash": extras.get("provenance", {}).get("split_sha256") == split_sha,
    }
    for key, fit_key, eval_key in (
        ("undiluted_maxp", "fit_undiluted", "eval_undiluted"),
        ("B1_full", "fit_b1", "eval_b1"),
    ):
        fit = data[fit_key]
        ev = data[eval_key]
        hash_checks[f"{key}_cfg_hash"] = fit.get("cfg_sha256") == cfg_sha
        hash_checks[f"{key}_weight_hash"] = fit.get("weight_sha256") == ev.get("weight_sha256")
        cm_rel = cm_path(key, 42)
        expected = summary.get("provenance", {}).get("cm_sha", {}).get(key)
        hash_checks[f"{key}_cm_hash"] = (
            os.path.isfile(cm_rel) and expected == sha256_file(cm_rel)
        )
        hash_checks[f"{key}_test_forbidden"] = (
            str(fit.get("protocol", {}).get("test_access", "")).lower().startswith("forbidden")
        )
    checks.update(hash_checks)

    raw = summary.get("raw_argmax_table", {})
    cand = raw.get("B1_full", {})
    cmp_info = eq.get("comparisons", {}).get("B1_full_raw_vs_simple_frontier", {}).get("candidate", {})
    sym = extras.get("symmetric_attribution", {})
    numeric = {
        "b1_fp_summary": cand.get("sign_fp_px"),
        "b1_fp_equal": cmp_info.get("sign_fp_px"),
        "b1_recall_summary": cand.get("sign", {}).get("recall_pos"),
        "b1_recall_equal": cmp_info.get("sign_recall_pos"),
        "v2b_delta_summary": summary.get("delta_vs_ce", {})
                                  .get("full_lovasz_v2b", {}).get("delta_F2"),
        "v2b_delta_symmetric": sym.get("CE_to_V2b_s42", {}).get("mean_dF"),
        "b1_delta_summary": summary.get("delta_vs_ce", {}).get("B1_full", {}).get("delta_F2"),
        "b1_delta_gate": bool(summary.get("strict", {}).get("checks", {})
                               .get("delta_F_ge_0.030")),
        "step0_lambda_d": step0.get("lambda_d"),
        "step0_lambda_v": step0.get("lambda_v"),
    }
    numeric_checks = {
        "b1_fp_match": close(numeric["b1_fp_summary"], numeric["b1_fp_equal"], 1e-6),
        "b1_recall_match": close(numeric["b1_recall_summary"], numeric["b1_recall_equal"]),
        "v2b_delta_match": close(numeric["v2b_delta_summary"], numeric["v2b_delta_symmetric"]),
        "b1_delta_gate_consistent": (
            numeric["b1_delta_gate"] == (numeric["b1_delta_summary"] >= 0.030)
        ),
    }
    checks.update(numeric_checks)

    return dict(
        part="方向二十二闭环审计（只读，未访问 test）",
        all_pass=bool(all(checks.values())),
        missing=[],
        forbidden_paths=forbidden,
        checks=checks,
        hashes=hashes,
        numeric=numeric,
        decisions=decisions,
        step0=dict(
            seed=step0.get("seed"),
            weather=step0.get("weather"),
            batch=step0.get("batch"),
            used_frames=step0.get("used_frames"),
            temperature=step0.get("temperature"),
            median_logit_grad_frobenius=step0.get("median_logit_grad_frobenius"),
            lambda_d=step0.get("lambda_d"),
            lambda_v=step0.get("lambda_v"),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(OUT, "direction22_closure"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    result = audit_sources()
    path = os.path.join(a.out_dir, "direction22_closure_audit.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(audit=path, all_pass=result["all_pass"],
                          failed=[k for k, v in result["checks"].items() if not v]),
                     ensure_ascii=False, indent=2))
    return 0 if result["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
