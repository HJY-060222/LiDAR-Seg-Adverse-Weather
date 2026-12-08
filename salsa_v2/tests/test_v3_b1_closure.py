# -*- coding: utf-8 -*-
"""Direction-22 closure package tests: read-only, no GPU, no test access."""
import os
import sys
import csv
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import v3_b1_closure_audit as AUD
import v3_b1_closure_report as REP


class TestClosureAudit(unittest.TestCase):
    def test_01_close_helper(self):
        self.assertTrue(AUD.close(1.0, 1.0 + 1e-10))
        self.assertFalse(AUD.close(1.0, 1.0 + 1e-4))
        self.assertTrue(AUD.close(None, None))
        self.assertFalse(AUD.close(None, 0.0))

    def test_02_missing_sources_fail_closed(self):
        r = AUD.audit_sources({"summary": "does-not-exist.json"})
        self.assertFalse(r["all_pass"])
        self.assertEqual(r["missing"], ["summary"])
        self.assertFalse(r["checks"]["required_files"])

    def test_03_forbidden_paths_detected(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "outputs")
            b1 = os.path.join(out, "v3_b1_s42")
            os.makedirs(os.path.join(b1, "seed123_extra"), exist_ok=True)
            os.makedirs(os.path.join(b1, "B1_full_s42"), exist_ok=True)
            os.makedirs(os.path.join(out, "cenet_probe"), exist_ok=True)
            with mock.patch.object(AUD, "OUT", out), mock.patch.object(AUD, "B1ROOT", b1):
                bad = AUD.find_forbidden_paths()
        self.assertTrue(any("seed123" in p for p in bad))
        self.assertTrue(any("cenet" in p for p in bad))
        self.assertFalse(any("B1_full_s42" in p for p in bad))

    def test_04_split_path_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"EXP_ROOT": td}):
                p = AUD.split_path("dense_fog")
        self.assertTrue(p.endswith(os.path.join("02_processed", "splits", "dense_fog_split.json")))


class TestClosureReport(unittest.TestCase):
    def test_05_gate_rows_status_and_labels(self):
        strict = {"checks": {"delta_F_ge_0.030": False, "truck_iou_ge_ce": True,
                             "sign_fp_le_150": False, "pred0_frac_le_1e-4": True,
                             "sign_recall_ge_95pct_v2b": True,
                             "sign_iou_and_recall_gt_ce": True,
                             "simple_control_frontier": False},
                  "thresholds": {"delta_F": 0.03}}
        rows = REP.build_gate_rows({"strict": strict})
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["status"] for r in rows].count("FAIL"), 3)
        self.assertEqual(rows[0]["label"], "逐帧 ΔF ≥ +0.030")
        self.assertEqual(rows[0]["threshold"], 0.03)

    def test_06_evidence_rows_use_full_precision(self):
        summary = {
            "raw_argmax_table": {
                "full_v2": {"F2_mean": 0.30148, "global_miou": 0.30224, "excl_sign": 0.31752,
                            "truck": {"iou": 0.12258}, "sign": {"iou": 0.05789, "recall_pos": 0.0605},
                            "sign_fp_px": 59, "trunk_fp_px": 659, "pred0_frac": None},
                "B1_full": {"F2_mean": 0.328432, "global_miou": 0.31611, "excl_sign": 0.31985,
                            "truck": {"iou": 0.08222}, "sign": {"iou": 0.25639, "recall_pos": 0.3385788449},
                            "sign_fp_px": 844, "trunk_fp_px": 1409, "pred0_frac": 0.0},
            },
            "delta_vs_ce": {
                "full_v2": {"delta_F2": 0.0},
                "B1_full": {"delta_F2": 0.026951},
            },
        }
        rows = REP.build_evidence_rows(summary)
        self.assertEqual([r["arm"] for r in rows], ["full_v2", "B1_full"])
        self.assertEqual(rows[1]["delta_F"], "0.02695")
        self.assertEqual(rows[1]["sign_recall"], "0.3386")
        self.assertEqual(rows[1]["pred0"], "0.000000")
        self.assertEqual(rows[0]["pred0"], "n/a")

    def test_07_build_bundle_refuses_failed_audit(self):
        with self.assertRaisesRegex(RuntimeError, "closure audit failed"):
            REP.build_bundle(audit={"all_pass": False, "checks": {"required_files": False}})

    def test_08_csv_writer_uses_bom(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "gate.csv")
            REP.write_csv(p, ["gate", "status"], [{"gate": "g1", "status": "PASS"}])
            with open(p, "rb") as fh:
                head = fh.read(3)
            self.assertEqual(head, b"\xef\xbb\xbf")
            with open(p, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]["gate"], "g1")

    def test_09_render_contains_claim_boundary(self):
        bundle = {
            "closure_status": "LOGIC_CLOSED_FOR_PAPER",
            "decisions": {"v2b": "PASS", "b1": "NO_GO_SEED42", "b2": "NO-GO",
                          "recipe_closed": True, "seed_expansion": "NOT_STARTED",
                          "cross_backbone": "NOT_STARTED", "test_access": "forbidden"},
            "strong_baseline": {"decision": "PASS", "dense_fog_f2": 0.226244,
                                "dense_fog_delta_f2": 0.016601,
                                "dense_fog_delta_ci95": [0.013468, 0.019750],
                                "four_weather_mean_delta_f2": 0.015359,
                                "v2b_minus_historical": 0.012907},
            "b1_evidence_rows": [], "b1_gate_rows": [],
            "simple_control": {"candidate_recall": 0.3386, "candidate_fp": 844,
                               "v2b_frontier_fp": {"bias": 11.7}, "undiluted_frontier_fp": {"bias": 11.0},
                               "pass_simple_control": False},
            "step0": {"temperature": {"T_u": 0.25, "T_v": 0.25}, "lambda_d": 0.00912682,
                      "lambda_v": 1.00496611},
            "training_cost": {"single_epoch_seconds": 17.884, "peak_alloc_MiB": 2109,
                              "peak_reserved_MiB": 2764, "b1_full_seconds": 860.7,
                              "undiluted_seconds": 840.4},
            "attribution": {"symmetric_replacement": {}, "khs_identity": "F=S/(K+H)",
                            "khs_max_abs_err": 1e-16, "khs_tol": 1e-12,
                            "lovasz_coefficient_note": "note", "lovasz_strict_note": "note",
                            "oof_boundary": "note"},
            "b2": {"status": "NO-GO", "reason": "reason"},
            "clean_overlap": {}, "v3_pilot_compare": {"per_arm": {}, "delta": {}},
            "provenance": {}, "audit_checks": {"a": True},
            "claim_boundary": ["No cross-backbone claim."],
        }
        text = REP.render_markdown(bundle)
        self.assertIn("LOGIC_CLOSED_FOR_PAPER", text)
        self.assertIn("No cross-backbone claim.", text)
        self.assertIn("NO_GO_SEED42", text)


if __name__ == "__main__":
    unittest.main()
