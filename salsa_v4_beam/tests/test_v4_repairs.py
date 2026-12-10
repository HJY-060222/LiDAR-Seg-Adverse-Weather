"""Regression cases for the 1649e03 audit; all inputs synthetic."""
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import intervene as I
import review as Q
import verifier as V
import main


def region(fid, idx, fp, supported=False, split="val", tp=0):
    return dict(split=split,frame_id=fid,region_id=str(idx),region_lin=list(range(idx,idx+fp+tp)),
                n_pixels=fp+tp,n_valid_sup=fp+tp,tp_sign=tp,fp_sign=fp,both_sides_supported=supported)


class TestCoverage(unittest.TestCase):
    def test_blank_only_and_150_boundary(self):
        cm=np.zeros((2,20,20),dtype=int)
        cm[0,19,1]=808
        cm[1,19,1]=1000
        cm[1,19,19]=1
        for n in (150,151):
            rows=[region("a",0,n),region("a",n,808-n,True),
                  region("b",0,1000,tp=1),region("other",0,3897,split="train")]
            gate,_=Q.audit_floor(rows,cm,["a","b"],expected_blank=1,expected_fp=808)
            self.assertEqual(gate["unsupported_fp_pixels"],n)
            self.assertEqual(gate["status"],"CONTINUE" if n==150 else "COVERAGE_LIMIT")
    def test_bad_alignment(self):
        cm=np.zeros((1,20,20),dtype=int);cm[0,19,1]=2
        with self.assertRaisesRegex(ValueError,"mismatch"):
            Q.audit_floor([region("a",0,1)],cm,["a"])
    def test_duplicate_indices(self):
        cm=np.zeros((1,20,20),dtype=int);cm[0,19,1]=2
        rows=[region("a",0,1),dict(region("a",0,1),region_id="other")]
        with self.assertRaisesRegex(ValueError,"indices"):
            Q.audit_floor(rows,cm,["a"])


class TestControls(unittest.TestCase):
    def test_joint_strata(self):
        echo=np.ones((2,2),bool);q=np.zeros_like(echo);q[0,0]=True
        r=np.zeros_like(echo);r[0]=True
        d=np.zeros_like(echo);d[0,1]=d[1,0]=True
        rnd,_,_=I.matched_random_delete(np.ones((2,2)),echo,q,d,np.zeros((2,2),int),0,echo,region_mask=r)
        self.assertEqual(int((rnd&r).sum()),1)
        self.assertEqual(int((rnd&~r).sum()),1)
        self.assertFalse((rnd&q).any())
    def test_threshold_full_denominator(self):
        with self.assertRaises(ValueError):
            V.threshold_for_recall([.9,.2,np.nan],[95,5,100],.95)
        self.assertEqual(V.threshold_for_recall([.9,.2],[85,15],.95,100),.2)
        self.assertEqual(V.threshold_for_recall([.9,.2],[95,5],.95,100),.9)
    def test_mixed_region_soft_target_and_oof(self):
        rows=[]
        for seq in ("a","b","c"):
            for tp in (1,99):
                rows.append(dict({f:0.0 for f in V.FEATURES["Base"]},tp_sign=tp,n_valid_sup=100,seq=seq))
        model=V.fit(rows,"Base")
        np.testing.assert_allclose(V.predict(model,rows),.5,atol=1e-6)
        folds=V.choose_folds(rows)
        for tr,te in folds:
            self.assertFalse({rows[i]["seq"] for i in tr}&{rows[i]["seq"] for i in te})
        np.testing.assert_allclose(V.group_oof(rows,"Base",folds),.5,atol=1e-6)
    def test_missing_features_not_zero_filled(self):
        with self.assertRaises(KeyError):
            V.fit([dict(tp_sign=1,n_valid_sup=2)],"Base")


class TestOperatingPoint(unittest.TestCase):
    def test_exact_replacement_and_nesting(self):
        base=np.zeros((2,20,20),int)
        base[0,19,1]=10; base[1,19,19]=5
        # Fallback to correct background for the false region; to truck for true region.
        false=region("a",0,10,True); true=region("b",0,0,True,tp=5)
        for r,c,n in ((false,1,10),(true,19,5)):
            x=np.zeros((20,20),int); x[1 if c==1 else 4,c]=n;r["fallback_cm"]=x.tolist()
        keep=Q.apply_rejections(base,["a","b"],[false,true],[.2,.8],0)
        np.testing.assert_array_equal(keep,base)
        mid=Q.apply_rejections(base,["a","b"],[false,true],[.2,.8],.5)
        self.assertEqual(mid[0,1,1],10); self.assertEqual(mid[1,19,19],5)
        end=Q.apply_rejections(base,["a","b"],[false,true],[.2,.8],1)
        self.assertEqual(end[1,4,19],5)
        self.assertEqual(Q.measure(mid)["blank_sign_fp"]["fp_pixels"],0)
        self.assertGreater(Q.measure(mid)["sign_recall"],Q.measure(end)["sign_recall"])
    def test_truck_trunk(self):
        cm=np.zeros((1,20,20),int); cm[0,4,4]=3;cm[0,16,16]=1;cm[0,4,16]=3
        r=Q.measure(cm)
        self.assertEqual(r["truck_iou"],.5);self.assertEqual(r["trunk_iou"],.25)
    def test_test_command_rejected(self):
        with self.assertRaisesRegex(ValueError,"forbids"):
            main.main(["fit-verifier","--split","test"])

class TestLegacyAuditCLI(unittest.TestCase):
    def test_audit_legacy_reads_cpu_only_and_stops(self):
        import hashlib
        ids=[f"seq{i%21}_{i}" for i in range(78)]
        cm=np.zeros((78,20,20),dtype=int)
        cm[:32,1,1]=100
        cm[32:,19,19]=5
        # 23 absent triggering frames, 808 FP total.
        cm[:22,19,1]=35;cm[22,19,1]=38
        records=[region(ids[i],0,int(cm[i,19,1]),False) for i in range(23)]
        records += [region(ids[i],0,0,True,tp=5) for i in range(32,78)]
        cfg=main.A.load_config()
        with tempfile.TemporaryDirectory() as t:
            src=Path(t)/"old";dst=Path(t)/"new";src.mkdir();dst.mkdir()
            (src/"regions.json").write_text(json.dumps({"records":records}))
            (src/"parity.json").write_text(json.dumps(dict(parity_ok=True,weight_sha256=cfg["model"]["sha256"],
                 F2=float(main.M.f2_frame(cm).mean()),**{"global":main.M.global_miou(cm.sum(0))})))
            np.savez(src/"val_cm.npz",cm=cm,ids=ids)
            before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}
            with patch.object(main,"out_root",return_value=(str(dst),cfg,"mock")),                  patch.object(main.A,"frame_ids",return_value=ids),                  patch.object(main.A,"load_model",side_effect=AssertionError("must not load model")):
                result=main.cmd_audit_floor(SimpleNamespace(input_dir=str(src),exp_root=str(src)))
                self.assertEqual(result["unsupported_fp_pixels"],808)
                self.assertEqual(result["status"],"COVERAGE_LIMIT")
                with self.assertRaisesRegex(ValueError,"no passing"):
                    main.require_gate(str(dst))
            self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()})
            self.assertEqual(json.loads((dst/"decision.md").read_text())["status"],"COVERAGE_LIMIT")
