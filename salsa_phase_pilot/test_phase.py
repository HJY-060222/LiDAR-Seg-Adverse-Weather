import unittest
import torch
import numpy as np
from phase_pilot import decision, phase_weight, proposals, single_forward, confusion, score


class Pointwise(torch.nn.Module):
    def forward(self,x):
        return torch.cat([x, -x],dim=1),None


class Strided(torch.nn.Module):
    def forward(self,x):
        sampled = x[..., ::4].repeat_interleave(4,-1)
        return torch.cat([sampled, -sampled],dim=1),None


class TestPhase(unittest.TestCase):
    def test_alignment(self):
        x=torch.randn(1,2,4,32)
        mask=torch.ones_like(x[:,0],dtype=torch.bool)
        pred,_=proposals(Pointwise(),x,mask)
        for p in pred.values():
            torch.testing.assert_close(p,pred["v2b"])
        pred,z=proposals(Strided(),x,mask)
        torch.testing.assert_close(pred["v2b"],pred["shift4"])
        for s in range(4):
            c=torch.arange(32)
            expected=x[..., (c-(c+s)%4)%32]
            torch.testing.assert_close(z[s],torch.cat([expected,-expected],dim=1).argmax(1))

    def test_weights(self):
        r=torch.tensor([[[1.,1,1,50,50,50,50,1]]])
        m=torch.ones_like(r,dtype=torch.bool)
        for s in range(4):
            w=phase_weight(r,m,s)
            torch.testing.assert_close(w[...,(-s)%4::4],torch.full_like(w[...,(-s)%4::4],1.1))
            torch.testing.assert_close(phase_weight(r.roll(1,-1),m.roll(1,-1),(s-1)%4).roll(-1,-1),w)
        torch.testing.assert_close(phase_weight(r,~m,2),torch.full_like(r,.1))
        self.assertGreater(phase_weight(r,m,1)[0,0,3],phase_weight(r,m,0)[0,0,3])

    def test_counts(self):
        p=np.array([0,1,1,19]); y=np.array([1,1,2,0])
        cm=confusion(p,y,y>0)
        self.assertEqual(cm[0,1],1)
        self.assertEqual(cm[19].sum(),0)
        self.assertAlmostEqual(score(cm),1/6)

    def test_center_reconstruction_for_decimator(self):
        x = torch.randn(1,2,4,32,generator=torch.Generator().manual_seed(42))
        mask = torch.ones_like(x[:,0],dtype=torch.bool)
        pred,_ = proposals(Strided(),x,mask)
        direct,_ = Pointwise()(x)
        torch.testing.assert_close(pred["center_only"],direct.argmax(1))

    def test_occupancy_distinguishes_missingness_from_depth(self):
        r = torch.ones(1,1,16)
        mask = torch.ones_like(r,dtype=torch.bool)
        mask[...,4] = False
        for s in range(4):
            torch.testing.assert_close(phase_weight(r,mask,s),phase_weight(r,mask,s,use_depth=False))
        stepped = r.clone()
        stepped[...,8:] *= 30
        torch.testing.assert_close(phase_weight(r,mask,1,use_depth=False),
                                   phase_weight(stepped,mask,1,use_depth=False))
        self.assertFalse(torch.equal(phase_weight(r,mask,1),phase_weight(stepped,mask,1)))

    def test_screen_does_not_credit_depth_for_occupancy(self):
        group={"geometry":dict(delta_F=.02,delta_global=.01)}
        for k in ("uniform","wrong_phase","occupancy","center_only"):
            group["geometry_vs_"+k]=dict(delta_F=.004,sequence_delta_F_CI95=[.001,.008])
        report={"full":group,"interior":group}
        self.assertEqual(decision(report),"ELIGIBLE_FOR_FROZEN_REPLICATION")
        group["geometry_vs_occupancy"]["delta_F"]=0
        self.assertEqual(decision(report),"DEPTH_SPECIFIC_GAIN_UNSUPPORTED")
        group["geometry_vs_uniform"]["delta_F"]=.002
        self.assertEqual(decision(report),"STOP_CURRENT_FORMULA")

    def test_deployable_selector_has_one_forward(self):
        class Count(Strided):
            calls = 0
            def forward(self,x):
                self.calls += 1
                return super().forward(x)
        x=torch.randn(1,2,4,32,generator=torch.Generator().manual_seed(9))
        x[:,0]=x[:,0].abs()
        mask=x[:,0]>.25
        m=Count()
        z,s=single_forward(m,x,mask)
        self.assertEqual(m.calls,1)
        pred,phases=proposals(m,x,mask)
        self.assertEqual(m.calls,6)
        torch.testing.assert_close(z.argmax(1),pred["single_phase"])
        torch.testing.assert_close(z.argmax(1),phases[s])

if __name__=="__main__":
    unittest.main()
