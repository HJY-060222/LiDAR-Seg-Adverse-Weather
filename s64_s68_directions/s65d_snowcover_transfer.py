# -*- coding: utf-8 -*-
"""方向二十八 阶段4（描述性迁移）：s65d_snowcover_transfer.py

把 LOSO 折模型（每折都没见过自己的留出序列）原样搬到 STF 雪天上，只报告稳定性统计：
  * 掩码面积比（预测为积雪的像素 / 有效像素）；
  * 逐序列均值与方差；
  * 与 WADS 上的积雪点比例并排（仅作参照）。
STF 无积雪真值：预注册为描述性证据，不作任何性能断言、不进 Go 判据。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import s65b_snowcover_train as S   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="方向二十八 阶段4：STF 描述性迁移")
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--max-models", type=int, default=6)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十八 阶段4：STF 雪天描述性迁移（无真值）")

    d = C.out_path("d28")
    audit = C.jload(os.path.join(d, "label_audit.json"))
    models = []
    import torch
    dev = C.device()
    for fold in audit["sequences"]:
        p = os.path.join(d, "model_fold%s_s%d.pt" % (fold, C.SEEDS[0]))
        if os.path.exists(p):
            models.append(torch.load(p, map_location="cpu", weights_only=True))
        if len(models) >= int(args.max_models):
            break
    if not models:
        raise RuntimeError("没有可用的折模型，请先跑 s65b")
    C.log("使用 %d 个冻结折模型（seed42），逐一在 STF 雪天上取平均掩码" % len(models))

    rows = []
    for weather in ("snow", "dense_fog"):
        fids = C.frame_ids(weather, "val")[: int(args.frames)]
        for fid in fids:
            x, y, m, r = S.load_frame(weather, fid)
            prob = np.zeros(r.shape, dtype=np.float64)
            with torch.no_grad():
                for sd in models:
                    model = S.build_model().to(dev)
                    model.load_state_dict(sd)
                    model.eval()
                    xb = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)[None]
                    prob += torch.softmax(model(xb), dim=1)[0, 1].cpu().numpy()
            prob /= len(models)
            pred = (prob >= 0.5) & m
            rows.append({"weather": weather, "seq": C.seq_of(fid), "frame_id": fid,
                         "valid_px": int(m.sum()), "snow_px": int(pred.sum()),
                         "snow_area_ratio": float(pred.sum() / max(int(m.sum()), 1)),
                         "mean_prob": float(prob[m].mean()) if m.any() else None})
        C.log("  %s: %d 帧" % (weather, len(fids)))

    C.write_csv(os.path.join(d, "transfer_stf.csv"), rows,
                ["weather", "seq", "frame_id", "valid_px", "snow_px", "snow_area_ratio", "mean_prob"])

    per_weather = {}
    for weather in sorted(set(r["weather"] for r in rows)):
        rr = [r for r in rows if r["weather"] == weather]
        per_seq = {}
        for r in rr:
            per_seq.setdefault(r["seq"], []).append(r["snow_area_ratio"])
        seq_stats = {s: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                         "n": len(v)} for s, v in per_seq.items()}
        per_weather[weather] = {
            "n_frames": len(rr),
            "area_ratio_mean": float(np.mean([r["snow_area_ratio"] for r in rr])),
            "area_ratio_sd_across_frames": float(np.std([r["snow_area_ratio"] for r in rr], ddof=1))
            if len(rr) > 1 else None,
            "per_sequence": seq_stats,
            "n_sequences": len(seq_stats),
        }

    res = {"direction": "28", "stage": "stage4_descriptive_transfer",
           "status": "DESCRIPTIVE_ONLY",
           "models_used": len(models), "model_seed": C.SEEDS[0],
           "stf": per_weather,
           "wads_natural_positive_rate": audit.get("natural_positive_rate"),
           "note": "STF 无积雪真值：只报面积比与逐序列方差，不作性能断言、不进 Go 判据",
           "caveat": "面积比是模型行为统计，不是精度；不同折模型的平均掩码会削峰",
           "test_access": "forbidden"}
    C.jdump(os.path.join(d, "transfer_stf.json"), res)
    for w, v in per_weather.items():
        C.log("  %-10s 面积比 %.4f（逐帧 sd %.4f，%d 帧/%d 序列）" %
              (w, v["area_ratio_mean"], C.nanify(v["area_ratio_sd_across_frames"]),
               v["n_frames"], v["n_sequences"]))
    C.log("阶段4 为描述性证据，结论仍由阶段3 的 LOSO IoU 决定")


if __name__ == "__main__":
    main()
