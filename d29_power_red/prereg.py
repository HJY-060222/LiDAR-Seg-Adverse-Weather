# -*- coding: utf-8 -*-
"""方向29 功效补足实验 预注册冻结。

这是在原方向29(PILOT_ONLY, 36序列)基础上的**正式扩展重评**：数据定义从
"仅 dense_fog"扩展为"四天气官方 train+val 合并"。按纪律，改变数据定义需重新预注册；
本脚本即该重新预注册。判据阈值一律不变，且预注册一旦冻结即绑定 config 指纹。
"""
import argparse
import os

import dr_common as R


def main():
    ap = argparse.ArgumentParser(description="方向29 功效补足：预注册冻结")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    R.exp_root(args.root)
    R.stage_banner("方向29 功效补足与判红 - 重新预注册冻结")

    body = [
        "# 预注册：方向二十九 功效补足与正式判红（四天气合并扩展重评）",
        "",
        "背景：原方向29仅 dense_fog 36 序列 < 40 门槛，PILOT_ONLY 关闭，无法出定量结论。",
        "本实验为消除功效不足，将序列域扩展为 dense_fog/light_fog/rain/snow 四天气的官方 train+val 帧并集。",
        "这是数据定义的改变，故重新预注册；判据阈值一律不变。",
        "",
        "数据：只读四天气官方 train 与 val 帧；test_access=forbidden，永不访问 test。",
        "序列ID：<weather>|<原seq>（跨天气同名序列加天气前缀避免 LOSO 折串台）。",
        "标签：序列全序列空白帧 traffic-sign 误报密度；分位阈值 %.2f 只在 train 序列上确定并冻结，val 用同一阈值。"
        % float(R.CFGD29["label"]["quartile"]),
        "特征：前 k<=%d 帧聚合统计（输入统计 + 冻结 V2b 输出统计），代码断言帧序号<k，不用真值做特征。"
        % R.K,
        "冻结 V2b(seed42)权重做前向，不训练骨干、不改 V2b 输出。",
        "",
        "主终点：LOSO AUROC（序列块 bootstrap 10000 次、ddof=1），三种子 42/123/2024。",
        "功效门槛：合并后序列数>=40 且正类>=8。达到功效才进入正式判据；否则仍 PILOT_ONLY。",
        "判据（阈值不变）：平均 AUROC>=0.75 且每个种子 95%CI 下界>0.5，且经 Holm(alpha=0.05) 校正优于全部基线，"
        "且主种子配对 AUROC 差对全部基线为正 -> GO(绿)；否则 NO_GO(红)。",
        "功效达标后不再以 PILOT_ONLY 逃避结论：数据够而结果不达标即正式判红。",
        "",
        "诚实边界：判红只针对『四天气合并域』这一新的数据定义，不外推为『序列早期预警在所有域不可行』；",
        "先导 AUROC 接近随机且不确定性标量基线更强，为负面信号，但正式否证以合并域的充足功效实验为准。",
        "不做多天气分层追阳性；k 敏感性只解释不入判据；power.py 估的所需序列数如实报告，不事后改门槛。",
    ]
    path, sha = R.freeze_prereg("v29_power", body)
    R.jdump(R.out_path("prereg_info.json"),
            {"prereg_path": os.path.relpath(path, os.path.dirname(R.HERE)),
             "prereg_sha256": sha, "config_sha256": R.sha256(R.C.CFG_PATH),
             "data_definition": "merged 4 weathers official train+val (expansion from dense_fog-only)",
             "gates_unchanged": {"auroc": 0.75, "ci_lower": 0.5, "holm_alpha": 0.05,
                                 "min_sequences": 40, "min_positives": 8},
             "test_access": "forbidden"})
    R.log("冻结预注册：%s（SHA %s）" % (os.path.basename(path), sha[:16]))
    R.log("下一步：python power.py 然后再 python build.py")


if __name__ == "__main__":
    main()
