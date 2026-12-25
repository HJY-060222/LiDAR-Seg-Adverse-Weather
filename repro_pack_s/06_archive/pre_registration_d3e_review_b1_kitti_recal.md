# 预注册 d3e_review_b1_kitti_recal

- 各种子在snow val按FPR=5%各自取阈值(同FPR不同阈值),冻结后迁移KITTI各前向一次
- val分数来自s78缓存seedidx=0/1/2;KITTI 11序列×50帧,复用d3e_e3_kitti的加载与前向
- 不训练不重选阈值不在KITTI调参;报告各seed阈值与各阈值下KITTI误拒率;阴性如实报

SHA-256: a5bb27c39cfb4c0d311dbd8c6c058fab4b5746e72db6c0f802ccfc3163f12ea4
