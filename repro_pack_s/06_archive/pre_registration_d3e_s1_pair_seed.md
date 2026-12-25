# 预注册 d3e_s1_pair_seed

- 三种子双头模型各对snow test前向一次,算valid semantic mIoU(19类并集非空,排除invalid)
- 与d3e_s1_eval.json的semantic-only逐种子配对(同口径),配对差=双头-semantic-only
- s78缓存pred仅seed42,无法给出三子,故必须重前向三次(每配置test一次)
- 选模核查:历史仅有val AUPRC最佳best.pth,无mIoU选模checkpoint,无法核查换标准差距是否消失,如实标注需P2重训
- 不因果表述'n选模/联合损失';只报逐种子配对差及均值±SD

SHA-256: 87d0ce91c5f3bcebd3b7b4f3eddc68e6954d390ea4b932836a5ff01e05325351
