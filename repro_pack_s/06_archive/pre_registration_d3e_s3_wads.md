# 预注册 d3e_s3_wads

- WADS外部雪天迁移压力测试(非外部语义可判定性验证):active-snow110主终点,accumulated-snow111单独报召回
- 零样本:冻结三种子decB+snow val阈值0.3222561,WADS->KITTI映射(s07._KITTI_REMAP);同点比MSP/熵/range-view DSOR
- 目标域重校准:仅部分WADS序列val重选阈值,独立序列test评一次;分别报源域冻结与目标域重校准阈值
- 区分分数不迁移 vs 仅阈值不迁移;按序列块CI;不强行加mIoU_OF
- 阴性如实报域偏移收窄外部有效性;test每配置一次

SHA-256: fa98a95faf0a75296000ef5baa3fd771a323216f53a6382d077df8af28740b3d
