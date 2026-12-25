# 预注册 d3e_e1

- MSP/熵/MaxLogit/Energy/DSOR五基线，τ在snow val按mIoU_OF最大/并列取大冻结
- 每个基线对snow test闭包计算一次(复用s78已落盘逐点缓存,非新采集)
- 主终点(本文0.1401 − 最优基线)mIoU_OF差CI下界>0；按点bootstrap10000
- 若基线接近/超过本文,如实写闭环优势收窄,不换指标

SHA-256: 916c992dedace0dfb6e9f4cea981abc1f716b723b81ab34408849bbedb6a9f40
