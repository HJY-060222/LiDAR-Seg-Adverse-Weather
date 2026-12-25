# 预注册 d3e_s2_native_dsor

- 原生3D DSOR/DROR从snow test帧point_idx对齐原始.bin点云,在learned head相同测试点上跑
- DSOR:mu_k=k近邻平均距离,theta=gamma*(mu_g+alpha*sd_g)*r,s=mu_k/theta (Kurup&Bos2021); DROR:s=1/半径r内近邻数
- 参数(k,gamma,alpha,radius)仅snow val冻结;test只读一次(本基线配置唯一一次)
- 与s79 range-view 5x5密度近似分开报,不混算;与learned head同点配对
- 报AUPRC/recall@FPR0.05/两类snow regime recall/接入mIoU_OF/滤波耗时
- 若孤立散射上原生DSOR优于learned→写互补性而非全面优越;阴性如实报

SHA-256: 0607b8327b24e20f1bd0de3bfe420a493bed0f2fe7249b6e5caa4add03ce7778
