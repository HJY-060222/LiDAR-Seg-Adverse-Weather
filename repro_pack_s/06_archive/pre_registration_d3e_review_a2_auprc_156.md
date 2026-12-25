# 预注册 d3e_review_a2_auprc_156

- 覆盖snow test全部156帧的逐序列AUPRC与learned-DSOR配对序列块闭环,零训练
- 用s78逐点缓存(24 seqname块),原生3D DSOR按S2冻结参数逐帧从.bin重算
- 无帧选择(全部156帧);配对差按seqname块bootstrap95%CI;阴性/缺支持如实报

SHA-256: aa255cb22fde97d2f1af93b3aa6e3a971d05a70df05101dbbdc791ee04c3b828
