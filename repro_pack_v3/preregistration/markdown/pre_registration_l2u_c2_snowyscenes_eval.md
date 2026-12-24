# 预注册 L2-external c2_snowyscenes_eval

- C2 Snowy Scenes(29类,28:snow逐点真值)零样本评估;不训练/不微调,直接复用L1 new_Spre/new_B 3seed
- 投影与s02同口径(FOV3/-25,64x2048,nearest-return,intensity/255);29→19有效+28:snow→20(invalid),4类无GT如实披露
- tau仅Snowy Scenes val按valid点FPR<=0.05冻结;test(1006帧)仅最终评估,不参与任何阈值/选模/调参
- 主指标:逐帧valid语义mIoU(19类对齐)、雪花真值AUPRC/recall@FPR0.05/mIoU_OF;配对bootstrap(seed=20261223)
- range-view几何基线(rel距离跳变/dror密度倒数)同点配对对照,不调参
- CI跨零标证据不足;阴性如实报;28:snow与论文invalid概念相关但不等同,仅作外部效度证据,不夸大

SHA-256: 980b5b82b64b6510e978333482f5d294c07d3d8161d83550680409aeb2a894b3
