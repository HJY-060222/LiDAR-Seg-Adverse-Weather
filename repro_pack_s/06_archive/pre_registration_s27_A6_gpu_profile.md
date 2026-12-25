# 预注册 S27 A6_gpu_profile

- A6 GPU 吞吐/显存/延迟画像：零训练纯测量，尽可能榨干 RTX 4070 Laptop 8GB
- 在既有 DecidabilityNet(batch=4 协议)上测不同 batch 的 train 与 inference 吞吐、峰值显存、单帧延迟
- 探测当前显存下最大安全 batch，给出部署开销证据；注明 batch/输入/硬件/计时边界
- 只做性能画像，不产生任何 test 结果、不触碰任何阈值与选模

SHA-256: 4c4fc4d29f2b34aae263af91ced30fe973e16df1a357d74a2424444a91371df9
