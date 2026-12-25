# 预注册 d3e_e9

- 同一代码路径测投影->模型->回写完整单帧时延,batch1/30次重复/CUDA同步,预热50
- 投影用s02_project_lidar.project_gpu,模型用d3 common.load_dec_b+geo_of,回写=softmax.cpu().numpy()
- 用snow val首帧(非test),零test访问
- 注明方向16的28.6/30.0ms投影瓶颈出自NAS工程另一路径,非同一管线
- 披露性无Go/No-Go;完整约30ms则写瓶颈在投影,不得只报模型本体5.80ms

SHA-256: 60be8f472a9a98f2f7d17d6af2d8a8cf170315b3eb5d8be02c5f76fe42f028b7
