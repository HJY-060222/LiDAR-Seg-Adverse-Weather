# 预注册 d3e_e2

- 复用s78 test_points.npz逐点pred/label，按points级20×20混淆矩阵报19类IoU_OF
- FI=预测20(invalid)且真值1..19；安全关键类things集合{2,3,4,5,6,7} 
- 披露性无Go/No-Go；安全关键类FI占比>5%触发§6.2限定句
- 零新增test前向

SHA-256: 9cc75e2f7d3ae18fb6d7e909e3dc7eba9780ac963c1c425c4a8d406ac53a0cf2
