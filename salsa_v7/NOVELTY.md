# V7 立项审查与可证伪假设

后续发现仅控制单侧频率的原模型有反例。请同时阅读 [V7.1 修订依据](ASSOCIATION_REVIEW.md)。原研究问题和主比较保持不变。

2026-12-15。V6.2 在 dense_fog 验证中，Point 相对 geometry 的树干误报净减少 3,696 次，其中 3,187 次来自真实植被，统计为三种子之和。相对 V2b 的树干误报仍增加 4,195 次。这个差异只为选题提供线索，不能说明由天气引起。早期草稿用于四天气条件表和 V6.2 接口。以下审查在确定最终候选算法和评价主次之前进行。

## 哪些已有工作排除了宽泛的创新主张

| 一手资料 | 已有贡献 | 对本项目的约束 |
|---|---|---|
| [Gong 等，Neighborhood co-occurrence modeling in 3D point cloud segmentation](https://link.springer.com/article/10.1007/s41095-021-0244-6) | 用标签与预测构造局部共现矩阵并通过 KL 项监督 | 共现矩阵和局部分布监督已有先例 |
| [TransUPR，IROS 2023](https://arxiv.org/abs/2302.08594) | 选择不确定点，结合邻域几何与语义修正投影预测 | 可插拔的邻域纠错已有先例 |
| [Rethinking Range-View LiDAR Segmentation in Adverse Weather](https://arxiv.org/abs/2506.08979) | 在输入端分离几何与反射强度，抑制异常并校准失真 | 不能把恶劣天气下的轻量化校正笼统当作创新 |
| [SemanticSTF 与 PointDR，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Xiao_3D_Semantic_Segmentation_in_the_Wild_Learning_Generalized_Models_for_CVPR_2023_paper.pdf) 与 [UniMix，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_UniMix_Towards_Domain_Adaptive_and_Generalizable_LiDAR_Semantic_Segmentation_in_CVPR_2024_paper.pdf) | 已研究恶劣条件点云泛化与适应 | 使用四天气带标签训练集时不得声称未知天气零样本泛化 |
| [SalsaNext](https://arxiv.org/abs/2003.03653) | 已结合加权交叉熵与 Lovász-Softmax，并研究不确定性 | 自建 SalsaNextLite 和原论文实现须分别报告 |

检索包括 LiDAR semantic segmentation、adverse weather、range view、neighborhood co-occurrence、label shift、conditional priors、spatial context 等组合。核查范围为所列原论文及摘要。统计学中的迭代比例拟合、对数优势比、双中心化和收缩估计本身也不是新发明。未找到同一整套实验与校正设计的描述，不等于已证实首创。投稿前仍需全文和代码对照查重。

## 研究假设

分清三个现象。某些环境下可见邻居减少，某类更常见，以及给定中心类别后邻居的类别关系改变。前两者单独发生时，不应将它们当成第三种现象。用四天气观测数据估计同柱、同距离段、同层去自身及上下异层的方向条件关系。比较共享表、只允许邻居边际分布移动的表、容许中心与邻居交互改变的表。对每个验证序列剔除所有天气训练集中同前缀的帧后重估。帧内条件置换的期望表保留扫描组成和支持量，切断该层次上的中心到邻居对应，用作反证。

**候选方法**只把天气间的类别对交互变化送给 Point。对拟合条件概率和边际模型的对数比，在邻居轴按训练集参考分布中心化，再在四个候选中心类上去均值。若对数比仅由中心偏置加邻居偏置组成，矩阵严格为零。对预测邻居概率做期望，汇总有支持的方向，作为冻结 Point 的残差。主候选 blind 用未标注扫描的距离、强度与占用统计给训练表赋权，不接收真实天气标签。标签已知时的结果仅用于辨别机制。供权统计可能编码地点特征，必须报告跨序列结果。

## 在看新数据之前确定的判读

1. 科学主问题看 19 类异层邻居的逐帧交叉熵，四天气等权。边际模型损失减天气交互模型损失应为正，且超过帧内置换期望表上的同一差值。需同时看真实天气相对错误天气的差值、各天气和序列区间。若只胜共享表，证据更符合类别构成变化。若置换也涨得同样多，暂不支持局部交互解释。
2. 分割主比较 blind−point 的四天气等权逐帧 mIoU，global、逐种子、dense_fog、树干等召回下的植被误报为并列诊断。保留 V2b 对照。若仅已知天气版本改善，只报告依赖天气标签的结果。若仅特定类或场景受益，收窄结论。模型估计利用了额外三种天气的训练标签，因此改进也要超过同数据的频率、边际和未去偏模型才有理由归因于交互。
3. 图像帧不配对，没有晴天同场景观测。天气、采集日期、道路环境、标注可见性均可能混杂。即使两项均为正，只能主张观测关联和预测效用。当前 V2b 与 Point 仍可能见过浓雾训练序列，分表重估不能消除主干的历史重叠。
4. 本轮属于机制先导。下一关为全流程独立序列、官方 SalsaNext 同预算复现、跨骨干与第二数据源、同场景受控退化和真实端到端耗时。未知天气下的迁移和因果结论需要独立实验证据。禁止用本轮验证选出最高分分支后称预设成功。
