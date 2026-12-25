# 人像 → 二次元：同目的模型调研 + 评估指标指南

> 面向 `Anime_v3` 工程（部署产物 `AnimeCharacter.onnx`）的外部调研
> 调研日期：2026-10-29　论文已下载到 `Anime_v3/docs/papers/`（23 篇，索引见 `papers/README.md`）
> 所有"实测"数字来自本机文件；所有"论文报告"数字来自 `docs/papers/` 里 PDF 的原文抽取，已标注出处

---

## 0. 一句话结论

1. **和你做同一件事（真实人像/照片 → 二次元风格整图）的模型，主流只有 5 个技术路线**：
   ① 轻量前馈 GAN（AnimeGAN v1/v2/v3、White-box Cartoonization）——
   **你的模型就在这条线上，参数最少的一档，而且罕见地由官方直接发 ONNX**；
   ② 注意力/归一化改进的 CycleGAN 变体（U-GAT-IT、AniGAN）；
   ③ StyleGAN2 潜码编辑（DualStyleGAN/Pastiche Master、JoJoGAN、VToonify、StyleGAN-NADA）——
   质量高但**重**（StyleGAN2 主干几十 M 参数），不适合当下的轻量平台；
   ④ 扩散模型（AnimeDiffusion、AniFaceDrawing）——
   **需要线稿/草图输入**，且推理步数决定成本，不是"一张照片进去一张动漫出来"的同类替代；
   ⑤ 漫画化/夸张化（CartoonGAN、CariGANs）——目标风格不同，可作对比基线。
2. **这个领域没有"标准指标"共识**，但事实上的通用组合是：
   **FID（或 KID）+ 用户偏好研究**，配对的场景才用 **PSNR / SSIM / MS-SSIM**，
   感知/多样性用 **LPIPS**，身份保持用 **人脸识别通过率**。
   2020 年后开始有人公开质疑"用 ImageNet Inception 算 FID 评二次元"这件事本身有偏
   （ACCV 2024 论文直接提出替代网络；另有 *Rethinking FID*）。
3. **你现在这份 `METRICS_PSNR_SSIM.md` 用 PSNR/SSIM 是"部署一致性验证"，用法正确**；
   但如果要写"模型效果好不好"，**必须补 FID/KID + 身份相似度 + 色差**，
   因为整图风格迁移是**无配对**任务，用 PSNR/SSIM 对比"原图 vs 输出"在方法学上是错的。

---

## 1. 先把自己的模型摆到坐标里（事实基线）

| 项目 | 值 | 来源 |
|---|---|---|
| 部署文件 | `Anime_v3/models/AnimeCharacter.onnx`（6,971,907 B ≈ 6.65 MB） | 本机实测 |
| 方法 | AnimeGANv3 = **DTGAN**（Double-Tail GAN），IEICE Trans. Inf. Syst. **E107.D(1):72–82, 2024** | 论文题录 |
| 风格 | Face → **Ghibli-c1**（2025-08-22 发布的官方 ONNX） | 本机 `REPRODUCTION_Ghibli.md` |
| 输入/输出 | `[1,3,512,512]` float32 NCHW；输出 `[0,255]`（归一化已烘焙进图） | 本机 `CURRENT_MODEL_STATE.md` |
| 节点数 / 初始化张量 | 206 节点 / 74 张量 | 本机实测 |
| 参数量（ONNX 内 float32 权重求和） | **1,734,100**（核心 1,734,092 + 入口/出口常量 8） | 本机实测（本次新增） |
| 论文声称 | 推理期生成器 **仅 1.02 M 参数**（"lightweight generator framework with only 1.02 million parameters in the inference phase"）；LADE 归一化 + 双尾结构 + 区域平滑损失 + 细粒度修正损失 | DTGAN 摘要 |
| 速度 | 512²：441 ms/张（CPU EP）；768²：1008 ms；256²：76 ms | 本机实测 |
| 许可 | ⚠️ 官方声明**仅限非商业**；训练数据取自受版权保护动画作品 | 本机文档 |

> ⚠️ **一个值得写进报告的小发现**：官方 ONNX 里实际有 **1.73 M** 个 float32 参数（6.65 MB），
> ✅ **2026-10-30 更新（已有定论）**：图结构分析（`13_graph_analysis.py`）显示导出图里**只有 1 个 Tanh**，
> 即只有主尾、没有 support tail，所以"双尾都留在图里"的解释不成立。
> 更硬的原因是：官方还有一个小号变体 `AnimeGANv3_PortraitSketch_25.onnx`，实测 **1,043,969 参数（1.04 M）**，
> 与论文摘要的 1.02 M 吻合 —— **论文的 1.02 M 指小号架构，我们用的 `_large_` 是加大版**（文件名里的 `large` 就是提示）。
> 详见 `IMPROVEMENT_PLAN.md` §1.1 与 §4。

---

## 2. 同目的模型全景表

### 2.1 学术模型（都能出"人像/照片 → 二次元"结果）

| # | 模型 | 年份/会议 | 任务 | 输入分辨率 | 体量 / 成本 | 轻量可部署? | 核心技术 | 论文（本地文件） |
|---|---|---|---|---|---|---|---|---|
| 1 | **AnimeGAN**（v1） | ICAIS 2020（Springer，付费墙） | 照片 → 动漫风整图 | 256 | 轻量生成器 | 是（社区大量 TFLite/ONNX） | 轻量 GAN + 灰度风格损失 | 未下载（DOI 10.1007/978-981-15-5577-0_18） |
| 2 | **AnimeGANv2** | 无独立论文（v1 论文 + 仓库演进） | 同上 | 256 / 512 | ONNX 实测 8.25 MB、387 节点 | **是（事实标准）** | 同上 + 更好的人脸保真 | 见本机 `REPRODUCTION_Ghibli.md` 对比表 |
| 3 | **AnimeGANv3 / DTGAN** ← 你用这个 | IEICE 2024 | 同上（含 Ghibli、face2comic 等多风格） | 512（动态） | ONNX 6.65 MB / 1.73 M 参数 | **是（官方直接发 ONNX）** | LADE 归一化、双尾生成器、区域平滑损失、细粒度修正损失 | `04_DTGAN_AnimeGANv3_IEICE2024.pdf`（**缺失，见 §7**） |
| 4 | **White-box Cartoonization** | CVPR 2020 | 照片 → 卡通/动漫（可控抽象程度） | 256 / 720p | **1.48 M 参数**；GPU LR 3.58 ms、HR 17.23 ms | **是**（TF-Keras 官方；社区 TFLite） | 白盒表示（表面/纹理/结构三支）+ 引导滤波调细节 | `02_WhiteBox_Cartoonization_CVPR2020.pdf` |
| 5 | **CartoonGAN** | CVPR 2018 | 照片 → 卡通（风格粗粒度） | 256 | 11.38 M 参数（据 White-box 论文对比表，非原文自报） | 可（但需自行导出） | 语义内容损失 + 对抗损失 | `03_CartoonGAN_CVPR2018.pdf` |
| 6 | **U-GAT-IT**（selfie2anime） | ICLR 2020 | 自拍 → 动漫人脸（可大幅改形） | 256 | 中等（ResNet 编解码） | 可（社区 TFLite/ONNX） | AdaLIN 归一化 + CAM 注意力 + CAM 损失 | `01_U-GAT-IT_AdaLIN_ICLR2020.pdf` |
| 7 | **AniGAN** | 2021（ACM TOG 投稿/arXiv） | 照片人脸 → 动漫人脸 | 256 | 中等 | 可（需自行导出） | 风格码（参考动漫图给 γ/β）引导 | `06_AniGAN_AnimeFace_2021.pdf` |
| 8 | **DualStyleGAN / Pastiche Master** | CVPR 2022 | 人像 → 卡通风（给定风格样例） | 1024 | **重**（StyleGAN2 主干，数十 M） | 否（且需风格样例） | 双层风格码 + ModRes 调制残差 | `07_PasticheMaster_DualStyleGAN_CVPR2022.pdf` |
| 9 | **JoJoGAN** | 2021 | 单张风格图 → 人脸风格化 | 1024 | **重**（GAN inversion + 微调） | 否 | 单样本微调 StyleGAN2 + 身份损失 | `08_JoJoGAN_OneShotFaceStylization.pdf` |
| 10 | **VToonify** | SIGGRAPH Asia 2022 | 人像 / **视频** → 卡通 | 1024 视频 | **重**（StyleGAN2 + 编码器） | 否（视频场景另说） | 编码器 + 潜码融合，时序一致性 | `09_VToonify_PortraitVideoToonify.pdf` |
| 11 | **StyleGAN-NADA** | SIGGRAPH 2022 | **文本**驱动任意风格（含动漫） | 1024 | **重** | 否 | CLIP 引导 + 方向性损失，零样本 | `10_StyleGAN-NADA_2108.00946.pdf` |
| 12 | **AnimeDiffusion** | 2023 | 动漫线稿 → 上色（扩散） | 512 | 重、多步采样 | 否 | 扩散 + CFG 微调 | `11_AnimeDiffusion_2303.11137.pdf` |
| 13 | **AniFaceDrawing** | SIGGRAPH 2023 | 草图 → 动漫人像（交互） | 512 | 重 | 否 | 分层草图引导扩散 | `13_AniFaceDrawing_2306.07476.pdf` |
| 14 | **CariGANs** | SIGGRAPH Asia 2018 | 照片 → **夸张漫画** | 256 | 轻（0.14 s/张，含 0.10 s 变形） | 可 | 几何夸张 + 外观风格分离 | `05_CariGANs_Photo2Caricature_SIGA2018.pdf` |
| 15 | **Enhancing Photo Animation** | ACCV 2024 | 照片 → 动漫（AnimeGAN 系改进） | 256 | 未核实（论文以质量指标为主） | 可能 | 风格相关自适应归一化 + 自建风格评估网络替代 FID | `12_PhotoAnimation_AugStylistic_ACCV2024.pdf` |
| 16 | **White-Box 扩展 GAN** | IJAEST 2021 | 照片 → 卡通（白盒表示 + 扩展 GAN） | 256 | 轻 | 可能 | 白盒表示 + 额外判别约束 | `14_WhiteBox_ExtendedGAN_2107.04551.pdf` |

> 说明：`20_CycleGAN`、`21_CUT`、`22_FastNeuralStyle` 是**通用基线**，不是专门做人像动漫化的模型，但几乎每篇论文都拿它们对比，
> 也在这个目录里，方便你复现对照实验。

### 2.2 工程/部署向产物（能直接拿到权重，比论文更实用）

| 产物 | 形态 | 说明 |
|---|---|---|
| **AnimeGANv3_Portrait_Inference**（TachibanaYoshino） | 官方 **ONNX** | 你现在用的就是它；仓库按风格发多套权重（Ghibli-c1、face2comic 等），另有 `Resnet50_Final.onnx`/`parsing_parsenet.onnx` 做人脸检测+解析+蒙版融合（背景保真） |
| **animegan2-pytorch**（bryandlee） | PyTorch → 自行导 ONNX/TFLite | v2 的社区事实标准；`face_paint_512_v2`、`celeba_distill`、`paprika`、`arcane` 等权重，256/512 |
| ailia-models `style_transfer/animeganv2` | **ONNX**（预转换） | 一条命令跑 AnimeGANv2，适合当对照 |
| **sayakpaul/whitebox-cartoonizer**（HF） | TF-Keras / TFLite | White-box 的现成部署版 |
| **Anime2Sketch**（Mukosame） | ONNX（社区） | 照片 → 线稿；常作为"动漫化流水线"的第一步 |
| U-GAT-IT 的 Selfie2Anime TFLite | TFLite | 手机端 256×256 自拍动漫化 |

> ⚠️ 许可提醒：AnimeGAN 系官方声明**仅限非商业**（学术/教学可用，商用需联系作者）；
> U-GAT-IT（NAVER）与 White-box（Wang & Yu）代码许可相对宽松，但**训练数据同样含版权动漫作品**，
> 商用前请逐一核对 LICENSE 与数据来源。

---

## 3. 五条技术路线，与你模型的差别

1. **轻量前馈 GAN（你在这一档）**
   一张图一次前向，无潜码搜索、无多步采样 → **可放进 ONNX 网页/端侧**。
   - AnimeGAN 系的思路：轻量生成器 + 灰度/风格损失，把"动漫感"压进网络权重；
   - White-box 的思路：把"卡通"拆成表面/纹理/结构三个可解释表示，再用引导滤波调细节 → **可控性更好、参数量 1.48 M 更小**，
     是最接近你模型的"可替代方案"（差别：它偏"卡通插画"，不是吉卜力那种柔和赛璐璐）。
2. **注意力归一化型 CycleGAN（U-GAT-IT / AniGAN）**
   能做人脸**结构变形**（眼睛放大、脸型改变），所以自拍→动漫效果比 AnimeGAN 更"二次元"；
   但需要 CAM 分支、结构更重，且**颜色风格由数据域决定**，不能像你那样换风格只换一个 ONNX。
3. **StyleGAN2 潜码编辑（DualStyleGAN / JoJoGAN / VToonify）**
   1024 高清、身份保持强、可指定任意风格样例，但：需要 GAN inversion（每张图要优化几十步）、
   StyleGAN2 主干几十 M 参数、**不适合 512 固定形状的轻量平台**。
4. **扩散模型（AnimeDiffusion / AniFaceDrawing）**
   质量上限最高，但 (a) 大多需要**线稿/草图**输入，(b) 多步采样 → 成本是前馈 GAN 的几十倍，
   (c) 输出分辨率/尺寸约束更宽松但确定性差。**不是你这个部署位点的同类替代**。
5. **漫画化/夸张化（CartoonGAN / CariGANs）**
   目标是"夸张漫画脸"，身份/几何会大幅变形，和"吉卜力柔和赛璐璐"的诉求不同；但它们的**身份识别通过率**评测方法值得借鉴。

---

## 4. 他们常用的"判断指标"——分类 + 定义 + 坑

### 4.1 分布级（无配对，衡量"像不像那个动漫域"）

| 指标 | 定义 | 方向 | 经验/注意 |
|---|---|---|---|
| **FID**（Fréchet Inception Distance） | 用 Inception-v3 池化特征，比较生成集与真实动漫集的均值/协方差的两个高斯距离 | 越低越好 | **本领域最常用**；但 Inception 在 ImageNet 上训，对二次元域**本身有偏**（ACCV 2024 论文直接用"自建风格评估网络"替代它）；样本量 < 2k 时方差很大；**跨论文的 FID 数值不可比** |
| **KID**（Kernel Inception Distance，MMD） | 特征核 MMD，无偏估计 | 越低越好 | U-GAT-IT 用它（×100：selfie2anime **11.61±0.57**）；小样本比 FID 稳 |
| **Precision / Recall**（改进版） | 生成分布落在真实流形上的比例 / 真实分布被覆盖的比例 | 都要高 | 用来区分"质量差"还是"多样性塌缩"；AnimeGAN 这类一对多风格化很适合看 Recall |
| **IS**（Inception Score） | 类别置信度分布 + 熵 | 越高越好 | 老指标，在风格迁移里意义有限（VToonify 论文明确说"我们的方法不在真实数据上训，用 IS/FID 不合理"） |

### 4.2 像素级（**只在有配对参考时**才用）

| 指标 | 定义 | 方向 | 在你的项目里怎么用才正确 |
|---|---|---|---|
| **PSNR** | `10·log10(255²/MSE)` | 越高越好 | ✅ 你现在的用法（部署版 vs 原模型一致性，98.58 dB）**正确**；❌ 不要用"输出 vs 输入照片"的 PSNR 说效果好坏 |
| **SSIM** | 亮度/对比度/结构三因子相似度 | 越高越好 | 同上；等价性验证 1.0000 合理 |
| **MS-SSIM** | 多尺度 SSIM | 越高越好 | AnimeDiffusion 用它（配对上色任务：**0.9596**） |
| **MAE** | 平均绝对误差 | 越低越好 | 你已经在用（0.0000） |
| **ΔE / CIEDE2000 色差** | 感知均匀色彩空间里的色差 | 越低越好 | ⭐ **强烈建议加**：你的偏色/过曝问题本质就是"整幅图的 ΔE 漂移"，这个指标能直接量化"平台版 vs 本地版"的颜色一致性，比 PSNR 更贴人眼 |
| **色彩统计（R/G/B 均值、直方图距离）** | 通道均值/直方图 EMD | 越接近越好 | 你 `01_normalization_ablation.py` 已经在用人眼+均值判断，可固化成指标 |

### 4.3 感知级（有参考、更贴人眼）

| 指标 | 说明 | 方向 |
|---|---|---|
| **LPIPS** | 深度特征（VGG/AlexNet）上的加权 L2，感知相似度 | 越低越好；AniGAN 用它评**多样性**（同一输入多个输出的两两 LPIPS，越高越多样） |
| **PieAPP** | 训练出来的成对偏好感知误差 | 越低越好 |
| **DISTS** | 结构与纹理分离的感知距离（可作补充） | 越低越好 |

> 关键区分：**LPIPS 有一个"越高越好"的用法**——评**多样性**（mode coverage）。
> 同一张照片、不同随机性下的输出两两 LPIPS 越大，说明模型没塌缩到单一风格。AniGAN 就是这么用的。

### 4.4 风格/内容级（风格迁移专用）

| 指标 | 说明 |
|---|---|
| **风格损失 / Gram 矩阵距离** | 与目标风格图（或动漫域统计）的特征相关性距离；CariGANs 用 VGG19 Gram 表示外观风格 |
| **内容损失（VGG 语义 + L1）** | 保证"脸还是这张脸"；CartoonGAN 用**语义内容损失**（高层特征稀疏正则） |
| **ArtFID** | 面向艺术风格迁移的组合指标（内容 + 风格两路特征的 Fréchet 距离加权），比单 FID 更贴合"风格迁移"任务 |
| **自建评估网络** | ACCV 2024 的做法：训一个二次元域的特征融合网络，替代 ImageNet Inception 算 Fréchet 距离 |

### 4.5 身份保持（人像任务的**隐藏刚需**）

| 指标 | 说明 |
|---|---|
| **人脸识别通过率 / 身份相似度** | 用 ArcFace/FaceNet 提特征，比较输入人脸与输出人脸的余弦相似度，或统计"top-1 仍能认回同一个人"的比例。**CariGANs 的用户研究里就直接问了"这张脸还能认出是谁吗"（正确识别百分比）**；JoJoGAN、VToonify 也都用身份损失/身份保持做定量对比 |
| **人眼可控的"像不像本人"** | 动漫化必然改五官，这类指标报出来一定要说明"是同一身份检索，不是像素相似" |

### 4.6 主观评测（这个领域最被信任的一项）

| 形式 | 说明 | 论文里的样本量 |
|---|---|---|
| 用户偏好 / 2AFC（两两选优） | 展示 A/B，问"哪张更好" | JoJoGAN、VToonify（31 人）、DualStyleGAN（27 人） |
| Likert 1–5 打分 | 分维度打"卡通感""整体质量" | White-box（1–5 分，卡通质量 + 整体质量） |
| 众包/多方法同屏选优 | 5 个方法同屏，被试选最佳 | U-GAT-IT（135 人）、AniGAN（20 人，报偏好百分比） |

### 4.7 部署/工程级（**你的场景最该强调**，学术论文反而少写）

| 指标 | 为什么重要 | 你已有的数据 |
|---|---|---|
| **数值一致性（部署版 vs 原模型 PSNR/SSIM/最大差）** | 证明"适配没有改坏模型" | ✅ 98.58 dB / 1.0000 / 最大差 1 |
| **延迟 / FPS**（分分辨率、分 EP） | 网页端可用性 | ✅ 441 ms@512（CPU）、76 ms@256 |
| **参数量 / 模型体积 / 峰值内存** | 与平台限额、下载体量相关 | ✅ 6.65 MB / 1.73 M 参数 |
| **预处理敏感性（letterbox vs resize、归一化组合）** | 你的踩坑点，几乎所有同类项目都会踩 | ✅ 13.46 dB / 20.03 dB 对照已有 |
| **色彩漂移（ΔE、通道均值）** | 平台直出图最常见的"偏色/过曝" | ⚠️ 有均值数据，缺规范指标 |

---

## 5. 各论文**实际**用了哪些指标（原文核对过）

| 论文 | 用了什么 | 原文里的具体数值（供你参照量级） |
|---|---|---|
| **U-GAT-IT**（ICLR'20） | **KID** + 用户研究（135 人）+ CAM 消融 | selfie2anime KID(×100) **11.61±0.57**；anime2selfie **11.52±0.57**；w/o CAM 12.85；w/ IN 13.64 |
| **White-box Cartoonization**（CVPR'20） | **FID** + 用户研究（1–5 分）+ 参数/耗时表 | 参数量 **1.48 M**（对比 CartoonGAN 11.38 M）；GPU LR **3.58 ms**、HR 17.23 ms |
| **CartoonGAN**（CVPR'18） | 内容/风格损失 + 消融 + 视觉对比（**未报 FID/KID**） | 语义内容损失、对抗损失为主 |
| **CariGANs**（SA'18） | 用户研究 + **人脸识别正确率** + 运行时间 | 256×256 全流程 **0.14 s**（其中变形 0.10 s） |
| **AniGAN**（2021） | **FID** + **LPIPS（多样性）** + 用户偏好（20 人） | face2anime / selfie2anime 双数据集 |
| **DualStyleGAN / Pastiche Master**（CVPR'22） | 用户研究（27 人）+ 风格/内容损失消融 | 示例驱动、1024 分辨率 |
| **JoJoGAN**（2021） | **FID** + LPIPS 讨论 + 身份损失消融 + 用户研究 | FID：JoJoGAN **109.9** vs StyleGAN-NADA 174.8 / BlendGAN 93.5 / Ojha 61.8（越低越好） |
| **VToonify**（SA'22） | 用户研究（31 人）+ 身份保持 + 时序一致性；**明确说 IS/FID 不适用**（非真实数据训练） | 视频场景 |
| **AnimeDiffusion**（2023） | **PSNR / MS-SSIM / FID**（配对上色任务） | 微调 10 epoch：PSNR **25.47**、MS-SSIM **0.9596**、FID **44.19**；未微调 12.42 / 0.8079 / 55.18 |
| **AniFaceDrawing**（SIGGRAPH'23） | **FID**（+ 用户研究） | 与 Danbooru-1k 的参考 FID **70.86** |
| **Enhancing Photo Animation**（ACCV'24） | **自建风格评估网络替代 FID** + 对比 AnimeGAN 系 | 明确指出 ImageNet-Inception FID 对二次元域有偏 |
| **White-box 扩展 GAN**（2021） | **FID** + 用户研究（1–5 分） | — |

**从这张表能提炼出的"这个领域的默认评测组合"**：

```
主指标:  FID ↓  (或 KID ↓，小样本更稳)
主观  :  用户偏好 / 1–5 分  (几乎每篇都有)
补充  :  LPIPS(多样性↑ / 感知↓)、PSNR·SSIM·MS-SSIM(仅配对任务)、参数量·推理耗时
身份  :  ArcFace 余弦相似度 / 人脸识别通过率  (人像类专属，非必报但很能区分优劣)
```

---

## 6. 给你的具体建议（按性价比排序）

### 6.1 该补的指标（结合你已有资产）

| 优先级 | 补什么 | 怎么做（可落地） | 成本 |
|---|---|---|---|
| ⭐⭐⭐ | **FID / KID（对二次元域）** | 参考集用你 `METRICS_PSNR_SSIM.md` 里提到的 `aipracticecafe/anime-faces-256px-v2`（≈8.7 万张）；输出统一缩到 256；用 `torch-fidelity` 或 `pytorch-fid`；**n ≥ 2000** 再下结论 | 中（要算一次特征） |
| ⭐⭐⭐ | **身份保持（ArcFace 余弦相似度）** | `insightface` buffalo_l：输入照片 vs 输出动漫图各提一个人脸 embedding，报均值/中位数与"相似度 > 阈值"的比例。**这是"像不像本人"的量化答案**，也是你对比 AnimeGANv2 / U-GAT-IT / White-box 时最能拉开差距的指标 | 低 |
| ⭐⭐ | **ΔE2000 色差 + 通道均值** | 把已有 `01_normalization_ablation.py` 的均值判断升级为 CIEDE2000（`skimage.color.deltaE_ciede2000`），直接量化"平台直出 vs 本地正确路径"的偏色程度（当前你的偏色案例 = PSNR 20.03 dB，加个 ΔE 会非常直观） | 极低 |
| ⭐⭐ | **用户偏好（2AFC）** | 10–20 张照片 × 4 个模型（AnimeGANv3 / AnimeGANv2 / White-box / U-GAT-IT），同一批人两两选优，报胜率与人数。**注意许可与数据来源**（只用你自己能用的照片） | 低（但要人） |
| ⭐ | **Precision/Recall** | 想看"是否只会一种脸"时才需要（AnimeGAN 类风格化常出现脸同质化） | 中 |
| ⭐ | **对齐版 ONNX 的"平台直出图"回归测试** | 把 §4.7 的一致性测试做成 CI：每次换模型跑 `12_eval_psnr_ssim.py` + ΔE，PSNR 掉到 <40 dB 或 ΔE > 3 就报警 | 低 |

### 6.2 不建议做的

- ❌ **不要**用"输出 vs 原照片"的 PSNR/SSIM 当效果分——无配对风格迁移里它只会奖励"过度保留原图"。
- ❌ **不要**拿不同论文的 FID 直接比大小（特征网络、分辨率、参考集都不同）。想比就自己统一跑一遍。
- ❌ **不要**为了追 FID 换更重的模型：你的核心卖点是 **6.65 MB / 512² / 单次前馈 / 一个 ONNX 自包含**，这在同类里是最优的一档；
  StyleGAN2/扩散路线 FID 可能更低，但**部署形态完全不是一个量级**。

### 6.3 如果平台表单必须填"对比实验"

用这个框架（诚实且专业）：

```
基线（统一在 CelebA 子集 n=200，512×512，输出缩到 256 算指标）：
  AnimeGANv3-Ghibli-c1(本模型)  FID=__, KID=__, 身份相似度=__, 延迟=441ms(CPU)
  AnimeGANv2-face_paint_512_v2  FID=__, KID=__, 身份相似度=__, 延迟=___
  White-box Cartoonization      FID=__, KID=__, 身份相似度=__, 延迟=___
  U-GAT-IT selfie2anime(256)    FID=__, KID=__, 身份相似度=__, 延迟=___
用户研究：N 人 2AFC，本模型胜率 __%
工程一致性：平台直出 vs 本地正确路径  PSNR=98.58dB, SSIM=1.0000, ΔE2000=__
```

---

## 7. 论文下载清单（`Anime_v3/docs/papers/`）

**已下载 23 篇**（PDF 完整性已用 `%PDF-` 头 + `%%EOF` 尾 + 首页标题逐个人工核对，索引见 `papers/README.md`）：

| 文件 | 标题 | 出处 |
|---|---|---|
| `01_U-GAT-IT_AdaLIN_ICLR2020.pdf` | U-GAT-IT: Unsupervised Generative Attentional Networks with AdaLIN | ICLR 2020 |
| `02_WhiteBox_Cartoonization_CVPR2020.pdf` | Learning to Cartoonize Using White-Box Cartoon Representations | CVPR 2020 |
| `03_CartoonGAN_CVPR2018.pdf` | CartoonGAN: GANs for Photo Cartoonization | CVPR 2018 |
| `05_CariGANs_Photo2Caricature_SIGA2018.pdf` | CariGANs: Unpaired Photo-to-Caricature Translation | SIGGRAPH Asia 2018 |
| `06_AniGAN_AnimeFace_2021.pdf` | AniGAN: Style-Guided GANs for Unsupervised Anime Face Generation | arXiv 2102.12593 |
| `07_PasticheMaster_DualStyleGAN_CVPR2022.pdf` | Pastiche Master: Exemplar-Based High-Resolution Portrait Style Transfer | CVPR 2022 |
| `08_JoJoGAN_OneShotFaceStylization.pdf` | JoJoGAN: One Shot Face Stylization | arXiv 2112.11641 |
| `09_VToonify_PortraitVideoToonify.pdf` | VToonify: Controllable High-Resolution Portrait Video Style Transfer | SIGGRAPH Asia 2022 |
| `10_StyleGAN-NADA_2108.00946.pdf` | StyleGAN-NADA: CLIP-Guided Domain Adaptation | SIGGRAPH 2022 |
| `11_AnimeDiffusion_2303.11137.pdf` | AnimeDiffusion: Anime Face Line Drawing Colorization via Diffusion | arXiv 2303.11137 |
| `12_PhotoAnimation_AugStylistic_ACCV2024.pdf` | Enhancing Photo Animation: Augmented Stylistic Modules… | ACCV 2024 |
| `13_AniFaceDrawing_2306.07476.pdf` | AniFaceDrawing: Anime Portrait Exploration during Your Sketching | SIGGRAPH 2023 |
| `14_WhiteBox_ExtendedGAN_2107.04551.pdf` | White-Box Cartoonization Using An Extended GAN Framework | IJAEST 2021 |
| `20_CycleGAN_ICCV2017.pdf` | Unpaired Image-to-Image Translation using Cycle-Consistent GANs | ICCV 2017 |
| `21_CUT_ContrastiveUnpaired_ICCV2021.pdf` | Contrastive Learning for Unpaired Image-to-Image Translation | ECCV 2020 |
| `22_FastNeuralStyle_Johnson2016.pdf` | Perceptual Losses for Real-Time Style Transfer and SR | ECCV 2016 |
| `30_Metric_FID_NeurIPS2017.pdf` | GANs Trained by a Two Time-Scale Update Rule…（FID 出处） | NeurIPS 2017 |
| `31_Metric_LPIPS_CVPR2018.pdf` | The Unreasonable Effectiveness of Deep Features as a Perceptual Metric | CVPR 2018 |
| `32_Metric_ImprovedPrecisionRecall.pdf` | Improved Precision and Recall Metric for Assessing Generative Models | NeurIPS 2019 |
| `33_Metric_KID_MMD_Demystifying.pdf` | Demystifying MMD GANs（KID 出处） | ICLR 2018 |
| `34_Metric_ArtFID_ECCV2022.pdf` | ArtFID: Quantitative Evaluation of Neural Style Transfer | ECCV 2022 |
| `35_Metric_PieAPP_CVPR2018.pdf` | PieAPP: Perceptual Image-Error Assessment through Pairwise Preference | CVPR 2018 |
| `36_Metric_RethinkingFID_2024.pdf` | Rethinking FID: Towards a Better Evaluation Metric for Image Generation | arXiv 2401.09603 |

### ⚠️ 唯一没下到的一篇：DTGAN（AnimeGANv3 自己的论文）

- 题录：Gang LIU, Xin CHEN, Zhixiang GAO, *A Novel Double-Tail Generative Adversarial Network for Fast Photo Animation*,
  IEICE Trans. Inf. Syst., **E107.D(1): 72–82 (2024)**, DOI [10.1587/transinf.2023EDP7061](https://doi.org/10.1587/transinf.2023EDP7061)（**JOURNAL FREE ACCESS**）
- PDF 直链（**手动**用浏览器打开即可下）：<https://www.jstage.jst.go.jp/article/transinf/E107.D/1/E107.D_2023EDP7061/_pdf/-char/en>
- 失败原因：这篇 PDF **有 21 MB**（页面标注 "Download PDF (21154K)"）。本机到 J-STAGE 的连接在传到
  0.3–1 MB 时就被反复 `Connection was reset`（试过：直连、断点续传、限速、cookie+Referer、三个 CORS 代理、
  IEICE 官方镜像 globals.ieice.org 域名解析失败）。**这是链路问题，不是文件问题**——你在浏览器里点开应该能正常下。
- 下到后放进 `papers/04_DTGAN_AnimeGANv3_IEICE2024.pdf` 即可，`download_papers.ps1` 会自动识别已存在并跳过。
- 摘要里的关键结论已记录在本文 §1（双尾结构、LADE、两个新损失、推理期 1.02 M 参数）。

### 另外两篇只能给题录（付费墙 / 无公开版）

- **AnimeGAN (v1)**: Jie Chen, Gang Liu, Xin Chen, *AnimeGAN: A Novel Lightweight GAN for Photo Animation*,
  ICAIS 2020, Springer, DOI 10.1007/978-981-15-5577-0_18（**付费墙**，无 arXiv 版）。
  AnimeGANv2 没有单独论文，方法即出自这一篇 + 官方仓库演进。
- **AnimeGANv2 的工程细节**最权威的来源其实是仓库 README 与 `REPRODUCTION_Ghibli.md` 里的实测对比（8.25 MB / 387 节点 / 256 固定尺寸）。

### 下不到时怎么重试

```powershell
# 重跑下载脚本（只补缺失/损坏的；-Force 全部重下）
& D:\intelligence_system\Anime_v3\docs\papers\download_papers.ps1
# 只补 DTGAN（限速 + 长超时，网络好的时候才可能成功）
curl.exe -L --limit-rate 300k -o 04_DTGAN_AnimeGANv3_IEICE2024.pdf `
  "https://www.jstage.jst.go.jp/article/transinf/E107.D/1/E107.D_2023EDP7061/_pdf/-char/en"
```

---

## 8. 诚实声明（写进任何对外材料前请保留）

- 本调研**没有复现任何对比模型**，表中的"体量/耗时"除标注"实测"外均来自论文原文或作者仓库；
  **跨论文数值（尤其 FID）不可直接横比**，因为特征网络、分辨率、参考集、样本量都不同。
- FID/KID 的绝对值对**参考集选择极其敏感**；本项目若要用，必须固定一套参考集与预处理并写进文档。
- 本报告 §1 里"1.73 M vs 论文 1.02 M"的差异是**基于 ONNX 权重求和的推断**，机制解释尚未经论文正文确认。
- 许可：AnimeGAN 系**仅限非商业**；其余模型需逐个核对 LICENSE 与训练数据版权。用于课程/学术/教学没问题，商用必须先谈授权。

---

## 附：本次新增的文件

```
Anime_v3/docs/
├── PRIOR_ART_AND_METRICS.md          ← 本文（调研报告）
└── papers/
    ├── README.md                     ← 23 篇论文索引（标题/出处/为什么相关）
    ├── download_papers.ps1           ← 可重跑的下载脚本（缺失/损坏自动补）
    ├── _extract_metrics.py           ← 从 PDF 里抽"用了哪些指标/参数量/速度"的扫描脚本
    ├── _metrics_scan.json            ← 上面脚本的扫描结果（23 篇）
    └── *.pdf                         ← 23 篇论文
```
