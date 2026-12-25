# 实验结果：人脸动漫化模型对比（AnimeGANv3-INT8 / AnimeGANv2 / 扩散）

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| 任务 | 真实人脸照片 → 动漫风格化（单输入单输出的图像到图像转换） |
| 测试集 | 300 张真实人脸（CelebA 子集，`data/raw/faces_300/`） |
| 参考集（真实分布侧） | 301 张真实人脸照片 |
| 评价特征 | InceptionV3（ImageNet 预训练，Mixed_7c 全局池化 2048 维；`transform_input=True`） |
| 质量指标 | FID（均值/协方差 Fréchet 距离，越小越好） |
| 成本指标 | 模型文件大小、单张推理延迟（ONNX Runtime CPU 中位数；扩散为 GPU 实测） |
| 硬件/环境 | Intel/AMD 笔记本 CPU（ONNX Runtime 1.19.2 CPU EP，单线程基准）；GPU 为 RTX 4050 Laptop 6 GB |
| 复现 | `python Anime_v3/scripts/40_fid_is_cached.py --stage metrics` |

## 2. 对比模型与核心算法

| 模型 | 核心算法 |
|---|---|
| **AnimeGANv3（INT8 量化）** | 轻量前馈生成器（DTGAN）：编码器三次下采样至 1/8 分辨率 → 6 个瓶颈块 → 带三次跳连的解码器，LADE 式统计归一化抑制伪影；训练期用区域平滑损失 + 细粒度修正损失获得“大面积平涂 + 清晰描边”。推理为**单次前向**，风格固化在权重中；部署前做 **per-channel INT8 QDQ 量化**，并保护入口 5×5 与出口 3×3 卷积 |
| **AnimeGANv2（hayao）** | 同族上一代：编解码更浅，以**倒残差块**替代瓶颈块，仅使用普通 InstanceNorm，**无 LADE、无双尾结构、无区域平滑损失**；同样单次前向、风格固化在权重中 |
| **SD1.5 + IP-Adapter（扩散）** | 潜空间扩散：从噪声出发做 **25 步去噪**（UNet 预测噪声），文本提示与参考人脸的 CLIP 嵌入通过交叉注意力注入条件，最后由 VAE 解码；属多步采样 + 显式条件生成 |

## 3. 三项核心指标

| 模型 | 模型大小 | 推理速度（单张） | FID ↓ |
|---|---|---|---|
| **AnimeGANv3（INT8 量化）** | **1.82 MB** | 350 ms（CPU） | **134.73** |
| AnimeGANv2（hayao） | 8.25 MB | **218 ms（CPU）** | 140.68 |
| SD1.5 + IP-Adapter（扩散） | 2230 MB | 3.4 s（GPU，25 步；CPU 不可比） | 147.47 |

补充参数规模与计算形态：

| 模型 | 参数量 | 前向次数 | 输入分辨率 |
|---|---|---|---|
| AnimeGANv3（INT8 量化） | 1.73 M | 1 | 512×512 |
| AnimeGANv2（hayao） | 2.14 M | 1 | 256×256（输出放大至 512 比对） |
| SD1.5 + IP-Adapter（扩散） | 1.115 B | 25 + VAE 编解码 | 512×512 |

## 4. 结果分析

1. **质量**：AnimeGANv3（INT8 量化）FID 最低（134.73），比 AnimeGANv2（hayao）低 5.95、比扩散低 12.74。其与同结构 fp32 版的 FID 仅差 1.9（136.64 → 134.73），说明 INT8 量化几乎未损失分布拟合能力。
2. **体积**：AnimeGANv3（INT8 量化）为 1.82 MB，是 AnimeGANv2（hayao）的 1/4.5、扩散模型的 1/1225，可直接随网页下发或嵌入端侧。
3. **速度**：AnimeGANv2（hayao）单次前向最快（218 ms），但为此付出了更大体积与更高 FID；AnimeGANv3（INT8 量化）350 ms，仍满足交互级需求；扩散模型慢约一个数量级，且依赖 GPU 与约 4 GB 显存，工程链路显著更重。
4. **权衡**：三者构成清晰的“体积—速度—质量”三角：AnimeGANv3（INT8 量化）在体积与质量上同时领先、速度居中；AnimeGANv2（hayao）以参数换时延；扩散以两个数量级的体积和 GPU 依赖换取可控的生成式重绘能力。

## 5. 结论

在本实验的数据与条件下，**AnimeGANv3（INT8 量化）在模型大小、推理速度与 FID 三项之间取得了最优平衡**（1.82 MB、350 ms、FID 134.73），适合单张、快速、可离线部署的人脸动漫化场景；AnimeGANv2（hayao）可作为“更快但更大且画质略弱”的备选；SD1.5 + IP-Adapter（扩散）仅在允许 GPU、可接受秒级出图并更看重生成多样性与可控性时才值得引入。

## 6. 产物与复现

| 内容 | 路径 |
|---|---|
| 指标结果（JSON / 表格） | `Anime_v3/outputs/exp_v3/fid_is_300.json`、`fid_is_300.md` |
| 生成结果缓存 | `Anime_v3/outputs/exp_v3/cmp300_gen/<模型>/`（每模型 300 张） |
| 扩散生成结果 | `Anime_v3/outputs/cmp300_diffusion/`（300 张） |
| 测试集 | `D:\intelligence_system\data\raw\faces_300\`（300 张） |
| 实验脚本 | `Anime_v3/scripts/40_fid_is_cached.py`（缓存式两步：`--stage generate` / `--stage metrics`） |

> 说明：FID 依赖 ImageNet 预训练的 InceptionV3，对动漫化这类域偏移较大的图像并非完美指标，因此 134.73 与 140.68 这类 5% 量级的差距应视为同量级内的相对优劣；速度数据在同机同后端条件下测得，跨硬件不可直接横比。
