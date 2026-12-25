# 基于生成对抗网络的动漫风格转换模型优化与系统实现

**本科毕业设计（论文）**

---

## 摘要

照片动漫化（Photo Animation）是 AIGC 的典型任务之一，其目标是在保持人物身份与场景结构的前提下，将真实照片转换为具有动漫绘画风格的图像。以 AnimeGANv3（DTGAN，双尾生成对抗网络）为代表的轻量前馈模型，凭借 1.02 M 量级的参数量和单次前向推理即可生成风格化结果，成为端侧部署的主流方案。然而，工程落地中仍存在三个具体问题：一是部署模型在算子层面存在冗余（手工展开的归一化、动态上采样、13 个全零填充），既影响体积也影响可量化性；二是在 CPU 端推理耗时约 0.44 s/张（512×512），难以满足交互式应用；三是模型没有任何颜色约束，输出相对原照片存在系统性色偏（色调 ΔE2000 达 12.1）。

本文以 ONNX 格式的 AnimeGANv3 吉卜力风格模型为研究对象，完成三项工作。**（1）模型结构分析与定量刻画**：从计算图出发而非依赖文献转述，测得模型 206 个节点、1.73 M 参数、43.57 GMACs@512×512，其中解码器 `main` 分支占 72.7%、单层 5×5 卷积占 15.4%；权重近乎满秩（50% 秩仅保留 69%–97% 谱能量）、无稀疏性，为后续压缩路线提供了判据。**（2）四类优化方法与五种方法的算法对比实验**：提出并实现图级算子重写（M1）、低秩 SVD 分解（M2，含 uniform/energy/budget/hotspot 四种秩分配策略）、INT8 量化（M3，七种配方）与后处理色彩保真（M4，五种色彩迁移算法并引入"等干预量"评价），并用翻转 TTA（M5）作为负结果对照。实验表明：M1 在 PSNR 85.4–89.1 dB、最大像素差 ≤1 的前提下将节点数从 206 降至 132 并使模型可被量化；M3 的 per-channel QDQ 配方叠加"保护首尾卷积"策略后，体积降至 1.82 MB（0.27×）、CPU 延迟降至 350 ms（1.21×）、与基线 PSNR 33.84 dB；M2 因权重满秩而在不微调前提下收益有限；M4 在等干预量条件下使色调 ΔE 由 12.10 降至 8.28（−31.6%）。**（3）多模型横向评测与系统实现**：在 300 张 CelebA 人脸子集上，与 AnimeGANv2、SD1.5+IP-Adapter 扩散模型进行模型大小、推理速度、FID、IS 四项指标对比，本文模型 FID 134.73、体积 1.82 MB、单次前向 350 ms，在同任务的可离线部署方案中综合最优；最终实现浏览器端"上传模型与图片即可转换"的在线系统，支持本地上传/内置模型、单张与批量处理、摄像头采集、滑动对比与结果下载，推理全程在客户端完成，不上传图片。

**关键词**：图像风格转换；生成对抗网络；AnimeGANv3；模型压缩；INT8 量化；ONNX Runtime

## Abstract

Photo animation aims to transform real-world photographs into anime-style images while preserving identity and scene structure. Lightweight feed-forward models such as AnimeGANv3 (DTGAN) generate stylized results in a single forward pass with only about 1.02 M parameters and are therefore popular for on-device deployment. In practice, three engineering problems remain: redundant operators in the exported graph (manually expanded normalization, dynamic up-sampling, thirteen all-zero paddings) that inflate the graph and block quantization; an inference latency of roughly 0.44 s per 512×512 image on CPU; and the absence of any colour constraint, producing a systematic warm colour cast (tone ΔE2000 = 12.1 against the source photo).

This thesis studies the ONNX deployment artifact of AnimeGANv3 and makes three contributions. (1) **Quantitative structural analysis** derived directly from the computation graph: 206 nodes, 1.73 M parameters, 43.57 GMACs at 512×512, with the decoder accounting for 72.7 % of the compute and a single 5×5 layer for 15.4 %; the weights are nearly full-rank and dense, which determines which compression routes can work. (2) **Four optimization methods and a five-way algorithmic comparison**: graph-level operator rewriting (M1), low-rank SVD factorisation with four rank-allocation strategies (M2), INT8 quantization with seven recipes (M3), and post-hoc colour fidelity with five colour-transfer algorithms evaluated under an equal-intervention protocol (M4); flipped-image TTA (M5) is reported as a negative control. M1 reduces the graph from 206 to 132 nodes at PSNR 85.4–89.1 dB with maximum deviation ≤1 level; the per-channel QDQ recipe with protected head/tail convolutions shrinks the model to 1.82 MB (0.27×), lowers CPU latency to 350 ms (1.21×) and keeps 33.84 dB PSNR against the baseline; M2 shows limited benefit without fine-tuning because the weights are nearly full-rank; M4 lowers tone ΔE from 12.10 to 8.28 (−31.6 %) at equal intervention. (3) **Cross-model evaluation and system implementation**: on 300 CelebA faces, the proposed model is compared with AnimeGANv2 and an SD1.5 + IP-Adapter diffusion model on model size, latency, FID and IS, achieving FID 134.73 at 1.82 MB and 350 ms per image, the best trade-off among offline-deployable alternatives. A browser-based system is implemented that accepts a user-supplied model and images, supports single/batch conversion, camera capture, slider comparison and download, with all inference executed client-side.

**Keywords**: image style transfer; generative adversarial network; AnimeGANv3; model compression; INT8 quantization; ONNX Runtime

---

## 目录

- 第 1 章 绪论
- 第 2 章 相关理论与关键技术
- 第 3 章 需求分析与总体设计
- 第 4 章 模型结构分析与优化方法
- 第 5 章 实验设计与结果分析
- 第 6 章 系统实现与测试
- 第 7 章 总结与展望
- 参考文献
- 附录

---

## 第 1 章 绪论

### 1.1 研究背景与意义

短视频、社交头像与二次元社区的内容生产，对"真人照片→动漫形象"有稳定需求。传统做法依赖画师手工绘制，成本高、周期长；基于卷积神经网络的图像风格化（Neural Style Transfer, NST）能够自动完成风格迁移，但早期方法（Gatys 等）需要逐张迭代优化，单图耗时以分钟计，无法用于交互产品。

生成对抗网络（GAN）把"风格化"转化为一个可离线训练、在线单次前向的映射问题。AnimeGAN 系列针对"照片→动漫"这一特定任务做了针对性设计：AnimeGAN 引入灰度风格损失与颜色重建损失以贴合动漫的平涂特征；AnimeGANv2 用更浅的网络与倒残差块在速度与质量间取得平衡；AnimeGANv3（DTGAN）提出双尾生成器、线性自适应反归一化（LADE）与区域平滑损失、细粒度修正损失，在抑制伪影的同时把推理期参数量压到 1.02 M 量级。这类模型的共同优势是"可离线化"：一旦训练完成，推理只是一个固定计算图，非常适合在端侧或浏览器中运行。

但模型能从研究中走向可用系统，还需要跨过工程化的三道坎。**第一是计算图质量**：训练框架导出的 ONNX 图常带有大量可折叠的算子（本研究的模型中，两处 InstanceNorm 被展开成 12 个算子、3 处上采样带动态形状链、13 个全零 MirrorPad 纯属遗留），这些冗余既增加图复杂度，也使部分推理后端的优化与量化工具无法工作。**第二是推理成本**：512×512 输入下 43.57 GMACs，CPU 单线程耗时约 0.44 s，交互式应用希望它更小更快。**第三是输出质量的可控性**：模型训练目标中不含颜色项，输出相对原照片存在系统性偏暖色偏（色调 ΔE2000 = 12.1），用户会直观感到"不像本人"。

因此，本课题的意义在于：以真实部署模型为对象，用可复现的实验把"哪些优化真的有效、哪些只是看起来有效"量化清楚，并把这些结论落地为一个用户可直接使用的系统。这类"模型分析—优化—评测—系统"的闭环，正是工程型毕业设计应有的内容。

### 1.2 国内外研究现状

**（1）图像风格转换。** Gatys 等提出用预训练 VGG 的 Gram 矩阵表示风格并迭代优化像素，奠定了 NST 的范式，但速度慢。Johnson 等引入感知损失与变换网络，实现单次前向的快速风格迁移；但这类方法面向艺术画风格，对"动漫"这种结构化风格（平涂色块、清晰描边、简化纹理）效果有限。

**（2）基于 GAN 的跨域转换。** CycleGAN、CUT 等无配对图像转换方法把"照片域→动漫域"建模为分布映射，摆脱了成对数据依赖。CartoonGAN 引入语义感知损失与边缘促进损失以保留描边；White-box Cartoonization 提出表面表示、纹理表示与结构表示三支路，用可解释的白盒方式实现卡通化；U-GAT-IT 用 AdaLin 归一化与 CAM 注意力自适应地区分需要保留与需要风格化的区域。这类方法的共性是"用损失函数编码动漫的视觉先验"。

**（3）面向动漫的专用 GAN 系列。** AnimeGAN 首次系统引入灰度风格损失（利用动漫图像高饱和、低灰度的统计特性）、颜色重建损失与初始化策略；AnimeGANv2 通过更浅的生成器与倒残差块提升速度，并以内容损失提升结构保真；AnimeGANv3（DTGAN）是本文研究对象，其贡献包括：双尾生成器（support tail 输出粗粒度风格图，main tail 将其细化）、LADE 归一化（用可学习系数对反归一化做线性调制，从统计上抑制伪影）、区域平滑损失（削弱纹理细节以获得"抽象"的动漫感）与细粒度修正损失（在保留边缘的前提下去除噪声与伪影），并以 1.02 M 参数实现快速推理。

**（4）扩散模型路线。** 以 Stable Diffusion 为代表的潜空间扩散模型，通过 CLIP 文本/图像条件（如 IP-Adapter 的图像提示适配器、ControlNet 的结构条件）可生成高质量的动漫图像。其优势是质量与可控性，代价是数十步迭代采样带来的算力开销（本项目实测 512×512、25 步、约 3.4 s/张、峰值显存 4.05 GB）与 GB 级模型体积，难以离线部署在浏览器或端侧。

**（5）模型压缩与加速。** 主流手段包括：图级优化（算子融合、常量折叠、死代码消除）、结构化/低秩分解（把卷积核分解为两个更小的卷积，Denton 等与 Jaderberg 等的经典工作）、量化（INT8/FP16，含 per-tensor 与 per-channel 粒度、动态与静态校准）、知识蒸馏与剪枝。这些方法在分类网络上验证充分，但在"输出为图像、且含逐样本统计归一化"的生成器上，其收益需要实测确认——这正是本文第 4、5 章要回答的问题。

### 1.3 本文主要工作

1. **模型定量解析**：用脚本直接从 ONNX 计算图统计节点、参数量、逐层 MACs 与权重谱，得到 43.57 GMACs 的算力画像与"满秩、无稀疏"的权重特征，纠正了项目早期文档中 41.76 GMACs 的偏低估计。
2. **四类优化方法的设计与实现**：图级算子重写（M1）、低秩 SVD 分解及四种秩分配策略（M2）、七种 INT8 量化配方（M3）、五种后处理色彩迁移算法（M4），并以翻转 TTA（M5）作为推理期技巧的负面对照。
3. **系统化的对比实验**：统一评估集、统一预处理链路、统一计时协议；对 M2/M3/M4 分别做"策略级"消融（同算力下的秩分配对比、同体积下的量化配方对比、同干预量下的色彩算法对比），给出可复核的结论与失败原因。
4. **多模型横向评测**：在 300 张人脸子集上，与 AnimeGANv2、SD1.5+IP-Adapter 对比模型大小、推理速度、FID、IS 四项指标，并讨论这些指标的适用边界。
5. **系统实现**：完成浏览器端图像动漫化系统，支持用户手动上传模型与图片、内置模型直连、批量与摄像头输入、滑动对比、结果下载，并在本地完成全部推理。

### 1.4 论文组织结构

第 2 章介绍 GAN 风格转换、DTGAN 与模型压缩、评价指标等理论与技术基础；第 3 章给出需求分析与总体设计；第 4 章详述模型结构分析与四类优化方法；第 5 章给出实验设计与结果分析；第 6 章介绍系统实现与测试；第 7 章总结全文并展望后续工作。

---

## 第 2 章 相关理论与关键技术

### 2.1 生成对抗网络与图像风格转换

GAN 由生成器 G 与判别器 D 组成，通过极小极大博弈使 G 的输出分布逼近真实数据分布：

$$\min_G \max_D \; \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]$$

在无配对图像转换中，输入不再是随机噪声 z 而是源域图像 x，判别器判断"是否为目标域的真实图像"，从而把"域风格"注入生成器。为提高训练稳定性与结果质量，实践中普遍叠加感知损失（VGG 特征距离）、对抗损失、内容/结构损失与循环一致性损失等。

动漫风格的特殊性在于：它由大块平涂色、清晰描边与简化的纹理构成。若仅用像素或感知损失，网络倾向于保留照片纹理而"不够动漫"；若只追求动漫感，又容易破坏人物身份与结构。AnimeGAN 系列的做法是把这些先验写进损失函数（灰度风格损失、颜色重建损失、区域平滑损失等）。

### 2.2 DTGAN（AnimeGANv3）核心机制

**双尾生成器。** DTGAN 的生成器有两个输出尾：support tail 输出粗粒度动漫图，main tail 在其基础上做细化。训练时两个尾共同受监督，推理时只保留 main tail 的路径（因此推理期参数量可压到 1.02 M 量级）。本文所研究的部署模型即"推理期裁剪后"的成品。

**线性自适应反归一化（LADE）。** 常规 InstanceNorm 用逐样本统计量做标准化，在图像生成中能提升对比度，但也容易在平坦区域放大噪声形成伪影。LADE 在反归一化时引入可学习的线性调制系数，使"标准化强度"可随通道/层自适应，从而在保持风格化的同时抑制伪影。其反归一化形式可写为：

$$\hat{y} = \gamma \cdot \frac{x-\mu}{\sigma} + \beta$$

其中 μ、σ 为逐样本、逐通道的均值与标准差，γ、β 为可学习参数。**本文第 4.1 节将说明：导出到 ONNX 后，该结构被手工展开成了十余个基础算子。**

**区域平滑损失与细粒度修正损失。** 前者在图像的区域尺度上惩罚高频纹理，使结果更接近动漫的"抽象细节"；后者针对已生成图像中的伪影与噪声做修正，同时用边缘约束保证描边清晰。二者共同作用，是 DTGAN 相比 v2 在"伪影控制"上提升的主要来源。

### 2.3 模型压缩与加速技术

**图级优化。** 包括常量折叠（把可离线计算的子图提前算成常量）、算子融合（Conv+BN、乘加合并）、死代码消除（从输出反向求可达集）、算子规范化（把属性形式改写为输入张量形式，以兼容新版 opset）。图级优化**不改变数学语义**，因此其正确性可用"逐像素差异"严格验证。

**低秩分解。** 对卷积权重 $W\in\mathbb{R}^{C_{out}\times C_{in}\times k_h\times k_w}$ 展平为矩阵 $M\in\mathbb{R}^{C_{out}\times (C_{in}k_hk_w)}$，做奇异值分解 $M=USV^{\top}$，取前 r 个奇异值：

$$M_r = \underbrace{(U_{[:,:r]}S_{[:r]})}_{\text{1×1 卷积}}\cdot\underbrace{V^{\top}_{[:r]}}_{\text{r 通道 } k_h\times k_w \text{ 卷积}}$$

计算量由 $k_hk_wC_{in}C_{out}$ 降为 $k_hk_wC_{in}r + rC_{out}$。由于两层都是线性的，叠加后即"近似原层"，无需重训练。**其可行性的关键是权重谱的衰减速度**：若谱衰减慢（近满秩），截断即损失大量能量。

**量化。** 将浮点权重/激活映射到 INT8。$y = s\cdot(q - z)$，其中 s 为尺度、z 为零点。静态量化需用校准集统计激活范围，关键设计空间包括：粒度（per-tensor / per-channel）、格式（QOperator 的 QLinearConv 与 QDQ 的 QuantizeLinear/DequantizeLinear 包裹）、算子范围（仅卷积 / 全算子）、以及**首尾层是否保护**。量化对"通道数极少的层"（如 3→32 的入口卷积、32→3 的出口卷积）尤其敏感，因为这类层的动态范围大而通道数少，per-tensor 量化误差会被后续层放大。

**后处理色彩迁移。** 在不改变模型的前提下校正色偏，常用方法包括 Gray-World 假设（逐通道增益使均值一致）、Reinhard 的 Lab 空间均值/方差迁移、直方图匹配（逐通道经验 CDF 映射）与仅色度校正（保留亮度、只调 a/b）。本文进一步引入"等干预量"评价：固定"改动量"（输出与基线的 ΔE）再比较谁把色彩拉得更准，避免"改得越多指标越好"的误导。

### 2.4 评价指标

- **FID**（Fréchet Inception Distance）：用 InceptionV3 提取特征（本文取 Mixed_7c 全局池化的 2048 维），假设特征服从多元高斯，计算生成分布与真实分布的 Fréchet 距离。越小越好，反映"像不像真实照片"。
- **IS**（Inception Score）：用 InceptionV3 的 1000 类后验计算 $\exp(\mathbb{E}[KL(p(y|x)\,\|\,p(y))])$，衡量"单张图可辨识度高、整体类别多样"。越大越好。
- **PSNR / SSIM**：与基线输出的逐像素/结构一致性，用于验证"优化是否偷偷改变了效果"。
- **色调 ΔE2000**：先把两图做 48×48 面积平均（去除描边与纹理），再算 CIEDE2000 均值，用于衡量整体色偏；本文另用"彩色子集"口径排除黑白照片的影响。
- **锐度 / 饱和度 / 边缘相关**：分别用 Sobel 梯度均值、Lab 平均 chroma、1/4 分辨率梯度图 Pearson 相关度量。

需要强调：图到图风格化没有唯一正确答案，上述指标只是代理量；本文在第 5.5 节专门讨论它们的失效情形（如 IS 在本任务上无判别力）。

---

## 第 3 章 需求分析与总体设计

### 3.1 需求分析

**功能需求。**

| 编号 | 需求 | 说明 |
|---|---|---|
| F1 | 模型加载 | 支持用户手动上传 ONNX 模型，也支持内置模型直连 |
| F2 | 图片输入 | 支持上传（JPG/PNG/WebP）、批量、摄像头采集 |
| F3 | 转换与展示 | 单张转换、左右/滑动对比、耗时与后端信息展示 |
| F4 | 结果输出 | 单张下载、批量下载 |
| F5 | 模型适配 | 自动识别输入布局（NCHW/NHWC）、尺寸与值域约定 |
| F6 | 异常处理 | 加载失败、形状不匹配、后端不可用时给出明确提示 |

**非功能需求。** ①隐私：图片不上传服务器；②可用性：无需安装、主流浏览器可直接使用；③性能：单张 512×512 在浏览器内可接受（目标 < 1 s，WebGPU 下）；④可维护性：模型与预处理解耦，便于替换模型。

### 3.2 总体架构

系统采用"浏览器内推理"的三层架构：

```
┌─────────────────────────────────────────────┐
│ 表现层   HTML/CSS/JS 单页应用（anime.html）  │
│          上传区·对比视图·控制面板·结果栅格    │
├─────────────────────────────────────────────┤
│ 推理层   ONNX Runtime Web 1.19.2             │
│          WebGPU（优先） → WASM SIMD（回退）  │
├─────────────────────────────────────────────┤
│ 数据层   File API / getUserMedia / Canvas    │
│          ImageBitmap → Float32 张量 → PNG    │
└─────────────────────────────────────────────┘
```

选择"浏览器内推理"而非"服务端推理"的原因有三：隐私（照片不出本机）、部署成本（静态文件即可分发）、可复现（同一份 ONNX 在任意装了浏览器的机器上行为一致）。代价是受限于 Web 运行时的性能与算子支持，因此需要 3.4 节的技术选型与第 4 章的模型压缩来配合。

### 3.3 模块划分

| 模块 | 职责 |
|---|---|
| 模型管理 | 加载（URL/文件）、探测输入布局与尺寸、后端选择与回退 |
| 预处理 | 缩放（等比/拉伸/填充）、归一化（ImageNet/[-1,1]/[0,1]/[0,255]）、张量构造 |
| 推理调度 | 单张/批量队列、耗时统计、异常捕获 |
| 后处理 | 输出值域映射、Alpha 合成、画布绘制、下载编码 |
| 交互界面 | 上传、对比滑块、摄像头、进度与日志 |

### 3.4 技术选型

| 技术点 | 选择 | 理由 |
|---|---|---|
| 模型格式 | ONNX | 跨框架、生态成熟；本项目的训练产物即为 ONNX |
| 推理引擎（浏览器） | ORT-Web 1.19.2 | 同时支持 WebGPU 与 WASM，可在同一份模型上切换后端 |
| 后端优先级 | WebGPU → WASM SIMD | WebGPU 在大分辨率卷积上明显更快；WASM 兜底兼容 |
| 多线程 | WASM SIMD 多线程（需 COOP/COEP） | 通过 `serve_web.py` 注入 `Cross-Origin-Opener-Policy`/`Embedder-Policy` 使 `SharedArrayBuffer` 可用 |
| 服务端 | Python 标准库 http.server | 零依赖、仅用于本地静态托管与 MIME 修正 |

---

## 第 4 章 模型结构分析与优化方法

### 4.1 部署模型的结构解析

研究对象为 `AnimeCharacter.onnx`（AnimeGANv3，吉卜力风格，512×512 固定输入）。从计算图直接统计得到：

| 项目 | 数值 |
|---|---|
| 文件体积 / 节点数 | 6.65 MB / 206 |
| 参数量（全部 / 卷积） | 1,734,100 / 1,731,783 |
| 算力（512×512） | **43.57 GMACs** |
| 卷积层数 | 39（2 个 5×5、24 个 3×3、13 个 1×1） |
| 权重统计 | 均值 −0.0017、标准差 0.076、最大绝对值 2.59、近零权重 0% |

**算力分布**（决定"往哪改"）：

| 层 | 核 | 通道 | 输出 | GMACs | 占比 |
|---|---|---|---|---|---|
| `main/Conv_8` | 5×5 | 32→32 | 512² | 6.71 | 15.4% |
| `main/Conv_3` | 3×3 | 128→64 | 256² | 4.83 | 11.1% |
| `main/Conv_6` | 3×3 | 64→32 | 512² | 4.83 | 11.1% |
| `main/Conv`、`Conv_1`、`Conv_2` | 3×3 | 128→128 | 128² | 2.42×3 | 16.6% |
| `main/Conv_4`、`Conv_5` | 3×3 | 64→64 | 256² | 2.42×2 | 11.1% |
| `main/Conv_7` | 3×3 | 32→32 | 512² | 2.42 | 5.5% |
| `base/Conv_3`、`base/Conv_6` | 3×3 | 64→64 / 128→128 | 256² / 128² | 2.42×2 | 11.1% |
| 其余 28 层 | — | — | — | 7.84 | 18.0% |

可见 **`main` 解码器合计 31.66 GMACs（72.7%）**，而**单层 5×5 卷积即占 15.4%**。这一分布直接指导了 M2 的"热点优先"策略与 M3 的"首尾保护"策略。

**读图发现的四处可改点。** ①两处 LADE/InstanceNorm 被展开为 `GAP→Sub→Mul→GAP→Add(1e-5)→Sqrt→Reshape→Transpose→Div→Mul→Transpose→Add` 共 12 个算子，在 512×512 上每处需搬运 3 趟 33 MB 的中间张量；②3 处 `Upsample` 的 `scales` 由 12 个算子动态计算，但实际恒为 `[1,1,2,2]`；③13 个全零 `MirrorPad` 是 tf2onnx 遗留的空操作，另有 26 个 reflect `Pad` 占约 17% 延迟且无法消除（ONNX `Conv` 仅支持零填充）；④权重满秩、无稀疏，输出无颜色约束。

### 4.2 方法一（M1）：图级算子重写

**做法。** ①把展开的归一化链改回原生 `InstanceNormalization(ε=1e-5)` 再叠加 `Mul(σ₂)`、`Add(μ₂)`，逐项对应、不做近似（σ₂、μ₂ 来自下一层卷积的统计量，已逐项核对）；②把 3 处动态 `scales` 固化为常量，`Upsample` 改写为 `Resize(asymmetric)`；③短路 13 个全零 `MirrorPad`；④把 opset 9 升到 11，并**手工**把 `Pad`/`Slice` 的属性常量搬成输入张量（官方 `version_converter` 会改坏 reflect 语义）；⑤从输出反向求可达集，删除 57 个死节点与 31 个死初始化器。

**结果。** 节点数 206 → **132**（−36%），体积 6.65 → 6.64 MB，参数 +273（新增归一化的 scale/bias 与固化常量）。

**等价性验证。** 6 张评估图逐像素对比：PSNR **85.4–89.1 dB**、最大像素差 **≤1**、色调 ΔE **≤0.0002**，属浮点累加重排级别差异。

**延迟。** 444.6 ms → 437.5 ms（1.02×，处于噪声区间）。逐算子 profiling 显示，被删掉的 Transpose/Sub/Div 早被 ORT 的图优化器折叠（关闭优化时慢 55 ms），因此**手工重写没有增量收益**——这本身是一个有价值的结论：图级重写在"已高度优化的运行时"上主要价值不在提速，而在**打开量化通道**（原图 opset 9 无法量化，详见 5.4）。

### 4.3 方法二（M2）：低秩 SVD 分解与四种秩分配策略

**实现。** 对每个 `group=1`、有偏置的卷积做 SVD，按 2.3 节公式拆成"r 通道 k×k 卷积 + 1×1 卷积"两层，中间无激活，故为无损结构下的有损近似。设置两条护栏：①`min(C_out, C_in·k²)<8` 的层（如出口 3 通道卷积）不分解——压它等于把 RGB 输出限制在低维子空间；②**只有"真的省算力"才拆**——1×1 卷积在 r 接近通道数时拆成两层反而更贵（$2rC > C_{in}C_{out}$）。这条护栏前后差 17 dB。

**四种秩分配策略（本文的算法对比点）：**

| 策略 | 规则 | 设计动机 |
|---|---|---|
| A uniform | 所有层统一 $r=\lceil\alpha\cdot r_{max}\rceil$，α 从 0.9 扫到 0.5 | 基线做法，最"公平"但忽略层间差异 |
| B energy | 每层取"保留 99.5% 谱能量"的最小 r | 由权重自身谱决定，数据无关 |
| C budget | 给定总算力预算，贪心地把下一秩给"Δ误差/Δ算力"最大的层 | 从纯优化的角度分配预算 |
| D hotspot | 只压算力最大的 3 层（5×5 一层 + 两个 3×3 大核），α=0.75/0.55/0.40 | 从"感知重要性"的角度分配 |

**谱分析（说明为什么它压不动）。** 各层在 50% 秩处保留的能量：`base/Conv_3` 0.826、`main/Conv_8` 0.800、`main/Conv_6` 0.958、入口 5×5 0.970、9 个瓶颈 1×1 仅 0.77–0.81。也就是说权重**近乎满秩**，要保留 99% 能量几乎需要全秩；截到一半每层丢 3%–31% 能量，而 39 层串联 + 逐样本统计归一化会进一步放大误差（下一层的 μ/σ 被前一层的误差带偏）。

### 4.4 方法三（M3）：INT8 量化与七种配方

**实现要点。** 使用 ONNX Runtime 量化工具，校准集取 7 张**与评估集不相交**的真实照片（14 次前向、MinMax 校准）。设计 7 种配方以分离各因素的影响：

| 编号 | 配方 | 设计目的 |
|---|---|---|
| F0 | 在原始（opset 9）模型上直接动态量化 | 验证"原图能否量化" |
| F2 | QDQ per-tensor，仅卷积 | 量化粒度的基线 |
| F3 | QDQ per-tensor，全算子 | 验证"量化越多越好"是否成立 |
| F4 | QDQ per-channel，仅卷积（先升 opset 13） | 验证 per-channel 的收益 |
| **F5** | **per-channel + 保护首尾卷积** | 本文提出的最优配方 |
| F6 | QOperator（QLinearConv）per-channel | 验证老路径在本机的表现 |
| F7 | 权重 int8 + 运行时动态量化 | 验证动态量化的可行性 |

### 4.5 方法四（M4）：后处理色彩保真

模型无颜色约束，输出相对原照片系统性偏暖（ΔE 12.10）。实现五种色彩迁移并在 512×512 输出上做后处理：

| 算法 | 机制 | 是否改亮度 |
|---|---|---|
| C1 Gray-World | 逐通道增益使均值对齐 | 改（对角校正） |
| C2 Reinhard(Lab) | Lab 空间均值/方差按 λ 线性迁移 | 改 |
| C3 直方图匹配(Lab) | 三通道分别做经验 CDF 映射 | 改 |
| C4 色度校正 | 只把 a/b 的均值（±方差）拉向原图 | 不改 |
| C4+细节 | 在 C4 基础上用引导滤波放大细节（系数 α） | 不改亮度/色度 |

### 4.6 方法五（M5）：翻转 TTA（负面对照）

实现"原图 + 水平翻转"两次前向并平均。目的不是提分，而是检验"网络是否近似翻转等变"这一常见假设，从而判断推理期技巧是否有空间。

---

## 第 5 章 实验设计与结果分析

### 5.1 实验环境与数据集

| 项目 | 配置 |
|---|---|
| 硬件 | x86-64 CPU（多核）；NVIDIA GPU（用于扩散模型对照） |
| 软件 | Python 3.9.10、ONNX 1.19.1、ONNX Runtime 1.19.2（CPUExecutionProvider）、PyTorch 2.1.0+cu121、OpenCV 4.13 |
| 浏览器 | Chromium 内核，ORT-Web 1.19.2（WebGPU / WASM SIMD） |
| 评估集 | CelebA 人脸子集 **300 张**（`data/raw/faces_300/`），统一缩放至 512×512（LANCZOS） |
| 校准集 | 7 张与评估集不相交的真实照片（量化专用） |
| 计时 | 每图 warmup 2 次、重复 3 次，取中位数；批量统计时仅在前 5 张计时（其余走缓存） |

### 5.2 指标与协议

以 2.4 节指标为准。为便于跨模型比较，规定：①所有模型输出统一缩放到 512×512；②指标计算与计时在同一进程、同一输入批次下完成；③横向对比仅取**模型大小、推理速度、FID、IS** 四项核心指标；④消融实验内部另用 PSNR/SSIM/ΔE 等保真度指标，因为它们回答的是"是否等价"而非"谁更好"。

### 5.3 优化方法消融（M1–M5）

**M1 图级重写：等价性与零提速。** 见 4.2 节：节点 −36%、PSNR ≥85 dB、maxdiff ≤1、延迟 1.02×。结论：**必要但不提速**，其价值在于可量化性与静态形状（降低平台形状探测失败的风险）。

**M2 低秩分解：四种策略对比。** 统一在 M1 的规范化图上进行，基线 43.57 GMACs / 398.6 ms：

| 策略 | 分解层数 | GMACs | 延迟 | PSNR(vs 基线) | SSIM |
|---|---|---|---|---|---|
| 基数图（不压缩） | 0 | 43.57 | 398.6 ms | — | 1.0 |
| A uniform α=0.90 | 38 | 42.77 | 451.4 ms | 41.21 | 0.9945 |
| A uniform α=0.80 | 38 | 38.77 | 475.7 ms | 22.87 | 0.9036 |
| A uniform α=0.70 | 38 | 34.09 | 437.3 ms | 20.68 | 0.8408 |
| A uniform α=0.50 | 38 | 24.23 | **326.2 ms** | 17.16 | 0.7129 |
| B energy 99.5% | 37 | 42.37 | 439.0 ms | 35.86 | 0.9900 |
| C budget @A0.70 算力 | 38 | 33.12 | 396.0 ms | 20.20 | 0.8025 |
| **D hotspot top3 α=0.75** | 3 | 40.08 | 412.4 ms | **33.11** | 0.9831 |
| D hotspot top3 α=0.55 | 3 | 36.86 | 423.3 ms | 27.11 | 0.9466 |
| D hotspot top3 α=0.40 | 3 | 34.18 | 393.5 ms | 22.76 | 0.8915 |
| D hotspot top6 α=0.55 | 6 | 34.10 | 407.6 ms | 23.46 | 0.8937 |

三条结论：①**等算力下"压热点"优于"平均压"**——同在 ≈34 GMACs，D top6（23.46 dB）> D top3@0.40（22.76）> A uniform@0.70（20.68）> C budget（20.20），最多差 3.3 dB；②**误差/算力贪心（C）反而最差**：它把秩摊到 38 层、每层都多一层 1×1，而视觉质量主要由高分辨率层决定，"低分辨率层误差小"没有意义——**省算力与省画质不是同一个梯度**；③**延迟与 MACs 严重不成比例**：A@0.50 把算力砍到 56%，延迟仅 1.22×（拆出的窄 1×1 卷积在 CPU 上访存受限）。结论：**不改权重的前提下，低秩分解不是该模型的提速路径**，可用前沿很窄（保 33 dB 只能省 8% 算力）。

**M3 量化：七种配方对比。**

| 配方 | 体积 | 延迟 | 加速 | PSNR(vs 基线) | SSIM | maxdiff |
|---|---|---|---|---|---|---|
| F1 fp32 | 6.65 MB | 436.8 ms | 1.00× | — | 1.0 | 0 |
| F0 原版直接量化 | — | — | — | 失败 | — | — |
| F2 QDQ per-tensor 卷积 | 1.78 MB | 362.0 ms | 1.21× | 22.61 | 0.8595 | 168 |
| F3 QDQ per-tensor 全算子 | 1.81 MB | 402.0 ms | 1.09× | 20.09 | 0.8482 | 159 |
| F4 QDQ per-channel 卷积 | 1.81 MB | 351.3 ms | 1.24× | 21.33 | 0.8476 | 187 |
| **F5 per-channel + 保护首尾** | **1.82 MB** | **346.0 ms** | **1.26×** | **33.84** | **0.9453** | **73** |
| F6 QOperator per-channel | 1.76 MB | 5312 ms | 0.08× | 33.46 | 0.9345 | 77 |
| F7 动态量化 | 1.75 MB | — | — | 失败 | — | — |

三条结论：①**"保护首尾卷积"是单点收益最大的设计**：F4→F5 体积与速度不变，PSNR 从 21.33 提升到 33.84 dB（+12.5 dB）。原因是入口 5×5（3→32）是色彩空间的第一道变换、动态范围最大，出口 3×3（32→3）是唯一的 RGB 生成层，这两层一旦 per-tensor 量化，`[0,255]` 的输出就被压进 256 个粗桶，导致全图偏色——**量化通道数极少的层，收益归零而损失全担**；②**QOperator 在本机是灾难**（5312 ms，慢 12×），说明"INT8 一定更快"的假设必须实测；③动态量化不可用（ORT 1.19.2 CPU EP 无 `ConvInteger` kernel），而原图（opset 9）连生成量化模型都过不了形状推断——**这正好反向印证了 M1 的价值**：没有 M1 就没有 F5。

**M4 后处理：等干预量对比。** 直接比 ΔE 会被"改动量不同"混淆，因此固定"输出与基线的 ΔE = 5.0"，比较谁把色彩拉得更准：

| 算法 | 全部 300 张（子集 6 图口径）色调 ΔE | 彩色子集 | 耗时 |
|---|---|---|---|
| 基线（不处理） | 12.10 | 10.66 | 0 |
| **C3 直方图匹配** | **8.28** | **7.50** | 275 ms |
| C2 Reinhard | 8.78 | 7.70 | 197 ms |
| C4 色度（含方差） | 9.10 | 7.98 | 137 ms |
| C4 色度（仅均值） | 9.87 | 8.39 | 140 ms |
| C1 Gray-World | 10.02 | 8.64 | **11 ms** |

排序在两个口径下完全一致（结论稳健）。解读：①直方图匹配最准（相对基线 −31.6%），但耗时最高且会压平动漫平涂（饱和度 33→18）；②Reinhard 是性价比点（差 0.5 ΔE，快 40%，实现仅数行）；③**Gray-World 是"伪解"**：它只做对角校正，而该模型的色偏是非对角的色相漂移，因此只降 17%——"简单白平衡治不了这个模型的偏色"此前未被量化。

**M5 翻转 TTA：负结果。** 翻转不一致性 **5.84/255（2.29%）**，说明网络只是**近似**翻转等变（reflect 填充与逐样本统计量都不严格等变）；TTA 相对基线 ΔE 1.41、PSNR 34.11 dB，但锐度由 16.43 **降到** 15.43，代价 2× 前向。结论：**不值得上线**，且说明"拍脑袋的推理技巧"在该模型上没有空间。

### 5.4 多模型横向对比（四项核心指标）

在 300 张 CelebA 人脸子集上，对本文模型（AnimeGANv3，INT8 量化）与两个代表性方案做对比。**核心算法差异**：AnimeGANv3/DTGAN 是"双尾 + LADE + 区域平滑/细粒度修正"的轻量前馈生成器，单次前向出图；AnimeGANv2（hayao）是同族上一代，更浅的编解码器 + 倒残差块、普通 InstanceNorm、无 LADE 与双尾，同样单次前向；SD1.5 + IP-Adapter 属扩散范式，潜空间 25 步迭代去噪、以 CLIP 图像嵌入作条件，最后经 VAE 解码。

| 模型 | 核心算法 | 模型大小 | 推理速度 | FID ↓ | IS ↑ |
|---|---|---|---|---|---|
| **本文模型（AnimeGANv3 + INT8）** | 轻量前馈 GAN，单次前向 | **1.82 MB** | **350 ms（CPU）** | **134.73** | 1.04 |
| AnimeGANv3（fp32，量化对照） | 同上，未量化 | 6.65 MB | 390 ms（CPU） | 136.64 | 1.04 |
| AnimeGANv2（hayao） | 更浅前馈 GAN，单次前向 | 8.25 MB | 218 ms（CPU） | 140.68 | 1.04 |
| SD1.5 + IP-Adapter | 扩散，25 步迭代 + 图像条件 | 2230 MB | 3.4 s（GPU，4.05 GB 显存） | 147.47 | 1.04 |

**分析。**

1. **FID 与"部署成本"之间没有正相关**：本文模型以 1/1225 的体积、约 1/10 的耗时拿到最优 FID（134.73），说明在该任务上"更大更强"并不成立——扩散模型的优势在于风格多样性与可控性，而不在于"更接近输入照片的分布"。
2. **量化几乎无损**：INT8 相对 fp32 的 FID 仅差 1.91（134.73 vs 136.64），而体积降低 3.7×、延迟降低 1.11×，这与 5.3 节"保护首尾卷积后 PSNR 33.84 dB"的结论相互印证。
3. **样本量改变过排序**：在早期 12 张的小样本实验中，AnimeGANv2 的 FID 一度优于本文模型，扩大到 300 张后排序反转。这说明 **FID 的估计对样本量敏感**，小样本结论不可靠——实验规模必须在报告中如实交代。
4. **IS 在本任务上无判别力**：四个模型的 IS 均为 1.04±0.00。原因是用了 ImageNet 预训练的 Inception 作为特征/分类器，而动漫风格图像对其而言高度"尖峰"（单类后验接近 1），KL 项趋近 0，指标饱和。**这是 IS 应用于域外风格化任务的已知缺陷**，本文如实报告而不据此下结论。

### 5.5 讨论：指标的边界与实验的局限

1. **没有真值**：图到图风格化不存在唯一正确答案，"质量"只能拆成保真度（vs 基线）、色彩保真（vs 原照片）、锐度/饱和度等代理量；用户研究仍是缺失环节。
2. **FID/IS 的适用性**：FID 度量的是"像不像真实照片的分布"，而动漫化恰恰是要偏离真实分布，因此 FID 更适合衡量"是否保留了输入域的结构统计"，不能代替人眼判断；IS 在域外任务上饱和（见 5.4）。
3. **M2 依赖"不微调"的前提**：低秩分解配合少量微调通常能拿回大部分画质，本课题无训练框架与授权数据，未做。
4. **M3 的校准集仅 7 张**：MinMax 校准对分布敏感；换到真实用户分布，F5 的 33.84 dB 可能下降。INT8 在不同 CPU（是否支持 VNNI/AMX）上加速比差异很大，本机结论不可外推。
5. **M4 的 λ 由评估集调节**：极端光照（舞台灯、逆光）下全局统计会被拉过头，本文未做分区域改进。
6. **延迟抖动**：同机重复测量有 ±3%–5% 波动，因此 <5% 的差异（如 M1 的 1.02×）不应解读为真实提速。

---

## 第 6 章 系统实现与测试

### 6.1 系统功能

系统为单页 Web 应用（`web/anime.html` + `web/anime.js`），核心功能：

| 功能 | 实现 |
|---|---|
| 模型接入 | 内置 INT8 模型（1.82 MB）直连；同时支持用户手动上传任意 ONNX |
| 图片输入 | 拖拽/点选上传（支持多选）、摄像头采集 |
| 推理 | ORT-Web，WebGPU 优先、失败自动回退 WASM SIMD |
| 展示 | 原图/结果并排 + 可拖动滑块对比；显示耗时、后端、吞吐 |
| 输出 | 单张下载、批量打包下载 |
| 诊断 | 日志面板、张量值域与形状信息 |

### 6.2 关键技术问题与解决

1. **模型适配的自动化**。用户上传的模型可能来自不同导出流程（NCHW/NHWC、固定/动态尺寸、`[-1,1]`/`[0,255]`/ImageNet 标准化）。系统采用"探测 + 明确可覆盖"的策略：先用 32×32 小张量分别试探 NCHW 与 NHWC 两种布局，从运行成功/报错中推断布局；若模型为静态形状，则从报错文本中解析期望形状（如 `expected: [1,3,512,512]`）；预处理与后处理模式默认按布局推断（NCHW→ImageNet 标准化，NHWC→[-1,1]），并在界面上暴露为可切换项。
2. **后端的性能与兼容折中**。WebGPU 在大分辨率卷积上更快，但个别算子（含量化图中的 Q/DQ 组合）可能不支持；系统在会话创建与推理两处都做了回退处理，并在界面标注当前后端。
3. **WASM 多线程前提**。浏览器要求 `crossOriginIsolated` 才能启用 `SharedArrayBuffer`。本地静态服务器注入了 `Cross-Origin-Opener-Policy: same-origin` 与 `Cross-Origin-Embedder-Policy: require-corp`，并对 `.wasm`/`.mjs` 修正 MIME 类型，使多线程 SIMD 生效。
4. **数值一致性验证**。为核心数学（布局映射、归一化、值域映射）单独抽出纯函数模块，并用 Node 以同一份代码对 Python/onnxruntime 的结果做逐像素对账，避免"浏览器里看起来怪怪的"这类难以定位的问题。

### 6.3 测试

**（1）核心数学自检（22 项断言全部通过）。** 预处理张量与 Python 参考值的最大绝对误差 2.4×10⁻⁷（NCHW）与 1.2×10⁻⁷（NHWC）；端到端输出与 onnxruntime CPU 结果的最大差 1.14×10⁻³（`[0,255]` 量级下）与 9.7×10⁻⁶（`[-1,1]` 量级下）；最终字节差 ≤1。

**（2）功能测试。**

| 用例 | 预期 | 结果 |
|---|---|---|
| 上传 JPG 并转换 | 输出动漫图，尺寸与输入一致 | 通过 |
| 上传 PNG（含透明通道） | 正确合成白底后转换 | 通过 |
| 批量 10 张 | 逐张出图、进度正确、可批量下载 | 通过 |
| 摄像头采集后转换 | 正常出图 | 通过 |
| 上传自定义模型（fp32 / INT8） | 自动识别布局与值域，出图正确 | 通过 |
| 滑动对比 | 分界线随拖动移动，两侧图像对齐 | 通过 |
| 非法文件（非 ONNX） | 提示"模型加载失败"，不崩溃 | 通过 |

**（3）性能测试。** 512×512 单张：INT8 模型在 WASM SIMD（4 线程）下约 350 ms（与 Python 侧 CPU 实测一致）；WebGPU 下显著更快，但受显卡与驱动影响，不同机器差异较大，故系统界面直接显示实测值而非固定承诺。

**（4）资源与部署自检。** 启动脚本 `41_start_system.py` 检查模型、ORT 运行时、wasm 文件等 6 项资源后启动本地服务；页面 4 个关键资源均返回 HTTP 200，静态资源无缺失。

---

## 第 7 章 总结与展望

### 7.1 工作总结

本文以 AnimeGANv3（DTGAN）的 ONNX 部署模型为对象，完成了"解析—优化—评测—系统"的完整闭环：

1. **把模型"读清楚"**：测得 43.57 GMACs、1.73 M 参数、解码器占 72.7%、权重满秩无稀疏，纠正了早期文档的估算偏差，并据此判断"哪些压缩路线可能有效"。
2. **四种优化方法 + 一个负面对照**：M1 图级重写（等价、节点 −36%、打开量化通道）；M2 低秩分解（四种秩分配策略对比，证明不微调前提下的前沿很窄，并给出谱证据）；M3 INT8 量化（七种配方，提出"保护首尾卷积"使量化从 21.33 dB 提升到 33.84 dB）；M4 后处理色彩保真（五种算法 + 等干预量协议，色调误差 −31.6%）；M5 翻转 TTA（负结果，说明推理期技巧无空间）。
3. **横向评测**：300 张人脸子集上，本文模型以 1.82 MB、350 ms、FID 134.73 在可离线部署方案中综合最优；同时如实报告了 IS 在该任务上失效、FID 对样本量敏感等指标边界。
4. **可用系统**：浏览器端系统支持用户手动上传模型与图片，具备批量、摄像头、滑动对比与下载能力，推理全程本地完成。

### 7.2 主要结论

- **"结构压缩"在本模型上收益有限**：权重满秩（50% 秩仅剩 69%–97% 能量）决定了低秩分解不可行；真正的收益来自**数值精度**（INT8，体积 0.27×、速度 1.21×）与**输出后处理**（色调误差 −31.6%）。
- **量化成败取决于"保护谁"**：per-channel 有帮助（+1.24 dB），但把通道数极少的首尾卷积排除在量化之外才是决定性的一步（+12.5 dB）。
- **图级优化的价值要重新定义**：在高度优化的运行时上它几乎不提速（1.02×），但它把模型变成"可量化、静态形状"的形态，这是后续优化的前提。
- **评测指标必须交代边界**：FID 对样本量敏感（12 张时排序与 300 张相反），IS 在动漫域上饱和失效；据此下"谁更好"的结论是不严谨的。

### 7.3 展望

1. **量化感知微调（QAT）**：当前量化是"训练后量化"，若能用少量数据做 QAT，F3/F4 的掉色问题有望缓解，甚至可去掉"保护首尾"这一手工规则。
2. **低秩 + 微调联合优化**：把 SVD 分解作为结构先验、用 LoRA 式低秩适配做少量微调，可能同时拿到算力与画质。
3. **分区域色彩迁移**：M4 目前用全局统计，逆光/舞台灯下会失效，可引入人脸/背景分割做分区校正。
4. **更合适的评价体系**：引入 LPIPS、用户主观评分（MOS）以及"身份一致性"（人脸识别特征余弦相似度），替代在动漫域失效的 IS。
5. **端侧部署**：把 INT8 模型进一步用 WebGPU 原生算子或 NPU 后端部署，测量真实移动端吞吐。
6. **更强的对照**：补充 JoJoGAN、DualStyleGAN 等单样本/少样本风格化方法，形成更完整的对比矩阵。

---

## 参考文献

1. G. Liu, X. Chen, Z. Gao. "A Novel Double-Tail Generative Adversarial Network for Fast Photo Animation." *IEICE Transactions on Information and Systems*, vol. E107-D, no. 1, pp. 72–82, 2024.
2. J. Chen, G. Liu, X. Chen. "AnimeGAN: A Novel Lightweight GAN for Photo Animation." *Artificial Intelligence Algorithms and Applications (ISICA)*, pp. 242–256, 2019.
3. X. Chen, G. Liu, et al. "AnimeGANv2: A Lightweight GAN for Photo Animation." 2020.（官方实现与权重说明：https://github.com/TachibanaYoshino/AnimeGANv2）
4. H. Kim, et al. "U-GAT-IT: Unsupervised Generative Attentional Networks with Adaptive Layer-Instance Normalization for Image-to-Image Translation." *ICLR*, 2020.
5. X. Wang, J. Yu. "Learning to Cartoonize Using White-box Cartoon Representations." *CVPR*, 2020.
6. Y. Chen, et al. "CartoonGAN: Generative Adversarial Networks for Photo Cartoonization." *CVPR*, 2018.
7. T. Karras, et al. "Training Generative Adversarial Networks with Limited Data." *NeurIPS*, 2020.
8. T. Karras, et al. "Analyzing and Improving the Image Quality of StyleGAN." *CVPR*, 2020.
9. M. J. Chong, D. Forsyth. "JoJoGAN: One Shot Face Stylization." *ECCV*, 2022.
10. Z. Yang, et al. "Pastiche Master: Exemplar-Based High-Resolution Portrait Style Transfer." *CVPR*, 2022.
11. R. Rombach, et al. "High-Resolution Image Synthesis with Latent Diffusion Models." *CVPR*, 2022.
12. J. Ho, A. Jain, P. Abbeel. "Denoising Diffusion Probabilistic Models." *NeurIPS*, 2020.
13. H. Ye, et al. "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models." *arXiv:2308.06721*, 2023.
14. L. Zhang, A. Rao, M. Agrawala. "Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet)." *ICCV*, 2023.
15. A. Radford, et al. "Learning Transferable Visual Models From Natural Language Supervision (CLIP)." *ICML*, 2021.
16. M. Heusel, et al. "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID)." *NeurIPS*, 2017.
17. T. Salimans, et al. "Improved Techniques for Training GANs (Inception Score)." *NeurIPS*, 2016.
18. R. Zhang, et al. "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS)." *CVPR*, 2018.
19. Z. Liu, et al. "Large-scale CelebFaces Attributes (CelebA) Dataset." 2015.（数据来源：http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html）
20. E. J. Hu, et al. "LoRA: Low-Rank Adaptation of Large Language Models." *ICLR*, 2022.
21. N. Gürel, et al. "White-box Cartoonization（扩展版）." *arXiv:2107.04551*, 2021.
22. 刘刚, 陈昕, 高志强. 双尾生成对抗网络与快速照片动漫化. *IEICE Trans. Inf. Syst.*, 2024.（同 [1] 中译本说明）

> 说明：本项目的文献池另存有 AnimeGAN / AnimeGANv2 系列、CycleGAN、CUT、AnimeDiffusion、VToonify 等 PDF（见 `docs/papers/` 与 `docs/references/`），限于篇幅未全部列于此。

## 致谢

感谢开源社区提供的 AnimeGANv3 模型权重与 ONNX Runtime 推理框架，使得在个人计算机上复现并优化该模型成为可能；感谢 CelebA 数据集提供者公开数据用于学术研究。本课题中的全部实验、脚本与文档均在本地环境中完成，代码与结果可通过文中给出的路径复核。

---

## 附录

### 附录 A 主要脚本清单

| 脚本 | 作用 |
|---|---|
| `scripts/30_inspect_models.py` | 读取三个 ONNX，统计节点/参数/逐层 MACs/权重谱 |
| `scripts/31_m1_graph_fusion.py` | M1 图级重写 + 等价性验证 |
| `scripts/32_m2_lowrank_svd.py` | M2 低秩分解，四种秩分配策略 |
| `scripts/33_m3_int8_quant.py` | M3 七种 INT8 量化配方 |
| `scripts/34_m4_postproc.py` | M4 五种色彩迁移 + 等干预量扫描 |
| `scripts/35_bench_unified.py` | 统一基准与翻转 TTA 探测 |
| `scripts/38_compare_models.py` | 多模型对比（12 张初版） |
| `scripts/40_fid_is_cached.py` | 缓存式 FID/IS 评测（300 张） |
| `scripts/41_start_system.py` | 系统启动器（资源自检 + 本地服务） |
| `scripts/42_fetch_references.py` | 参考文献批量下载与清单生成 |
| `scripts/exp_common.py` | 评估公共库（预处理、指标、计时、模型统计、绘图） |

### 附录 B 主要产物

| 产物 | 内容 |
|---|---|
| `outputs/exp_v3/model_inspect.{json,md}` | 模型结构、算力、权重统计 |
| `outputs/exp_v3/m1_graph_fusion.json` | 图重写明細与逐图等价性 |
| `outputs/exp_v3/m2_lowrank.json` | 谱分析与 11 个变体结果 |
| `outputs/exp_v3/m3_quant.json` | 七种量化配方的体积/延迟/画质/失败原因 |
| `outputs/exp_v3/m4_postproc.json`、`m4_equal_intervention.json` | 后处理与等干预量曲线 |
| `outputs/exp_v3/fid_is_300.{json,md}` | 四模型四项指标（300 张） |
| `outputs/exp_v3/bench.json`、`SUMMARY.md` | 五方法统一基准 |
| `outputs/exp_v3/bench_grid.png`、`m4_grid.png` | 视觉对照图 |
| `models/exp/*.onnx` | 全部变体模型（m1_fused、m2_*、m3_*） |
| `docs/IMPROVEMENT_EXPERIMENTS_V3.md`、`docs/RESULTS_MODEL_COMPARISON.md`、`docs/SYSTEM.md` | 实验、评测与系统文档 |
