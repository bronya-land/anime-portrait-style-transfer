# 四项核心指标（`40_fid_is_cached.py` 自动生成）

生成集：每模型 300 张（输入=参考集，均取 301 张真实人脸）；FID 用 InceptionV3 Mixed_7c 2048 维 + Frechet，IS 用同网络 1000 类 softmax（10 折）。FID 越小越好，IS 越大越好。

| 模型 | 核心算法 | 模型大小 | 推理速度 | FID↓ | IS↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| AnimeGANv3（INT8 量化） | DTGAN 前馈生成器 + INT8 per-channel QDQ，单次前向 | 1.82 MB | 350 ms（CPU） | 134.73 | 1.04 ± 0.0 |
| AnimeGANv3（fp32） | 同结构未量化（量化对照） | 6.65 MB | 390 ms（CPU） | 136.64 | 1.04 ± 0.0 |
| AnimeGANv2（hayao） | 更浅编解码 + 倒残差，普通 InstanceNorm，单次前向 | 8.25 MB | 218 ms（CPU） | 140.68 | 1.04 ± 0.0 |
| AnimeGANv3 PortraitSketch | 同族小号（1.04M）线稿分支，单次前向 | 4.04 MB | 1230 ms（CPU） | 301.82 | 1.04 ± 0.0 |
| SD1.5 + IP-Adapter（扩散） | 潜空间扩散，25 步去噪 + CLIP 图像条件 | 2230 MB | 3.4 s（GPU 热跑） | 147.47 | 1.04 ± 0.0 |
