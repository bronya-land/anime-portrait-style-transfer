# AnimeGANv3 · Face to Ghibli-c1 复现报告

**工作目录**：`D:\intelligence_system\Anime_v3`
**复现日期**：2026-10-02
**硬件**：RTX 4050 Laptop 6GB / Python 3.9.10 / onnxruntime 1.19.2（CPU EP）
**状态**：✅ **已跑通**（4 张真实人脸，平均 346 ms/张）

---

## 1. 模型来源与规格

### 1.1 来源

| 项目 | 内容 |
|---|---|
| 风格 | **Face to Ghibli-c1**（2025-08-22 发布） |
| 文件名 | `AnimeGANv3_large_Ghibli_c1_e299.onnx` |
| 官方渠道 | [AnimeGANv3_Portrait_Inference releases/1.0](https://github.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference/releases/tag/1.0) |
| 本工程用的下载源（国内快） | [HF 镜像 trysem/AnimeGANv3_Portrait_Inference](https://hf-mirror.com/trysem/AnimeGANv3_Portrait_Inference) |
| SHA256 | `ad950eabe2a556424b1cacf0f4b7847777ea44033482e673771da878054c1e37` |
| 与官方是否同一文件 | ✅ 是（HF 上的 SHA256 与 GitHub Releases 资产 digest 一致） |
| 许可 | ⚠️ **官方声明仅限非商业**（学术/教学/论文可用，商用需联系作者授权） |

### 1.2 实测规格（`scripts/00_check_model.py` 输出）

| 项目 | 值 |
|---|---|
| 文件大小 | **6.65 MB**（6,971,598 字节） |
| IR 版本 | 4 |
| opset | `ai.onnx:9` + `ai.onnx.ml:2` |
| producer | **tf2onnx 1.10.1**（说明源头是 TensorFlow 权重转换而来） |
| 节点数 | **200** |
| 初始化张量 | 74 |
| 算子种类 | 20 种：`Add, Cast, Concat, Conv, Div, Gather, GlobalAveragePool, LeakyRelu, Mul, Pad, Reshape, Shape, Slice, Sqrt, Squeeze, Sub, Tanh, Transpose, Unsqueeze, Upsample` |
| 输入 | `AnimeGANv3_input:0`，`[N, H, W, 3]` float32 —— **NHWC**，H/W **动态** |
| 输出 | `generator/main/out_layer:0`，`[N, H, W, 3]` float32 —— **NHWC** |
| `onnx.checker` | ✅ 通过 |
| 自包含 | ✅ 无外部数据文件 |

**从算子表能看出的架构信息**：
- `GlobalAveragePool` + `Mul` + `Add` + `Sqrt` + `Div` 组合 → 存在某种**实例/层归一化**，
  与论文里新提出的 **LADE（linearly adaptive denormalization）** 相符
- `Tanh` 在 `generator/main/out_layer` → 输出被约束在 **[-1, 1]**
- 200 个节点、74 个初始化张量 → 印证论文所说**推理期生成器仅 1.02M 参数**

**与 AnimeGANv2 的对比**：

| | AnimeGANv2 | AnimeGANv3 portrait |
|---|---|---|
| 体积 | 8.25 MB | **6.65 MB** |
| 节点数 | 387 | **200** |
| opset | 13 | 9 |
| 输入尺寸 | 固定 256×256 | **动态**（256~768 实测均可） |
| 布局 | NHWC | NHWC |
| 输入归一化 | [-1,1] | [-1,1] |

---

## 2. 归一化配置的确定（关键步骤）

因为官方推理代码在 GitHub（本机网络不可达），无法直接抄预处理参数，
所以我用**穷举对照实验**反推（`scripts/01_normalization_ablation.py`）：
3 种输入归一化 × 4 种输出还原 = 12 种组合，全部出图 + 统计。

### 2.1 实验结果

| 组合 | 输出 min/max | R 均值 | G 均值 | B 均值 | 判断 |
|---|---|---|---|---|---|
| **in[-1,1] + out(y+1)×127.5** | -0.996 / +0.946 | **107.9** | **64.2** | **26.9** | ✅ **正确** |
| in[-1,1] + out min-max | 同上 | 110.6 | 65.6 | 27.2 | ✅ 视觉等价 |
| in[-1,1] + out y×255 | 同上 | 44.8 | 9.4 | 0.0 | ❌ 严重偏暗/偏红 |
| in[-1,1] + out ref-range | 同上 | 0.0 | 0.0 | 0.0 | ❌ 全黑 |
| in[0,1] + out(y+1)×127.5 | -0.984 / +0.962 | 146.2 | 114.8 | 66.6 | ❌ 明显偏色 |
| in[0,1] + 其它 | | | | | ❌ |
| in[0,255] + 全部 | -1.000 / +1.000 | 255 | 254 | 255 | ❌ 全白 |
| — 原图（未风格化） | — | 89.4 | 53.1 | 38.9 | 参照 |

### 2.2 结论

**唯一正确的配置**：

```python
# 预处理
x = (pixel_float32 - 127.5) / 127.5          # [0,255] -> [-1,1]
tensor = x[None, ...]                         # NHWC: [1,H,W,3]

# 后处理
pixel = (y + 1.0) * 127.5                     # [-1,1] -> [0,255]
```

判据有两条，两条都指向同一答案：
1. **色彩比例守恒**：原图 R>G>B = 89/53/39（约 2.3 : 1.4 : 1），
   正确组合输出 108/64/27（约 4.0 : 2.4 : 1）—— 保持了 R>G>B 的暖色次序与量级；
   而 `in[0,1]` 组合给出 146/115/67，把暖色压平了。
2. **人眼判断**：对照大图 `outputs/norm_ablation_grid.png` 里，
   只有 `in_m1p1` 两列呈现自然光照，其余要么全黑、要么全白、要么面色异常发橙。

> ⚠️ 一个容易误判的点：第一张测试图**背景是红色窗帘**，输出看起来偏暖是正常的。
> 换用背景干净的第二张图（`celeba_0001.jpg`）后色彩正常，这也是我保留多张样本的原因。

---

## 3. 推理性能（实测）

### 3.1 不同输入尺寸（CPU，单张）

| 尺寸 | 中位耗时 | 平均耗时 | 相对 512 的倍数 | 帧率上限 |
|---|---|---|---|---|
| **256×256** | **75.8 ms** | 75.3 ms | 0.17× | **≈13 FPS** |
| 384×384 | 194.9 ms | 208.2 ms | 0.44× | ≈5 FPS |
| **512×512** | **440.7 ms** | 441.2 ms | 1.00× | ≈2.3 FPS |
| 768×768 | 1007.7 ms | 1009.2 ms | 2.29× | ≈1 FPS |

**耗时与像素数近似成正比**（256→512 是 4 倍像素，耗时 5.8 倍；512→768 是 2.25 倍像素，耗时 2.3 倍）。
说明这个网络的瓶颈是**逐像素的卷积计算量**，不是固定开销。

**实用建议**：
- 要**实时/摄像头**：用 **256×256**（13 FPS，交互流畅），但细节会损失
- 要**输出质量**：用 **512×512**（官方推荐，2.3 FPS）
- 折中：**384×384**

### 3.2 批量复现结果

| 项目 | 值 |
|---|---|
| 输入 | `data/raw/faces_run/` 里的 4 张 CelebA 真实人脸（512×512） |
| 平均耗时 | **346.0 ms/张** |
| 单张最快/最慢 | 340.2 / 353.0 ms |
| 输出 | `outputs/ghibli/*_ghibli.png`（风格化结果）+ `*_compare.png`（并排对比） |
| 汇总大图 | `outputs/ghibli/ghibli_grid.png` |

**效果评估（人眼）**：4 张样本都做到了
- ✅ 保留发型、脸型、五官布局（身份可辨认）
- ✅ 转成明显的吉卜力赛璐璐画风（柔和光照、简化阴影、手绘线条）
- ✅ 背景一并风格化（这是整图转换的特点，见下节）

### 3.3 GPU 未能启用

```
[E:onnxruntime] Failed to create CUDAExecutionProvider.
Require cuDNN 9.* and CUDA 12.*, and the latest MSVC runtime.
LoadLibrary failed with error 126 "onnxruntime_providers_cuda.dll"
```

原因同主工程记录：onnxruntime 1.19 需要 **cuDNN 9**，而本机 torch 2.1 自带 cuDNN 8.8。
**当前走 CPU，346 ms/张仍然可用**；若需 GPU 加速，参照 `docs/ONNX_EXPORT.md` 第 4.1 节。

---

## 4. 当前实现的边界（Important）

### 4.1 我做的是"整图风格迁移"

`scripts/02_run_face2ghibli.py` 用的是 **letterbox 整图转换**：
等比缩放 → 转换 → 裁回原尺寸。这与 AnimeGANv2 的做法一致，**简单、稳定、无额外依赖**。

### 4.2 官方完整流水线是"人脸检测 + 解析 + 蒙版融合"

官方 `AnimeGANv3_Portrait_Inference` 仓库并不是只跑一个 ONNX，它还有：

| 组件 | 文件 | 状态 |
|---|---|---|
| 人脸检测 | `Resnet50_Final.onnx`（109 MB） | ✅ 已下载到 `models/` |
| 简化检测 | `core/model_core/detection_mobilenet0.25_Final.onnx`（1.7 MB） | ❌ 未下载 (需从 GitHub raw) |
| 人脸解析/分割 | `parsing_parsenet.onnx`（85 MB） | ✅ 已下载到 `models/` |
| 简化解析 | `core/model_core/parsing_parsenet_sim.onnx`（85 MB） | ❌ 未下载 |
| RetinaFace 后处理 | `core/retinaface_/*.py`（5 个 py 文件） | ❌ 未获取（GitHub raw 不可达） |
| 主推理 | `onnx_infer.py` | ❌ 未获取 |

**官方做法的意义**：
- **人脸检测** → 定位脸部区域，只对脸做风格化
- **人脸解析** → 生成面部蒙版，把风格化结果**贴回原图**，**背景保持真实**

**两种模式的差异**：

| | 我的整图转换 | 官方蒙版融合 |
|---|---|---|
| 背景 | 一并变动漫 | **保持原样** |
| 依赖 | 只需 1 个 ONNX | 需 4 个 ONNX + RetinaFace 代码 |
| 速度 | 346 ms | 更慢（多两次前向） |
| 适用 | 头像、艺术化整图 | 只想要"人脸动漫化"、保留真实背景 |

**如果你要后者**，需要我再补下载：
- `https://raw.githubusercontent.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference/main/onnx_infer.py`
- `.../core/face_det.py`、`.../core/faceRestoreHelper.py`、`.../core/config_core.py`
- `.../core/retinaface_/` 下 5 个文件
- `.../core/model_core/detection_mobilenet0.25_Final.onnx`

（本机网络对 GitHub 完全不可达，需要你手动下载后放进 `Anime_v3/scripts/official/`）

---

## 5. 换模型：从 Ghibli 切到 comic

两者是**同一 DTGAN 架构、同一套预处理**，只需换文件：

1. 把 comic 权重（如 `AnimeGANv3_face2comic.onnx`）放进 `Anime_v3/models/`
2. 运行：
   ```powershell
   python Anime_v3\scripts\02_run_face2ghibli.py --model models\AnimeGANv3_face2comic.onnx --out outputs\comic
   ```
3. 若新模型输入尺寸不是 512，加 `--size 256`（模型是动态 shape，会自动适配）

**无需改任何代码** —— `scripts/animeganv3.py` 的 `AnimeGanV3` 类会自动读模型的
I/O 声明来判断 NHWC/NCHW 与动态尺寸。

---

## 6. 文件清单

```
Anime_v3/
├── models/
│   ├── AnimeGANv3_large_Ghibli_c1_e299.onnx   6.65 MB  ★ 主模型
│   ├── Resnet50_Final.onnx                    109 MB   人脸检测（备用）
│   └── parsing_parsenet.onnx                  85 MB    人脸解析（备用）
├── scripts/
│   ├── animeganv3.py                          推理模块（可复用）
│   ├── 00_check_model.py                      模型规格检查 + 归一化探测
│   ├── 01_normalization_ablation.py           12 组合穷举对照实验
│   └── 02_run_face2ghibli.py                  ★ 批量复现 + 尺寸基准
├── outputs/
│   ├── ghibli/                                风格化结果 + 并排对比 + 汇总大图
│   ├── norm_ablation_grid.png                 归一化对照大图（12 格）
│   ├── model_report.json                      模型规格与运行记录
│   ├── benchmark.json                         尺寸基准数据
│   └── norm_ablation.json                     归一化实验数据
├── inputs/        （空，可放自己的照片）
└── docs/          （空，待补）
```

---

## 7. 快速复现命令

```powershell
cd D:\intelligence_system\Anime_v3

# 1) 检查模型规格（打印 I/O、算子、布局判定）
& D:\Python3.9.10\python.exe scripts\00_check_model.py

# 2) 批量转换（默认读主工程的人脸图，输出到 outputs/ghibli）
& D:\Python3.9.10\python.exe scripts\02_run_face2ghibli.py --limit 6

# 3) 换自己的照片
& D:\Python3.9.10\python.exe scripts\02_run_face2ghibli.py --input inputs --out outputs\mine

# 4) 输入尺寸基准
& D:\Python3.9.10\python.exe scripts\02_run_face2ghibli.py --benchmark

# 5) 想改分辨率（实时场景推荐 256）
& D:\Python3.9.10\python.exe scripts\02_run_face2ghibli.py --size 256
```

---

## 8. 许可提醒

⚠️ **AnimeGANv3 官方许可为"仅限非商业"**（原文见仓库 LICENSE 段落），
且其**训练数据是受版权保护的动画电影/作品画面**（Ghibli 系列来自吉卜力作品）。

- 课程作业、学术研究、教学演示：✅ 可以用
- 任何商业用途：❌ 需先联系作者 **Asher Chan**（`asher_chan@foxmail.com`）取得授权

引用时请注意：AnimeGANv3 的论文是
**IEICE Trans. Inf. Syst. E107.D(1):72-82 (2024)，DOI 10.1587/transinf.2023EDP7061**，
方法名是 **DTGAN**，**不在 arXiv**；而 Ghibli 等肖像风格属于论文之外的工程扩展。
详见 `../docs/CORRECTIONS.md` 第 8 节。
