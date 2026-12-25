# AnimeGANv3 人像动漫化（Portrait → Anime）

一个可直接在本机浏览器运行的人像转二次元风格系统：基于 **AnimeGANv3 Face to Ghibli-c1（DTGAN）**，将生成器导出为 ONNX、做 INT8 量化与卷积融合，再用 **onnxruntime-web（WebGPU / WASM SIMD）** 推理。图片只在本地浏览器处理，不上传到服务器。

![浏览器端人像动漫化界面](outputs/web_ui.png)

> 课程／毕业设计整理仓库。主系统只需要 Python 标准库和现代浏览器；模型运行时的 WASM 与 ONNX 文件已随仓库提供，开箱即可本地运行。

## 功能

- 拖动或点击上传人像，也支持摄像头采集；内置示例图可先体验。
- 原图与动漫化结果并排／滑动对比，支持批量转换和下载 PNG 结果。
- WebGPU 优先，自动回退到多线程 WASM SIMD；结果保持原图尺寸。
- 模型 INT8 量化、首尾卷积保护、卷积融合与标定；纯浏览器端本地推理。
- 附带模型对比、量化消融、FID、延迟、可视化与平台部署文档。

## 快速开始

要求：Windows 10/11、Python 3.9+、较新的 Chrome / Edge（WebGPU 体验更好，也支持 CPU 回退）。不需要执行 `pip install`，也不需要 Node.js 或 `.venv`。

```powershell
git clone https://github.com/bronya-land/anime-portrait-style-transfer.git
cd anime-portrait-style-transfer
python scripts/41_start_system.py --open
```

脚本会先检查页面、推理核心、模型和 onnxruntime-web 是否齐全，然后启动本地服务并打开 <http://127.0.0.1:8090/anime.html>；按 `Ctrl+C` 停止。也可以直接启动服务：

```powershell
python scripts/serve_web.py --port 8090
```

首次推理需要初始化本地 WASM／WebGPU（约 1–3 秒），之后单张推理约 0.3–1 秒量级，随 CPU/GPU、浏览器和图片尺寸不同而变化。

> 不要直接双击 `web/anime.html`：`file://` 下浏览器不允许按正确 MIME 加载 `.wasm`，多线程 WASM 也缺少所需的 COOP/COEP 响应头。

## 模型与实验结果

部署所用模型为 `web/models/int8_protect.onnx`，**1,904,242 字节（约 1.82 MiB）**；输入 `float32[1,3,512,512]`（NCHW，ImageNet 标准化），输出范围 `[0,255]`。系统会先把输入等比 letterbox 到 512×512，推理后再缩放回原图尺寸。

| 项目 | 记录值 |
|---|---|
| 生成器 | AnimeGANv3 Ghibli-c1（DTGAN） |
| 参数规模 | 1.73M 级轻量生成器；原始部署模型约 6.65 MiB，量化后约 1.82 MiB |
| CPU 推理 | 单线程约 1.2–2 秒／张；4 线程约 350–500 毫秒／张（项目本机实测） |
| 浏览器推理 | WebGPU 与多线程 WASM 两条路径；无 WebGPU 时自动回退 |
| FID 对照 | INT8 134.73，FP32 136.64（300 张 CelebA 子集；存在域偏移，仅作相对参考） |

实验环境为 Python 3.9.10、ONNX 1.19.1、ONNX Runtime 1.19.2、RTX 4050 Laptop 6GB。详细数据、实验设计、局限和复现说明见 [`docs/RESULTS_MODEL_COMPARISON.md`](docs/RESULTS_MODEL_COMPARISON.md)、[`docs/IMPROVEMENT_EXPERIMENTS_V3.md`](docs/IMPROVEMENT_EXPERIMENTS_V3.md)、[`docs/FRONTEND.md`](docs/FRONTEND.md) 与 [`docs/PLAYGROUND.md`](docs/PLAYGROUND.md)。部分对比实验（如扩散模型路线）只保留结果与文档，其大权重不在本仓库中。

## 目录

```text
scripts/   主系统启动、HTTP 服务、模型转换/量化/融合、评估与可视化脚本
models/    部署 ONNX、量化模型、实验 ONNX 与生成器结构代码
web/       前端页面、数学核心、onnxruntime-web 与浏览器端部署模型（运行必需）
docs/      系统、模型、实验、结果和部署文档
outputs/   界面截图、定性对比图、FID/延迟等实验摘要
requirements.txt  可选：仅研究/实验脚本使用的 Python 依赖
```

主要入口文档： [`docs/SYSTEM.md`](docs/SYSTEM.md)、[`docs/CURRENT_MODEL_STATE.md`](docs/CURRENT_MODEL_STATE.md)、[`docs/IMPROVEMENT_PLAN.md`](docs/IMPROVEMENT_PLAN.md)、[`docs/THESIS_毕业设计论文.docx`](docs/THESIS_毕业设计论文.docx)。

## 实验复现

主系统无需安装任何第三方 Python 包。若要运行或改造 `scripts/` 下的模型导出、量化与评估实验，建议新建 Python 3.9 虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 中的依赖面向研究脚本（PyTorch、ONNX、OpenCV 等），未固定 CUDA 版本；请按 PyTorch 官方指引选择与本机匹配的 wheel。旧文档里出现的 `D:\intelligence_system\Anime_v3`、`D:\Python3.9.10\python.exe` 是原实验机器路径，请替换为本仓库根目录和你的 Python 解释器。量化/重新校准脚本还需要本地 CelebA 图像或输出缓存，仓库不分发这些第三方数据集。

## 仓库边界

为便于在 GitHub 维护，本发布副本保留源码、文档、轻量部署模型、实验 ONNX、截图与 JSON/Markdown 结果，**未包含**：

- `models/torch_ckpt/`（约 104MB 训练检查点）、`Resnet50_Final.onnx` 与 `parsing_parsenet.onnx`（约 185MB，备用的人脸检测/解析权重，主系统不加载）；
- `docs/papers/`、`docs/references/` 下的论文 PDF；
- `outputs/exp_v3/`、`outputs/cmp300_diffusion/` 中数百张原始中间图（保留其指标与摘要）；以及 `*.log`、`__pycache__`。

原实验文档中的部分绝对路径、历史输出记录和已排除资源的命令仅作溯源用；不影响主系统启动。人像测试数据来源为 CelebA 的少量研究用途样本，使用时请遵守原数据集条款并尊重肖像权。

## 第三方许可与使用范围

- 生成器与权重来自 **AnimeGANv3（作者 Asher Chan）**；其官方声明及本项目文档注明：**模型仅限非商业用途**，训练所用动画数据版权属于原权利人。学术、教学或非商业研究可用；商用需自行联系作者取得授权。
- `web/vendor/ort/` 是 onnxruntime-web 的第三方分发文件，遵循其各自许可；第三方组件版权归原作者所有。
- 本仓库是课程／毕业设计整理成果，未额外施加 LICENSE；这不改变任何第三方组件、模型权重、论文、数据集或商标的原有许可。公开分发或再发布模型前，请自行确认上游权重条款。

致谢：AnimeGANv3 / DTGAN 的作者与开源社区，以及 ONNX Runtime Web 项目。
