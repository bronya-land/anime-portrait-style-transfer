# ONNX 图像转换工作台（playground）：上传模型 + 图片，直接看效果

> 目标：**不写代码**也能验证一个"图像→图像"的 ONNX 模型到底行不行。
> 页面在浏览器里本地推理，模型与图片都不会上传到任何服务器。
> 文件：`web/playground.html` + `web/playground.js` + `web/playground_core.js`

---

## 1. 启动

```powershell
cd D:\intelligence_system
& D:\Python3.9.10\python.exe Anime_v3\scripts\serve_web.py --port 8090
# 然后浏览器打开：http://127.0.0.1:8090/playground.html
```

**必须用这个服务，不要双击 html**：`file://` 下浏览器会禁止加载 `.wasm`
（报 "Incorrect response MIME type" 之类），且 ORT 的多线程需要 HTTP 响应头里的
`Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`（已加在 `serve_web.py` 里）。

页面里 `http://127.0.0.1:8090/` 也还能打开原来的固定模型版 `index.html`，两者互不影响。

---

## 2. 怎么用

1. **模型**：左侧下拉框选内置模型，或把任意 `.onnx` 拖到"拖拽 / 点击上传 .onnx"区域。
2. **图片**：把一张或多张图片拖进"图片"区域（可多选，会依次转换）。
3. 想改参数就改（见 §3），不想改就保持"自动"。
4. 点 **转换** → 右侧并排显示原图与结果，底部出现结果缩略图（点击切换），点 **下载** 存 PNG。
5. 状态区会显示：模型耗时、总耗时、执行后端、输入张量形状、**输入/输出的实际值域**。
   值域这一行是排查问题的关键（见 §4）。

### 内置模型（已按各自约定预设参数）

| 下拉项 | 文件 | 约定 |
|---|---|---|
| `int8_protect` | `models/int8_protect.onnx`（1.82 MB） | NCHW 固定 512；输入 ImageNet 标准化；输出 [0,255] |
| `deploy_nchw_512` | `models/deploy_nchw_512.onnx`（6.65 MB） | 同上是 float32 部署版 |
| `animeganv3_ghibli_c1` | `models/animeganv3_ghibli_c1.onnx`（6.65 MB） | **NHWC 动态尺寸**；输入 [-1,1]；输出 [-1,1] |
| `opt_fused` | `models/opt_fused.onnx`（6.64 MB） | NCHW 固定 512；与部署版数值等价（maxdiff ≤1） |

这 4 个都是从 `Anime_v3/models/` 复制过来的（见 `docs/IMPROVEMENT_EXPERIMENTS_V3.md`）。
任意自己训练/下载的单输入单输出 ONNX 也能直接拖进来。

---

## 3. 参数（默认全自动，出问题再手动改）

| 控件 | 含义 | 什么时候要动 |
|---|---|---|
| **输入布局** | NCHW（`[1,3,H,W]`）/ NHWC（`[1,H,W,3]`） | 结果像"彩色电视雪花"→ 九成是布局选反了 |
| **预处理** | `ImageNet 标准化 (p/255-μ)/σ` / `[-1,1]` / `[0,1]` / `[0,255]` | 结果偏色、发灰、对比度异常 |
| **后处理** | `[0,255] 直出` / `[-1,1]→(y+1)*127.5` / `[0,1]→y*255` | 结果全黑/全白/像底片 |
| **缩放方式** | letterbox（等比+黑边）/ stretch（拉伸） | 输出有黑边（会自动裁）、或不想让人脸变形 |
| **推理尺寸** | 仅动态模型的输入边长（自动对齐 32 的倍数） | 静态模型下是灰的（不可改） |
| **执行后端** | 自动（WebGPU→WASM）/ 仅 WASM | WebGPU 报错、或想对比两者速度 |
| **输出缩回原图尺寸** | 结果按原图分辨率输出（双线性放大） | 想直接对比/保存原尺寸 |

自动探测是怎么做的：

1. 先用 32×32 的空张量**真跑一次**：能跑通 → 动态尺寸模型（布局按 NCHW 探针是否通过判）。
2. 跑不通 → 从 ORT 报错文本里抠出"期望形状"（如 `expected: [1,3,512,512]`）→ 定静态尺寸与布局。
3. 预处理默认值：NCHW 固定尺寸 → ImageNet 标准化（平台约定）；NHWC 动态 → `[-1,1]`。
4. 后处理：拿到输出后看实际值域自动判定（[-1,1] / [0,1] / [0,255]）。

---

## 4. 出问题怎么查（按这个顺序）

| 现象 | 原因 | 处理 |
|---|---|---|
| 全黑 / 全白 / 底片 | 后处理选错 | 看状态区"输出值域"，手选对应后处理 |
| 偏色、发灰、肤色蜡黄 | 预处理选错 | 把预处理在 `ImageNet` 与 `[-1,1]` 之间切换试一次 |
| 彩色雪花 / 通道错位 | 布局选错 | 切 NCHW / NHWC |
| 报错 `Got: [1,512,512,3] Expected: [1,3,512,512]` | 静态模型尺寸/布局不匹配 | 布局改 NCHW，尺寸改 512 |
| 很慢（>3 s/张） | WASM 单线程 | 状态区看线程数；确认用 `serve_web.py` 启动（需要 COOP/COEP 才能多线程）；或等 WebGPU |
| WebGPU 报算子不支持（INT8 模型常见） | 后端能力 | 页面会自动用 WASM 重建会话；也可直接把后端选成"仅 WASM" |
| 模型加载失败 | 不是单输入单输出、或 opset 过高 | 看日志里的原始报错 |

---

## 5. 这次做了哪些验证（不是"看着像能跑"）

| 验证 | 方法 | 结果 |
|---|---|---|
| 预处理数学 | JS 张量 vs Python 张量逐元素比 | maxdiff **2.4e-7**（float32 精度级） |
| 端到端推理 | JS+ORT(wasm) vs Python(onnxruntime) | 部署版 512² maxdiff **1.14e-3**（255 量级）、原始版 **9.7e-6**；最终字节 maxdiff **≤1** |
| 后处理推断 | 自动判定 vs 真值约定 | 两种模型都判对（255 / pm1） |
| 缩放几何 / 报错形状解析 | 单元断言 | 全通过 |
| 页面资源 | HTTP HEAD | html/js/mjs/wasm/onnx 全部 200，MIME 正确；COOP/COEP 已下发 |
| 量化模型能否在 ORT-web 跑 | Node + 同一个 webgpu bundle | 1×3×512×512 跑通，输出 [93, 156] |

自检脚本（可随时回归）：

```powershell
cd D:\intelligence_system\Anime_v3
& D:\Python3.9.10\python.exe scripts\36_prep_selftest.py    # 生成 Python 真值
node scripts\37_selftest_playground.mjs                     # 22 项断言（需 8090/8099 服务）
```

> `37_selftest_playground.mjs` 默认连 `http://127.0.0.1:8099/`（可用环境变量
> `PLAYGROUND_BASE` 改）。它验证的是 `web/playground_core.js` —— 也就是页面里真正跑的那段数学。

---

## 6. 已知限制

1. **只支持单输入单输出、float32 输入**。多输入（例如扩散模型的 condition）或
   int64 输入的模型不在本次范围内（会给出明确报错）。
2. **大图不会自动分块**：超过 1024 的处理会很慢（WASM），建议先用 512/768。
3. **色调/画质只能肉眼看**：页面不计算 PSNR/ΔE（那套指标在
   `scripts/12_eval_psnr_ssim.py` / `35_bench_unified.py` 里离线跑）。
4. 线程数受浏览器 `crossOriginIsolated` 限制：用 `serve_web.py` 启动才有 4 线程，
   用其它静态服务器可能只有单线程（慢 3–4 倍）。
