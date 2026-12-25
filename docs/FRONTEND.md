# 前端程序：图片 → 吉卜力风格（浏览器本地推理）

**位置**：`Anime_v3/web/`
**模型**：`AnimeGANv3_large_Ghibli_c1_e299.onnx`（6.65 MB，DTGAN）
**推理**：**全部在浏览器内完成**，图片不上传任何服务器
**后端**：ONNX Runtime Web（WebGPU 优先，回退 WASM+SIMD）

---

## 1. 启动

```powershell
& D:\Python3.9.10\python.exe Anime_v3\scripts\serve_web.py --port 8090
# 然后浏览器打开 http://127.0.0.1:8090/
```

加 `--open` 可自动打开浏览器。

**为什么必须起服务器，不能双击 index.html**：
1. `file://` 协议下浏览器禁止加载 `.wasm` 与 ES module（CORS 限制）
2. WebAssembly 要求 `Content-Type: application/wasm`，否则报
   `Incorrect response MIME type`
3. 必须用 `localhost` 而非局域网 IP（安全上下文要求）

---

## 2. 界面功能

| 区域 | 功能 |
|---|---|
| **上传** | 点击选择 或 拖拽图片到虚线框；支持 JPG / PNG / WebP |
| **模型推理尺寸** | 512（默认，官方推荐）/ 384 / 256（最快）/ 768 / 原始尺寸 |
| **操作** | 转换 / 下载（PNG）/ 清除 |
| **状态** | 耗时、推理后端、输入尺寸、模型状态 |
| **日志** | 完整过程日志，出错时打印堆栈 |
| **展示** | 左：原始图片；右：吉卜力风格输出（自动缩回原图尺寸） |

### 推理尺寸怎么选

模型输入 H/W 是**动态**的，但**不能随便给**——实测发现两个硬约束：

**约束 1：H 与 W 必须对齐到 32 的倍数**

模型内部有 `GlobalAveragePool` + `Resize/Upsample` 的"压缩再放大"结构（LADE 归一化），
尺寸不是 32 的倍数时下采样与上采样对不齐，残差相加会直接失败：

```
[WebGPU] Kernel "[Add] generator/main/add" failed.
Error: Can't perform binary op on the given tensors
```

**实测触发案例**：1279×1705 选"原始尺寸"时必崩。
现在 `makeInputCanvas()` 会把 w/h 都 `snap32()`（向下取整到 32 的倍数，且不小于 64），
并加了 `MAX_INFER_SIDE=1024` 上限。同时保留**后端自动回退**：
WebGPU 失败时自动重建 WASM 会话重试一次。

**约束 2：模型有效工作范围约 256–768，超过会明显偏色**

这是实测结论，界面已加提示：

| 尺寸 | 参考耗时 | 质量 |
|---|---|---|
| **256** | ~76 ms | 最快，但细节弱（眼睛/牙齿会糊） |
| 384 | ~195 ms | 折中 |
| **512** | ~441 ms | ✅ **官方推荐，速度质量平衡** |
| **768** | ~1008 ms | ✅ **细节最好** |
| 原始尺寸（如 960×1280） | — | ⚠️ **明显发灰、偏橙**，不推荐 |

> 转换后输出会**自动缩放回你上传图片的原始尺寸**。
> 注意这意味着选小尺寸会把模糊结果放大到原尺寸——所以 **768 通常是最佳选择**。

---

## 3. 实现要点

### 3.1 核心代码结构（`web/app.js`）

```
loadModel()      初始化 ORT → 创建 session → 预热
convert()        预处理 → 推理 → 后处理 → 显示
  ├ makeInputCanvas()   按选定尺寸等比缩放原图
  ├ toTensor()          像素 → NHWC float32 [-1,1]
  ├ runOnce()           创建 Tensor → session.run
  └ toImageData()       输出 [-1,1] → ImageData
```

### 3.2 归一化（与 Python 侧完全一致）

由 Python 的 12 组合穷举实验确定（见 `docs/REPRODUCTION_Ghibli.md` 第 2 节）：

```javascript
// 预处理
out[j] = (pixel - 127.5) / 127.5;         // [0,255] -> [-1,1]
// 后处理
d[j] = (y + 1.0) * 127.5;                 // [-1,1] -> [0,255]
```

### 3.3 四个实测踩到的坑（已在代码里修掉）

**坑 1：WebGPU 后端返回的 `dims` 含 null**

```javascript
// ❌ 错误写法
const h = res.dims[1];   // WebGPU 下是 null → "dims[1] must be an integer, got: null"
```
该模型输出空间尺寸恒等于输入尺寸，所以改为**由调用方传入已知的 w/h**。

**坑 2：`ort.Tensor` 的 shape 不能含 null**
预热时曾传 `size=null`，导致 shape 变成 `[1,null,null,3]` 并在 `new ort.Tensor` 抛错。

**坑 3：不能假设输入是正方形** ⚠️ 最容易漏的一个

早期版本为了"省事"，用数据长度反推边长：`size = round(sqrt(len/3))`。
这在方形输入下能用，但**真实照片几乎都不是正方形**：

```
输入预处理：原图 1279×1705 → 384×512
转换失败：无法从长度 589824 推出方形尺寸
```

`384×512` 是**矩形**，`sqrt(589824/3)=443.4` 不是整数，直接抛错。
现在 `runOnce(floatData, w, h)` **显式接收宽高**，张量形状为 `[1, h, w, 3]`，
并对长度做一致性校验（`len === w*h*3`），错误信息也更有指向性。

> 这是用户实际上传图片时暴露出来的，比自检用的合成方形图更接近真实场景。
> 实测覆盖：竖图 383×511 → 384×512、横图 640×360 → 512×288，均正常。

**坑 4：canvas 在部分环境不刷新屏幕**
`canvas.drawImage()` 在无头/软件渲染环境有时不刷新，而 `<img src=dataURL>` 一定可见。
所以**原图与结果都用 `<img>` 显示**（原图先画到临时 canvas 再 `toDataURL`）。

**坑 5：WebGPU 在尺寸未对齐 32 时 Add 算子失败** ⚠️ 最难定位的一个

```
[WebGPU] Kernel "[Add] generator/main/add" failed.
Error: Can't perform binary op on the given tensors
```

选"原始尺寸"（1279×1705）时触发。原因见上文"约束 1"。
修法：`snap32()` 对齐 + `MAX_INFER_SIDE` 上限 + **WebGPU→WASM 自动回退**。

### 3.4 布局：右侧显示区划分成左右两块

按需求把显示区改成网格两列：

```
┌─ 转换对比 ─────────────────────────────────────────┐
│ 模型输入 576×768 · 输出 1279×1705 · 1320 ms · webgpu,wasm │
├──────────────────────┬─────────────────────────────┤
│   原始图片            │   吉卜力风格输出              │
│   （左）              │   （右）                     │
└──────────────────────┴─────────────────────────────┘
```

CSS 用 `display:grid; grid-template-columns:1fr 1fr`，
小于 860px 时由外层 flex 自动堆叠。`.panel-head` 里还显示本次的
模型输入尺寸、输出尺寸、耗时、后端，一眼能看到实际发生了什么。

### 3.4 自检模式

```
http://127.0.0.1:8090/?selftest=1&report=1
```
用程序生成的合成人脸跑完整链路，把日志 POST 回 `outputs/web_selftest.log`。
这是为了在**无头浏览器**里做文本化验证——截图渲染在无头环境不可靠。

实测自检输出：
```
模型就绪（945 ms）
执行后端 webgpu,wasm
SELFTEST-PASS backend=webgpu,wasm outMean=162.6 outStd=44.06 colorRatio=0.999 size=512x512
```
`colorRatio=0.999` 表示 99.9% 的像素是彩色（不是灰/黑），证明模型确实执行了。

另有 `?image=<路径>&auto=1` 参数可直接指定图片并自动转换，便于演示与验证。

---

## 4. 验证结果

用无头 Edge + 真实照片（`web/samples/face1.jpg`、`face3.jpg`）验证：

| 检查项 | 结果 |
|---|---|
| 模型加载 | ✅ 945 ms，输入 `AnimeGANv3_input:0`，输出 `generator/main/out_layer:0` |
| 执行后端 | ✅ `webgpu,wasm`（WebGPU 成功启用；失败时自动回退 WASM） |
| 预处理（方形） | ✅ 512×512 → 512×512 |
| 推理 | ✅ 输出 512×512，`outStd=44.06`、`colorRatio=0.999` |
| **非方形竖图** | ✅ 383×511 → 384×512（`outputs/test_tall.png`） |
| **非方形横图** | ✅ 640×360 → 512×288（`outputs/test_wide.png`） |
| **大图 1279×1705 + 512** | ✅ → 384×512，正常（`outputs/test_big.png`） |
| **大图 + 原始尺寸** | ✅ → 960×1280，不再崩溃（`outputs/t_orig.png`），但画质偏色 |
| **大图 + 768（推荐）** | ✅ → 576×768，质量最好（`outputs/web_final.png`） |
| 左右分栏显示 | ✅ 左原图 / 右输出，标题栏显示实际尺寸与耗时 |

**效果**：保留发型、脸型与五官特征（身份可辨认），同时转为明显的吉卜力赛璐璐画风。

---

## 5. 文件清单

```
Anime_v3/web/
├── index.html                                  页面（含样式）
├── app.js                                      全部逻辑
├── models/
│   └── animeganv3_ghibli_c1.onnx               6.65 MB 主模型
├── samples/                                    4 张示例人脸（可删）
└── vendor/ort/                                 ONNX Runtime Web 1.19.2（约 100 MB）
    ├── ort.webgpu.bundle.min.mjs               347 KB  ESM 入口（wasm 内联）
    ├── ort-wasm-simd-threaded.jsep.wasm       20.8 MB  WebGPU/WASM 后端
    └── ...
```

`scripts/serve_web.py` 是配套的静态服务器（含正确的 wasm MIME 与日志回传接口）。

---

## 6. 换成其它风格（如 comic）

前端**不需要改代码**，只要把模型放进 `web/models/` 并改 `app.js` 第一行的常量：

```javascript
const MODEL_URL = 'models/你的模型.onnx';
```

因为 `runOnce` 是从数据长度反推尺寸、`layout` 由模型声明决定、归一化用的是
AnimeGANv3 全系列通用配置（实测 Ghibli 与 PortraitSketch 同架构）。

---

## 7. 已知限制

| 限制 | 说明 |
|---|---|
| **整图风格化** | 背景也会一并动漫化。官方完整流水线是"人脸检测+解析+蒙版融合"只改脸，需要额外的 Python 代码，本机网络拿不到 |
| **GPU 依赖浏览器** | 需要支持 WebGPU 的浏览器（Chrome/Edge 113+）。不支持时自动回退 WASM，速度较慢但可用 |
| **单张处理** | 目前一次一张；批量处理可用 Python 版 `02_run_face2ghibli.py` |
| **无摄像头实时** | 如需摄像头实时，可参照主工程 `web/` 的实现补上（256px 下理论可达 13 FPS） |
| ⚠️ **许可** | 模型**仅限非商业用途**（作者 Asher Chan），商用需授权 |

---

## 8. 与主工程前端的关系

| | 主工程 `web/` | 本目录 `web/` |
|---|---|---|
| 模型 | AnimeGANv2（3 画风）+ 扩散模型 | AnimeGANv3 Ghibli-c1 |
| 功能 | 上传 + **摄像头实时** + 三模式（浏览器/服务器/扩散） | **专注上传 → 转换 → 下载** |
| 依赖 | 需要后端可选的扩散通道 | **纯前端，零后端** |
| 适用 | 演示多方案对比 | 单一风格的简洁工具 |

两者共用同一份 ONNX Runtime Web 依赖（从主工程复制而来）。
