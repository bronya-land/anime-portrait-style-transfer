# 人像动漫化系统

> 目标：**一张人像照片进去，一张动漫风格图出来**。模型内置（AnimeGANv3 Ghibli-c1 的 INT8 量化版，1.82 MB），
> 推理全部在浏览器本地完成，图片不出本机。

---

## 1. 启动（一条命令）

```powershell
cd D:\intelligence_system
& D:\Python3.9.10\python.exe Anime_v3\scripts\41_start_system.py --open
```

然后浏览器打开 **http://127.0.0.1:8090/anime.html**

启动脚本会先做资源自检（缺哪个文件会直接报出来），再起本地服务。手动起服务也可以：

```powershell
& D:\Python3.9.10\python.exe Anime_v3\scripts\serve_web.py --port 8090
```

**不要双击 html 打开**：`file://` 下浏览器禁止加载 `.wasm`（MIME 报错），且 ORT 多线程需要
HTTP 响应头里的 `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`（`serve_web.py` 已加）。

---

## 2. 功能

| 功能 | 说明 |
|---|---|
| 上传 | 拖拽或点击，支持 JPG/PNG/WebP，**可多选批量** |
| 摄像头 | 点「用摄像头」抓一帧直接转换（需 localhost 与设备权限） |
| 对比视图 | 原图/结果**滑动竖条对比**（点击画布任意位置也可跳转） |
| 批量结果 | 结果以缩略图排在下方，点击切换，逐张可下载 PNG |
| 状态 | 模型大小、执行后端（WebGPU/WASM）、单张耗时、吞吐（张/秒） |
| 选项 | 输出缩回原图尺寸、保留 letterbox 黑边 |

推理后端：优先 **WebGPU**，不可用或算子不支持时自动回退 **WASM（多线程 SIMD）**。
实测参考：CPU 单线程约 1.2–2 s/张，4 线程约 350–500 ms/张，WebGPU 更快（取决于显卡）。

---

## 3. 系统结构

```
浏览器（全部本地）
  anime.html ──► anime.js ──┬─► onnxruntime-web 1.19.2   vendor/ort/
                            ├─► playground_core.js        预处理/后处理/布局数学（与 Python 逐像素对账过）
                            └─► models/int8_protect.onnx  1.82 MB，INT8 per-channel QDQ
本地静态服务
  serve_web.py  ──  正确的 wasm MIME + COOP/COEP（开多线程）+ 无缓存
启动器
  41_start_system.py  ──  资源自检 + 起服务 + 打开浏览器
```

**模型接口约定**（详见 `docs/CURRENT_MODEL_STATE.md`）：

| 项目 | 值 |
|---|---|
| 输入 | `[1,3,512,512]` float32，NCHW，`(p/255 − ImageNet均值) / ImageNet标准差` |
| 输出 | `[1,3,512,512]` float32，像素值 `[0,255]`（出口已烘 `(y+1)×127.5`） |
| 尺寸 | 固定 512×512（静态导出） |
| 量化 | per-channel INT8 QDQ，**首尾卷积不量化**（保护色彩入口与 RGB 输出） |

处理链路：`上传 → letterbox 缩放 512 → ImageNet 标准化 → 模型 → [0,255] 输出 → 裁掉黑边 → 按需缩回原尺寸。`

---

## 4. 验证记录

| 项 | 方法 | 结果 |
|---|---|---|
| 预处理数学 | JS 张量 vs Python 张量 | maxdiff 2.4e-7 |
| 端到端推理 | JS+ORT wasm vs Python onnxruntime | maxdiff ≤1/255（字节级一致） |
| 后处理/布局/缩放几何 | 22 项单元断言 | 全部通过（`node Anime_v3/scripts/37_selftest_playground.mjs`） |
| 页面与资源 | HTTP HEAD | html/js/mjs/wasm/onnx 全 200，MIME 正确，COOP/COEP 已下发 |
| 模型质量 | FID（300 张） | 134.73，同批对比中最优（见 `docs/RESULTS_MODEL_COMPARISON.md`） |

---

## 5. 常见问题

| 现象 | 处理 |
|---|---|
| 页面空白/控制台报 wasm 相关错误 | 确认用 `serve_web.py` 起的服务，而不是双击文件 |
| 结果偏色、发灰 | 该模型输入必须是 ImageNet 标准化；若你换成了原始导出版（NHWC、[-1,1]），请改用 `web/playground.html` 手动指定预处理 |
| 很慢（>2 s/张） | 状态区看后端与线程数；确认 `crossOriginIsolated=true`（需 COOP/COEP），或让浏览器走 WebGPU |
| WebGPU 报算子不支持 | 页面会自动用 WASM 重建会话；也可直接关掉 GPU 加速 |
| 人脸被放大/裁切 | 用的是 letterbox（等比 + 黑边后裁掉），不会裁到人脸；若原图很小会先被放大到 512 |
| 想批量处理几百张 | 浏览器单页够用但慢；批量建议用 Python：`scripts/39/40_*.py` 的生成 + 指标流程 |

---

## 6. 相关文件

| 文件 | 作用 |
|---|---|
| `web/anime.html` | 系统页面（布局与样式） |
| `web/anime.js` | 模型加载、批量转换、对比滑块、摄像头、下载 |
| `web/playground_core.js` | 预处理/后处理/缩放数学（浏览器与 Node 自检共用） |
| `web/models/int8_protect.onnx` | 内置模型（1.82 MB，INT8） |
| `scripts/41_start_system.py` | 启动器（自检 + 起服务 + 开浏览器） |
| `scripts/serve_web.py` | 静态服务（wasm MIME、COOP/COEP、无缓存） |
| `web/playground.html` | 通用版工具（可上传任意 ONNX，用于换模型调试） |
