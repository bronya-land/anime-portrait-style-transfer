"""实验公共库：统一的评估集、指标、计时、模型统计。

所有改进方法（M1 图融合 / M2 低秩分解 / M3 INT8 量化 / M4 后处理）都跑同一套：

  输入约定   : 平台链路 —— resize 512 -> /255 -> ImageNet 标准化 -> NCHW
  模型输出   : [0,255] 浮点（AnimeCharacter.onnx 的出口已烘好 (y+1)*127.5）
  评估集     : data/raw/faces_input/celeba_000{0..5}.jpg（CelebA 真人脸，6 张）

指标口径见 docs/IMPROVEMENT_EXPERIMENTS_V3.md §1.3。这里只放纯函数，不含实验逻辑。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from onnx import numpy_helper
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent          # .../Anime_v3
REPO = ROOT.parent                                     # .../intelligence_system

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

BASELINE = ROOT / "models" / "AnimeCharacter.onnx"     # 现行部署版（= v1）
EXP_DIR = ROOT / "models" / "exp"                      # 本次实验产出的所有变体
OUT_DIR = ROOT / "outputs" / "exp_v3"                  # 本次实验的所有数值/图


def res(p) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


# --------------------------------------------------------------------------- #
# 1. 数据与 I/O
# --------------------------------------------------------------------------- #
def eval_images(limit: int = 6) -> list[tuple[str, Image.Image]]:
    """固定的评估集：CelebA 真人脸（不用 web/samples 里的同一批重复图）。"""
    d = REPO / "data" / "raw" / "faces_input"
    files = sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return [(f.stem, Image.open(f).convert("RGB")) for f in files[:limit]]


def platform_tensor(img: Image.Image, size: int = 512) -> np.ndarray:
    """模拟平台预处理：LANCZOS 缩放 -> /255 -> ImageNet 标准化 -> NCHW float32。"""
    a = np.asarray(img.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - IM_MEAN) / IM_STD
    return np.ascontiguousarray(a[None, ...], dtype=np.float32)


def to_uint8(y: np.ndarray) -> np.ndarray:
    """模型输出 [1,3,H,W] 的 [0,255] -> uint8 HWC。"""
    return np.clip(y[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)


def load_session(path: Path, opt_level: str = "all"):
    """opt_level: all / basic / disable —— 用于量化 ORT 图优化本身的贡献。"""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = {
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    }[opt_level]
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name


def bench(sess, iname: str, tensors: list[np.ndarray], reps: int = 3, warmup: int = 2) -> dict:
    """延迟：先 warmup 2 次，再对每张图重复 reps 次，报告总体中位数/均值/p95。"""
    feed = {iname: tensors[0]}
    for _ in range(warmup):
        sess.run(None, feed)
    ts: list[float] = []
    for t in tensors:
        for _ in range(reps):
            t0 = time.perf_counter()
            sess.run(None, {iname: t})
            ts.append(time.perf_counter() - t0)
    a = np.asarray(ts) * 1000.0
    return {
        "median_ms": round(float(np.median(a)), 1),
        "mean_ms": round(float(a.mean()), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "n_runs": int(a.size),
    }


# --------------------------------------------------------------------------- #
# 2. 指标
# --------------------------------------------------------------------------- #
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def maxdiff(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def delta_e(a: np.ndarray, b: np.ndarray) -> float:
    """CIEDE2000 平均色差（全分辨率，对纹理敏感）。"""
    from skimage.color import deltaE_ciede2000, rgb2lab

    return float(np.mean(deltaE_ciede2000(rgb2lab(a / 255.0), rgb2lab(b / 255.0))))


def _down(img: np.ndarray, n: int = 48) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    return cv2.resize(img.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)


def tone_delta_e(a: np.ndarray, b: np.ndarray) -> float:
    """整体色调色差：先 48×48 面积平均（去掉纹理/描边差异），再算 ΔE2000。

    这正是"输出人脸的肤色/环境色有没有跑偏"这个问题的口径；
    全分辨率 ΔE 会把"动漫化产生的描边"也算成色差，所以两个都报。
    """
    return delta_e(_down(a), _down(b))


def sharpness(img: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def edge_corr(a: np.ndarray, b: np.ndarray) -> float:
    """边缘图相关性（1/4 分辨率梯度幅值的 Pearson 相关）：结构是否被保留。"""
    import cv2

    def gm(im):
        g = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.resize(np.hypot(gx, gy), (128, 128), interpolation=cv2.INTER_AREA).ravel()

    x, y = gm(a), gm(b)
    x = x - x.mean()
    y = y - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y) + 1e-9
    return float(np.dot(x, y) / d)


def saturation(img: np.ndarray) -> float:
    """Lab 空间 chroma 均值：风格化"色彩浓度"的代理（动漫化通常会抬高）。"""
    from skimage.color import rgb2lab

    lab = rgb2lab(img / 255.0)
    return float(np.mean(np.hypot(lab[:, :, 1], lab[:, :, 2])))


# --------------------------------------------------------------------------- #
# 3. 模型统计（读模型文件本身）
# --------------------------------------------------------------------------- #
def model_stats(path: Path) -> dict:
    """体积 / 节点数 / 参数量 / 算力(MACs)。MACs 用 shape inference 后的静态形状算。"""
    import onnx
    from onnx import shape_inference

    m = onnx.load(str(path))
    g = m.graph
    inits = {i.name: i for i in g.initializer}

    def n_elem(t):
        n = 1
        for d in t.dims:
            n *= int(d)
        return n

    params_all = sum(n_elem(t) for t in inits.values())
    conv_params = sum(n_elem(t) for t in inits.values() if len(t.dims) == 4)
    size_mb = path.stat().st_size / (1024 * 1024)

    # 原模型的 3 个 Upsample 的 scales 是运行时算出来的（Gather/Slice/Cast/Concat），
    # shape inference 推不动下游。为了把 MACs 算准，先给这些 scales 塞上常量 [1,1,2,2] 的副本
    # ——只影响这份"统计用副本"，不改动磁盘上的模型，也不参与任何推理。
    import numpy as np

    m = onnx.load(str(path))
    for k, n in enumerate([n for n in m.graph.node if n.op_type == "Upsample"]):
        nm = f"__stats_scales_{k}"
        m.graph.initializer.append(numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), nm))
        n.input[1] = nm

    macs = 0
    unknown = []
    try:
        inf = shape_inference.infer_shapes(m, strict_mode=False)
        sh = {}
        for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
            sh[vi.name] = [d.dim_value if d.dim_value > 0 else None for d in vi.type.tensor_type.shape.dim]
        for vi in inf.graph.initializer:
            sh[vi.name] = [int(d) for d in vi.dims]
        for n in inf.graph.node:
            if n.op_type != "Conv":
                continue
            xs = sh.get(n.input[0])
            ws = sh.get(n.input[1])
            ys = sh.get(n.output[0])
            if not xs or not ws or not ys or None in ys[:2] or None in ws:
                unknown.append(n.name)
                continue
            oh, ow = ys[2], ys[3]
            cin, cout = ws[1], ws[0]
            kh, kw = ws[2], ws[3]
            macs += oh * ow * kh * kw * cin * cout
    except Exception as exc:  # noqa: BLE001
        unknown.append(f"infer_failed:{type(exc).__name__}")

    ops = sorted({n.op_type for n in g.node})
    return {
        "file": path.name,
        "path": str(path),
        "size_mb": round(size_mb, 2),
        "ir_version": int(m.ir_version),
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "nodes": len(g.node),
        "initializers": len(g.initializer),
        "params_all": int(params_all),
        "params_conv": int(conv_params),
        "macs_gmacs": round(macs / 1e9, 2),
        "macs_unknown_convs": len(unknown),
        "op_types": ops,
    }


# --------------------------------------------------------------------------- #
# 4. 输出与可视化
# --------------------------------------------------------------------------- #
def profile_ops(path: Path, tensor: np.ndarray, topk: int = 10) -> dict:
    """按算子类型汇总耗时（ORT profiling）。用来解释"为什么快/不快"。"""
    import json as _json
    import os
    import tempfile

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.enable_profiling = True
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.profile_file_prefix = str(Path(tempfile.gettempdir()) / "ortprof")
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    nm = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {nm: tensor})
    prof = sess.end_profiling()
    ev = _json.loads(Path(prof).read_text(encoding="utf-8"))
    try:
        os.unlink(prof)
    except OSError:
        pass

    agg: dict[str, float] = {}
    for e in ev:
        if e.get("cat") != "Node" or "dur" not in e:
            continue
        op = e.get("args", {}).get("op_name") or e.get("name", "?").split("_")[0]
        agg[op] = agg.get(op, 0.0) + e["dur"] / 1000.0 / 3.0   # µs -> ms, 3 次平均
    total = sum(agg.values())
    top = sorted(agg.items(), key=lambda kv: -kv[1])[:topk]
    return {
        "total_ms": round(total, 1),
        "top_ops_ms": {k: round(v, 1) for k, v in top},
        "share_top_pct": round(100.0 * sum(v for _, v in top) / max(total, 1e-9), 1),
    }


def toposort(graph) -> None:
    """ONNX 要求节点拓扑有序；插入/替换算子后重排。"""
    avail = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    pending, ordered = list(graph.node), []
    while pending:
        rest, moved = [], False
        for n in pending:
            if all(i in avail for i in n.input):
                ordered.append(n)
                avail |= set(n.output)
                moved = True
            else:
                rest.append(n)
        pending = rest
        if not moved:
            raise RuntimeError(f"图里有环或缺失输入：{[n.name for n in pending][:5]}")
    del graph.node[:]
    graph.node.extend(ordered)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def md_table(header: list[str], rows: list[list], aligns: list[str] | None = None) -> str:
    aligns = aligns or ["l"] + ["r"] * (len(header) - 1)
    rule = {"l": ":---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule[a] for a in aligns) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def make_grid(rows: list[tuple[str, list[tuple[str, np.ndarray]]]], path: Path,
              cell: int = 384, pad: int = 6, head: int = 16) -> Path:
    """rows: [(行名, [(列名, RGB uint8 图), ...]), ...] —— 每行同一张样本的不同方法。"""
    import cv2

    ncol = max(len(cells) for _, cells in rows)
    w = cell
    canvas_w = ncol * (w + pad) + pad
    canvas_h = len(rows) * (w + pad + head) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 16, 20))
    d = ImageDraw.Draw(canvas)
    for r, (row_name, cells) in enumerate(rows):
        y0 = pad + r * (w + pad + head)
        for c, (col, im) in enumerate(cells):
            x0 = pad + c * (w + pad)
            thumb = cv2.resize(im, (w, w), interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(thumb.astype(np.uint8)), (x0, y0 + head))
            d.text((x0 + 2, y0 + 3), f"{row_name} | {col}"[:46], fill=(230, 230, 230))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
