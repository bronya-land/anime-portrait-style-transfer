"""01 归一化/输出范围对照实验：找出与官方一致的配置。

背景：
  这套 ONNX 是 tf2onnx 从 TensorFlow 导出的，输入输出都是 NHWC。
  网络末端是 Tanh，所以输出必然落在 [-1,1]。
  但"输入该归一化到哪个区间"和"输出该怎么还原成 0-255"都有多种可能，
  不同组合会明显改变色彩（本项目实测有偏黄的现象）。

  官方代码在 GitHub（raw.githubusercontent.com），本机网络不可达，
  所以这里用**穷举对照**的方式反推正确配置，并把每种组合都出图供肉眼判断。

用法：
    python Anime_v3/scripts/01_normalization_ablation.py --model models/AnimeGANv3_large_Ghibli_c1_e299.onnx
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

# 输入归一化候选
IN_NORMS = {
    "in_m1p1": lambda a: (a - 127.5) / 127.5,     # [-1,1]
    "in_0p1": lambda a: a / 255.0,                # [0,1]
    "in_raw": lambda a: a,                        # [0,255]
}
# 输出还原候选
OUT_DENORMS = {
    "out_m1p1": lambda y, ref: (y + 1.0) * 127.5,      # tanh 输出映射回 [0,255]
    "out_0p1": lambda y, ref: y * 255.0,
    "out_minmax": lambda y, ref: _minmax(y),
    "out_refrange": lambda y, ref: _ref_range(y, ref),
}


def _minmax(y: np.ndarray) -> np.ndarray:
    lo, hi = float(y.min()), float(y.max())
    if hi - lo < 1e-6:
        return np.zeros_like(y)
    return (y - lo) / (hi - lo) * 255.0


def _ref_range(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """按输入图自身的 min/max 范围线性拉伸（假设网络保持动态范围）。"""
    lo, hi = float(ref.min()), float(ref.max())
    if hi - lo < 1e-6:
        return _minmax(y)
    return (y - lo) / (hi - lo) * 255.0


def letterbox(img: Image.Image, size: int):
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), (left, top))
    return canvas, (left, top, left + nw, top + nh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--json", default="outputs/norm_ablation.json")
    args = ap.parse_args()

    import onnxruntime as ort

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path

    # 选输入图
    if args.image:
        img_path = Path(args.image)
    else:
        cands = sorted((REPO / "data/raw/faces_run").glob("*.jpg"))
        if not cands:
            cands = sorted((ROOT / "inputs").glob("*.*"))
        img_path = cands[0]
    src = Image.open(img_path).convert("RGB")
    print(f"输入图: {img_path}  {src.size}")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    print(f"provider: {sess.get_providers()}   size={args.size}")

    lb, box = letterbox(src, args.size)
    ref = np.asarray(lb, dtype=np.float32)  # 原始 0-255

    # 预热
    sess.run([out_name], {in_name: np.zeros((1, args.size, args.size, 3), np.float32)})

    out_dir = ROOT / "outputs" / "norm_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    print()
    print(f"{'组合':<26} {'耗时ms':>8} {'输出min':>9} {'输出max':>9} {'R均值':>8} {'G均值':>8} {'B均值':>8}")
    print("-" * 84)
    for (in_tag, in_fn), (out_tag, out_fn) in itertools.product(IN_NORMS.items(), OUT_DENORMS.items()):
        x = in_fn(ref)
        t0 = time.perf_counter()
        y = sess.run([out_name], {in_name: np.ascontiguousarray(x[None, ...])})[0]
        dt = (time.perf_counter() - t0) * 1000
        y = y[0]  # NHWC -> (H,W,3)
        px = out_fn(y, ref).clip(0, 255).astype(np.uint8)
        res = Image.fromarray(px)
        tag = f"{in_tag}+{out_tag}"
        res.save(out_dir / f"{tag}.png")
        r, g, b = (float(px[..., i].mean()) for i in range(3))
        results[tag] = {"ms": round(dt, 1), "out_min": float(y.min()), "out_max": float(y.max()),
                        "R": round(r, 1), "G": round(g, 1), "B": round(b, 1)}
        print(f"{tag:<26} {dt:8.1f} {y.min():9.3f} {y.max():9.3f} {r:8.1f} {g:8.1f} {b:8.1f}")

    # 参考：原图的通道均值（用于判断哪个组合的色彩最接近自然）
    r0, g0, b0 = (float(ref[..., i].mean()) for i in range(3))
    print("-" * 84)
    print(f"{'原图 (未风格化)':<26} {'':>8} {'':>9} {'':>9} {r0:8.1f} {g0:8.1f} {b0:8.1f}")

    # 拼对照大图：第一行原图，之后每行一个组合
    tags = list(results.keys())
    cell = 320
    cols = 4
    rows = 1 + (len(tags) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (cell + 8) + 8, rows * (cell + 30) + 8), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    canvas.paste(src.resize((cell, cell), Image.LANCZOS), (8, 26))
    d.text((8, 6), "ORIGINAL", fill=(255, 220, 120))
    for i, tag in enumerate(tags):
        r_, c_ = divmod(i + 1, cols)
        x = 8 + c_ * (cell + 8)
        y = 8 + r_ * (cell + 30) + 18
        canvas.paste(Image.open(out_dir / f"{tag}.png").resize((cell, cell), Image.LANCZOS), (x, y))
        d.text((x, y - 14), tag, fill=(150, 210, 255))
    grid = ROOT / "outputs" / "norm_ablation_grid.png"
    canvas.save(grid)
    print(f"\n对照大图: {grid}")

    rp = ROOT / args.json
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"input": str(img_path), "source_rgb_mean": [r0, g0, b0],
                              "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"数据: {rp}")


if __name__ == "__main__":
    main()
