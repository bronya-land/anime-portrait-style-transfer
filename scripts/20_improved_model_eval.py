"""20 「改进后模型 v2」组装与实测：清洁图 + 烘焙后处理，回答"改进后长什么样、值多少"。

改进后模型（v2）的定义（三段，全部可单独开关）：
  ① 图：models/opt/AnimeCharacter_opset11_manual.onnx
     = 原权重（**未改一个数**）+ 删 13 个空 Pad + opset 11，193 节点，输入/输出约定与平台一致
  ② 后处理 A（色彩保持）：Lab 统计往原图拉 λ
  ③ 后处理 B（细节档位）：引导滤波 base + α·detail

本脚本量三件事：
  1. ① 与现行部署版是否**位级等价**（PSNR=inf / maxdiff=0 才算）
  2. ② 是否真的把颜色拉回原图：指标 = 输出与**原照片**的 Lab 全局均值 ΔE（越小越接近真人肤色）
  3. 总延迟拆解：模型 + 后处理（用 cv2 的 Lab，而不是慢的 skimage）

产物：outputs/improved/improved_compare.png + improved_report.json

用法：python Anime_v3/scripts/20_improved_model_eval.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def platform_tensor(img: np.ndarray) -> np.ndarray:
    x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
    x = (x - IM_MEAN) / IM_STD
    return np.ascontiguousarray(x[None, ...], dtype=np.float32)


def to_u8(y: np.ndarray) -> np.ndarray:
    return np.clip(y[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def sharpness(a: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def lab_mean(a_u8: np.ndarray) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(a_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return np.array([lab[..., i].mean() for i in range(3)])


def delta_e_mean(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    """全局均值色差（只比"整体色调"，不是逐像素）。"""
    from skimage.color import deltaE_ciede2000

    la, lb = lab_mean(a_u8), lab_mean(b_u8)
    return float(np.mean(deltaE_ciede2000(la.reshape(1, 1, 3), lb.reshape(1, 1, 3))))


def color_keep(out: np.ndarray, src: np.ndarray, lam: float) -> np.ndarray:
    """cv2 版 Lab 统计迁移（~5ms/张，比 skimage 快 50×）。"""
    import cv2

    o = out.astype(np.float32) / 255.0
    s = src.astype(np.float32) / 255.0
    lo = cv2.cvtColor(o, cv2.COLOR_RGB2LAB)
    ls = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    mo, so = lo.reshape(-1, 3).mean(0), lo.reshape(-1, 3).std(0)
    ms, ss = ls.reshape(-1, 3).mean(0), ls.reshape(-1, 3).std(0)
    m = (1 - lam) * mo + lam * ms
    sd = (1 - lam) * so + lam * ss
    ln = (lo - mo) / (so + 1e-6) * sd + m
    rgb = cv2.cvtColor(ln, cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0, 0, 255)


def detail_alpha(out: np.ndarray, alpha: float, r: int = 4, eps: float = 1e-2) -> np.ndarray:
    import cv2

    res = np.empty_like(out, dtype=np.float32)
    k = (2 * r + 1, 2 * r + 1)
    for c in range(3):
        ch = out[:, :, c].astype(np.float32) / 255.0
        mg = cv2.boxFilter(ch, -1, k)
        var = cv2.boxFilter(ch * ch, -1, k) - mg * mg
        a = var / (var + eps)
        b = mg - a * mg
        base = cv2.boxFilter(a, -1, k) * ch + cv2.boxFilter(b, -1, k)
        res[:, :, c] = np.clip((base + alpha * (ch - base)) * 255.0, 0, 255)
    return res


def collect(limit: int) -> list[Path]:
    c: list[Path] = []
    for d in (ROOT / "web" / "samples", REPO / "data/raw/faces_run"):
        if d.exists():
            c += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return c[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="models/AnimeCharacter.onnx")
    ap.add_argument("--v2", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.35)
    ap.add_argument("--alpha", type=float, default=1.15)
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    m1, m2 = res(args.v1), res(args.v2)
    for p in (m1, m2):
        if not p.exists():
            raise SystemExit(f"[FAIL] 缺少 {p}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    s1 = ort.InferenceSession(str(m1), sess_options=so, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(m2), sess_options=so, providers=["CPUExecutionProvider"])
    n1, n2 = s1.get_inputs()[0].name, s2.get_inputs()[0].name

    rows, panels = [], []
    times = {"v1": [], "v2": [], "color": [], "detail": []}
    eq_psnr, eq_max = [], []
    for p in collect(args.limit):
        src = np.asarray(Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS))
        x = platform_tensor(src)

        t0 = time.perf_counter(); y1 = to_u8(s1.run(None, {n1: x})[0]); times["v1"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); y2 = to_u8(s2.run(None, {n2: x})[0]); times["v2"].append(time.perf_counter() - t0)

        eq_psnr.append(psnr(y1, y2))
        eq_max.append(int(np.abs(y1.astype(np.int16) - y2.astype(np.int16)).max()))

        t0 = time.perf_counter(); c1 = color_keep(y2, src, args.lam); times["color"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); c2 = detail_alpha(c1, args.alpha); times["detail"].append(time.perf_counter() - t0)
        v2 = np.clip(c2, 0, 255).astype(np.uint8)

        row = {
            "image": p.name,
            "dE_out_vs_photo_v1": round(delta_e_mean(y2, src), 2),
            "dE_out_vs_photo_v2": round(delta_e_mean(v2, src), 2),
            "sharp_v1": round(sharpness(y2), 2),
            "sharp_v2": round(sharpness(v2), 2),
            "rgb_mean_v1": [round(float(v), 1) for v in y2.reshape(-1, 3).mean(0)],
            "rgb_mean_v2": [round(float(v), 1) for v in v2.reshape(-1, 3).mean(0)],
        }
        rows.append(row)
        panels.append((p.name, src, y2, v2))
        print(f"  {p.name:22s} ΔE(输出 vs 原图) {row['dE_out_vs_photo_v1']:.2f} → "
              f"{row['dE_out_vs_photo_v2']:.2f}   锐度 {row['sharp_v1']:.2f} → {row['sharp_v2']:.2f}")

    ms = lambda v: round(float(np.median(v)) * 1000, 1)  # noqa: E731
    summary = {
        "graph_equivalence": {
            "psnr_min": None if not np.isfinite(min(eq_psnr)) else round(min(eq_psnr), 2),
            "max_pixel_diff": int(max(eq_max)),
            "verdict": "位级等价" if max(eq_max) == 0 else "不等价",
        },
        "latency_ms": {
            "v1_model": ms(times["v1"]),
            "v2_model": ms(times["v2"]),
            "color_keep": ms(times["color"]),
            "detail_alpha": ms(times["detail"]),
        },
        "dE_vs_photo": {
            "v1_mean": round(float(np.mean([r["dE_out_vs_photo_v1"] for r in rows])), 2),
            "v2_mean": round(float(np.mean([r["dE_out_vs_photo_v2"] for r in rows])), 2),
        },
        "sharpness": {
            "v1_mean": round(float(np.mean([r["sharp_v1"] for r in rows])), 2),
            "v2_mean": round(float(np.mean([r["sharp_v2"] for r in rows])), 2),
        },
        "params": {"v1_notes": "6.65MB / 1,734,100 params / 206 nodes",
                   "v2_notes": "6.65MB / 1,734,100 params / 193 nodes (weights identical)"},
        "rows": rows,
        "config": {"size": args.size, "lambda": args.lam, "alpha": args.alpha},
    }

    print("\n" + "=" * 78)
    print("改进后模型 v2 vs 现行部署版 v1")
    print("=" * 78)
    print(f"  图等价性      : PSNR={summary['graph_equivalence']['psnr_min']} "
          f"maxdiff={summary['graph_equivalence']['max_pixel_diff']} "
          f"→ {summary['graph_equivalence']['verdict']}")
    print(f"  模型延迟      : {summary['latency_ms']['v1_model']} ms → {summary['latency_ms']['v2_model']} ms")
    print(f"  后处理开销    : 色彩 {summary['latency_ms']['color_keep']} ms + 细节 "
          f"{summary['latency_ms']['detail_alpha']} ms")
    print(f"  色彩保真 ΔE   : {summary['dE_vs_photo']['v1_mean']} → {summary['dE_vs_photo']['v2_mean']}"
          f"（输出与原照片整体色调的差，越小越接近真人）")
    print(f"  锐度          : {summary['sharpness']['v1_mean']} → {summary['sharpness']['v2_mean']}")

    outdir = ROOT / "outputs" / "improved"
    outdir.mkdir(parents=True, exist_ok=True)
    name, src, y2, v2 = panels[-1]
    cells = [("原照片", src), ("v1 现行(512)", y2), (f"v2 色彩λ={args.lam}", np.clip(
        color_keep(y2, src, args.lam), 0, 255).astype(np.uint8)), (f"v2 全开 λ+α={args.alpha}", v2)]
    gap = 8
    w, h = args.size, args.size
    canvas = Image.new("RGB", (w * len(cells) + gap * (len(cells) - 1), h + 18), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    for i, (tag, im) in enumerate(cells):
        canvas.paste(Image.fromarray(im.astype(np.uint8)), (i * (w + gap), 18))
        d.text((i * (w + gap) + 4, 3), str(tag), fill=(235, 235, 235))
    gp = outdir / "improved_compare.png"
    canvas.save(gp)
    print(f"\nwrote {gp}  (样本 {name})")

    jp = outdir / "improved_report.json"
    jp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {jp}")


if __name__ == "__main__":
    main()
