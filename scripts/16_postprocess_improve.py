"""16 后处理改进：不动权重，学 White-box Cartoonization 的「细节控制」+ 经典「色彩保持」。

两条思路都来自论文，而且**不需要训练**：

  A. 引导滤波调细节（White-box Cartoonization, CVPR 2020 §4.4 的做法）
     论文用引导滤波抽「平滑表面」，再用它控制输出细节强度，从而在不重训的前提下
     调"卡通/写实"的档位。这里把它做成后处理：
        base    = guidedFilter(out, out, r, eps)     # 结构层
        detail  = out - base
        out'    = base + alpha * detail              # alpha<1 更平（更卡通），>1 更锐
  B. 色彩保持（CycleGAN/U-GAT-IT 的 identity loss 思想的后处理版本）
     把输出在 Lab 空间的均值/方差往**原图照片**拉一部分：
        out' = renorm(out to mix(in_stats, out_stats, lam))
     用于压住"整图偏色/过饱和"，代价是会削弱风格色（所以要量 ΔE 与人眼）。

评估（没有 ground truth，所以只报"改了多少 + 变化方向"）：
  ΔE2000      与基线输出的色差（越大改得越多）
  梯度能量    锐度代理（越高越锐）
  通道均值    看色彩是否被拉回原图
产物：outputs/postproc/postproc_grid.png + postproc_report.json

用法：
    python Anime_v3/scripts/16_postprocess_improve.py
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


# --------------------------------------------------------------------------- #
def platform_tensor(img: Image.Image, size: int) -> np.ndarray:
    a = np.asarray(img.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - IM_MEAN) / IM_STD
    return np.ascontiguousarray(a[None, ...], dtype=np.float32)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """单通道/多通道版 guided filter（He et al.），只用 cv2.boxFilter，不依赖 ximgproc。"""
    import cv2

    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
        p = p.mean(axis=2) if p.ndim == 3 else p
    k = (2 * r + 1, 2 * r + 1)
    mean_g = cv2.boxFilter(g, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    corr_gp = cv2.boxFilter(g * p, -1, k)
    corr_gg = cv2.boxFilter(g * g, -1, k)
    cov_gp = corr_gp - mean_g * mean_p
    var_g = corr_gg - mean_g * mean_g
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, -1, k)
    mean_b = cv2.boxFilter(b, -1, k)
    return mean_a * g + mean_b


def detail_control(out: np.ndarray, r: int = 4, eps: float = 1e-2, alpha: float = 1.0) -> np.ndarray:
    """逐通道引导滤波 + 细节重加权。alpha<1 更平滑（更卡通），>1 更锐利。"""
    res = np.empty_like(out, dtype=np.float32)
    for c in range(out.shape[2]):
        ch = out[:, :, c].astype(np.float32) / 255.0
        base = guided_filter(ch, ch, r, eps)
        detail = ch - base
        res[:, :, c] = np.clip((base + alpha * detail) * 255.0, 0, 255)
    return res


def color_preserve(out: np.ndarray, src: Image.Image, lam: float = 0.5) -> np.ndarray:
    """把输出的 Lab 统计往原图拉 lam（0=不动，1=完全采用原图统计）。"""
    from skimage.color import lab2rgb, rgb2lab

    o = out.astype(np.float64) / 255.0
    s = np.asarray(src.convert("RGB").resize((out.shape[1], out.shape[0]), Image.LANCZOS),
                   dtype=np.float64) / 255.0
    lo, ls = rgb2lab(o), rgb2lab(s)
    mo, so_ = lo.reshape(-1, 3).mean(0), lo.reshape(-1, 3).std(0)
    ms, ss = ls.reshape(-1, 3).mean(0), ls.reshape(-1, 3).std(0)
    m = (1 - lam) * mo + lam * ms
    sd = (1 - lam) * so_ + lam * ss
    ln = (lo - mo) / (so_ + 1e-6) * sd + m
    rgb = np.clip(lab2rgb(ln), 0, 1) * 255.0
    return rgb


def sharpness(img: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def delta_e(a, b):
    from skimage.color import deltaE_ciede2000, rgb2lab

    return float(np.mean(deltaE_ciede2000(rgb2lab(a / 255.0), rgb2lab(b / 255.0))))


def collect(limit: int) -> list[Path]:
    c: list[Path] = []
    for d in (ROOT / "web" / "samples", REPO / "data/raw/faces_run"):
        if d.exists():
            c += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return c[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    model = res(args.model)
    if not model.exists():
        model = ROOT / "models" / "AnimeCharacter.onnx"

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"模型: {model.name}")

    # 1. 基础输出
    imgs = collect(args.limit)
    outs = []
    for p in imgs:
        src = Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
        t0 = time.perf_counter()
        y = sess.run(None, {iname: platform_tensor(src, args.size)})[0]
        dt = time.perf_counter() - t0
        outs.append((p, src, np.clip(y[0].transpose(1, 2, 0), 0, 255), dt))
        print(f"  {p.name:22s} {dt*1000:6.0f} ms")

    # 2. 变体
    variants = [
        ("baseline", lambda o, s: o),
        ("detail_smooth_a0.70", lambda o, s: detail_control(o, alpha=0.70)),
        ("detail_sharp_a1.35", lambda o, s: detail_control(o, alpha=1.35)),
        ("color_keep_l0.50", lambda o, s: color_preserve(o, s, 0.50)),
        ("sharp+color", lambda o, s: color_preserve(detail_control(o, alpha=1.35), s, 0.50)),
    ]

    rows, grid_imgs = [], []
    for tag, fn in variants:
        t0 = time.perf_counter()
        processed = [fn(o, s) for (_, s, o, _) in outs]
        post_ms = (time.perf_counter() - t0) / max(len(outs), 1) * 1000
        de = [delta_e(o, p) for (_, _, o, _), p in zip(outs, processed)]
        sh = [sharpness(p) for p in processed]
        sh0 = [sharpness(o) for (_, _, o, _) in outs]
        means = [p.reshape(-1, 3).mean(0) for p in processed]
        rows.append({
            "variant": tag,
            "post_ms": round(post_ms, 1),
            "delta_e_vs_baseline": round(float(np.mean(de)), 3),
            "sharpness": round(float(np.mean(sh)), 2),
            "sharpness_base": round(float(np.mean(sh0)), 2),
            "rgb_mean": [round(float(x), 1) for x in np.mean(means, axis=0)],
        })
        last = processed[-1]
        grid_imgs.append((tag, last))

    print("\n" + "=" * 96)
    print(f"{'variant':22s} {'post(ms)':>9s} {'ΔE vs base':>11s} {'锐度':>7s} "
          f"{'（基线锐度）':>12s} {'R/G/B 均值':>20s}")
    print("=" * 96)
    for r in rows:
        print(f"{r['variant']:22s} {r['post_ms']:9.1f} {r['delta_e_vs_baseline']:11.3f} "
              f"{r['sharpness']:7.2f} {r['sharpness_base']:12.2f} {str(r['rgb_mean']):>20s}")

    # 3. 可视化：最后一张图 × 5 个变体
    outdir = ROOT / "outputs" / "postproc"
    outdir.mkdir(parents=True, exist_ok=True)
    src_last = imgs[-1]
    cells = [("原图", np.asarray(Image.open(src_last).convert("RGB").resize((args.size, args.size),
                                                                          Image.LANCZOS)))]
    cells += [(tag, np.clip(im, 0, 255).astype(np.uint8)) for tag, im in grid_imgs]
    w = args.size
    gap = 6
    canvas = Image.new("RGB", (w * len(cells) + gap * (len(cells) - 1), w + 18), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    for i, (tag, im) in enumerate(cells):
        canvas.paste(Image.fromarray(im.astype(np.uint8)), (i * (w + gap), 18))
        d.text((i * (w + gap) + 4, 3), str(tag), fill=(235, 235, 235))
    gp = outdir / "postproc_grid.png"
    canvas.save(gp)
    print(f"\nwrote {gp}")
    print(f"（图里第 1 格是原图，后面依次是 {' / '.join(t for t, _ in grid_imgs)}；"
          f"样本 {src_last.name}）")

    (outdir / "postproc_report.json").write_text(
        json.dumps({"model": model.name, "sample": src_last.name, "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {outdir / 'postproc_report.json'}")


if __name__ == "__main__":
    main()
