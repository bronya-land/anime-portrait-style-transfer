"""17 大图分块推理 vs 整图缩放：网站上传的都是"大照片"，这是最容易看见差别的地方。

现状（02_run_face2ghibli.py / 平台流程）是「整图等比缩到 512 → 转 → 再放大回去」，
1279×1705 的照片等于只用了原图 30% 的像素信息，细节必然糊。
本脚本对比两种做法（都不需要改模型）：

  A. letterbox-512（现状）
  B. 分块（tiling）：按 512×512 原生分辨率切片，重叠 64 px，用 Hanning 窗加权融合

指标：总耗时、每块耗时、锐度（Sobel 梯度均值，越高细节越多）、
      接缝检查（重叠带内的相邻像素差 vs 全图平均，越接近 1 越没有接缝）。
产物：outputs/tiling/tiling_compare.png + tiling_report.json

用法：
    python Anime_v3/scripts/17_tiling_compare.py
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
SIZE = 512


def tensor_from_array(a: np.ndarray) -> np.ndarray:
    x = (a.astype(np.float32) / 255.0).transpose(2, 0, 1)
    x = (x - IM_MEAN) / IM_STD
    return np.ascontiguousarray(x[None, ...], dtype=np.float32)


def to_u8(y: np.ndarray) -> np.ndarray:
    return np.clip(y[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)


def sharpness(a: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def letterbox(img: Image.Image, size: int = SIZE):
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    c = Image.new("RGB", (size, size), (128, 128, 128))
    left, top = (size - nw) // 2, (size - nh) // 2
    c.paste(img.resize((nw, nh), Image.LANCZOS), (left, top))
    return c, (left, top, left + nw, top + nh)


def run_letterbox(sess, iname, img: Image.Image):
    canvas, box = letterbox(img)
    t0 = time.perf_counter()
    y = sess.run(None, {iname: tensor_from_array(np.asarray(canvas))})[0]
    dt = time.perf_counter() - t0
    out = Image.fromarray(to_u8(y)).crop(box).resize(img.size, Image.LANCZOS)
    return np.asarray(out), dt


def run_tiled(sess, iname, img: Image.Image, overlap: int = 64):
    """原生分辨率分块。返回 (全尺寸结果, 总耗时, 块数, 每块耗时列表)。"""
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    if max(h, w) <= SIZE:
        canvas, box = letterbox(img)
        t0 = time.perf_counter()
        y = sess.run(None, {iname: tensor_from_array(np.asarray(canvas))})[0]
        dt = time.perf_counter() - t0
        out = Image.fromarray(to_u8(y)).crop(box).resize(img.size, Image.LANCZOS)
        return np.asarray(out), dt, 1, [dt]

    step = SIZE - overlap
    ys = list(range(0, max(h - SIZE, 0) + 1, step))
    xs = list(range(0, max(w - SIZE, 0) + 1, step))
    if ys[-1] != h - SIZE:
        ys.append(h - SIZE)
    if xs[-1] != w - SIZE:
        xs.append(w - SIZE)
    ys = sorted({min(max(0, y), max(0, h - SIZE)) for y in ys})
    xs = sorted({min(max(0, x), max(0, w - SIZE)) for x in xs})

    # Hanning 权重窗（避免 0 权重导致除以 0）
    wy = np.hanning(SIZE).astype(np.float32) + 1e-3
    wx = np.hanning(SIZE).astype(np.float32) + 1e-3
    win = np.outer(wy, wx)[:, :, None]

    acc = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    times = []
    for y0 in ys:
        for x0 in xs:
            tile = a[y0:y0 + SIZE, x0:x0 + SIZE]
            if tile.shape[0] != SIZE or tile.shape[1] != SIZE:      # 贴边补齐
                pad = np.full((SIZE, SIZE, 3), 128, dtype=np.uint8)
                pad[:tile.shape[0], :tile.shape[1]] = tile
                tile = pad
            t0 = time.perf_counter()
            y = sess.run(None, {iname: tensor_from_array(tile)})[0]
            times.append(time.perf_counter() - t0)
            acc[y0:y0 + SIZE, x0:x0 + SIZE] += to_u8(y).astype(np.float32) * win
            wsum[y0:y0 + SIZE, x0:x0 + SIZE] += win
    out = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
    return out, float(sum(times)), len(times), times


def seam_ratio(res: np.ndarray, tiles_x: list[int]) -> float:
    """接缝带内相邻列梯度 / 全图平均梯度。≈1 说明看不出接缝。"""
    g = res.astype(np.float32).mean(axis=2)
    d = np.abs(np.diff(g, axis=1))
    base = float(np.mean(d)) + 1e-6
    seams = []
    for x in tiles_x:
        lo, hi = max(1, x - 2), min(d.shape[1], x + 2)
        seams.append(float(np.mean(d[:, lo:hi])))
    return float(np.mean(seams) / base) if seams else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--image", default="web/samples/big_1279x1705.jpg")
    ap.add_argument("--overlap", type=int, default=64)
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    model = res(args.model)
    if not model.exists():
        model = ROOT / "models" / "AnimeCharacter.onnx"
    img_path = res(args.image)
    img = Image.open(img_path).convert("RGB")
    print(f"模型 {model.name}   图片 {img_path.name} {img.size}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    sess.run(None, {iname: np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)})   # warmup

    a_lb, t_lb = run_letterbox(sess, iname, img)
    a_ti, t_ti, n_tiles, _ = run_tiled(sess, iname, img, args.overlap)

    # 接缝位置（tiling 的 x 起点 + SIZE 边界）
    step = SIZE - args.overlap
    xs = list(range(0, max(img.size[0] - SIZE, 0) + 1, step)) + [max(img.size[0] - SIZE, 0)]
    xs = sorted(set(xs))

    rows = [
        {"method": "letterbox-512", "ms": round(t_lb * 1000, 1), "tiles": 1,
         "sharpness": round(sharpness(a_lb), 2), "seam_ratio": None,
         "note": "现状流程：整图缩到 512 再放大回去"},
        {"method": f"tiling-512(ov={args.overlap})", "ms": round(t_ti * 1000, 1), "tiles": n_tiles,
         "sharpness": round(sharpness(a_ti), 2), "seam_ratio": round(seam_ratio(a_ti, xs[1:]), 3),
         "note": "原生分辨率分块 + Hanning 融合，细节不掉"},
    ]
    print("\n" + "=" * 104)
    print(f"{'method':24s} {'total(ms)':>10s} {'tiles':>6s} {'锐度':>8s} {'接缝比':>8s}  note")
    print("=" * 104)
    for r in rows:
        print(f"{r['method']:24s} {r['ms']:10.1f} {r['tiles']:6d} {r['sharpness']:8.2f} "
              f"{str(r['seam_ratio']):>8s}  {r['note']}")

    ratio = rows[1]["sharpness"] / max(rows[0]["sharpness"], 1e-6)
    print(f"\n锐度提升：×{ratio:.2f}（{rows[0]['sharpness']:.2f} → {rows[1]['sharpness']:.2f}）；"
          f"耗时增加 {rows[1]['ms']/max(rows[0]['ms'],1e-6):.1f}×；接缝比 {rows[1]['seam_ratio']} "
          f"（<1.3 基本看不出）")

    # 可视化：并排 + 100% 裁切局部（看细节差）
    outdir = ROOT / "outputs" / "tiling"
    outdir.mkdir(parents=True, exist_ok=True)
    W, H = img.size
    scale = 640 / max(W, H)
    tw, th = int(W * scale), int(H * scale)
    lb_s = Image.fromarray(a_lb).resize((tw, th), Image.LANCZOS)
    ti_s = Image.fromarray(a_ti).resize((tw, th), Image.LANCZOS)
    # 原分辨率局部（左上角 320×320 区域）对比
    crop = (int(W * 0.30), int(H * 0.18), int(W * 0.30) + 320, int(H * 0.18) + 320)
    lb_c = Image.fromarray(a_lb).crop(crop)
    ti_c = Image.fromarray(a_ti).crop(crop)

    gap = 8
    canvas = Image.new("RGB", (lb_s.width + ti_s.width + lb_c.width + ti_c.width + gap * 3, max(th, 320) + 20),
                       (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    x = 0
    for tag, im in (("letterbox-512", lb_s), ("tiling-512", ti_s),
                    ("lb 局部100%", lb_c), ("tiling 局部100%", ti_c)):
        canvas.paste(im, (x, 20))
        d.text((x + 4, 4), tag, fill=(235, 235, 235))
        x += im.width + gap
    p = outdir / "tiling_compare.png"
    canvas.save(p)
    print(f"wrote {p}")

    (outdir / "tiling_report.json").write_text(
        json.dumps({"image": img_path.name, "size": list(img.size), "rows": rows,
                    "sharpness_ratio": round(ratio, 2)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {outdir / 'tiling_report.json'}")


if __name__ == "__main__":
    main()
