"""18 推理分辨率档位对比：512 是不是最优？用锐度 + 100% 局部裁切回答。

背景：AnimeGANv3 是动态尺寸模型，官方推荐 512，但"送到网络里的分辨率"直接决定
      ① 细节多少 ② 速度（MACs ∝ H·W）③ 风格强度（贴着 512 训练分布时最稳）。
本脚本在 384 / 512 / 640 / 768 上各跑一遍，输出：
  延迟、锐度（梯度均值）、相对 512 的增量，以及一张 100% 裁切对照图（看线条/眼睛细节）。

产物：outputs/resolution/resolution_grid.png + resolution_report.json

用法：python Anime_v3/scripts/18_resolution_sweep.py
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


def tensor(img: np.ndarray) -> np.ndarray:
    x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
    x = (x - IM_MEAN) / IM_STD
    return np.ascontiguousarray(x[None, ...], dtype=np.float32)


def tensor_pristine(img: np.ndarray) -> np.ndarray:
    """原模型（未做平台适配）的约定：NHWC + [-1,1]。"""
    x = (img.astype(np.float32) - 127.5) / 127.5
    return np.ascontiguousarray(x[None, ...], dtype=np.float32)


def sharpness(a: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def letterbox(img: Image.Image, size: int):
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    c = Image.new("RGB", (size, size), (128, 128, 128))
    left, top = (size - nw) // 2, (size - nh) // 2
    c.paste(img.resize((nw, nh), Image.LANCZOS), (left, top))
    return np.asarray(c), (left, top, left + nw, top + nh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--image", default="web/samples/face1.jpg")
    ap.add_argument("--sizes", default="384,512,640,768")
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    model = res(args.model)
    if not model.exists():
        model = ROOT / "models" / "AnimeGANv3_large_Ghibli_c1_e299.onnx"
    img = Image.open(res(args.image)).convert("RGB")
    sizes = [int(s) for s in args.sizes.split(",")]
    print(f"模型 {model.name}   图 {Path(args.image).name} {img.size}   sizes={sizes}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    ishape = sess.get_inputs()[0].shape
    nhwc = bool(ishape) and ishape[-1] == 3
    dynamic = any(not isinstance(d, int) or d <= 0 for d in (ishape[1:3] if ishape else [0]))
    print(f"输入 {iname} {ishape}  布局={'NHWC' if nhwc else 'NCHW'}  动态尺寸={dynamic}")
    if not dynamic:
        raise SystemExit("这个模型输入尺寸是固定的，改尺寸请用 models/AnimeGANv3_large_Ghibli_c1_e299.onnx")

    def prep(a: np.ndarray) -> np.ndarray:
        if nhwc:
            return tensor_pristine(a)
        return tensor(a)

    def post(y: np.ndarray) -> np.ndarray:
        arr = y[0] if nhwc else y[0].transpose(1, 2, 0)
        if nhwc:
            arr = (arr + 1.0) * 127.5
        return np.clip(arr, 0, 255).astype(np.uint8)

    rows, panels = [], []
    for size in sizes:
        arr, box = letterbox(img, size)
        sess.run(None, {iname: prep(arr)})                        # warmup
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            y = sess.run(None, {iname: prep(arr)})[0]
            ts.append(time.perf_counter() - t0)
        out = post(y)
        resized = np.asarray(Image.fromarray(out).crop(box).resize(img.size, Image.LANCZOS))
        rows.append({
            "size": size,
            "latency_ms": round(float(np.median(ts)) * 1000, 1),
            "sharpness": round(sharpness(resized), 2),
            "macs_ratio": round((size / sizes[0]) ** 2, 2),
        })
        panels.append((size, resized))
        print(f"  {size}×{size}: {rows[-1]['latency_ms']:8.1f} ms   锐度 {rows[-1]['sharpness']:.2f}")

    base = next(r for r in rows if r["size"] == 512)
    print("\n" + "=" * 88)
    print(f"{'size':>6s} {'latency(ms)':>12s} {'×vs512':>8s} {'锐度':>8s} {'锐度 vs 512':>12s}")
    print("=" * 88)
    for r in rows:
        print(f"{r['size']:6d} {r['latency_ms']:12.1f} {r['latency_ms']/base['latency_ms']:8.2f} "
              f"{r['sharpness']:8.2f} {r['sharpness']/base['sharpness']:12.2f}")

    # 100% 裁切对照（取脸部中心）
    W, H = img.size
    cw = min(260, W // 2)
    boxc = (W // 2 - cw // 2, int(H * 0.30), W // 2 - cw // 2 + cw, int(H * 0.30) + cw)
    crops = [(f"{s}", Image.fromarray(a).crop(boxc)) for s, a in panels]
    gap = 8
    w0, h0 = crops[0][1].size
    canvas = Image.new("RGB", (w0 * len(crops) + gap * (len(crops) - 1), h0 + 18), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    for i, (tag, im) in enumerate(crops):
        canvas.paste(im, (i * (w0 + gap), 18))
        d.text((i * (w0 + gap) + 4, 3), f"{tag} (100%)", fill=(235, 235, 235))
    outdir = ROOT / "outputs" / "resolution"
    outdir.mkdir(parents=True, exist_ok=True)
    canvas.save(outdir / "resolution_grid.png")
    print(f"\nwrote {outdir / 'resolution_grid.png'}")

    (outdir / "resolution_report.json").write_text(
        json.dumps({"image": Path(args.image).name, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"wrote {outdir / 'resolution_report.json'}")


if __name__ == "__main__":
    main()
