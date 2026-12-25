"""10 复现平台上的"坏"效果，并与正确输出对比定位原因。

已知：
  · 平台版模型与原模型在数值上完全等价（最大像素差 1）
  · 但用户上传 512 图得到的输出出现：脸部极度过曝发橙、背景偏紫、有纹理带纹

本脚本做三件事：
  A. 用不同"错误喂法"去驱动**正确的原模型**，看哪一种能复现出那种坏效果
     （这样就能反推平台到底做错了什么）
  B. 把用户的平台输出与工程的正确输出并排对比
  C. 量化差异（亮度分布、饱和度、色相偏移）

用法：
    python Anime_v3/scripts/10_reproduce_bad_output.py --user outputs/user_platform_output.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def load_letterbox(p: Path, size: int) -> np.ndarray:
    img = Image.open(p).convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    c = Image.new("RGB", (size, size), (128, 128, 128))
    c.paste(img.resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(c, np.float32)


def load_resize(p: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS), np.float32)


def stats(png: np.ndarray, tag: str) -> dict:
    a = png.astype(np.float32)
    r, g, b = a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean()
    mx = a.max(axis=2); mn = a.min(axis=2)
    sat = ((mx - mn) / np.maximum(mx, 1e-6)).mean()          # 近似饱和度
    over = (a >= 250).mean() * 100                            # 过曝像素占比
    dark = (a <= 5).mean() * 100                              # 死黑占比
    print(f"  {tag:28s} 亮度 {a.mean():6.1f}  R{r:6.1f} G{g:6.1f} B{b:6.1f}  "
          f"饱和度 {sat:.3f}  过曝 {over:5.2f}%  死黑 {dark:5.2f}%")
    return {"tag": tag, "mean": float(a.mean()), "r": float(r), "g": float(g), "b": float(b),
            "sat": float(sat), "over": float(over), "dark": float(dark)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--user", default="outputs/user_platform_output.png")
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="outputs/diagnose_bad")
    args = ap.parse_args()

    import onnxruntime as ort

    def r(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    model = r(args.model)
    if not model.exists():
        print(f"[FAIL] 找不到模型 {model}")
        sys.exit(1)

    # 输入图
    if args.image:
        img_path = Path(args.image)
        if not img_path.is_absolute():
            img_path = ROOT / img_path
    else:
        cands = sorted((REPO / "data/raw/faces_run").glob("*.jpg"))
        img_path = cands[0]
    print(f"输入图: {img_path}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    A = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    iname, oname = A.get_inputs()[0].name, A.get_outputs()[0].name

    out = r(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- A. 用不同喂法复现坏效果 ----------
    print()
    print("=" * 78)
    print("A. 不同喂法驱动的输出对比（找出哪种能复现平台效果）")
    print("=" * 78)

    cases = []
    px_lb = load_letterbox(img_path, args.size)
    px_rs = load_resize(img_path, args.size)

    def run(x_hwc_unit: np.ndarray, label: str):
        """x_hwc_unit 是 [0,1] 的 HWC，按指定方式映射后送网络"""
        x = x_hwc_unit[None, ...].astype(np.float32)          # NHWC
        y = A.run([oname], {iname: x})[0][0]
        png = np.clip((y + 1.0) * 127.5, 0, 255).astype(np.uint8)
        cases.append((label, png))
        return png

    # 正确
    run(((px_lb - 127.5) / 127.5 + 1) / 2, "正确: letterbox + [-1,1]")
    run(px_rs / 255.0, "正确: resize + [-1,1]")
    # 错误喂法
    run(px_rs / 255.0 * 0.5 + 0.5, "错误: 把 [0,1] 当 [-1,1] 的反演再压缩")   # 值域被压到 [0.5,1]
    run(np.clip(px_rs / 255.0, 0, 1), "错误: 直接喂 [0,1]（未归一化到[-1,1]）")
    run(np.clip(px_rs / 255.0 * 0.5, 0, 1), "错误: 喂 [0,0.5]（半幅）")
    # 过曝：输出多乘一次再裁
    x = px_rs[None, ...] / 255.0
    y = A.run([oname], {iname: x})[0][0]
    png = np.clip((y + 1.0) * 127.5 * 1.8, 0, 255).astype(np.uint8)
    cases.append(("错误: 正确输出再乘 1.8（平台二次归一化）", png))
    png = np.clip(((y + 1.0) * 0.5) * 255 * 2.0, 0, 255).astype(np.uint8)
    cases.append(("错误: 输出按 [0,1] 再乘 255（双重归一化）", png))

    for label, png in cases:
        stats(png, label)
        Image.fromarray(png).save(out / f"{label.split(':')[0][:2]}_{abs(hash(label)) % 10000}.png")

    # ---------- B & C. 与用户图对比 ----------
    user = r(args.user)
    print()
    print("=" * 78)
    print("B/C. 用户平台输出 vs 工程正确输出")
    print("=" * 78)
    user_png = None
    if user.exists():
        u = Image.open(user).convert("RGB")
        if u.size != (args.size, args.size):
            u = u.resize((args.size, args.size), Image.LANCZOS)
        user_png = np.asarray(u)
        stats(user_png, "用户平台输出")
    else:
        print(f"  （未找到用户图 {user}）")

    good = cases[1][1]     # resize + [-1,1]，实测观感最好的一档
    stats(good, "工程正确输出(resize)")
    if user_png is not None:
        d = np.abs(user_png.astype(np.int16) - good.astype(np.int16))
        print(f"  与工程正确输出的差异: 最大 {d.max()}  平均 {d.mean():.1f}")

    # ---------- 拼图 ----------
    cell = args.size
    sep = np.full((cell, 6, 3), 24, np.uint8)
    tiles = []
    labels = []
    if user_png is not None:
        tiles.append(user_png); labels.append("USER (platform)")
    tiles.append(good); labels.append("CORRECT (resize)")
    tiles.append(cases[0][1]); labels.append("CORRECT (letterbox)")
    # 找一个最像用户图的错误喂法
    if user_png is not None:
        best, bestd = None, 1e18
        for label, png in cases[2:]:
            dd = np.abs(png.astype(np.int16) - user_png.astype(np.int16)).mean()
            if dd < bestd:
                best, bestd = (label, png), dd
        if best:
            tiles.append(best[1]); labels.append(f"REPRO: {best[0][:26]}")
            print(f"  最接近用户输出的复现: {best[0]}  (平均差 {bestd:.1f})")

    row = []
    for i, t in enumerate(tiles):
        row.append(t)
        if i != len(tiles) - 1:
            row.append(sep)
    grid = np.concatenate(row, axis=1)
    im = Image.fromarray(grid)
    dr = ImageDraw.Draw(im)
    x = 0
    for lab in labels:
        dr.text((x + 8, 6), lab, fill=(255, 220, 120))
        x += cell + 6
    im.save(out / "comparison.png")
    print(f"\n  对比图: {out/'comparison.png'}")


if __name__ == "__main__":
    main()
