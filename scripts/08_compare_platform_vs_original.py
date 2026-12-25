"""08 对比"平台部署版"与"原模型"的输出差异，定位效果变差的原因。

原模型在前端里效果很好，而平台用的 in01_out0255 版效果差。本脚本做三类对比：

  A. 像素级等价性
     原模型路径：图 -> (p-127.5)/127.5 -> 网络 -> (y+1)*127.5 -> PNG
     平台版路径：图 -> p/255 -> in01_out0255 -> PNG（模型自己输出 0-255）
     两者应逐像素一致。

  B. 缩放行为差异（重要）
     原模型输入是 **动态尺寸**，前端会把图**等比缩放 + 灰边填充**（letterbox）后再送网络，
     所以人脸不会被拉伸。
     而平台版被固化在 512×512，若平台直接 resize 非方形图，人脸会被**拉伸变形**。
     这里用 4:3 与 3:4 的图分别测两种做法。

  C. 数值偏差来源
     逐层抓取 pre_out / core / post_add / output，看哪一步引入了偏差。

用法：
    python Anime_v3/scripts/08_compare_platform_vs_original.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def find_images(n=3):
    for sub in ("data/raw/faces_run", "web/samples"):
        d = REPO / sub
        if d.exists():
            fs = sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".png"))
            if fs:
                return fs[:n]
    return []


def load(p: Path, size: int, letterbox: bool) -> np.ndarray:
    """letterbox=True 做等比缩放+灰边；False 直接拉伸填满。"""
    img = Image.open(p).convert("RGB")
    if letterbox:
        w, h = img.size
        s = size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (size, size), (128, 128, 128))
        canvas.paste(img.resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
        return np.asarray(canvas, np.float32)
    return np.asarray(img.resize((size, size), Image.LANCZOS), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pristine", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--platform", default="models/AnimeCharacter_in01_out0255.onnx")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    pristine, platform = res(args.pristine), res(args.platform)
    for p in (pristine, platform):
        if not p.exists():
            print(f"[FAIL] 找不到 {p}")
            sys.exit(1)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    A = ort.InferenceSession(str(pristine), sess_options=so, providers=["CPUExecutionProvider"])
    B = ort.InferenceSession(str(platform), sess_options=so, providers=["CPUExecutionProvider"])
    print("=" * 78)
    print("模型 I/O 对照")
    print("=" * 78)
    print(f"  原模型  : in {A.get_inputs()[0].shape}  out {A.get_outputs()[0].shape}")
    print(f"  平台版  : in {B.get_inputs()[0].shape}  out {B.get_outputs()[0].shape}")

    imgs = find_images(3)
    if not imgs:
        print("[FAIL] 找不到测试图片")
        sys.exit(1)

    out = ROOT / "outputs/compare_platform"
    out.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 78)
    print("A. 像素级等价性（同为 letterbox 预处理）")
    print("=" * 78)
    for p in imgs:
        px = load(p, args.size, letterbox=True)
        xa = ((px - 127.5) / 127.5)[None]                       # NHWC [-1,1]
        ya = A.run([A.get_outputs()[0].name], {A.get_inputs()[0].name: xa})[0][0]
        png_a = np.clip((ya + 1.0) * 127.5, 0, 255).astype(np.uint8)

        xb = (px / 255.0).transpose(2, 0, 1)[None]              # NCHW [0,1]
        yb = B.run([B.get_outputs()[0].name], {B.get_inputs()[0].name: xb})[0][0]
        png_b = np.clip(yb.transpose(1, 2, 0), 0, 255).astype(np.uint8)

        d = np.abs(png_a.astype(np.int16) - png_b.astype(np.int16))
        print(f"  {p.name:24s} 最大差 {d.max():3d}  平均差 {d.mean():7.4f}  "
              f"PNG 均值 A={png_a.mean():6.1f} B={png_b.mean():6.1f}")

    # 数值链路追踪
    print()
    print("=" * 78)
    print("C. 逐层数值追踪（第 1 张图）")
    print("=" * 78)
    import onnx
    m = onnx.load(str(platform))
    for nm in ("pre_out", "core_out", "post_add"):
        m.graph.output.append(onnx.helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
    probe = ROOT / "models/_probe_cmp.onnx"
    onnx.save(m, str(probe))
    P = ort.InferenceSession(str(probe), sess_options=so, providers=["CPUExecutionProvider"])
    px = load(imgs[0], args.size, letterbox=True)
    xb = (px / 255.0).transpose(2, 0, 1)[None]
    vals = dict(zip([o.name for o in P.get_outputs()], P.run(None, {P.get_inputs()[0].name: xb})))
    xa = ((px - 127.5) / 127.5)
    print(f"  输入[0,1]   -> pre_out 应为 x*2-1  : 误差 {np.abs(vals['pre_out'][0].transpose(1,2,0) - xa).max():.2e}")
    print(f"  xa 范围 [{xa.min():+.4f}, {xa.max():+.4f}]   pre_out 范围 [{vals['pre_out'].min():+.4f}, {vals['pre_out'].max():+.4f}]")
    ya = A.run([A.get_outputs()[0].name], {A.get_inputs()[0].name: xa[None]})[0][0]
    core = vals['core_out'][0].transpose(1, 2, 0)
    print(f"  core_out vs 原模型输出            : 误差 {np.abs(core - ya).max():.2e}")
    print(f"  post_add 应为 core+1               : 误差 {np.abs(vals['post_add'][0].transpose(1,2,0) - (core+1)).max():.2e}")
    probe.unlink()

    # B. 缩放行为
    print()
    print("=" * 78)
    print("B. 缩放行为：letterbox（不拉伸） vs 直接 resize（拉伸）")
    print("=" * 78)
    src = Image.open(imgs[1]).convert("RGB")
    # 造一个明显非方形的输入
    wide = src.resize((640, 360), Image.LANCZOS)
    tall = src.resize((360, 640), Image.LANCZOS)
    tmp_w = ROOT / "outputs/compare_platform/_wide.png"
    tmp_t = ROOT / "outputs/compare_platform/_tall.png"
    wide.save(tmp_w); tall.save(tmp_t)

    panels = []
    for tag, f in (("wide 640x360", tmp_w), ("tall 360x640", tmp_t)):
        for mode, lb in (("letterbox", True), ("resize(拉伸)", False)):
            px = load(f, args.size, letterbox=lb)
            xa = ((px - 127.5) / 127.5)[None]
            y = A.run([A.get_outputs()[0].name], {A.get_inputs()[0].name: xa})[0][0]
            png = np.clip((y + 1.0) * 127.5, 0, 255).astype(np.uint8)
            panels.append((f"{tag} / {mode}", png))
            print(f"  {tag:14s} {mode:14s} -> 输出均值 {png.mean():6.1f}")

    cell = args.size
    sep = np.full((cell, 6, 3), 24, np.uint8)
    row1 = np.concatenate([panels[0][1], sep, panels[1][1]], axis=1)
    row2 = np.concatenate([panels[2][1], sep, panels[3][1]], axis=1)
    grid = np.concatenate([row1, np.full((6, row1.shape[1], 3), 24, np.uint8), row2], axis=0)
    im = Image.fromarray(grid)
    d = ImageDraw.Draw(im)
    d.text((8, 6), panels[0][0], fill=(255, 220, 120))
    d.text((cell + 14, 6), panels[1][0], fill=(255, 220, 120))
    d.text((8, cell + 12), panels[2][0], fill=(255, 220, 120))
    d.text((cell + 14, cell + 12), panels[3][0], fill=(255, 220, 120))
    im.save(out / "letterbox_vs_resize.png")
    print(f"  对比图: {out/'letterbox_vs_resize.png'}")
    tmp_w.unlink(); tmp_t.unlink()


if __name__ == "__main__":
    main()
