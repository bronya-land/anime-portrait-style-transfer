"""07 用真实图片做端到端等价性验证（证明烘焙后的模型与原始模型输出一致）。

为什么要这个脚本：
  用随机噪声张量去"看输出范围"是没有意义的——网络对噪声的响应本来就不在正常值域。
  正确的验证方式是：拿一张真实图片，分别走两条路径，比较最终 PNG 像素：

    路径 A（原始模型 + Python 手动归一化）
        图 -> (p-127.5)/127.5 -> AnimeGANv3_large_Ghibli_c1_e299.onnx (NHWC)
           -> y -> (y+1)*127.5 -> PNG

    路径 B（烘焙模型，平台式调用）
        图 -> p/255 (NCHW, [0,1]) -> AnimeCharacter_in01_out01.onnx
           -> z -> z*255 -> PNG

  两条路径的 PNG 应逐像素一致（差异仅为浮点舍入）。这样就能确信：
  平台只要喂 [0,1] 的 NCHW 图、拿到 [0,1] 的输出乘 255，就能得到正确结果。

用法：
    python Anime_v3/scripts/07_verify_baked_e2e.py \
        --pristine models/AnimeGANv3_large_Ghibli_c1_e299.onnx \
        --baked models/AnimeCharacter_in01_out01.onnx \
        --image ../data/raw/faces_run/celeba_0000.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def load_image(p: Path, size: int) -> np.ndarray:
    img = Image.open(p).convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pristine", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--baked", default="models/AnimeCharacter_in01_out01.onnx")
    ap.add_argument("--image", default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="outputs/verify_baked")
    args = ap.parse_args()

    import onnxruntime as ort

    def resolve(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    pristine, baked = resolve(args.pristine), resolve(args.baked)
    for p in (pristine, baked):
        if not p.exists():
            print(f"[FAIL] 找不到 {p}")
            sys.exit(1)

    # 找输入图
    if args.image:
        img_path = Path(args.image)
        if not img_path.is_absolute():
            img_path = ROOT / img_path
    else:
        cands = sorted((REPO / "data/raw/faces_run").glob("*.jpg")) or \
                sorted((ROOT / "web/samples").glob("*.jpg"))
        img_path = cands[0]
    print(f"输入图: {img_path}")

    px = load_image(img_path, args.size)          # [0,255] HWC

    so = ort.SessionOptions()
    so.log_severity_level = 3
    A = ort.InferenceSession(str(pristine), sess_options=so, providers=["CPUExecutionProvider"])
    B = ort.InferenceSession(str(baked), sess_options=so, providers=["CPUExecutionProvider"])
    print(f"A 原始模型 : in {A.get_inputs()[0].shape}  out {A.get_outputs()[0].shape}")
    print(f"B 烘焙模型 : in {B.get_inputs()[0].shape}  out {B.get_outputs()[0].shape}")

    # ---------- 路径 A：原始模型 + 手动归一化 ----------
    xa = (px - 127.5) / 127.5                     # [-1,1], NHWC
    ya = A.run([A.get_outputs()[0].name], {A.get_inputs()[0].name: xa[None, ...]})[0][0]
    png_a = np.clip((ya + 1.0) * 127.5, 0, 255).astype(np.uint8)

    # ---------- 路径 B：烘焙模型，按平台方式调用 [0,1] NCHW ----------
    xb = (px / 255.0).transpose(2, 0, 1)[None, ...]   # NCHW, [0,1]
    yb = B.run([B.get_outputs()[0].name], {B.get_inputs()[0].name: xb})[0][0]
    yb_hwc = yb.transpose(1, 2, 0)
    png_b = np.clip(yb_hwc * 255.0, 0, 255).astype(np.uint8)

    print()
    print("=" * 78)
    print("结果对比")
    print("=" * 78)
    print(f"  路径A 输出(NHWC) 值域 [{ya.min():+.4f}, {ya.max():+.4f}]  -> PNG 均值 {png_a.mean():.1f}")
    print(f"  路径B 输出(NCHW) 值域 [{yb_hwc.min():+.4f}, {yb_hwc.max():+.4f}]  -> PNG 均值 {png_b.mean():.1f}")
    d = np.abs(png_a.astype(np.int16) - png_b.astype(np.int16))
    print(f"  PNG 最大像素差 {d.max()}   平均像素差 {d.mean():.4f}   不同像素占比 {(d>0).mean()*100:.3f}%")

    # 全黑检测
    for tag, arr in (("A", png_a), ("B", png_b)):
        std = float(arr.std())
        print(f"  路径{tag} 亮度 std={std:.2f}  {'✅ 有内容' if std > 2 else '❌ 疑似全黑/纯色'}")

    if d.max() <= 2:
        print("\n  ✅ 两条路径等价 —— 烘焙模型的归一化是正确的")
        print("     平台只需：喂 [0,1] 的 NCHW 图，把输出（也是 [0,1]）×255 出图")
        rc = 0
    else:
        print("\n  ❌ 两条路径不等价，烘焙有误，需要检查")
        rc = 2

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(png_a).save(out / "A_pristine_manual.png")
    Image.fromarray(png_b).save(out / "B_baked_platform_style.png")
    side = np.concatenate([png_a, np.full((args.size, 8, 3), 24, np.uint8), png_b], axis=1)
    Image.fromarray(side).save(out / "AB_side_by_side.png")
    print(f"  对比图: {out/'AB_side_by_side.png'}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
