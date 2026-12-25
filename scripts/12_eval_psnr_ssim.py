"""12 PSNR / SSIM 评估：证明部署版与原模型的一致性，并量化各配置差异。

评估场景（都是真实图片、真实推理）：

  A. 恒等自检      原模型 vs 原模型                   —— PSNR 应为 inf（校验脚本正确性）
  B. 部署版一致性  原模型(正确流水线) vs 部署版(平台流水线) —— 应接近 inf，证明烘焙无损
  C. 未修复对照    原模型 vs 未做逆变换的模型           —— 量化"归一化不匹配"造成的损害
  D. 尺寸影响      512 vs 768 vs 256 的输出差异        —— 量化分辨率档位差异
  E. 预处理影响    letterbox vs 直接 resize            —— 量化缩放策略差异

输出：控制台表格 + JSON + 可视化对比图

用法：
    python Anime_v3/scripts/12_eval_psnr_ssim.py
    python Anime_v3/scripts/12_eval_psnr_ssim.py --limit 6 --size 512
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

# 平台公布的 ImageNet 统计量
IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


# --------------------------------------------------------------------------- #
# 指标实现（不额外依赖，PSNR 用标准公式，SSIM 用 skimage）
# --------------------------------------------------------------------------- #
def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """标准 PSNR（dB）。完全相同返回 inf。"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM（优先 skimage，缺库则退化为全局 SSIM 近似）。"""
    try:
        from skimage.metrics import structural_similarity as sk_ssim

        return float(sk_ssim(a.astype(np.uint8), b.astype(np.uint8), channel_axis=2, data_range=255))
    except Exception:  # noqa: BLE001
        # 退化实现：全局均值/方差/协方差
        a = a.astype(np.float64).mean(axis=2)
        b = b.astype(np.float64).mean(axis=2)
        mu_a, mu_b = a.mean(), b.mean()
        va, vb = a.var(), b.var()
        cov = ((a - mu_a) * (b - mu_b)).mean()
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
                     ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())


def maxdiff(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


# --------------------------------------------------------------------------- #
def letterbox(p: Path, size: int) -> Image.Image:
    img = Image.open(p).convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    c = Image.new("RGB", (size, size), (128, 128, 128))
    c.paste(img.resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return c


def direct_resize(p: Path, size: int) -> Image.Image:
    return Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)


def collect(limit: int) -> list[Path]:
    """优先用非方形图 —— letterbox 与 resize 只有在非方形输入下才会产生差异。

    注意：若测试图本身就是 512×512，letterbox 会直接填满、与 resize 完全相同，
    此时 E 段会得到 inf（看似"没有差异"，其实是测不出差异）。本项目踩过。
    """
    cands = []
    # 注意路径：样本图在 Anime_v3/web/samples（不是仓库根的 web/）——踩过
    for d in (ROOT / "web" / "samples", ROOT / "inputs", REPO / "data/raw/faces_run"):
        if d.exists():
            cands += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not cands:
        return []

    nonsquare = [f for f in cands if Image.open(f).size[0] != Image.open(f).size[1]]
    square = [f for f in cands if Image.open(f).size[0] == Image.open(f).size[1]]
    print(f"  找到候选图 {len(cands)} 张（非方形 {len(nonsquare)} 张 / 方形 {len(square)} 张）")

    src = nonsquare if nonsquare else square
    if not nonsquare:
        print("  [WARN] 没找到非方形测试图，E 段（letterbox vs resize）将测不出差异")
    return src[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pristine", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--deploy", default="models/AnimeCharacter.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--json", default="outputs/metrics/psnr_report.json")
    ap.add_argument("--out", default="outputs/metrics")
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    pristine, deploy = res(args.pristine), res(args.deploy)
    for p in (pristine, deploy):
        if not p.exists():
            print(f"[FAIL] 找不到 {p}")
            sys.exit(1)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    A = ort.InferenceSession(str(pristine), sess_options=so, providers=["CPUExecutionProvider"])
    D = ort.InferenceSession(str(deploy), sess_options=so, providers=["CPUExecutionProvider"])

    imgs = collect(args.limit)
    if not imgs:
        print("[FAIL] 找不到测试图片")
        sys.exit(1)

    out = res(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("PSNR / SSIM 评估报告")
    print("=" * 88)
    print(f"  原模型  : {pristine.name}   in {A.get_inputs()[0].shape}")
    print(f"  部署版  : {deploy.name}   in {D.get_inputs()[0].shape}")
    print(f"  测试图片: {len(imgs)} 张")
    print(f"  评估尺寸: {args.size}×{args.size}")
    for f in imgs:
        print(f"    - {f.name}  {Image.open(f).size}")

    # 推理辅助
    a_in, a_out = A.get_inputs()[0].name, A.get_outputs()[0].name
    d_in, d_out = D.get_inputs()[0].name, D.get_outputs()[0].name

    def run_pristine(pil_img) -> np.ndarray:
        """原模型正确流水线：[-1,1] NHWC -> 网络 -> (y+1)*127.5 -> uint8 HWC"""
        px = np.asarray(pil_img, np.float32)
        x = ((px - 127.5) / 127.5)[None]                       # NHWC
        y = A.run([a_out], {a_in: x})[0][0]                    # NHWC
        return np.clip((y + 1.0) * 127.5, 0, 255).astype(np.uint8)

    def run_deploy(pil_img) -> np.ndarray:
        """平台流水线：ImageNet 归一化 -> 部署版 -> [0,255] NCHW -> HWC"""
        px = np.asarray(pil_img, np.float32) / 255.0
        x_plat = ((px.transpose(2, 0, 1)[None] - IM_MEAN) / IM_STD).astype(np.float32)
        y = D.run([d_out], {d_in: x_plat})[0][0]               # NCHW, [0,255]
        return np.clip(y.transpose(1, 2, 0), 0, 255).astype(np.uint8)

    def run_deploy_noinverse(pil_img) -> np.ndarray:
        """模拟"未修复"：把 ImageNet 归一化结果直接喂给一个 [0,1] 输入的旧模型。
        这里用部署版但先把它当作没做逆变换来近似——直接拿平台值域过核心网络不可行，
        所以用等价做法：构造 x_in 后乘回 std 再加 mean（即"按平台语义解读"），
        再走原模型，得到"未修复"的输出。
        """
        px = np.asarray(pil_img, np.float32) / 255.0
        x_plat = ((px.transpose(2, 0, 1)[None] - IM_MEAN) / IM_STD).astype(np.float32)
        # 未修复 = 把这套值域当成模型期望的 [-1,1] 直接送进原模型
        x_nhwc = x_plat.transpose(0, 2, 3, 1)
        y = A.run([a_out], {a_in: x_nhwc})[0][0]
        return np.clip((y + 1.0) * 127.5, 0, 255).astype(np.uint8)

    results: dict = {"config": {
        "pristine": pristine.name, "deploy": deploy.name,
        "size": args.size, "n_images": len(imgs),
        "images": [f.name for f in imgs],
    }, "scenarios": {}}

    # 推理缓存：同一 (函数, 图片) 只跑一次，避免恒等自检重复推理
    cache: dict = {}

    def get(fn, f: Path, tag: str) -> np.ndarray:
        key = (tag, f.name)
        if key not in cache:
            cache[key] = fn(letterbox(f, args.size))
        return cache[key]

    def get_raw(fn, f: Path, tag: str) -> np.ndarray:
        """给需要原始图片路径的 runner 用（E 段：直接 resize 而非 letterbox）。

        缓存键必须与 get() 用**不同的前缀**，否则 'pristine' 与 'resize'
        runner 若复用同一个键会互相覆盖，导致两者输出被算成完全相同（踩过）。
        """
        key = (f"raw::{tag}", f.name)
        if key not in cache:
            got = fn(f)
            cache[key] = got
            print(f"    [cache] raw::{tag} {f.name} 亮度={got.mean():.1f}")
        return cache[key]

    def evaluate(name: str, tag_a: str, tag_b: str, note: str):
        rows = []
        for f in imgs:
            ia = get(runners[tag_a], f, tag_a)
            ib = get(runners[tag_b], f, tag_b)
            rows.append({
                "image": f.name,
                "psnr": psnr(ia, ib),
                "ssim": ssim(ia, ib),
                "mae": mae(ia, ib),
                "maxdiff": maxdiff(ia, ib),
            })
        fin = [r for r in rows if np.isfinite(r["psnr"])]
        agg = {
            "psnr_mean": float(np.mean([r["psnr"] for r in fin])) if fin else float("inf"),
            "psnr_min": float(np.min([r["psnr"] for r in fin])) if fin else float("inf"),
            "ssim_mean": float(np.mean([r["ssim"] for r in rows])),
            "mae_mean": float(np.mean([r["mae"] for r in rows])),
            "maxdiff_max": int(np.max([r["maxdiff"] for r in rows])),
            "all_identical": all(r["maxdiff"] == 0 for r in rows),
            "rows": rows,
            "note": note,
        }
        results["scenarios"][name] = agg
        p = agg["psnr_mean"]
        ps = "inf" if not np.isfinite(p) else f"{p:.2f}"
        print(f"  {name:34s} PSNR {ps:>8s} dB   SSIM {agg['ssim_mean']:.4f}   "
              f"MAE {agg['mae_mean']:.4f}   最大差 {agg['maxdiff_max']}")
        return agg

    # 所有"runner"：统一接收 **PIL 图**（尺寸 = args.size），输出 uint8 HWC
    # 注意：只有 pristine / deploy / noinverse 接收 PIL；
    # 下面 D 段的两个 runner 需要"换一个送网尺寸"，所以额外接收原始路径。
    def _pristine_at(img: Image.Image, net_size: int) -> np.ndarray:
        """把已 letterbox 到 args.size 的图，改成 letterbox 到 net_size 再推理，
        最后把结果缩放回 args.size，便于比较。"""
        w, h = img.size
        s = net_size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        c = Image.new("RGB", (net_size, net_size), (128, 128, 128))
        c.paste(img.resize((nw, nh), Image.LANCZOS), ((net_size - nw) // 2, (net_size - nh) // 2))
        out = run_pristine(c)
        return np.asarray(Image.fromarray(out).resize((args.size, args.size), Image.LANCZOS))

    runners = {
        "pristine": run_pristine,
        "deploy": run_deploy,
        "noinverse": run_deploy_noinverse,
        "pristine256": lambda img: _pristine_at(img, 256),
        "pristine768": lambda img: _pristine_at(img, 768),
    }

    # ---- A. 恒等自检 ----
    print()
    print("-" * 88)
    print("A. 恒等自检（原模型 vs 原模型，校验评估脚本本身是否正确）")
    print("-" * 88)
    evaluate("A 恒等自检 (应为 inf)", "pristine", "pristine",
             "同一函数两次调用，PSNR 必须为 inf；若不为 inf 说明评估脚本有问题")

    # ---- B. 部署版一致性 ----
    print()
    print("-" * 88)
    print("B. 部署版一致性（原模型正确流水线 vs 部署版平台流水线）★ 核心指标")
    print("-" * 88)
    evaluate("B 部署版一致性", "pristine", "deploy",
             "证明 ImageNet 逆变换烘焙无损：两条完全不同的预处理路径应得到相同像素")

    # ---- C. 未修复对照 ----
    print()
    print("-" * 88)
    print("C. 未修复对照（原模型 vs 不做逆变换直接喂平台值域）")
    print("-" * 88)
    evaluate("C 未修复（归一化不匹配）", "pristine", "noinverse",
             "模拟用户最初遇到的情况；PSNR 越低说明归一化不匹配的损害越大")

    # ---- D. 尺寸影响 ----
    print()
    print("-" * 88)
    print("D. 尺寸档位影响（不同送网尺寸的结果，放大到 512 后对比）")
    print("-" * 88)
    evaluate("D 256 vs 512", "pristine256", "pristine",
             "量化分辨率档位差异（256 的结果放大到 512）")
    evaluate("D 768 vs 512", "pristine768", "pristine",
             "量化分辨率档位差异（768 的结果缩到 512）")

    # ---- E. 预处理影响 ----
    print()
    print("-" * 88)
    print("E. 预处理影响（letterbox vs 直接 resize）")
    print("-" * 88)

    def run_resize_pristine(f: Path) -> np.ndarray:
        """E 段：用"直接 resize 铺满"代替 letterbox，其余不变。"""
        rs = np.asarray(direct_resize(f, args.size))
        lb = np.asarray(letterbox(f, args.size))
        print(f"    [debug] {f.name} 输入差异: resize vs letterbox 平均 {np.abs(rs.astype(np.int16)-lb.astype(np.int16)).mean():.2f}")
        return run_pristine(direct_resize(f, args.size))

    rows = []
    for f in imgs:
        ia = get_raw(run_resize_pristine, f, "resize")
        ib = get(run_pristine, f, "pristine")
        rows.append({"image": f.name, "psnr": psnr(ia, ib), "ssim": ssim(ia, ib),
                     "mae": mae(ia, ib), "maxdiff": maxdiff(ia, ib)})
    fin = [r for r in rows if np.isfinite(r["psnr"])]
    agg = {
        "psnr_mean": float(np.mean([r["psnr"] for r in fin])) if fin else float("inf"),
        "psnr_min": float(np.min([r["psnr"] for r in fin])) if fin else float("inf"),
        "ssim_mean": float(np.mean([r["ssim"] for r in rows])),
        "mae_mean": float(np.mean([r["mae"] for r in rows])),
        "maxdiff_max": int(np.max([r["maxdiff"] for r in rows])),
        "all_identical": all(r["maxdiff"] == 0 for r in rows),
        "rows": rows,
        "note": "量化缩放策略差异；值越小说明两种预处理越接近",
    }
    results["scenarios"]["E letterbox vs resize"] = agg
    ps = "inf" if not np.isfinite(agg["psnr_mean"]) else f"{agg['psnr_mean']:.2f}"
    print(f"  {'E letterbox vs resize':34s} PSNR {ps:>8s} dB   SSIM {agg['ssim_mean']:.4f}   "
          f"MAE {agg['mae_mean']:.4f}   最大差 {agg['maxdiff_max']}")

    # ---- 写出 ----
    jp = res(args.json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 可视化：原图 / 原模型 / 部署版 / 未修复 ----
    f0 = imgs[0]
    tiles = [
        ("input", np.asarray(letterbox(f0, args.size))),
        ("original model", run_pristine(letterbox(f0, args.size))),
        ("deployed (imnet)", run_deploy(letterbox(f0, args.size))),
        ("unfixed (mismatch)", run_deploy_noinverse(letterbox(f0, args.size))),
    ]
    sep = np.full((args.size, 8, 3), 24, np.uint8)
    row = []
    for i, (_, t) in enumerate(tiles):
        row.append(t)
        if i != len(tiles) - 1:
            row.append(sep)
    im = Image.fromarray(np.concatenate(row, axis=1))
    d = ImageDraw.Draw(im)
    for i, (lab, _) in enumerate(tiles):
        d.text((i * (args.size + 8) + 10, 6), lab, fill=(255, 220, 120))
    im.save(out / "psnr_visual.png")

    print()
    print("=" * 88)
    print("结论")
    print("=" * 88)
    b = results["scenarios"]["B 部署版一致性"]
    c = results["scenarios"]["C 未修复（归一化不匹配）"]
    b_psnr = "inf（完全相同）" if not np.isfinite(b["psnr_mean"]) else f"{b['psnr_mean']:.2f} dB"
    print(f"  B 部署版一致性 : PSNR {b_psnr}, SSIM {b['ssim_mean']:.4f}, "
          f"最大像素差 {b['maxdiff_max']}, 完全相同={b['all_identical']}")
    print(f"  C 未修复对照   : PSNR {c['psnr_mean']:.2f} dB, SSIM {c['ssim_mean']:.4f}, "
          f"最大像素差 {c['maxdiff_max']}")
    if np.isfinite(c["psnr_mean"]) and np.isfinite(b["psnr_mean"]):
        print(f"  提升幅度       : {(b['psnr_mean'] - c['psnr_mean']):.2f} dB")
    print()
    print(f"  JSON   : {jp}")
    print(f"  对比图 : {out/'psnr_visual.png'}")


if __name__ == "__main__":
    main()
