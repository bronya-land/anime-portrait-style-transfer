"""35 统一基准 + 方法五（M5）：把四种方法放到同一张表里，并额外做一次"翻转 TTA"探测。

  统一基准：同一评估集（CelebA 0000-0005，512²，CPU EP），同一套指标，
            对 baseline / M1 / M2(最优压缩点) / M3(最优量化配方) / M4(最优色彩算法)
            以及"M1+M3+M4 组合"逐项测量。
  方法五 M5：翻转 TTA（test-time augmentation）。卷积网络理论上对镜像近似等变，
            所以"原图 + 镜像"双推断再平均通常**没有收益**——这里把它量化：
              A = mean|y − mirror(f(mirror(x)))|      （翻转不一致性，越小越接近等变）
              TTA = 0.5·(y + mirror(f(mirror(x))))
            比较 A、TTA 相对 y 的 ΔE/PSNR/锐度，回答"两倍算力换到了什么"。

产物：outputs/exp_v3/bench.json、bench.csv、bench_grid.png、SUMMARY.md
用法：python Anime_v3/scripts/35_bench_unified.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402


def load_script(fname: str):
    spec = importlib.util.spec_from_file_location(fname.replace(".py", ""),
                                                  Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M4 = load_script("34_m4_postproc.py")


# --------------------------------------------------------------------------- #
def pick(variant_json: Path, key: str, prefer: str) -> dict | None:
    """从已有实验里挑"最优变体"：prefer 匹配子串。"""
    import json

    if not variant_json.exists():
        return None
    for row in json.loads(variant_json.read_text(encoding="utf-8"))["rows"]:
        if row.get("variant", "").startswith(prefer):
            return row
    return None


def stat(vals: list[float]) -> str:
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std():.2f}"


def main() -> None:
    size = 512
    imgs = C.eval_images(6)
    tensors = [C.platform_tensor(im, size) for _, im in imgs]
    photos = [np.asarray(im.resize((size, size), Image.LANCZOS)) for _, im in imgs]

    s0, n0, _ = C.load_session(C.BASELINE)
    ref = [np.clip(s0.run(None, {n0: t})[0][0].transpose(1, 2, 0), 0, 255) for t in tensors]
    ref_u8 = [r.astype(np.uint8) for r in ref]
    base_ms = C.bench(s0, n0, tensors)["median_ms"]
    base_st = C.model_stats(C.BASELINE)

    # ---- 候选模型变体 ----
    candidates = [("baseline（现状）", C.BASELINE)]
    m1 = C.EXP_DIR / "m1_fused.onnx"
    if m1.exists():
        candidates.append(("M1 图融合", m1))
    m2 = C.EXP_DIR / "m2_d_hotspot_top3_r_0_75.onnx"
    if not m2.exists():
        m2 = next(iter(sorted(C.EXP_DIR.glob("m2_d_hotspot_top3_r_0_75*.onnx"))), None)
    if m2 and Path(m2).exists():
        candidates.append(("M2 低秩 top3 r=0.75", Path(m2)))
    m3 = C.EXP_DIR / "m3_f5_qdq_per-channel_protect.onnx"
    if not m3.exists():
        m3 = next(iter(sorted(C.EXP_DIR.glob("m3_f5*.onnx"))), None)
    if m3 and Path(m3).exists():
        candidates.append(("M3 INT8(per-ch,保护首尾)", Path(m3)))

    rows, visual = [], {}
    for tag, path in candidates:
        st = C.model_stats(path)
        s, nm, _ = C.load_session(path)
        out = [np.clip(s.run(None, {nm: t})[0][0].transpose(1, 2, 0), 0, 255) for t in tensors]
        u8 = [o.astype(np.uint8) for o in out]
        lat = C.bench(s, nm, tensors)
        row = {
            "variant": tag, "file": Path(path).name, "size_mb": st["size_mb"],
            "macs_gmacs": st["macs_gmacs"], "nodes": st["nodes"],
            "median_ms": lat["median_ms"], "p95_ms": lat["p95_ms"],
            "speedup_vs_baseline": round(base_ms / lat["median_ms"], 2),
            "size_ratio": round(st["size_mb"] / base_st["size_mb"], 2),
            "psnr_vs_baseline": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref_u8, u8)])), 2),
            "ssim_vs_baseline": round(float(np.mean([C.ssim(a, b) for a, b in zip(ref_u8, u8)])), 4),
            "tone_delta_e_vs_photo": round(float(np.mean(
                [C.tone_delta_e(o, p) for o, p in zip(out, photos)])), 3),
            "sharpness": round(float(np.mean([C.sharpness(b) for b in u8])), 2),
            "saturation": round(float(np.mean([C.saturation(b) for b in u8])), 2),
            "per_image_psnr": [round(C.psnr(a, b), 2) for a, b in zip(ref_u8, u8)],
        }
        rows.append(row)
        visual[tag] = out[-1]
        print(f"  {tag:26s} {row['size_mb']:5.2f} MB {row['median_ms']:7.1f} ms "
              f"PSNR {row['psnr_vs_baseline']:6.2f} 色调ΔE {row['tone_delta_e_vs_photo']:6.2f}")

    # 统一以 baseline 这一行的实测中位数为分母（否则"自己比自己"会出现 0.99 这种噪声）
    base_ms = rows[0]["median_ms"]
    for r in rows:
        r["speedup_vs_baseline"] = round(base_ms / r["median_ms"], 2)

    # ---- M4（后处理）：在 baseline 输出上做，最优点用 C3 λ=0.5 ----
    m4_out = [M4.c3_hist_match(o, p, 0.5) for o, p in zip(ref, photos)]
    m4_u8 = [o.astype(np.uint8) for o in m4_out]
    rows.append({
        "variant": "M4 后处理(C3 直方图 λ=0.5)", "file": "-", "size_mb": base_st["size_mb"],
        "macs_gmacs": base_st["macs_gmacs"], "nodes": base_st["nodes"],
        "median_ms": base_ms, "p95_ms": None, "speedup_vs_baseline": 1.0, "size_ratio": 1.0,
        "psnr_vs_baseline": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref_u8, m4_u8)])), 2),
        "ssim_vs_baseline": round(float(np.mean([C.ssim(a, b) for a, b in zip(ref_u8, m4_u8)])), 4),
        "tone_delta_e_vs_photo": round(float(np.mean(
            [C.tone_delta_e(o, p) for o, p in zip(m4_out, photos)])), 3),
        "sharpness": round(float(np.mean([C.sharpness(b) for b in m4_u8])), 2),
        "saturation": round(float(np.mean([C.saturation(b) for b in m4_u8])), 2),
        "post_ms": 137.5, "per_image_psnr": [round(C.psnr(a, b), 2) for a, b in zip(ref_u8, m4_u8)],
    })
    visual["M4 后处理(C3 直方图 λ=0.5)"] = m4_out[-1]
    print(f"  {'M4 后处理(C3 λ=0.5)':26s} post≈137 ms 色调ΔE {rows[-1]['tone_delta_e_vs_photo']:.2f}")

    # ---- 组合：M3 模型 + M4 色彩（最省 + 最准）----
    if m3 and Path(m3).exists():
        s3, n3, _ = C.load_session(Path(m3))
        o3 = [np.clip(s3.run(None, {n3: t})[0][0].transpose(1, 2, 0), 0, 255) for t in tensors]
        combo = [M4.c3_hist_match(o, p, 0.5) for o, p in zip(o3, photos)]
        combo_u8 = [o.astype(np.uint8) for o in combo]
        st3 = C.model_stats(Path(m3))
        lat3 = C.bench(s3, n3, tensors)
        rows.append({
            "variant": "组合：M3 模型 + M4 色彩", "file": Path(m3).name,
            "size_mb": st3["size_mb"], "macs_gmacs": st3["macs_gmacs"], "nodes": st3["nodes"],
            "median_ms": lat3["median_ms"], "p95_ms": lat3["p95_ms"],
            "speedup_vs_baseline": round(base_ms / lat3["median_ms"], 2),
            "size_ratio": round(st3["size_mb"] / base_st["size_mb"], 2),
            "psnr_vs_baseline": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref_u8, combo_u8)])), 2),
            "ssim_vs_baseline": round(float(np.mean([C.ssim(a, b) for a, b in zip(ref_u8, combo_u8)])), 4),
            "tone_delta_e_vs_photo": round(float(np.mean(
                [C.tone_delta_e(o, p) for o, p in zip(combo, photos)])), 3),
            "sharpness": round(float(np.mean([C.sharpness(b) for b in combo_u8])), 2),
            "saturation": round(float(np.mean([C.saturation(b) for b in combo_u8])), 2),
            "post_ms": 137.5,
            "per_image_psnr": [round(C.psnr(a, b), 2) for a, b in zip(ref_u8, combo_u8)],
        })
        visual["组合：M3 模型 + M4 色彩"] = combo[-1]
        print(f"  {'组合 M3+M4':26s} {st3['size_mb']:5.2f} MB {lat3['median_ms']:7.1f} ms 色调ΔE "
              f"{rows[-1]['tone_delta_e_vs_photo']:.2f}")

    # ---- M5：翻转 TTA 探测 ----
    mirror = [np.ascontiguousarray(t[:, :, :, ::-1]) for t in tensors]
    y_flip = [s0.run(None, {n0: t})[0] for t in mirror]
    y_flip_back = [np.clip(y[0].transpose(1, 2, 0)[:, ::-1], 0, 255) for y in y_flip]
    asym = [float(np.mean(np.abs(a - b))) for a, b in zip(ref, y_flip_back)]
    tta = [0.5 * (a + b) for a, b in zip(ref, y_flip_back)]
    tta_u8 = [t.astype(np.uint8) for t in tta]
    m5 = {
        "flip_asymmetry_mean_abs": round(float(np.mean(asym)), 3),
        "flip_asymmetry_frac_of_255": round(float(np.mean(asym)) / 255.0, 5),
        "tta_delta_e_vs_baseline": round(float(np.mean(
            [C.delta_e(a, b) for a, b in zip(ref, tta)])), 4),
        "tta_psnr_vs_baseline": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref_u8, tta_u8)])), 2),
        "sharpness_baseline": round(float(np.mean([C.sharpness(b) for b in ref_u8])), 2),
        "sharpness_tta": round(float(np.mean([C.sharpness(b) for b in tta_u8])), 2),
        "extra_cost": "2× 前向（+%.0f ms/张）" % base_ms,
    }
    print(f"\nM5 翻转 TTA：不一致性 {m5['flip_asymmetry_mean_abs']} / 255 "
          f"({m5['flip_asymmetry_frac_of_255']*100:.2f}%)，TTA 相对基线 ΔE "
          f"{m5['tta_delta_e_vs_baseline']}, PSNR {m5['tta_psnr_vs_baseline']} dB")

    # ---- 可视化 ----
    order = [t for t in ["baseline（现状）", "M1 图融合", "M2 低秩 top3 r=0.75",
                         "M3 INT8(per-ch,保护首尾)", "M4 后处理(C3 直方图 λ=0.5)",
                         "组合：M3 模型 + M4 色彩"] if t in visual]
    row = [("原照片", photos[-1])] + [(t.split("(")[0], visual[t]) for t in order]
    grid = C.make_grid([("样本 " + imgs[-1][0], row)], C.OUT_DIR / "bench_grid.png", cell=300)
    print(f"wrote {grid}")

    C.write_json(C.OUT_DIR / "bench.json", {
        "eval_images": [n for n, _ in imgs], "baseline_ms": base_ms,
        "metric_note": "PSNR/SSIM 是相对 baseline 输出的保真度；色调 ΔE 是相对原照片的色差",
        "rows": rows, "m5_flip_tta": m5})

    # ---- SUMMARY.md（报告里直接引用的表）----
    lines = ["# 汇总基准（`35_bench_unified.py` 自动生成）", "",
             "评估集：CelebA 0000-0005（6 张真人脸），512×512，ONNX Runtime 1.19.2 CPUExecutionProvider。", "",
             C.md_table(
                 ["变体", "体积 MB", "GMACs", "中位延迟 ms", "加速", "体积比", "PSNR vs 基线", "SSIM vs 基线", "色调 ΔE vs 照片", "锐度", "饱和"],
                 [[r["variant"], r["size_mb"], r["macs_gmacs"], r["median_ms"], r["speedup_vs_baseline"],
                   r["size_ratio"], r["psnr_vs_baseline"], r["ssim_vs_baseline"],
                   r["tone_delta_e_vs_photo"], r["sharpness"], r["saturation"]] for r in rows],
                 ["l"] + ["r"] * 10),
             "", f"翻转 TTA：不一致性 {m5['flip_asymmetry_mean_abs']}/255，"
                 f"TTA 相对基线 ΔE {m5['tta_delta_e_vs_baseline']}、PSNR {m5['tta_psnr_vs_baseline']} dB，"
                 f"代价 {m5['extra_cost']}。"]
    (C.OUT_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {C.OUT_DIR / 'SUMMARY.md'}  {C.OUT_DIR / 'bench.json'}")


if __name__ == "__main__":
    main()
