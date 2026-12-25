"""34 方法四（M4）：后处理色彩保真 + 细节档位 —— 三种色彩迁移算法的同场对比。

问题：这个模型的输出有**系统性暖偏**（皮肤偏橙、环境偏黄），而模型里没有任何颜色约束
（见 ALGORITHM_COMPARISON D9）。不改权重时，唯一能救的就是后处理，但"怎么拉"是个算法问题：

  C1 Gray-World 白平衡   逐通道增益 = 原图通道均值 / 输出通道均值（对角线校正，保结构）
  C2 Reinhard(Lab)       把输出 Lab 的均值/方差按 λ 拉向原图（经典色彩迁移，会动明度）
  C3 直方图匹配(Lab)     逐通道把输出的 Lab 直方图映射到原图（最强，但会压平动漫的平涂）
  C4 仅色度校正(Lab a,b)  只把 a/b 的均值(可选方差)拉向原图，**不动明度** —— 专门治"偏色"

配一个细节档位（White-box Cartoonization §4.4 的引导滤波思路）：
  out' = base + α·(out − base),  base = guidedFilter(out)，α>1 提锐、α<1 更平。

评价口径（没有 GT，所以只报"往哪动、动多少"）：
  色调 ΔE(输出, 原照片)  越小越接近真人肤色  ← 主指标
  ΔE(输出, 基线输出)     越大说明风格被改得越多（风格保留度的反向指标）
  饱和度 / 锐度          保证"还是个动漫图"
  后处理耗时             可交付性

产物：outputs/exp_v3/m4_postproc.json + m4_grid.png
用法：python Anime_v3/scripts/34_m4_postproc.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402


# --------------------------------------------------------------------------- #
# 引导滤波（He et al.）+ 细节档位
# --------------------------------------------------------------------------- #
def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 4, eps: float = 1e-2) -> np.ndarray:
    import cv2

    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mg, mp = cv2.boxFilter(g, -1, k), cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(g * p, -1, k) - mg * mp
    var = cv2.boxFilter(g * g, -1, k) - mg * mg
    a = cov / (var + eps)
    b = mp - a * mg
    return cv2.boxFilter(a, -1, k) * g + cv2.boxFilter(b, -1, k)


def detail_level(out: np.ndarray, alpha: float, r: int = 4, eps: float = 1e-2) -> np.ndarray:
    """α>1 提锐、α<1 更平；逐通道做，保持色度不变。"""
    res = np.empty_like(out, dtype=np.float32)
    for c in range(out.shape[2]):
        ch = out[:, :, c].astype(np.float32) / 255.0
        base = guided_filter(ch, ch, r, eps)
        res[:, :, c] = np.clip((base + alpha * (ch - base)) * 255.0, 0, 255)
    return res


# --------------------------------------------------------------------------- #
# 三种色彩迁移
# --------------------------------------------------------------------------- #
def c1_gray_world(out: np.ndarray, photo: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """逐通道增益（对角白平衡）。"""
    mo = out.reshape(-1, 3).mean(0) + 1e-6
    mp = photo.reshape(-1, 3).mean(0) + 1e-6
    gain = 1.0 + lam * (mp / mo - 1.0)
    return np.clip(out.astype(np.float32) * gain.reshape(1, 1, 3), 0, 255)


def c2_reinhard(out: np.ndarray, photo: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """Lab 均值/方差线性迁移（Reinhard 2001）。"""
    lo, lp = rgb2lab(out / 255.0), rgb2lab(photo / 255.0)
    mo, so = lo.reshape(-1, 3).mean(0), lo.reshape(-1, 3).std(0)
    mp, sp = lp.reshape(-1, 3).mean(0), lp.reshape(-1, 3).std(0)
    m = (1 - lam) * mo + lam * mp
    s = (1 - lam) * so + lam * sp
    ln = (lo - mo) / (so + 1e-6) * s + m
    return np.clip(lab2rgb(ln), 0, 1) * 255.0


def c3_hist_match(out: np.ndarray, photo: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Lab 三通道分别做直方图匹配（累积分布映射）。"""
    lo, lp = rgb2lab(out / 255.0), rgb2lab(photo / 255.0)
    res = lo.copy()
    for c in range(3):
        src_v, ref_v = lo[:, :, c].ravel(), np.sort(lp[:, :, c].ravel())
        # 经验 CDF 映射：src 的分位 -> ref 的分位
        order = np.argsort(src_v)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(src_v.size)
        mapped = ref_v[np.clip((ranks / max(src_v.size - 1, 1) * (ref_v.size - 1)).astype(int),
                               0, ref_v.size - 1)]
        res[:, :, c] = (1 - lam) * lo[:, :, c] + lam * mapped.reshape(lo.shape[:2])
    return np.clip(lab2rgb(res), 0, 1) * 255.0


def c4_chroma(out: np.ndarray, photo: np.ndarray, lam: float = 1.0, scale_std: bool = False) -> np.ndarray:
    """只动色度 a/b（均值，可选方差），明度 L 完全保留 —— 专治暖偏。"""
    lo, lp = rgb2lab(out / 255.0), rgb2lab(photo / 255.0)
    ln = lo.copy()
    for c in (1, 2):
        mo, so = lo[:, :, c].mean(), lo[:, :, c].std()
        mp, sp = lp[:, :, c].mean(), lp[:, :, c].std()
        m = (1 - lam) * mo + lam * mp
        s = (1 - lam) * so + lam * sp if scale_std else so
        ln[:, :, c] = (lo[:, :, c] - mo) / (so + 1e-6) * s + m
    return np.clip(lab2rgb(ln), 0, 1) * 255.0


# --------------------------------------------------------------------------- #
def equal_intervention(outs, photos, target_de: float = 5.0) -> dict:
    """等干预量对比：固定"改动量 ΔE(输出,基线)"≈target_de，看谁把色彩拉得更准。

    直接比 λ 没有意义（不同算法的 λ 语义不同），所以对每种算法扫 λ、画出
    (改动量, 色调误差) 曲线，再在目标改动量处线性插值取色调误差 —— 这才是可比口径。
    """
    methods = {
        "C1 Gray-World": lambda o, p, lam: c1_gray_world(o, p, lam),
        "C2 Reinhard": lambda o, p, lam: c2_reinhard(o, p, lam),
        "C3 直方图匹配": lambda o, p, lam: c3_hist_match(o, p, lam),
        "C4 色度均值": lambda o, p, lam: c4_chroma(o, p, lam, False),
        "C4 色度均值+方差": lambda o, p, lam: c4_chroma(o, p, lam, True),
    }
    lams = [round(0.1 * i, 2) for i in range(1, 11)]
    out = {}
    for name, fn in methods.items():
        pts = []
        for lam in lams:
            got = [fn(o, p, lam) for o, p in zip(outs, photos)]
            pts.append((round(float(np.mean([C.delta_e(g, o) for g, o in zip(got, outs)])), 3),
                        round(float(np.mean([C.tone_delta_e(g, p) for g, p in zip(got, photos)])), 3),
                        round(float(np.mean([C.saturation(g) for g in got])), 2),
                        lam))
        pts.sort()
        interp = None
        for a, b in zip(pts, pts[1:]):
            if a[0] <= target_de <= b[0] and b[0] > a[0]:
                w = (target_de - a[0]) / (b[0] - a[0])
                interp = {"lambda": round(a[3] + w * (b[3] - a[3]), 2),
                          "tone_delta_e": round(a[1] + w * (b[1] - a[1]), 2),
                          "saturation": round(a[2] + w * (b[2] - a[2]), 1)}
                break
        out[name] = {"curve": pts, "at_equal_intervention": interp}
    return out


def main() -> None:
    size = 512
    imgs = C.eval_images(6)
    tensors = [C.platform_tensor(im, size) for _, im in imgs]
    photos = [np.asarray(im.resize((size, size), Image.LANCZOS)) for _, im in imgs]

    sess, iname, _ = C.load_session(C.BASELINE)
    outs = [np.clip(sess.run(None, {iname: t})[0][0].transpose(1, 2, 0), 0, 255) for t in tensors]

    variants = [
        ("基线（不处理）", lambda o, p: o),
        ("C1 Gray-World λ=1.0", lambda o, p: c1_gray_world(o, p, 1.0)),
        ("C2 Reinhard λ=0.5", lambda o, p: c2_reinhard(o, p, 0.5)),
        ("C2 Reinhard λ=1.0", lambda o, p: c2_reinhard(o, p, 1.0)),
        ("C3 直方图匹配 λ=0.5", lambda o, p: c3_hist_match(o, p, 0.5)),
        ("C3 直方图匹配 λ=1.0", lambda o, p: c3_hist_match(o, p, 1.0)),
        ("C4 色度均值 λ=1.0", lambda o, p: c4_chroma(o, p, 1.0, False)),
        ("C4 色度均值+方差 λ=1.0", lambda o, p: c4_chroma(o, p, 1.0, True)),
        ("C4 + 细节 α=1.15", lambda o, p: detail_level(c4_chroma(o, p, 1.0, False), 1.15)),
        ("C4 + 细节 α=1.35", lambda o, p: detail_level(c4_chroma(o, p, 1.0, False), 1.35)),
    ]

    rows, last_vis = [], {}
    # 稳健性：CelebA 里有黑白/近黑白照片（对它们"把颜色拉向原图"等于去色，指标会虚高），
    # 因此额外报一个"彩色子集"（原照片饱和度 > 20）的口径。
    sat_photo = [float(C.saturation(p.astype(np.uint8))) for p in photos]
    color_idx = [i for i, s in enumerate(sat_photo) if s > 20.0]
    print(f"原照片饱和度: {[round(s, 1) for s in sat_photo]}  彩色子集索引={color_idx}")

    for tag, fn in variants:
        t0 = time.perf_counter()
        got = [fn(o, p) for o, p in zip(outs, photos)]
        post_ms = (time.perf_counter() - t0) / len(outs) * 1000
        tone = [C.tone_delta_e(g, p) for g, p in zip(got, photos)]          # vs 原照片（越小越好）
        full = [C.delta_e(g, p) for g, p in zip(got, photos)]
        vs_base = [C.delta_e(g, o) for g, o in zip(got, outs)]              # 改动量
        rows.append({
            "variant": tag,
            "tone_delta_e_vs_photo": round(float(np.mean(tone)), 3),
            "tone_delta_e_color_subset": round(float(np.mean([tone[i] for i in color_idx])), 3),
            "delta_e_vs_photo_full": round(float(np.mean(full)), 3),
            "delta_e_vs_baseline": round(float(np.mean(vs_base)), 3),
            "sharpness": round(float(np.mean([C.sharpness(g) for g in got])), 2),
            "saturation": round(float(np.mean([C.saturation(g) for g in got])), 2),
            "edge_corr_vs_photo": round(float(np.mean(
                [C.edge_corr(g.astype(np.uint8), p.astype(np.uint8)) for g, p in zip(got, photos)])), 4),
            "post_ms": round(post_ms, 1),
        })
        last_vis[tag] = got[-1]
        print(f"  {tag:24s} ΔE(photo) {rows[-1]['tone_delta_e_vs_photo']:6.2f} "
              f"[彩色子集 {rows[-1]['tone_delta_e_color_subset']:6.2f}]  "
              f"ΔE(base) {rows[-1]['delta_e_vs_baseline']:6.2f}  "
              f"锐度 {rows[-1]['sharpness']:5.2f}  饱和 {rows[-1]['saturation']:5.1f}  "
              f"{rows[-1]['post_ms']:5.1f} ms")

    # 可视化：最后一张样本
    order = ["基线（不处理）", "C1 Gray-World λ=1.0", "C2 Reinhard λ=1.0",
             "C3 直方图匹配 λ=1.0", "C4 色度均值 λ=1.0", "C4 + 细节 α=1.35"]
    row = [("原照片", photos[-1])] + [(t.replace(" λ", "\nλ").replace(" α", "\nα"), last_vis[t])
                                      for t in order if t in last_vis]
    grid = C.make_grid([("样本 " + imgs[-1][0], row)], C.OUT_DIR / "m4_grid.png", cell=320)
    print(f"wrote {grid}")

    C.write_json(C.OUT_DIR / "m4_postproc.json", {
        "method": "M4 后处理色彩保真 + 引导滤波细节档位",
        "eval_images": [n for n, _ in imgs],
        "photo_baseline": {
            "tone_delta_e": round(float(np.mean(
                [C.tone_delta_e(o, p) for o, p in zip(outs, photos)])), 3),
            "saturation": round(float(np.mean([C.saturation(o) for o in outs])), 2),
            "sharpness": round(float(np.mean([C.sharpness(o) for o in outs])), 2)},
        "rows": rows})

    # ---- 等干预量对比（比"定 λ"更公平）----
    eq = equal_intervention(outs, photos, target_de=5.0)
    eq_color = equal_intervention([outs[i] for i in color_idx], [photos[i] for i in color_idx],
                                  target_de=5.0)
    print("\n等干预量对比（改动量 ΔE(输出,基线) = 5.0 时，谁的色调更接近原照片）：")
    print(f"  {'算法':18s} {'全部 6 张':>22s} {'彩色子集':>22s}")
    table = []
    for k, v in eq.items():
        at = v["at_equal_intervention"]
        atc = eq_color[k]["at_equal_intervention"]
        if at and atc:
            table.append([k, at["lambda"], at["tone_delta_e"], at["saturation"],
                          atc["tone_delta_e"], atc["saturation"]])
            print(f"  {k:18s} 色调ΔE {at['tone_delta_e']:6.2f} 饱和 {at['saturation']:5.1f}"
                  f"      色调ΔE {atc['tone_delta_e']:6.2f} 饱和 {atc['saturation']:5.1f}")
        else:
            table.append([k, "-", "-", "-", "-", "-"])
    C.write_json(C.OUT_DIR / "m4_equal_intervention.json", {
        "target_delta_e_vs_baseline": 5.0,
        "color_subset_index": color_idx, "photo_saturation": [round(s, 2) for s in sat_photo],
        "rows": table, "detail_all": eq, "detail_color_subset": eq_color})
    print(f"wrote {C.OUT_DIR / 'm4_postproc.json'}  {C.OUT_DIR / 'm4_equal_intervention.json'}")


if __name__ == "__main__":
    main()
