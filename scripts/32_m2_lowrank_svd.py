"""32 方法二（M2）：低秩（SVD）卷积分解 —— "把算力花在哪一层"的四种分配策略对比。

原理（Denton 2014 / Jaderberg 2014 的 low-rank conv approximation）：
  任意 Conv 的权重 W ∈ R^{Cout×Cin×kh×kw} 摊平成 M ∈ R^{Cout×(Cin·kh·kw)}，SVD: M = U S Vᵀ。取前 r 个奇异值：
      第一层：Vᵀ[:r] 重排成 r×Cin×kh×kw 的卷积（同 pads/strides）
      第二层：U[:,:r]·S[:r] 当成 1×1 卷积（带上原 bias）
  算力 kh·kw·Cin·Cout → kh·kw·Cin·r + r·Cout（每像素）。
  两层都是线性的、中间没有激活，所以叠起来就是"近似原来那一层"，**不需要重训**。

本实验要回答的不是"能不能压"，而是"**同样的算力预算，秩该分给谁**"：
  A uniform  每层统一 r = ratio·min(Cout, Cin·kh·kw)，扫 0.9→0.5 画质量-算力曲线
  B energy   每层按"保留 99.5% 谱能量"取最小 r（权重自己的谱说了算）
  C budget   在 A 的算力预算下，贪心把秩加给"Δ误差/Δ算力"最大的层
  D hotspot  只动算力最大的 3 层（main/Conv_8 的 5×5 与两个 512² 大核），各取 0.75 秩
  另加：rmax<8 的层（例如 3 通道的最后一层）一律不分解 —— 压它等于把输出限制在低维子空间。

产物：models/exp/m2_*.onnx + outputs/exp_v3/m2_lowrank.json

用法：python Anime_v3/scripts/32_m2_lowrank_svd.py
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

BASE = C.EXP_DIR / "m1_fused.onnx"      # 建在 M1 的规范化图上；接口与 baseline 完全一致
MIN_RMAX = 8                            # 可分解的最小秩上限（小于它的层不压）


# --------------------------------------------------------------------------- #
# 1. 读卷积 / SVD / 算力
# --------------------------------------------------------------------------- #
def conv_layers(g) -> list[dict]:
    inits = {i.name: i for i in g.initializer}
    arr = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    out = []
    for n in g.node:
        if n.op_type != "Conv" or len(n.input) < 2:
            continue
        w = arr.get(n.input[1])
        if w is None or w.ndim != 4:
            continue
        attr = {a.name: a for a in n.attribute}
        if attr.get("group") is not None and attr["group"].i != 1:
            continue
        cout, cin, kh, kw = w.shape
        out.append({
            "node": n, "w": w, "bias": n.input[2] if len(n.input) > 2 else None,
            "cout": cout, "cin": cin, "kh": kh, "kw": kw, "attr": attr, "arr": arr,
            "rmax": int(min(cout, cin * kh * kw)),
            "svd": np.linalg.svd(w.reshape(cout, -1), full_matrices=False),
        })
    return out


def err_at(s: np.ndarray, r: int) -> float:
    return float(np.sum(s[r:] ** 2) / (np.sum(s ** 2) + 1e-12))


def macs_of(c: dict, r: int, hw: int) -> float:
    """分解成两层后的算力。"""
    return hw * (c["kh"] * c["kw"] * c["cin"] * r + r * c["cout"])


def macs_full(c: dict, hw: int) -> float:
    """原来那一层的算力（比较基准）。"""
    return hw * c["kh"] * c["kw"] * c["cin"] * c["cout"]


def out_hw_map(path: Path) -> dict[str, int]:
    from onnx import shape_inference

    inf = shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=False)
    sh = {}
    for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
        sh[vi.name] = [d.dim_value if d.dim_value > 0 else None for d in vi.type.tensor_type.shape.dim]
    return {n.name: sh[n.output[0]][2] * sh[n.output[0]][3]
            for n in inf.graph.node
            if n.op_type == "Conv" and n.output[0] in sh and None not in sh[n.output[0]][2:4]}


# --------------------------------------------------------------------------- #
# 2. 四种秩分配策略
# --------------------------------------------------------------------------- #
def ranks_uniform(layers, ratio: float) -> dict[str, int]:
    out = {}
    for c in layers:
        if c["rmax"] < MIN_RMAX:
            continue
        r = max(1, int(math.ceil(ratio * c["rmax"])))
        if r < c["rmax"]:
            out[c["node"].name] = r
    return out


def ranks_energy(layers, target: float = 0.995) -> dict[str, int]:
    out = {}
    for c in layers:
        if c["rmax"] < MIN_RMAX:
            continue
        s = c["svd"][1]
        e = np.cumsum(s ** 2) / np.sum(s ** 2)
        r = int(np.searchsorted(e, target)) + 1
        if r < c["rmax"]:
            out[c["node"].name] = r
    return out


def ranks_budget(layers, budget_macs: float, hw: dict[str, int]) -> dict[str, int]:
    """贪心：从 r=4 起步，每步给 Δ误差/Δ算力 最大的层 +1 秩，直到预算用尽。"""
    cand = []
    for c in layers:
        if c["rmax"] < MIN_RMAX:
            continue
        cand.append({"c": c, "r": min(4, c["rmax"] - 1),
                     "s": c["svd"][1], "hw": hw.get(c["node"].name, 0)})
    total = sum(macs_of(it["c"], it["r"], it["hw"]) for it in cand)
    while True:
        best, best_score, best_mac = None, 0.0, 0.0
        for it in cand:
            if it["r"] >= it["c"]["rmax"] - 1:
                continue
            d_mac = macs_of(it["c"], it["r"] + 1, it["hw"]) - macs_of(it["c"], it["r"], it["hw"])
            if total + d_mac > budget_macs:
                continue
            d_err = err_at(it["s"], it["r"]) - err_at(it["s"], it["r"] + 1)
            score = d_err / max(d_mac, 1.0)
            if score > best_score:
                best, best_score, best_mac = it, score, d_mac
        if best is None:
            break
        best["r"] += 1
        total += best_mac
    return {it["c"]["node"].name: it["r"] for it in cand}


def ranks_hotspot(layers, hw: dict[str, int], topk: int = 3, ratio: float = 0.75) -> dict[str, int]:
    ranked = sorted(layers, key=lambda c: -macs_full(c, hw.get(c["node"].name, 0)))
    out = {}
    for c in ranked[:topk]:
        r = max(1, int(math.ceil(ratio * c["rmax"])))
        if r < c["rmax"] and c["rmax"] >= MIN_RMAX:
            out[c["node"].name] = r
    return out


# --------------------------------------------------------------------------- #
# 3. 生成变体
# --------------------------------------------------------------------------- #
def build(src: Path, dst: Path, ranks: dict[str, int], hw: dict[str, int] | None = None) -> dict:
    m = onnx.load(str(src))
    g = m.graph
    layers = {c["node"].name: c for c in conv_layers(g)}
    hw = hw or out_hw_map(src)
    new_nodes, k, skipped = [], 0, 0
    for n in g.node:
        c = layers.get(n.name)
        if c is None or n.name not in ranks:
            new_nodes.append(n)
            continue
        r = int(min(ranks[n.name], c["rmax"]))
        # 关键护栏：1×1 卷积拆成两层，在 r 接近通道数时反而更贵（2r·C > C_in·C_out），
        # 只有"真的省算力"才拆。
        if macs_of(c, r, hw.get(n.name, 0)) >= macs_full(c, hw.get(n.name, 0)):
            skipped += 1
            new_nodes.append(n)
            continue
        u, s, vt = c["svd"]
        w1 = vt[:r].reshape(r, c["cin"], c["kh"], c["kw"]).astype(np.float32)
        w2 = (u[:, :r] * s[:r]).reshape(c["cout"], r, 1, 1).astype(np.float32)
        k += 1
        g.initializer.append(numpy_helper.from_array(w1, f"m2/{k}_a_w"))
        g.initializer.append(numpy_helper.from_array(w2, f"m2/{k}_b_w"))
        keep = {a.name: helper.get_attribute_value(a) for a in n.attribute
                if a.name in ("pads", "strides", "dilations", "auto_pad")}
        n1 = helper.make_node("Conv", [n.input[0], f"m2/{k}_a_w"], [f"m2/{k}_mid"],
                              name=f"m2/{k}_a", **keep)
        ins2 = [f"m2/{k}_mid", f"m2/{k}_b_w"]
        if c["bias"] is not None:
            g.initializer.append(numpy_helper.from_array(c["arr"][c["bias"]].astype(np.float32),
                                                         f"m2/{k}_b_b"))
            ins2.append(f"m2/{k}_b_b")
        n2 = helper.make_node("Conv", ins2, list(n.output), name=f"m2/{k}_b")
        new_nodes.extend([n1, n2])
    del g.node[:]
    g.node.extend(new_nodes)
    C.toposort(g)
    # 把被替换下来的原始权重删干净，否则体积/参数量会把"旧权重 + 新两层"重复计数
    used = {i for n in g.node for i in n.input}
    keep_init = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep_init)
    onnx.checker.check_model(m)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    return {"dst": dst.name, "decomposed": k, "skipped_unprofitable": skipped, "ranks": ranks}


# --------------------------------------------------------------------------- #
def evaluate(dst: Path, ref: list[np.ndarray], tensors, srcs) -> dict:
    st = C.model_stats(dst)
    s, nm, _ = C.load_session(dst)
    got = [C.to_uint8(s.run(None, {nm: t})[0]) for t in tensors]
    lat = C.bench(s, nm, tensors)
    return {
        "size_mb": st["size_mb"], "params_conv": st["params_conv"], "macs_gmacs": st["macs_gmacs"],
        "median_ms": lat["median_ms"], "p95_ms": lat["p95_ms"],
        "psnr_db": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref, got)])), 2),
        "ssim": round(float(np.mean([C.ssim(a, b) for a, b in zip(ref, got)])), 4),
        "delta_e": round(float(np.mean([C.delta_e(a, b) for a, b in zip(ref, got)])), 3),
        "tone_delta_e": round(float(np.mean([C.tone_delta_e(a, b) for a, b in zip(ref, got)])), 3),
        "sharpness": round(float(np.mean([C.sharpness(b) for b in got])), 2),
        "edge_corr_vs_baseline": round(float(np.mean([C.edge_corr(a, b) for a, b in zip(ref, got)])), 4),
        "maxdiff": int(max(C.maxdiff(a, b) for a, b in zip(ref, got))),
    }


def main() -> None:
    assert BASE.exists(), f"先跑 31_m1_graph_fusion.py 生成 {BASE.name}"
    imgs = C.eval_images(6)
    tensors = [C.platform_tensor(im) for _, im in imgs]
    s0, n0, _ = C.load_session(C.BASELINE)
    ref = [C.to_uint8(s0.run(None, {n0: t})[0]) for t in tensors]
    base_ms = C.bench(s0, n0, tensors)["median_ms"]

    m = onnx.load(str(BASE))
    layers = conv_layers(m.graph)
    hw = out_hw_map(BASE)
    print(f"基数图 {BASE.name}: {len(layers)} 个可分解卷积")

    spectrum = [{"layer": c["node"].name, "shape": list(map(int, c["w"].shape)), "rmax": c["rmax"],
                 "r99": int(np.searchsorted(np.cumsum(c["svd"][1] ** 2) / np.sum(c["svd"][1] ** 2), 0.99)) + 1,
                 "energy_at_half": round(float(np.cumsum(c["svd"][1] ** 2)[c["rmax"] // 2 - 1]
                                               / np.sum(c["svd"][1] ** 2)), 4),
                 "macs_g": round(macs_full(c, hw.get(c["node"].name, 0)) / 1e9, 3)}
                for c in layers]

    strategies: list[tuple[str, dict[str, int]]] = []
    for ratio in (0.9, 0.8, 0.7, 0.6, 0.5):
        strategies.append((f"A uniform r={ratio:.2f}", ranks_uniform(layers, ratio)))
    strategies.append(("B energy 99.5%", ranks_energy(layers, 0.995)))
    # C 的预算 = A 在 r=0.7 时的算力
    ranks70 = ranks_uniform(layers, 0.7)
    tmp = C.EXP_DIR / "_m2_calib_r070.onnx"
    build(BASE, tmp, ranks70, hw)
    budget = C.model_stats(tmp)["macs_gmacs"] * 1e9
    strategies.append(("C budget @r0.70 算力", ranks_budget(layers, budget, hw)))
    for ratio in (0.75, 0.55, 0.40):
        strategies.append((f"D hotspot top3 r={ratio:.2f}", ranks_hotspot(layers, hw, 3, ratio)))
    strategies.append(("D hotspot top6 r=0.55", ranks_hotspot(layers, hw, 6, 0.55)))

    rows = []
    ref_stats = C.model_stats(BASE)
    rows.append({"variant": "M1 基数图（无压缩）", "decomposed": 0, **{
        k: ref_stats[k] for k in ("size_mb", "params_conv", "macs_gmacs")},
        "median_ms": C.bench(*C.load_session(BASE)[:2], tensors)["median_ms"],
        "psnr_db": None, "ssim": 1.0, "delta_e": 0.0, "tone_delta_e": 0.0,
        "sharpness": round(float(np.mean([C.sharpness(b) for b in ref])), 2),
        "edge_corr_vs_baseline": 1.0, "maxdiff": 0})

    for tag, ranks in strategies:
        slug = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")[:30]
        dst = C.EXP_DIR / f"m2_{slug}.onnx"
        info = build(BASE, dst, ranks, hw)
        r = evaluate(dst, ref, tensors, imgs)
        rows.append({"variant": tag, "decomposed": info["decomposed"], "file": dst.name, **r})
        print(f"  {tag:22s} {r['macs_gmacs']:6.2f} GMACs {r['median_ms']:6.1f} ms "
              f"PSNR {r['psnr_db']:6.2f} SSIM {r['ssim']:.4f} ΔE {r['delta_e']:6.2f}")

    for r in rows:
        r["speedup_vs_baseline"] = round(base_ms / r["median_ms"], 2)
        r["macs_ratio_vs_base"] = round(r["macs_gmacs"] / ref_stats["macs_gmacs"], 3)

    C.write_json(C.OUT_DIR / "m2_lowrank.json", {
        "method": "M2 低秩 SVD 卷积分解（4 种秩分配策略）",
        "base_graph": BASE.name, "baseline_ms": base_ms,
        "baseline_stats": C.model_stats(C.BASELINE), "base_graph_stats": ref_stats,
        "spectrum": spectrum, "rows": rows, "images": [n for n, _ in imgs]})
    print(f"\nbaseline {base_ms:.1f} ms | wrote {C.OUT_DIR / 'm2_lowrank.json'}")


if __name__ == "__main__":
    main()
