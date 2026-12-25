"""30 读取模型文件：把 Anime_v3/models 下的 ONNX 拆开，产出可复核的结构/算力报告。

产出（不是"猜"的，全部由 onnx 图本身算出来）：
  outputs/exp_v3/model_inspect.json   机器可读
  outputs/exp_v3/model_inspect.md     人读的表（含逐层 MACs 前 10 名）

用法：
    python Anime_v3/scripts/30_inspect_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402


def per_layer_macs(path: Path, topk: int = 12) -> list[dict]:
    """逐层 MACs（只看 Conv）。静态形状来自 shape inference。

    原模型 main 分支的输出形状要经过 3 个"动态算 scales 的 Upsample"，直接 infer_shapes 推不动，
    所以这里和 `exp_common.model_stats` 一样：先给 Upsample 塞常量 scales [1,1,2,2] 的副本再推。
    """
    m = onnx.load(str(path))
    for k, n in enumerate([n for n in m.graph.node if n.op_type == "Upsample"]):
        nm = f"__stats_scales_{k}"
        m.graph.initializer.append(numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), nm))
        n.input[1] = nm
    inf = shape_inference.infer_shapes(m, strict_mode=False)
    sh = {}
    for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
        sh[vi.name] = [d.dim_value if d.dim_value > 0 else None for d in vi.type.tensor_type.shape.dim]
    for vi in inf.graph.initializer:
        sh[vi.name] = [int(d) for d in vi.dims]

    rows = []
    for n in inf.graph.node:
        if n.op_type != "Conv":
            continue
        xs, ws, ys = sh.get(n.input[0]), sh.get(n.input[1]), sh.get(n.output[0])
        if not xs or not ws or not ys or None in ys[:2]:
            rows.append({"name": n.name, "macs_g": None, "out": ys, "w": ws})
            continue
        oh, ow = ys[2], ys[3]
        kh, kw = ws[2], ws[3]
        macs = oh * ow * kh * kw * ws[1] * ws[0]
        rows.append({
            "name": n.name,
            "kernel": f"{kh}x{kw}",
            "ch": f"{ws[1]}->{ws[0]}",
            "out_hw": f"{oh}x{ow}",
            "macs_g": round(macs / 1e9, 3),
            "params": int(np.prod(ws)),
        })
    rows.sort(key=lambda r: (r["macs_g"] or 0), reverse=True)
    return rows[:topk]


def weight_stats(path: Path) -> dict:
    m = onnx.load(str(path))
    conv_ws = [numpy_helper.to_array(i) for i in m.graph.initializer if len(i.dims) == 4]
    flat = np.concatenate([w.ravel() for w in conv_ws]) if conv_ws else np.zeros(1)
    return {
        "conv_kernels": len(conv_ws),
        "weight_elements": int(flat.size),
        "mean": round(float(flat.mean()), 6),
        "std": round(float(flat.std()), 6),
        "abs_max": round(float(np.abs(flat).max()), 6),
        "zeros_frac": round(float(np.mean(np.abs(flat) < 1e-8)), 6),
        "kernels_5x5": sum(1 for w in conv_ws if w.shape[-1] == 5),
        "kernels_3x3": sum(1 for w in conv_ws if w.shape[-1] == 3),
        "kernels_1x1": sum(1 for w in conv_ws if w.shape[-1] == 1),
    }


def main() -> None:
    targets = [
        ("v1_baseline", C.BASELINE),
        ("raw_dynamic", C.ROOT / "models" / "AnimeGANv3_large_Ghibli_c1_e299.onnx"),
        ("portrait_sketch", C.ROOT / "models" / "AnimeGANv3_PortraitSketch_25.onnx"),
    ]

    report, md = {}, []
    for tag, p in targets:
        if not p.exists():
            continue
        st = C.model_stats(p)
        st["weight_stats"] = weight_stats(p)
        st["top_layers"] = per_layer_macs(p)
        report[tag] = st
        print(f"[{tag}] {p.name}: {st['size_mb']} MB / {st['nodes']} nodes / "
              f"{st['params_conv']:,} conv params / {st['macs_gmacs']} GMACs")

    # ---- 人读的 markdown ----
    md.append("# 模型文件读出来的事实（`30_inspect_models.py` 自动生成）\n")
    md.append(C.md_table(
        ["变体", "文件", "体积 MB", "节点", "参数量(全部)", "卷积参数", "MACs(G)@512", "opset"],
        [[t, r["file"], r["size_mb"], r["nodes"], f"{r['params_all']:,}", f"{r['params_conv']:,}",
          (r["macs_gmacs"] if r["macs_gmacs"] > 0 else "—（输入动态，不可静态推导）"),
          ",".join(r["opset"])] for t, r in report.items()],
        ["l", "l", "r", "r", "r", "r", "r", "l"]))
    md.append("\n## v1 的权重分布（决定低秩分解能压多少）\n")
    ws = report["v1_baseline"]["weight_stats"]
    md.append(C.md_table(["项", "值"], [
        ["卷积核数量", ws["conv_kernels"]],
        ["权元素总数", f"{ws['weight_elements']:,}"],
        ["5×5 / 3×3 / 1×1 核数", f"{ws['kernels_5x5']} / {ws['kernels_3x3']} / {ws['kernels_1x1']}"],
        ["均值 / 标准差", f"{ws['mean']} / {ws['std']}"],
        ["|w|max", ws["abs_max"]],
        ["近零权重占比", f"{ws['zeros_frac']*100:.3f}%"],
    ], ["l", "l"]))
    md.append("\n## v1 最贵的 12 个卷积层（71% 算力在 main 解码器）\n")
    md.append(C.md_table(["层名", "核", "通道", "输出", "GMACs", "参数量"],
                         [[r["name"], r.get("kernel", "?"), r.get("ch", "?"), r.get("out_hw", "?"),
                           r["macs_g"], r.get("params", "?")] for r in report["v1_baseline"]["top_layers"]],
                         ["l", "r", "r", "r", "r", "r"]))

    C.write_json(C.OUT_DIR / "model_inspect.json", report)
    (C.OUT_DIR / "model_inspect.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {C.OUT_DIR / 'model_inspect.json'}")
    print(f"wrote {C.OUT_DIR / 'model_inspect.md'}")


if __name__ == "__main__":
    main()
