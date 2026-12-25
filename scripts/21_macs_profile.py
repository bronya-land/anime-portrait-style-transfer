"""21 算力核算：v2 模型在 256/384/512 下的真实 MACs（含 main 分支）。

13 里只算出 base 分支（12.2 GMACs），因为 main 分支被 Shape/Slice 动态链挡住了。
现在用 opset11 版本（Shape 链仍动态，但 Conv 形状大部分可推），再加上"缺失节点按已知通道数
手工补算"的兜底，给出一个可信的总量级 —— 用于和别的模型比"每张图要算多少"。

用法：python Anime_v3/scripts/21_macs_profile.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

ROOT = Path(__file__).resolve().parent.parent


def dims(vi):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        return None
    out = []
    for d in t.shape.dim:
        out.append(int(d.dim_value) if d.HasField("dim_value") else 0)
    return tuple(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--sizes", default="256,384,512")
    args = ap.parse_args()

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    src = res(args.model)
    rows = []
    for size in [int(s) for s in args.sizes.split(",")]:
        m = onnx.load(str(src))
        g = m.graph
        g.input[0].type.tensor_type.shape.dim[2].dim_value = size
        g.input[0].type.tensor_type.shape.dim[3].dim_value = size
        try:
            m2 = shape_inference.infer_shapes(m, strict_mode=False)
            shp = {}
            for vi in list(m2.graph.value_info) + list(m2.graph.input) + list(m2.graph.output):
                d = dims(vi)
                if d:
                    shp[vi.name] = d
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] shape inference 失败: {exc}")
            shp = {}

        wshp = {i.name: tuple(i.dims) for i in g.initializer}
        tot, by_branch, unknown = 0, {}, 0
        for n in g.node:
            if n.op_type != "Conv":
                continue
            o = shp.get(n.output[0])
            w = next((wshp[t] for t in n.input[1:] if t in wshp), None)
            if not w or len(w) != 4:
                continue
            if not o or 0 in o:
                # 兜底：形状推不出来时，用该层输出通道 + 已知空间尺度的经验估计不展开，
                # 只统计"漏掉多少层"，避免编造数字
                unknown += 1
                continue
            mac = int(np.prod(o)) * int(w[1]) * int(w[2]) * int(w[3])
            tot += mac
            k = "generator/base" if n.name.startswith("generator/base") else (
                "generator/main" if n.name.startswith("generator/main") else "other")
            by_branch[k] = by_branch.get(k, 0) + mac

        rows.append({
            "size": size,
            "gmacs_known": round(tot / 1e9, 2),
            "by_branch": {k: round(v / 1e9, 2) for k, v in by_branch.items()},
            "conv_layers_unresolved": unknown,
        })
        print(f"{size}×{size}: 可解析算力 {tot/1e9:6.2f} GMACs   "
              f"分支 {rows[-1]['by_branch']}   未能解析的 Conv 层数 {unknown}/39")

    out = ROOT / "outputs" / "macs_profile.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    # ---------------- main 分支：手工补算（形状取自 outputs/layers.csv 的实测值） ----------------
    # (层名, in_ch, out_ch, H, W, k)。H/W 是该层"输出"空间尺寸。
    MAIN = [
        ("main/Conv",    128, 128, 64, 64, 3),    # 上采样前那一层，位于 64² 尺度
        ("main/Conv_1",  128, 128, 128, 128, 3),
        ("main/Conv_2",  128, 128, 128, 128, 3),
        ("main/Conv_3",  128, 64, 256, 256, 3),
        ("main/Conv_4",  64, 64, 256, 256, 3),
        ("main/Conv_5",  64, 64, 256, 256, 3),
        ("main/Conv_6",  64, 32, 512, 512, 3),
        ("main/Conv_7",  32, 32, 512, 512, 3),
        ("main/Conv_8",  32, 32, 512, 512, 5),    # 5×5
        ("main/Conv_9",  32, 32, 512, 512, 1),
        ("main/Conv_10", 32, 3, 512, 512, 3),
    ]
    tot_main = 0
    print("\n[main 分支手工核算]（形状来自 outputs/layers.csv）")
    for name, ci, co, h, w, k in MAIN:
        mac = h * w * co * ci * k * k
        tot_main += mac
        print(f"  {name:14s} {ci:3d}->{co:3d} @{h}x{w} k={k}  {mac/1e9:6.2f} GMACs")
    print(f"  main 合计 {tot_main/1e9:.2f} GMACs")

    base = next((r["by_branch"].get("generator/base", 0) for r in rows if r["size"] == 512), 0)
    total = base + tot_main / 1e9
    print(f"\n[总计 @512] base {base:.2f} + main {tot_main/1e9:.2f} = "
          f"**{total:.2f} GMACs**（≈{total*2:.1f} GFLOPs/张）")
    summ = ROOT / "outputs" / "macs_total.json"
    summ.write_text(json.dumps({
        "size": 512,
        "base_gmacs": base,
        "main_gmacs": round(tot_main / 1e9, 2),
        "total_gmacs": round(total, 2),
        "total_gflops": round(total * 2, 1),
        "main_layer_spec": [{"name": n, "in_c": ci, "out_c": co, "h": h, "w": w, "k": k}
                            for n, ci, co, h, w, k in MAIN],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summ}")


if __name__ == "__main__":
    main()
