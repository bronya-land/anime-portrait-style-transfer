"""13 模型图结构分析：找出参数/算力花在哪、双尾结构是否都在用、哪些部分可以裁剪。

回答三个问题（都是"改模型之前必须知道"的）：
  1. 1.73M 参数分布在哪些层？与论文声称的 1.02M 差在哪？
  2. DTGAN 的"双尾"（support tail / main tail）在导出的 ONNX 里是不是都在参与计算？
  3. 有没有"算了但不影响输出"的冗余分支（可以安全剪掉）？

用法：
    python Anime_v3/scripts/13_graph_analysis.py
    python Anime_v3/scripts/13_graph_analysis.py --model models/AnimeCharacter.onnx --size 512
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent


def shape_of(vi) -> tuple | None:
    if vi.type.HasField("tensor_type"):
        t = vi.type.tensor_type
        if t.HasField("shape"):
            return tuple(
                d.dim_value if d.HasField("dim_value") else d.dim_param
                for d in t.shape.dim
            )
    return None


def numel(shape) -> int:
    n = 1
    for d in shape:
        if not isinstance(d, int) or d <= 0:
            return 0
        n *= d
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "AnimeCharacter.onnx"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    m = onnx.load(args.model)
    g = m.graph

    # ---------- 1. 形状推导（用真实输入形状） ----------
    inp = g.input[0]
    ishape = shape_of(inp)
    fixed = [1, 3, args.size, args.size] if ishape[-1] != 3 else [1, args.size, args.size, 3]
    # AnimeCharacter.onnx 是 NCHW [1,3,H,W]；原始模型是 NHWC
    inp.type.tensor_type.shape.dim[0].dim_value = 1
    if ishape[-1] == 3:                      # NHWC
        inp.type.tensor_type.shape.dim[1].dim_value = args.size
        inp.type.tensor_type.shape.dim[2].dim_value = args.size
    else:                                    # NCHW
        inp.type.tensor_type.shape.dim[2].dim_value = args.size
        inp.type.tensor_type.shape.dim[3].dim_value = args.size

    m2 = onnx.shape_inference.infer_shapes(m)
    shp = {}
    for vi in list(m2.graph.value_info) + list(m2.graph.input) + list(m2.graph.output):
        s = shape_of(vi)
        if s:
            shp[vi.name] = s
    print(f"input  {inp.name} {shp.get(inp.name)}")
    for o in g.output:
        print(f"output {o.name} {shp.get(o.name)}")

    # ---------- 2. 权重统计 ----------
    init_elems = {}
    for i in g.initializer:
        a = numpy_helper.to_array(i)
        init_elems[i.name] = (a.size, a.dtype)
    consumers = defaultdict(list)
    for n in g.node:
        for t in n.input:
            consumers[t].append(n.name)

    total = sum(v[0] for v in init_elems.values())
    print(f"\n[参数] 初始化张量 {len(g.initializer)} 个，元素总数 {total:,}")
    print("[参数] 最大的 12 个张量：")
    for name, (sz, dt) in sorted(init_elems.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"    {name[:56]:58s} {sz:9,}")

    # ---------- 3. 可达性：哪些节点真的影响输出 ----------
    # 反向从 output 回溯
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    live, stack = set(), [o.name for o in g.output]
    while stack:
        t = stack.pop()
        n = producer.get(t)
        if n is None or n.name in live:
            continue
        live.add(n.name)
        stack.extend(n.input)
    dead = [n for n in g.node if n.name not in live]
    print(f"\n[可达性] 节点 {len(g.node)} 个，其中 {len(live)} 个影响输出；"
          f"不影响输出的 {len(dead)} 个")
    if dead:
        for n in dead[:10]:
            print(f"    dead: {n.op_type:12s} {n.name[:60]}")

    # ---------- 4. 双尾结构：找所有 Tanh 与末端结构 ----------
    tails = [n for n in g.node if n.op_type == "Tanh"]
    print(f"\n[双尾] Tanh 节点 {len(tails)} 个：")
    for n in tails:
        used_by = consumers.get(n.output[0], [])
        mark = "  <-- 直连输出" if any(u == "" for u in used_by) or any(
            n.output[0] in (o.name for o in g.output) for _ in [0]) else ""
        print(f"    {n.name[:52]:54s} out={n.output[0][:34]:36s} 下游={used_by[:2]}{mark}")

    # ---------- 5. 算力（MACs）按层类型 + 按名字前缀 ----------
    macs_by_op, macs_by_prefix, params_by_prefix = Counter(), Counter(), Counter()
    node_macs = []
    for n in g.node:
        out_s = shp.get(n.output[0]) if n.output else None
        if not out_s:
            continue
        o_elems = numel(out_s)
        mac = 0
        if n.op_type == "Conv":
            # weight shape: [O, C/g, kH, kW]
            w = next((init_elems[t] for t in n.input[1:2] if t in init_elems), None)
            wshape = next((tuple(d.dims) for t in n.input[1:2]
                           for d in [next((i for i in g.initializer if i.name == t), None)] if d), None)
            if wshape and len(wshape) == 4:
                mac = o_elems * (wshape[1] * wshape[2] * wshape[3])
        elif n.op_type in ("GlobalAveragePool",):
            mac = numel(shp.get(n.input[0], (0,)))
        elif n.op_type in ("Mul", "Add", "Sub", "Div"):
            mac = o_elems
        if mac:
            node_macs.append((n.name, n.op_type, mac))
            macs_by_op[n.op_type] += mac
            prefix = n.name.split("/")[0]
            macs_by_prefix[prefix] += mac

    total_mac = sum(macs_by_op.values())
    print(f"\n[算力] {args.size}x{args.size} 单次前向 ≈ {total_mac/1e9:.2f} GMACs "
          f"({total_mac*2/1e9:.2f} GFLOPs)")
    print("[算力] 按算子：")
    for op, v in macs_by_op.most_common(8):
        print(f"    {op:22s} {v/1e9:7.3f} GMACs  {100*v/total_mac:5.1f}%")
    print("[算力] 最重的 10 个节点：")
    for name, op, mac in sorted(node_macs, key=lambda t: -t[2])[:10]:
        print(f"    {op:8s} {name[:56]:58s} {mac/1e6:8.1f} MMACs")

    # ---------- 6. 权重按节点归属（看尾部/头部） ----------
    print("\n[权重] 按节点（含权重的前 10 个 Conv）：")
    conv_w = []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        tot = sum(init_elems[t][0] for t in n.input if t in init_elems)
        if tot:
            conv_w.append((n.name, tot, tuple(init_elems[t][1].__name__ if hasattr(init_elems[t][1], "__name__") else str(init_elems[t][1]) for t in n.input if t in init_elems)))
    for name, tot, _ in sorted(conv_w, key=lambda t: -t[1])[:10]:
        print(f"    {name[:58]:60s} {tot:8,}")

    if args.json:
        out = {
            "model": str(Path(args.model).name),
            "size": args.size,
            "total_params": total,
            "nodes": len(g.node),
            "live_nodes": len(live),
            "dead_nodes": len(dead),
            "tanh_nodes": [n.name for n in tails],
            "gmacs": round(total_mac / 1e9, 3),
            "macs_by_op": {k: round(v / 1e9, 4) for k, v in macs_by_op.items()},
        }
        p = ROOT / "outputs" / "graph_analysis.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {p}")

    # ---------- 7. 逐层表（CSV，便于贴报告） ----------
    rows = []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        wname = [t for t in n.input[1:] if t in init_elems]
        if not wname:
            continue
        o = shp.get(n.output[0])
        i = shp.get(n.input[0])
        if not o or not i:
            continue
        wsh = next(tuple(d.dims) for d in g.initializer if d.name == wname[0])
        k = wsh[-1]
        rows.append({
            "layer": n.name,
            "in_c": i[1], "in_h": i[2], "in_w": i[3],
            "out_c": o[1], "out_h": o[2], "out_w": o[3],
            "kernel": k,
            "params": int(np.prod(wsh)),
            "macs": numel(o) * wsh[1] * k * k,
        })
    print("\n[逐层] Conv 明细（前 6 行示意，完整见 outputs/layers.csv）：")
    print(f"    {'layer':34s} {'in(C,H,W)':18s} {'out(C,H,W)':18s} {'k':>2s} {'params':>8s} {'MMACs':>8s}")
    for r in rows:
        print(f"    {r['layer'][:34]:34s} {str((r['in_c'],r['in_h'],r['in_w'])):18s} "
              f"{str((r['out_c'],r['out_h'],r['out_w'])):18s} {r['kernel']:2d} {r['params']:8d} "
              f"{r['macs']/1e6:8.1f}")

    base_p = sum(r["params"] for r in rows if r["layer"].startswith("generator/base"))
    main_p = sum(r["params"] for r in rows if r["layer"].startswith("generator/main"))
    base_m = sum(r["macs"] for r in rows if r["layer"].startswith("generator/base"))
    main_m = sum(r["macs"] for r in rows if r["layer"].startswith("generator/main"))
    print(f"\n[分支] base(下采样/特征): params={base_p:,}  MACs={base_m/1e9:.2f}G")
    print(f"[分支] main(上采样/重建): params={main_p:,}  MACs={main_m/1e9:.2f}G")

    csv = ROOT / "outputs" / "layers.csv"
    csv.parent.mkdir(exist_ok=True)
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write("layer,in_c,in_h,in_w,out_c,out_h,out_w,kernel,params,macs\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in
                              ("layer", "in_c", "in_h", "in_w", "out_c", "out_h", "out_w",
                               "kernel", "params", "macs")) + "\n")
    print(f"wrote {csv}  ({len(rows)} conv layers)")


if __name__ == "__main__":
    main()
