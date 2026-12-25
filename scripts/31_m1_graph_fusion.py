"""31 方法一（M1）：图级算子重写 —— 把"手工展开的归一化 + 动态上采样 + 空 Pad"换成原生算子。

改的三件事（全部**不改一个权重**，只改计算图）：

  ① 手工展开的 InstanceNorm（每个 14 个算子 + 3 次 [1,512,512,32] 的 Transpose）
     → 原生 InstanceNormalization + 1 次 Mul/Add。导出图里这两处是
        GAP→Sub→Mul→GAP→Add→Sqrt→Reshape→Transpose→Div→Mul→Transpose→Add 的手工版，
        在 512² 上每处要搬 8.4M 个 float（33 MB）来回三趟。
     数学等价性：图里实际算的是 y = (x1−μ1)/σ1 · σ2 + μ2（σ2/μ2 来自下一层 x2），
        所以写成 InstanceNormalization(x1)·σ2 + μ2 —— 逐项对应，不做任何近似。

  ② 3 处动态上采样（Gather/Slice/Cast/Mul/Unsqueeze/Concat/Div 共 12 个算子算出来的 scales）
     → 常量 scales + 原生 Resize（asymmetric 坐标，与 Upsample 的原点对齐语义一致）。
        scales 恒为 [1,1,2,2]，是结构决定的，不是数据决定的。

  ③ 13 个全零 MirrorPad（tf2onnx 从 TF MirrorPad 带过来的空操作）→ 直接短路删除。

  ④ opset 9 → 11（Pad/Slice 的常量搬到输入张量，Upsample→Resize）。
     注意：官方 version_converter 会改坏数值（见 14b 注释），这里手工搬，逐项可查。

产物：models/exp/m1_fused.onnx
       outputs/exp_v3/m1_graph_fusion.json

用法：python Anime_v3/scripts/31_m1_graph_fusion.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

DST = C.EXP_DIR / "m1_fused.onnx"

# 手工归一化区里"必须保留"的节点：x2 = Conv_9(x1) 上算 σ2 / μ2 的那 6 个
KEEP_STATS = {
    "generator/main/moments/mean",
    "generator/main/moments/SquaredDifference",
    "generator/main/moments/SquaredDifference__632",
    "generator/main/moments/variance",
    "generator/main/add_4",
    "generator/main/Sqrt_1",
}


# --------------------------------------------------------------------------- #
def consumers(g) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n in g.node:
        for i in n.input:
            out.setdefault(i, []).append(n.name)
    return out


def prune_dead(g) -> int:
    """从 graph output 反向可达，删掉所有不再被使用的节点（以及孤立 initializer）。"""
    prod = {o: n for n in g.node for o in n.output}
    live, stack = set(), [o.name for o in g.output]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or n.name in live:
            continue
        live.add(n.name)
        stack.extend(n.input)
    dropped = [n for n in g.node if n.name not in live]
    keep = [n for n in g.node if n.name in live]
    del g.node[:]
    g.node.extend(keep)
    used = {i for n in g.node for i in n.input}
    keep_init = [i for i in g.initializer if i.name in used]
    n_init_drop = len(g.initializer) - len(keep_init)
    del g.initializer[:]
    g.initializer.extend(keep_init)
    return len(dropped), n_init_drop


def drop_noop_pads(g) -> int:
    """全零 pads 的 Pad：把消费者的输入直接改接上游张量。"""
    alias: dict[str, str] = {}
    keep = []
    n_drop = 0
    for n in g.node:
        if n.op_type == "Pad":
            pads = next((a for a in n.attribute if a.name == "pads"), None)
            allzero = pads is not None and all(int(x) == 0 for x in pads.ints)
            allzero = allzero or (pads is None and len(n.input) > 1 and _is_zero_tensor(g, n.input[1]))
            if allzero:
                alias[n.output[0]] = _resolve(alias, n.input[0])
                n_drop += 1
                continue
        keep.append(n)

    def _fix(name: str) -> str:
        return _resolve(alias, name)

    for n in keep:
        for k, i in enumerate(n.input):
            n.input[k] = _fix(i)
    for o in g.output:
        o.name = _fix(o.name)
    del g.node[:]
    g.node.extend(keep)
    return n_drop


def _resolve(alias, name):
    while name in alias:
        name = alias[name]
    return name


def _is_zero_tensor(g, name) -> bool:
    for i in g.initializer:
        if i.name == name:
            return bool(np.all(numpy_helper.to_array(i) == 0))
    return False


def _channels_of(g, tensor: str) -> int:
    """x 的通道数：顺着生产者往上找 Conv 的输出通道（= 该层权重 shape[0]）。"""
    prod = {o: n for n in g.node for o in n.output}
    inits = {i.name: i for i in g.initializer}
    seen = set()
    t = tensor
    while t not in seen:
        seen.add(t)
        n = prod.get(t)
        if n is None:
            break
        if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] in inits:
            return int(inits[n.input[1]].dims[0])
        t = n.input[0]
    raise RuntimeError(f"无法推断 {tensor} 的通道数")


def fuse_instancenorm(g) -> dict:
    """把两处手工展开的归一化换成原生 InstanceNormalization + Mul(σ) + Add(μ)。"""
    out_prod = {o: n for n in g.node for o in n.output}
    cons: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    def eat(tensor: str):
        """张量的唯一消费者（多于一个就返回 None，避免误合并）。"""
        cs = cons.get(tensor, [])
        return cs[0] if len(cs) == 1 else None

    # 找两处：GAP(mean) -> Sub -> Mul -> GAP(var) -> Add(eps) -> Sqrt 这条统计链
    gaps = [n for n in g.node if n.op_type == "GlobalAveragePool"]
    chains = []
    for gap in gaps:
        if not gap.name.endswith("/mean"):
            continue
        x1 = gap.input[0]
        # μ2 有两个消费者（Sub 和最后的 Add），所以这里按"算子类型"找，而不是要求唯一消费者
        sub = next((n for n in cons.get(gap.output[0], [])
                    if n.op_type == "Sub" and n.input[:2] == [x1, gap.output[0]]), None)
        if sub is None:
            continue
        sq = eat(sub.output[0]) or next(
            (n for n in cons.get(sub.output[0], []) if n.op_type == "Mul"), None)
        if sq is None or sq.op_type != "Mul":
            continue
        var = eat(sq.output[0])
        if var is None or var.op_type != "GlobalAveragePool":
            continue
        add = eat(var.output[0])
        if add is None or add.op_type != "Add":
            continue
        sq_rt = eat(add.output[0])
        if sq_rt is None or sq_rt.op_type != "Sqrt":
            continue
        chains.append({"mean1": gap, "sub": sub, "sq": sq, "var": var,
                       "add": add, "sqrt": sq_rt, "x1": x1})
    assert len(chains) == 2, f"预期 2 处手工归一化，实际 {len(chains)}"

    # 区分：chain2 的 mean 被"另一处"的 sub 用到（即 μ2 参与 x2 的归一化），
    # chain1 的 mean 只有自己的 sub 用 —— 用节点名里 moments_1 / moments 区分更稳。
    def is_chain2(ch) -> bool:
        return "/moments/" in ch["mean1"].name

    c1 = next(ch for ch in chains if not is_chain2(ch))
    c2 = next(ch for ch in chains if is_chain2(ch))
    assert c2["mean1"].name in KEEP_STATS

    x1 = c1["x1"]                     # 被归一化的张量（Conv_8 输出）
    sigma2 = c2["sqrt"].output[0]     # σ2 (1,C,1,1)
    mu2 = c2["mean1"].output[0]       # μ2 (1,C,1,1)

    # y = z*σ2 + μ2 的那个 Add
    # y = z·σ2 + μ2 的那个 Add：μ2 只有两个消费者 —— Sub（算方差）和它。
    # 注意不能要求 σ2 直接是它的输入：σ2 中间还夹着 Reshape/Transpose（为 NHWC 广播准备的）。
    y_add = next((n for n in cons.get(mu2, []) if n.op_type == "Add" and n.name not in KEEP_STATS), None)
    assert y_add is not None, "没找到 y = z*σ2 + μ2 的 Add 节点"

    # 删掉整条手工归一化链。
    # 注意：chain2 的 μ2/σ2 是新算子要用的，必须保留它的统计链（Sub/Mul/GAP/Add/Sqrt）；
    # 它下游的 Reshape/Transpose 广播准备节点会被 prune_dead 自动清掉。
    dead = set()
    for ch in chains:
        if is_chain2(ch):
            continue
        dead |= {ch[k].name for k in ("sub", "sq", "var", "add", "sqrt", "mean1")}
    # 归一化区的 Transpose / Div / Mul / Reshape / Add(y) 由 prune_dead 统一清掉：
    # 我们先把 y_add 的输出接到新算子上
    nch = _channels_of(g, x1)
    g.initializer.append(numpy_helper.from_array(np.ones((nch,), dtype=np.float32), "m1/in_scale"))
    g.initializer.append(numpy_helper.from_array(np.zeros((nch,), dtype=np.float32), "m1/in_bias"))
    in_node = helper.make_node(
        "InstanceNormalization", [x1, "m1/in_scale", "m1/in_bias"], ["m1/in_norm"],
        name="m1/in_norm", epsilon=1e-5)   # 与图中 const_fold_opt__1036 = 1e-5 一致
    mul = helper.make_node("Mul", ["m1/in_norm", sigma2], ["m1/scaled"], name="m1/scaled")
    add = helper.make_node("Add", ["m1/scaled", mu2], [y_add.output[0]], name="m1/out")
    g.node.extend([in_node, mul, add])

    y_out = y_add.output[0]
    # 让原本从 y_add 读数据的节点改读新 Add 的输出（名字相同，所以不用改）
    # 删掉旧的 y_add 与手工链
    old_names = dead | {y_add.name}
    keep = [n for n in g.node if n.name not in old_names]
    del g.node[:]
    g.node.extend(keep)
    return {"chains": 2, "removed_manual_norm_nodes": len(old_names), "y_tensor": y_out}


def static_upsample_scales(g) -> int:
    """Upsample 的 scales 恒为 [1,1,2,2]（结构决定），换成常量输入，切断 12 节点的动态链。"""
    n_ok = 0
    for n in g.node:
        if n.op_type == "Upsample":
            nm = f"m1/upsample_scales_{n_ok}"
            g.initializer.append(numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), nm))
            n.input[1] = nm
            n_ok += 1
    return n_ok


def opset11(g, model) -> dict:
    """opset 9 → 11：Pad/Slice 常量搬进输入张量，Upsample → Resize(asymmetric)。"""
    cnt = 0

    def const(arr, hint):
        nonlocal cnt
        cnt += 1
        nm = f"m1/opset11_{hint}_{cnt}"
        g.initializer.append(numpy_helper.from_array(np.asarray(arr), nm))
        return nm

    info = {"pad": 0, "slice": 0, "upsample_to_resize": 0}
    out = []
    for n in g.node:
        if n.op_type == "Pad":
            pad = next((a for a in n.attribute if a.name == "pads"), None)
            if pad is not None:
                n.input.append(const(np.asarray(list(pad.ints), dtype=np.int64), "pads"))
                keep = [a for a in n.attribute if a.name != "pads"]
                del n.attribute[:]
                n.attribute.extend(keep)
                info["pad"] += 1
        elif n.op_type == "Slice" and len(n.input) == 1:
            st = next((a for a in n.attribute if a.name == "starts"), None)
            en = next((a for a in n.attribute if a.name == "ends"), None)
            ax = next((a for a in n.attribute if a.name == "axes"), None)
            if st is not None and en is not None:
                n.input.append(const(np.asarray(list(st.ints), dtype=np.int64), "starts"))
                n.input.append(const(np.asarray(list(en.ints), dtype=np.int64), "ends"))
                if ax is not None:
                    n.input.append(const(np.asarray(list(ax.ints), dtype=np.int64), "axes"))
                del n.attribute[:]
                info["slice"] += 1
        elif n.op_type == "Upsample":
            mode = "linear"
            for a in n.attribute:
                if a.name == "mode":
                    mode = a.s.decode() if isinstance(a.s, bytes) else str(a.s)
            roi = const(np.zeros((0,), dtype=np.float32), "roi")
            r = helper.make_node(
                "Resize", [n.input[0], roi, n.input[1]], list(n.output), name=n.name,
                mode=mode, coordinate_transformation_mode="asymmetric")
            info["upsample_to_resize"] += 1
            out.append(r)
            continue
        out.append(n)
    del g.node[:]
    g.node.extend(out)
    for o in model.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 11
    return info


# --------------------------------------------------------------------------- #
def toposort(g) -> None:
    """ONNX 要求节点拓扑有序；新插入的算子要按依赖重新排一遍。"""
    avail = {i.name for i in g.input} | {i.name for i in g.initializer}
    pending = list(g.node)
    ordered = []
    while pending:
        progressed = False
        rest = []
        for n in pending:
            if all(i in avail for i in n.input):
                ordered.append(n)
                avail |= set(n.output)
                progressed = True
            else:
                rest.append(n)
        pending = rest
        if not progressed:
            raise RuntimeError(f"图里有环或缺失输入：{ [n.name for n in pending][:5] }")
    del g.node[:]
    g.node.extend(ordered)


def main() -> None:
    src = C.BASELINE
    m = onnx.load(str(src))
    g = m.graph
    print(f"src: {src.name}  nodes={len(g.node)}")

    info = {}
    info.update(fuse_instancenorm(g))
    info["noop_pads_removed"] = drop_noop_pads(g)
    info["upsample_scales_const"] = static_upsample_scales(g)
    info.update(opset11(g, m))
    dropped, init_dropped = prune_dead(g)
    toposort(g)
    info.update({"dead_nodes_pruned": dropped, "dead_initializers_pruned": init_dropped,
                 "nodes_after": len(g.node)})

    g.name = "AnimeCharacter_m1_fused"
    onnx.checker.check_model(m)
    DST.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(DST))
    print(f"built {DST.name}: nodes={len(g.node)}  {DST.stat().st_size/1e6:.2f} MB")

    # ---- 数值等价性 + 延迟 ----
    imgs = C.eval_images(6)
    tensors = [C.platform_tensor(im) for _, im in imgs]

    s0, n0, _ = C.load_session(src)
    ref = [s0.run(None, {n0: t})[0] for t in tensors]
    s1, n1, _ = C.load_session(DST)
    got = [s1.run(None, {n1: t})[0] for t in tensors]

    ps, md, de = [], [], []
    for a, b in zip(ref, got):
        au, bu = C.to_uint8(a), C.to_uint8(b)
        ps.append(C.psnr(au, bu))
        md.append(C.maxdiff(au, bu))
        de.append(C.delta_e(au, bu))

    # ORT 图优化等级作为"对照组"：M1 的收益里有多少只是 ORT 自己的融合
    lat = {}
    for tag, p, lvl in [("baseline/all", src, "all"), ("baseline/basic", src, "basic"),
                        ("baseline/disable", src, "disable"), ("m1/all", DST, "all")]:
        s, nm, _ = C.load_session(p, opt_level=lvl)
        lat[tag] = C.bench(s, nm, tensors)["median_ms"]

    print("\n数值等价性：", "PSNR", [None if not np.isfinite(x) else round(x, 2) for x in ps],
          "maxdiff", md, "ΔE", [round(x, 3) for x in de])
    print("延迟(ms)：", lat)

    # 按算子类型拆开看：M1 省下的到底是哪些算子
    prof = {"baseline": C.profile_ops(src, tensors[0]), "m1": C.profile_ops(DST, tensors[0])}
    print("算子耗时(ms)：")
    for tag, p in prof.items():
        print(f"  {tag:9s} total={p['total_ms']:6.1f}  {p['top_ops_ms']}")

    report = {
        "method": "M1 图级算子重写（InstanceNorm 融合 + 静态 Resize + 删空 Pad + opset11）",
        "src": src.name,
        "dst": str(DST),
        "rewrite": info,
        "stats_src": C.model_stats(src),
        "stats_dst": C.model_stats(DST),
        "equivalence": {
            "psnr_db": [None if not np.isfinite(x) else round(x, 2) for x in ps],
            "maxdiff": md,
            "delta_e_vs_baseline": [round(float(x), 4) for x in de],
            "bit_exact": bool(max(md) == 0),
        },
        "latency_ms": lat,
        "images": [n for n, _ in imgs],
    }
    C.write_json(C.OUT_DIR / "m1_graph_fusion.json", report)
    print(f"wrote {C.OUT_DIR / 'm1_graph_fusion.json'}")


if __name__ == "__main__":
    main()
