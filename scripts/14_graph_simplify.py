"""14 图简化 + opset 升级：先做"不改训练、不改数值"的结构清理，为量化/加速铺路。

从 13 的分析能看到三个具体毛病（都是 tf2onnx 导出遗留的）：

  1. **19 个零 padding 的 MirrorPad**（pads 全 0）——纯空转，白吃一次内存拷贝；
  2. **opset 9**：Pad 的 pads 写在 attribute 里。ONNX Runtime 的量化工具要求 opset ≥ 11
     （pads 必须是输入张量），它自己"自动升级"后会 shape 推导失败（实测报
     `ShapeInferenceError: (op_type:Pad) Input 1 is out of bounds`）——所以量化必须先自己升 opset；
  3. **主分支里一堆 Shape→Slice→Concat→Cast 动态链**：输入是固定 512，这些本可以折成常量
     （onnxsim 在本机的 py3.9 上编译失败，所以这里只做 A/B 两步，动态链保留但记录在案）。

本脚本做两件事并**逐个验证数值等价**（PSNR=inf 才算安全）：
  A. 删除零 padding 的 Pad
  B. opset 9 → 11（version_converter 正规转换，不是"训练框架升级"那套）

产物：models/opt/AnimeCharacter_opset11.onnx（以及 _nopad 中间件）

用法：
    python Anime_v3/scripts/14_graph_simplify.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def platform_tensor(p: Path, size: int) -> np.ndarray:
    img = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - IM_MEAN) / IM_STD
    return np.ascontiguousarray(a[None, ...], dtype=np.float32)


def collect(limit: int) -> list[Path]:
    c = []
    for d in (ROOT / "web" / "samples", REPO / "data/raw/faces_run"):
        if d.exists():
            c += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return c[:limit]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def run(model_path: Path, tensors: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    n = s.get_inputs()[0].name
    for _ in range(2):
        s.run(None, {n: tensors[0]})
    outs = [s.run(None, {n: t})[0] for t in tensors]
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        s.run(None, {n: tensors[0]})
        ts.append(time.perf_counter() - t0)
    return outs, float(np.median(ts))


def drop_noop_pads(m: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """删掉 pads 全为 0 的 Pad 节点，把消费者直接接到上游。"""
    g = m.graph
    removed = 0
    keep = []
    alias = {}                      # 被删节点输出 -> 上游张量名

    def resolve(t: str) -> str:
        while t in alias:
            t = alias[t]
        return t

    for n in g.node:
        if n.op_type == "Pad":
            pads = None
            for a in n.attribute:
                if a.name == "pads":
                    pads = list(a.ints)
            if pads is not None and len(n.input) == 1 and all(p == 0 for p in pads):
                alias[n.output[0]] = resolve(n.input[0])
                removed += 1
                continue
        keep.append(n)

    if removed:
        del g.node[:]
        g.node.extend(keep)
        for n in g.node:
            for i, t in enumerate(n.input):
                if t in alias:
                    n.input[i] = resolve(t)
        for o in g.output:
            if o.name in alias:
                o.name = resolve(o.name)

    return m, removed


def measure_spec(m: onnx.ModelProto) -> dict:
    return {
        "nodes": len(m.graph.node),
        "initializers": len(m.graph.initializer),
        "bytes": int(sum(np.prod(numpy_helper.to_array(i).shape or [1]) for i in m.graph.initializer) * 4),
        "ops": len({n.op_type for n in m.graph.node}),
        "pads": sum(1 for n in m.graph.node if n.op_type == "Pad"),
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
    }


def full_macs(m: onnx.ModelProto, size: int) -> tuple[float, dict]:
    """opset 升级后形状能推全，这里算"真实总算力"（13 里主分支因动态链没算进去）。"""
    from onnx import shape_inference as si

    g = m.graph
    g.input[0].type.tensor_type.shape.dim[2].dim_value = size
    g.input[0].type.tensor_type.shape.dim[3].dim_value = size
    m2 = si.infer_shapes(m, strict_mode=False)
    shp = {}
    for vi in list(m2.graph.value_info) + list(m2.graph.input) + list(m2.graph.output):
        t = vi.type.tensor_type
        if t.HasField("shape"):
            shp[vi.name] = tuple(d.dim_value if d.HasField("dim_value") else 0 for d in t.shape.dim)
    init = {i.name: tuple(d.dims) for i in g.initializer}
    tot, by_prefix = 0.0, {}
    for n in g.node:
        if n.op_type != "Conv":
            continue
        o = shp.get(n.output[0])
        w = next((init[t] for t in n.input[1:] if t in init), None)
        if not o or not w or 0 in o:
            continue
        mac = int(np.prod(o)) * int(w[1]) * int(w[2]) * int(w[3])
        tot += mac
        k = "generator/base" if n.name.startswith("generator/base") else (
            "generator/main" if n.name.startswith("generator/main") else "other")
        by_prefix[k] = by_prefix.get(k, 0) + mac
    return tot / 1e9, {k: round(v / 1e9, 2) for k, v in by_prefix.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeCharacter.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    src = res(args.model)
    optdir = ROOT / "models" / "opt"
    optdir.mkdir(parents=True, exist_ok=True)

    tensors = [platform_tensor(p, args.size) for p in collect(args.limit)]
    ref, t_ref = run(src, tensors)
    ref_u8 = [np.clip(o[0].transpose(1, 2, 0), 0, 255).astype(np.uint8) for o in ref]

    stages = [("A0_original", src, ref_u8, t_ref, measure_spec(onnx.load(src)))]

    # ---- A. 删零 padding 的 Pad ----
    m = onnx.load(src)
    m, n_removed = drop_noop_pads(m)
    p_a = optdir / "AnimeCharacter_nopad.onnx"
    onnx.save(m, p_a)
    outs, t_a = run(p_a, tensors)
    stages.append(("A1_noop_pad_removed", p_a,
                   [np.clip(o[0].transpose(1, 2, 0), 0, 255).astype(np.uint8) for o in outs],
                   t_a, measure_spec(m)))
    print(f"[A] 删除零 padding 的 Pad: {n_removed} 个")

    # ---- B. opset 9 -> 11 ----
    m = onnx.load(p_a)
    print(f"[B] 尝试 opset {[o.version for o in m.opset_import if o.domain in ('', 'ai.onnx')]} -> 11 …")
    try:
        from onnx import version_converter

        m11 = version_converter.convert_version(m, 11)
        p_b = optdir / "AnimeCharacter_opset11.onnx"
        onnx.save(m11, p_b)
        outs, t_b = run(p_b, tensors)
        stages.append(("B1_opset11", p_b,
                       [np.clip(o[0].transpose(1, 2, 0), 0, 255).astype(np.uint8) for o in outs],
                       t_b, measure_spec(m11)))
        gmacs, branch = full_macs(onnx.load(p_b), args.size)
        print(f"[B] opset11 保存成功；真实总算力 ≈ {gmacs:.2f} GMACs，"
              f"分支分布 {branch}")
    except Exception as exc:  # noqa: BLE001
        print(f"[B] FAILED: {type(exc).__name__}: {exc}")

    # ---- 汇总 ----
    print("\n" + "=" * 92)
    print(f"{'stage':24s} {'nodes':>6s} {'Pad':>4s} {'ops':>4s} {'size(MB)':>9s} "
          f"{'latency(ms)':>12s} {'PSNR vs A0':>11s} {'maxdiff':>8s}")
    print("=" * 92)
    rows = []
    for tag, path, outs_u8, lat, spec in stages:
        ps, md = [], []
        for a, b in zip(ref_u8, outs_u8):
            ps.append(psnr(a, b))
            md.append(int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()))
        row = {
            "stage": tag,
            "file": path.name,
            "nodes": spec["nodes"],
            "pads": spec["pads"],
            "opset": spec["opset"],
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
            "latency_ms": round(lat * 1000, 1),
            "psnr_vs_original": ("inf" if not np.isfinite(np.mean(ps)) else round(float(np.mean(ps)), 2)),
            "max_pixel_diff": int(max(md)),
        }
        rows.append(row)
        print(f"{tag:24s} {spec['nodes']:6d} {spec['pads']:4d} {spec['ops']:4d} "
              f"{row['size_mb']:9.2f} {row['latency_ms']:12.1f} {str(row['psnr_vs_original']):>11s} "
              f"{row['max_pixel_diff']:8d}")

    out = ROOT / "outputs" / "graph_simplify.json"
    out.write_text(json.dumps({"rows": rows,
                               "removed_noop_pads": n_removed}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nwrote {out}")
    print("\n结论：PSNR=inf 且 maxdiff=0 的变换是**语义等价**的，可以直接替换部署文件；"
          "\n      否则只能作为本地实验件，不能上平台。")


if __name__ == "__main__":
    main()
