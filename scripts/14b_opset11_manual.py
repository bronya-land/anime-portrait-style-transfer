"""14b 手工 opset 9 -> 11：只把 Pad 的 pads 从 attribute 搬到输入张量（其余不动）。

为什么要自己写：ONNX 官方 version_converter 实测把数值改坏了（PSNR 27.95 dB，maxdiff 187）。
原因很可能是它的 Pad/Resize 适配器没保留 `mode=reflect`。这里只做"pads 搬家"这一件事，
然后立刻用同一批图验证数值是否严格等价。

产物：models/opt/AnimeCharacter_opset11_manual.onnx

用法：python Anime_v3/scripts/14b_opset11_manual.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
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


def sess(path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    return s, s.get_inputs()[0].name


def latency(s, name, x, runs=5):
    for _ in range(2):
        s.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {name: x})
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def upgrade(src: Path, dst: Path) -> dict:
    """把 opset-9/10 时代的三种遗留算子改写成 opset-11 形式：
       Pad      : pads 属性 -> 输入张量
       Slice    : starts/ends/axes 属性 -> 输入张量
       Upsample : 弃用算子 -> Resize（asymmetric 坐标，等价于 Upsample 的原点对齐语义）
    """
    m = onnx.load(src)
    g = m.graph
    info = {"pad_moved": 0, "slice_moved": 0, "upsample_to_resize": 0,
            "ops_in_graph": sorted({n.op_type for n in g.node})}
    cnt = [0]

    def const(arr, hint):
        cnt[0] += 1
        name = f"opset11/{hint}_{cnt[0]}"
        g.initializer.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    new_nodes = []
    for n in g.node:
        # ---- Pad ----
        if n.op_type == "Pad":
            pads_attr = next((a for a in n.attribute if a.name == "pads"), None)
            if pads_attr is not None:
                n.input.append(const(np.asarray(list(pads_attr.ints), dtype=np.int64), "pads"))
                keep = [a for a in n.attribute if a.name != "pads"]
                del n.attribute[:]
                n.attribute.extend(keep)
                info["pad_moved"] += 1
            new_nodes.append(n)
            continue

        # ---- Slice ----
        if n.op_type == "Slice" and len(n.input) == 1:
            starts = next((a for a in n.attribute if a.name == "starts"), None)
            ends = next((a for a in n.attribute if a.name == "ends"), None)
            axes = next((a for a in n.attribute if a.name == "axes"), None)
            if starts and ends:
                n.input.append(const(np.asarray(list(starts.ints), dtype=np.int64), "starts"))
                n.input.append(const(np.asarray(list(ends.ints), dtype=np.int64), "ends"))
                if axes is not None:
                    n.input.append(const(np.asarray(list(axes.ints), dtype=np.int64), "axes"))
                del n.attribute[:]
                info["slice_moved"] += 1
            new_nodes.append(n)
            continue

        # ---- Upsample -> Resize ----
        if n.op_type == "Upsample":
            mode = b"nearest"
            for a in n.attribute:
                if a.name == "mode":
                    mode = a.s
            scales_in = n.input[1] if len(n.input) > 1 else None
            if scales_in is None:
                sc = next((a for a in n.attribute if a.name == "scales"), None)
                if sc is None:
                    raise RuntimeError(f"Upsample {n.name} 既无 scales 输入也无 scales 属性")
                scales_in = const(np.asarray(list(sc.floats), dtype=np.float32), "scales")
            roi = const(np.zeros((0,), dtype=np.float32), "roi")
            r = helper.make_node(
                "Resize",
                inputs=[n.input[0], roi, scales_in],
                outputs=list(n.output),
                name=n.name + "_resize",
                mode=mode.decode() if isinstance(mode, bytes) else str(mode),
                coordinate_transformation_mode="asymmetric",
            )
            new_nodes.append(r)
            info["upsample_to_resize"] += 1
            continue

        new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)

    for o in m.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 11

    onnx.save(m, dst)
    info["saved"] = dst.name
    try:
        onnx.checker.check_model(str(dst))
        info["checker"] = "ok"
    except Exception as exc:  # noqa: BLE001
        info["checker"] = f"{type(exc).__name__}: {exc}"[:200]
    try:
        shape_inference.infer_shapes_path(str(dst), str(dst), strict_mode=False)
        info["shape_inference"] = "ok"
    except Exception as exc:  # noqa: BLE001
        info["shape_inference"] = f"{type(exc).__name__}: {exc}"[:200]
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/opt/AnimeCharacter_nopad.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    src = res(args.src)
    dst = ROOT / "models" / "opt" / "AnimeCharacter_opset11_manual.onnx"
    tensors = [platform_tensor(p, args.size) for p in collect(args.limit)]

    s0, n0 = sess(src)
    ref = [s0.run(None, {n0: t})[0] for t in tensors]
    t0 = latency(s0, n0, tensors[0])

    info = upgrade(src, dst)
    print(json.dumps(info, ensure_ascii=False, indent=2))

    s1, n1 = sess(dst)
    out = [s1.run(None, {n1: t})[0] for t in tensors]
    t1 = latency(s1, n1, tensors[0])

    ps, md = [], []
    for a, b in zip(ref, out):
        au = np.clip(a[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        bu = np.clip(b[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        ps.append(psnr(au, bu))
        md.append(int(np.abs(au.astype(np.int16) - bu.astype(np.int16)).max()))

    print(f"\n数值等价性：PSNR={np.mean(ps):.2f} dB  maxdiff={max(md)}  "
          f"(inf/0 表示完全一致)")
    print(f"延迟：{t0*1000:.1f} ms -> {t1*1000:.1f} ms")

    ok = all(np.isfinite(p) is False for p in ps) or max(md) <= 1
    print(f"结论：{'✅ 可用于后续量化实验' if ok else '❌ 数值不可靠，不要拿去量化/部署'}")

    (ROOT / "outputs" / "opset11_manual.json").write_text(
        json.dumps({"info": info, "psnr": [None if not np.isfinite(p) else round(p, 2) for p in ps],
                    "maxdiff": max(md), "latency_before_ms": round(t0 * 1000, 1),
                    "latency_after_ms": round(t1 * 1000, 1), "ok": bool(ok)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
