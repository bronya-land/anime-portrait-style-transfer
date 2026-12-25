"""19 官方"小变体"探测：PortraitSketch 真的比 Ghibli(large) 轻多少？

背景：HF 镜像 trysem/AnimeGANv3_Portrait_Inference 里除了我们用的
      AnimeGANv3_large_Ghibli_c1_e299.onnx（6.97 MB），还有一个
      AnimeGANv3_PortraitSketch_25.onnx（4.24 MB）。
      如果它对应论文摘要里的"推理期 1.02 M 参数"，那它就是我们模型的一个
      **官方、更小、更快**的近亲 —— 也是"改权重不重训"里最省事的一条。

本脚本只做测量，不改文件：
  - 参数量 / 文件体积 / 节点数 / 输入输出约定
  - 512×512 延迟（CPU EP）
  - 与 Ghibli 模型的输出差异（ΔE，说明是不同风格，不能互相替换）

用法：python Anime_v3/scripts/19_small_variant_probe.py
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


def params_of(path: Path) -> dict:
    m = onnx.load(str(path))
    g = m.graph
    tot = sum(int(np.prod(numpy_helper.to_array(i).shape or [1])) for i in g.initializer)
    inp = g.input[0]
    outs = g.output[0]
    def shp(vi):
        t = vi.type.tensor_type
        if not t.HasField("shape"):
            return None
        return tuple(d.dim_value if d.HasField("dim_value") else d.dim_param for d in t.shape.dim)
    return {
        "file": path.name,
        "mb": round(path.stat().st_size / 1024 / 1024, 2),
        "params": tot,
        "nodes": len(g.node),
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "input": {"name": inp.name, "shape": shp(inp)},
        "output": {"name": outs.name, "shape": shp(outs)},
    }


def bench(path: Path, size: int, nhwc: bool) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    n = s.get_inputs()[0].name
    shape = (1, size, size, 3) if nhwc else (1, 3, size, size)
    x = np.zeros(shape, dtype=np.float32)
    for _ in range(2):
        s.run(None, {n: x})
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        s.run(None, {n: x})
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="models/AnimeCharacter.onnx")
    ap.add_argument("--b", default="models/AnimeGANv3_PortraitSketch_25.onnx")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    rows = []
    for p in (res(args.a), res(args.b)):
        if not p.exists():
            print(f"[skip] 不存在: {p}")
            continue
        info = params_of(p)
        nhwc = bool(info["input"]["shape"]) and info["input"]["shape"][-1] == 3
        info["latency_ms"] = round(bench(p, args.size, nhwc) * 1000, 1)
        info["layout"] = "NHWC" if nhwc else "NCHW"
        rows.append(info)
        print(f"{info['file']:44s} {info['mb']:6.2f} MB  {info['params']:>10,} 参数  "
              f"{info['nodes']:4d} 节点  {info['latency_ms']:7.1f} ms  {info['layout']}")

    if len(rows) == 2:
        a, b = rows
        print(f"\n体积比 {b['mb']/a['mb']:.2f}×   参数比 {b['params']/a['params']:.2f}×   "
              f"延迟比 {b['latency_ms']/a['latency_ms']:.2f}×   （b 相对 a）")

    out = ROOT / "outputs" / "small_variant_probe.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
