"""AnimeGANv3 肖像模型检查：读 I/O 规格 + 跑一次真实推理验证。

目的：
  1. 打印 ONNX 的输入/输出张量名、形状、dtype、算子集（AnimeGANv2 是 NHWC，
     AnimeGANv3 的肖像模型布局未知，必须实测确认）
  2. 用真实人脸图跑一次，输出并排对比图
  3. 自动探测归一化方式（[-1,1] vs [0,1] vs [0,255]）并给出建议

用法：
    python Anime_v3/scripts/00_check_model.py --model models/AnimeGANv3_large_Ghibli_c1_e299.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent  # D:\intelligence_system


# --------------------------------------------------------------------------- #
def describe(model_path: Path) -> dict:
    import onnx

    m = onnx.load(str(model_path), load_external_data=False)
    g = m.graph
    spec = {
        "file": model_path.name,
        "size_bytes": model_path.stat().st_size,
        "size_mb": round(model_path.stat().st_size / 1024 / 1024, 2),
        "ir_version": m.ir_version,
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "producer": f"{m.producer_name} {m.producer_version}".strip(),
        "inputs": [
            {"name": i.name,
             "dtype": i.type.tensor_type.elem_type,
             "shape": [d.dim_value or d.dim_param or "?" for d in i.type.tensor_type.shape.dim]}
            for i in g.input
        ],
        "outputs": [
            {"name": o.name,
             "dtype": o.type.tensor_type.elem_type,
             "shape": [d.dim_value or d.dim_param or "?" for d in o.type.tensor_type.shape.dim]}
            for o in g.output
        ],
        "node_count": len(g.node),
        "initializer_count": len(g.initializer),
        "op_types": sorted({n.op_type for n in g.node}),
    }
    print("=" * 78)
    print(f"模型规格: {spec['file']}  ({spec['size_mb']} MB)")
    print("=" * 78)
    print(f"  IR 版本      : {spec['ir_version']}")
    print(f"  opset        : {spec['opset']}")
    print(f"  producer     : {spec['producer']}")
    print(f"  节点数       : {spec['node_count']}")
    print(f"  初始化张量   : {spec['initializer_count']}")
    print(f"  算子种类     : {len(spec['op_types'])}")
    print(f"  算子         : {', '.join(spec['op_types'])}")
    for tag, items in (("输入", spec["inputs"]), ("输出", spec["outputs"])):
        for it in items:
            print(f"  {tag}         : {it['name']}  shape={it['shape']}  dtype={it['dtype']}")
    try:
        onnx.checker.check_model(str(model_path))
        spec["checker"] = "ok"
        print("  onnx.checker : 通过 ✔")
    except Exception as e:  # noqa: BLE001
        spec["checker"] = f"failed: {e}"
        print(f"  onnx.checker : 失败 {e}")
    # 布局判定：末维为 3 -> NHWC
    last = spec["inputs"][0]["shape"][-1]
    spec["layout"] = "NHWC" if last == 3 else "NCHW"
    print(f"  布局判定     : {spec['layout']}  (输入末维={last})")
    return spec


def pick_input_size(spec: dict, default: int = 512) -> int:
    """从输入形状里取 H/W；动态维度则用 default。"""
    shp = spec["inputs"][0]["shape"]
    if spec["layout"] == "NHWC" and len(shp) == 4:
        h, w = shp[1], shp[2]
    elif len(shp) == 4:
        h, w = shp[2], shp[3]
    else:
        return default
    vals = [v for v in (h, w) if isinstance(v, int) and v > 0]
    return vals[0] if vals else default


# --------------------------------------------------------------------------- #
def find_face_images(limit: int) -> list[Path]:
    """优先用工程里的人脸图。"""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for sub in ("data/raw/faces_run", "data/raw/faces_input"):
        d = REPO / sub
        if d.exists():
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in exts)
            if files:
                return files[:limit]
    # 退回到 Anime_v3/inputs
    d = ROOT / "inputs"
    files = sorted(f for f in d.iterdir() if f.suffix.lower() in exts)
    return files[:limit]


def letterbox(img, size: int):
    """等比缩放 + 灰边填充，返回 (PIL 图, 裁回框)。"""
    from PIL import Image

    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (left, top))
    return canvas, (left, top, left + nw, top + nh)


def to_tensor(arr, layout: str):
    import numpy as np

    a = arr.astype(np.float32)
    if layout == "NHWC":
        return np.ascontiguousarray(a[None, ...])
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None, ...])


def try_normalizations(sess, in_name, out_name, pil_img, layout: str, size: int):
    """探测三种常见归一化，返回结果与统计量。"""
    import numpy as np

    arr = np.asarray(pil_img, dtype=np.float32)
    variants = {
        "[-1,1] (x-127.5)/127.5": (arr - 127.5) / 127.5,
        "[0,1]   x/255": arr / 255.0,
        "[0,255] 原值": arr,
    }
    out = {}
    for name, v in variants.items():
        t0 = time.perf_counter()
        y = sess.run([out_name], {in_name: to_tensor(v, layout)})[0]
        dt = time.perf_counter() - t0
        y = y[0]
        if layout == "NCHW":
            y = y.transpose(1, 2, 0)
        # 把输出还原到 0-255 可视化：先按"输出范围与输入范围一致"的假设做
        lo, hi = y.min(), y.max()
        out[name] = {
            "seconds": dt,
            "min": float(lo), "max": float(hi), "mean": float(y.mean()),
            "std": float(y.std()),
            "raw": y,
        }
        print(f"    {name:26s} {dt*1000:7.1f} ms  输出 min={lo:+.3f} max={hi:+.3f} "
              f"mean={y.mean():+.3f} std={y.std():.3f}")
    return out


def to_uint8(y):
    import numpy as np

    lo, hi = float(y.min()), float(y.max())
    if hi - lo < 1e-6:
        return np.zeros_like(y, dtype=np.uint8)
    return ((y - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--json", default="outputs/model_report.json")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        print(f"[FAIL] 模型不存在: {model_path}")
        sys.exit(1)

    spec = describe(model_path)
    size = pick_input_size(spec)

    print()
    print("=" * 78)
    print("ONNX Runtime 后端")
    print("=" * 78)
    import onnxruntime as ort

    print(f"  onnxruntime {ort.__version__}")
    print(f"  可用 providers: {ort.get_available_providers()}")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    print(f"  实际使用     : {sess.get_providers()}")
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"  输入 {in_name}  输出 {out_name}  推理尺寸 {size}")

    # 预热
    import numpy as np

    shape = (1, size, size, 3) if spec["layout"] == "NHWC" else (1, 3, size, size)
    dummy = np.zeros(shape, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(2):
        sess.run([out_name], {in_name: dummy})
    print(f"  预热完成（{(time.perf_counter()-t0)/2*1000:.1f} ms/次）")

    faces = find_face_images(args.limit)
    if not faces:
        print("[WARN] 找不到人脸输入图，跳过推理验证")
        print("       可放几张照片到 Anime_v3/inputs/ 或运行主工程的 02_prepare_data.py")
        sys.exit(0)

    from PIL import Image

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"spec": spec, "input_size": size, "providers": sess.get_providers(), "runs": []}

    print()
    print("=" * 78)
    print(f"归一化探测（{len(faces)} 张输入）")
    print("=" * 78)
    f0 = faces[0]
    src0 = Image.open(f0).convert("RGB")
    lb0, box0 = letterbox(src0, size)
    print(f"  用 {f0.name} 探测：")
    variants = try_normalizations(sess, in_name, out_name, lb0, spec["layout"], size)

    best = max(variants.items(), key=lambda kv: kv[1]["std"])
    print(f"  -> 标准差最大的是 {best[0]}（std={best[1]['std']:.3f}），"
          f"说明它是最可能的正确归一化")

    print()
    print("=" * 78)
    print("正式转换（用探测出的归一化）")
    print("=" * 78)
    for f in faces:
        src = Image.open(f).convert("RGB")
        lb, box = letterbox(src, size)
        arr = np.asarray(lb, dtype=np.float32)
        if best[0].startswith("[-1,1]"):
            arr = (arr - 127.5) / 127.5
        elif best[0].startswith("[0,1]"):
            arr = arr / 255.0
        t0 = time.perf_counter()
        y = sess.run([out_name], {in_name: to_tensor(arr, spec["layout"])})[0]
        dt = time.perf_counter() - t0
        y = y[0]
        if spec["layout"] == "NCHW":
            y = y.transpose(1, 2, 0)
        res = Image.fromarray(to_uint8(y))
        full = res.crop(box).resize(src.size, Image.LANCZOS)

        res.save(out_dir / f"{f.stem}_ghibli_{size}.png")
        full.save(out_dir / f"{f.stem}_ghibli_full.png")
        canvas = Image.new("RGB", (src.width * 2 + 8, src.height), (24, 24, 28))
        canvas.paste(src, (0, 0))
        canvas.paste(full, (src.width + 8, 0))
        canvas.save(out_dir / f"{f.stem}_compare.png")

        print(f"  {f.name:24s} {dt*1000:7.1f} ms  -> {f.stem}_compare.png")
        report["runs"].append({"input": str(f), "seconds": round(dt, 4)})

    rp = ROOT / args.json
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告写入 {rp}")
    print(f"对比图在 {out_dir}")


if __name__ == "__main__":
    main()
