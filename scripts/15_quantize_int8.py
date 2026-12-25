"""15 INT8 量化实验：在不改训练的前提下，把部署版压小/提速，并量出代价。

前置：先用 14_graph_simplify.py（去空 Pad）+ 14b_opset11_manual.py（opset 9→11，位级等价）
生成 models/opt/AnimeCharacter_opset11_manual.onnx。
直接用 models/AnimeCharacter.onnx 会失败：ORT 量化器要求 opset ≥ 11，而原模型的
Pad/Slice/Upsample 都是 opset-9 写法（踩坑记录见 docs/IMPROVEMENT_PLAN.md）。

四个变体对照：
  fp32             现状基线（已去空 Pad + opset11，数值等价）
  dynamic_int8     动态量化（权重 INT8）—— 只省体积
  static_int8_all  静态 QDQ 全量化（权重+激活 INT8，MinMax 校准）—— 省体积 + 提速
  static_int8_conv 只量化 Conv —— 保护入口/出口的归一化常量与 0-255 输出段

一律沿用平台约定（resize + /255 + ImageNet 标准化 + NCHW 输入，输出直接 0–255），
只要 PSNR/SSIM/ΔE 对得上就能直接替换部署文件。

用法：
    python Anime_v3/scripts/15_quantize_int8.py --limit 6
    python Anime_v3/scripts/15_quantize_int8.py --skip-static
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def platform_tensor(p: Path, size: int) -> np.ndarray:
    img = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - IM_MEAN) / IM_STD
    return np.ascontiguousarray(a[None, ...], dtype=np.float32)


def to_uint8(y: np.ndarray) -> np.ndarray:
    return np.clip(y[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a, b):
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def delta_e(a, b):
    from skimage.color import deltaE_ciede2000, rgb2lab

    la = rgb2lab(a.astype(np.float64) / 255.0)
    lb = rgb2lab(b.astype(np.float64) / 255.0)
    return float(np.mean(deltaE_ciede2000(la, lb)))


def collect(limit: int) -> list[Path]:
    c: list[Path] = []
    for d in (ROOT / "web" / "samples", REPO / "data/raw/faces_run"):
        if d.exists():
            c += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return c[:limit]


def new_sess(path, profiling: bool = False, prefix: str | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profiling:
        so.enable_profiling = True
        so.profile_file_prefix = prefix
    s = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    return s, s.get_inputs()[0].name


def latency(s, name, x, warmup=2, runs=5):
    for _ in range(warmup):
        s.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {name: x})
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def profile_nodes(model: Path, x, outdir: Path):
    prefix = str(outdir / "prof")
    s, name = new_sess(model, profiling=True, prefix=prefix)
    s.run(None, {name: x})
    path = s.end_profiling()
    with open(path, encoding="utf-8") as fh:
        events = json.load(fh)
    by_branch: dict[str, float] = {}
    nodes = []
    for e in events:
        if e.get("cat") != "Node":
            continue
        op = (e.get("args") or {}).get("op_name") or e.get("name", "")
        dur = float(e.get("dur", 0))
        key = "generator/base" if op.startswith("generator/base") else (
            "generator/main" if op.startswith("generator/main") else op.split("/")[0] or "other")
        by_branch[key] = by_branch.get(key, 0.0) + dur
        nodes.append((op, dur))
    return {k: round(v / 1000, 2) for k, v in by_branch.items()}, nodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/opt/AnimeCharacter_opset11_manual.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--skip-static", action="store_true")
    ap.add_argument("--json", default="outputs/quant/quant_report.json")
    args = ap.parse_args()

    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    src = res(args.model)
    if not src.exists():
        raise SystemExit(f"[FAIL] 找不到 {src}，请先跑 14_graph_simplify.py 与 14b_opset11_manual.py")

    qdir = ROOT / "models" / "quant"
    qdir.mkdir(parents=True, exist_ok=True)
    outdir = ROOT / "outputs" / "quant"
    outdir.mkdir(parents=True, exist_ok=True)

    imgs = collect(args.limit)
    tensors = [platform_tensor(p, args.size) for p in imgs]
    print(f"基线模型 {src.name}   测试图 {len(imgs)} 张   {args.size}x{args.size}")

    base_sess, iname = new_sess(src)
    ref = [base_sess.run(None, {iname: t})[0] for t in tensors]
    ref_u8 = [to_uint8(r) for r in ref]
    t_base = latency(base_sess, iname, tensors[0])

    variants = [("fp32", src, base_sess, ref_u8)]

    def safe_run(sess, name, ts):
        """量化后的图有时会在个别算子（如 Resize/Pad）上直接报错 —— 记下来而不是中断。"""
        try:
            return [to_uint8(sess.run(None, {name: t})[0]) for t in ts], None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"[:300]

    dyn = qdir / "AnimeCharacter_dynamic_int8.onnx"
    print("\n[1/3] 动态量化（权重 INT8）...")
    quantize_dynamic(str(src), str(dyn), weight_type=QuantType.QUInt8)
    s_dyn, n_dyn = new_sess(dyn)
    outs_dyn, err_dyn = safe_run(s_dyn, n_dyn, tensors)
    print(f"      产物 {dyn.name} {dyn.stat().st_size/1024/1024:.2f} MB"
          + (f"  ✗ 运行失败: {err_dyn}" if err_dyn else "  ✓ 可运行"))
    variants.append(("dynamic_int8", dyn, s_dyn, outs_dyn))

    class Reader(CalibrationDataReader):
        def __init__(self, ts):
            self.ts, self.i = ts, 0

        def get_next(self):
            if self.i >= len(self.ts):
                return None
            d = {iname: self.ts[self.i]}
            self.i += 1
            return d

    if not args.skip_static:
        for tag, ops in (("static_int8_conv", ["Conv"]), ("static_int8_all", None)):
            out = qdir / f"AnimeCharacter_{tag}.onnx"
            print(f"\n[2/3] 静态 QDQ 量化（{tag}，校准 {len(tensors)} 张）...")
            kw = dict(
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=ops,
            )
            try:
                quantize_static(str(src), str(out), Reader(tensors), **kw)
            except ValueError as exc:
                # opset 11 不支持 per-channel QDQ（要 ≥13）；退回 per-tensor
                print(f"      [WARN] per-channel 不支持（{exc}），改用 per-tensor")
                kw["per_channel"] = False
                quantize_static(str(src), str(out), Reader(tensors), **kw)
            print(f"      产物 {out.name}  {out.stat().st_size/1024/1024:.2f} MB")
            s_q, n_q = new_sess(out)
            outs_q, err_q = safe_run(s_q, n_q, tensors)
            if err_q:
                print(f"      ✗ 运行失败: {err_q}")
            variants.append((tag, out, s_q, outs_q))

    print("\n" + "=" * 100)
    print(f"{'variant':18s} {'size(MB)':>9s} {'lat(ms)':>9s} {'speedup':>8s} "
          f"{'PSNR(dB)':>9s} {'SSIM':>7s} {'dEmean':>7s} {'dEmax':>7s} {'maxdiff':>8s}")
    print("=" * 100)
    rows = []
    for tag, path, sess, outs in variants:
        row = {
            "variant": tag,
            "file": path.name,
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        }
        if outs is None:
            row["status"] = "run_failed"
            rows.append(row)
            print(f"{tag:18s} {row['size_mb']:9.2f}   ✗ 该量化产物在 ORT 上跑不起来（见上方错误），不可部署")
            continue
        lat = latency(sess, sess.get_inputs()[0].name, tensors[0])
        ps, ss, de, md = [], [], [], []
        for a, b in zip(ref_u8, outs):
            ps.append(psnr(a, b))
            ss.append(ssim(a, b))
            de.append(delta_e(a, b))
            md.append(int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()))
        row.update({
            "status": "ok",
            "latency_ms": round(lat * 1000, 1),
            "speedup_vs_fp32": round(t_base / lat, 2),
            "psnr_db": None if not np.isfinite(np.mean(ps)) else round(float(np.mean(ps)), 2),
            "ssim": round(float(np.mean(ss)), 4),
            "delta_e_mean": round(float(np.mean(de)), 3),
            "delta_e_max": round(float(np.max(de)), 3),
            "max_pixel_diff": int(max(md)),
        })
        rows.append(row)
        print(f"{tag:18s} {row['size_mb']:9.2f} {row['latency_ms']:9.1f} {row['speedup_vs_fp32']:8.2f} "
              f"{str(row['psnr_db']):>9s} {row['ssim']:7.4f} {row['delta_e_mean']:7.3f} "
              f"{row['delta_e_max']:7.3f} {row['max_pixel_diff']:8d}")

    print("\n[profile] fp32 逐节点耗时（按分支聚合）：")
    by_branch, nodes = profile_nodes(src, tensors[0], outdir)
    total = sum(by_branch.values()) or 1.0
    for k, v in sorted(by_branch.items(), key=lambda kv: -kv[1]):
        print(f"    {k:26s} {v:8.1f} ms  {100*v/total:5.1f}%")
    print("    最慢 8 个节点：")
    for op, dur in sorted(nodes, key=lambda t: -t[1])[:8]:
        print(f"      {op[:62]:64s} {dur/1000:7.1f} ms  {100*dur/1000/total:5.1f}%")

    try:
        gap = 6
        panels = [(tag, Image.fromarray(outs[0])) for tag, _, _, outs in variants if outs]
        w, h = panels[0][1].size
        canvas = Image.new("RGB", (w * len(panels) + gap * (len(panels) - 1), h + 18), (20, 20, 24))
        d = ImageDraw.Draw(canvas)
        for i, (tag, im) in enumerate(panels):
            canvas.paste(im, (i * (w + gap), 18))
            d.text((i * (w + gap) + 4, 3), tag, fill=(230, 230, 230))
        canvas.save(outdir / "quant_visual.png")
        print(f"\nwrote {outdir / 'quant_visual.png'}")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 可视化失败: {exc}")

    report = {
        "source": src.name,
        "size": args.size,
        "images": [p.name for p in imgs],
        "rows": rows,
        "profile_ms_by_branch": by_branch,
    }
    jp = res(args.json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {jp}")


if __name__ == "__main__":
    main()
