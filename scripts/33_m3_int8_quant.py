"""33 方法三（M3）：INT8 量化 —— 体积 / 延迟 / 画质三方权衡，六种量化配方同场对比。

为什么配方要分这么细：INT8 在这台机器上的结论**完全取决于配方**（同一个模型，
有的配方快 1.2×，有的慢 12×，有的直接跑不起来）。所以把配方当自变量做实验：

  F1 fp32               参考（baseline 原图输出）
  F2 QDQ per-tensor     Conv 量化，per-tensor（opset 11 唯一可用配置）
  F3 QDQ per-tensor     全算子
  F4 QDQ per-channel    Conv 量化（需 opset≥13，见 bump_opset13）
  F5 QDQ per-channel + 保护首尾卷积（不动入口 5×5 与出口 3×3）
  F6 QOperator          per-channel（老式 QLinearConv 路径）
  F7 dynamic int8       权重离线 int8 + 运行时动态量化（本机 ORT 无 ConvInteger CPU kernel）

另外记录"原图 opset9 是否可量化"——这也算 M1 的收益之一。

产物：models/exp/m3_*.onnx + outputs/exp_v3/m3_quant.json

用法：python Anime_v3/scripts/33_m3_int8_quant.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

CALIB_NAMES = ["eval_sq_0.jpg", "eval_sq_1.jpg", "eval_tall_360x640.jpg",
               "eval_wide_640x360.jpg", "big_1279x1705.jpg", "tall_383x511.jpg",
               "wide_640x360.jpg"]
PROTECT = ["generator/base/Conv/Conv2D", "generator/main/Conv_10/Conv2D"]


# --------------------------------------------------------------------------- #
def bump_opset13(src: Path, dst: Path) -> dict:
    """opset 11 → 13：只为打开 QDQ 的 per-channel（ORT 要求 ≥13）。Squeeze/Unsqueeze 的
    axes 在 13 变成输入张量，其余算子不动。"""
    m = onnx.load(str(src))
    g = m.graph
    n_moved = 0
    for n in g.node:
        if n.op_type in ("Squeeze", "Unsqueeze") and len(n.input) == 1:
            ax = next((a for a in n.attribute if a.name == "axes"), None)
            if ax is None:
                continue
            nm = f"m3/axes13_{n_moved}"
            g.initializer.append(numpy_helper.from_array(np.asarray(list(ax.ints), dtype=np.int64), nm))
            n.input.append(nm)
            keep = [a for a in n.attribute if a.name != "axes"]
            del n.attribute[:]
            n.attribute.extend(keep)
            n_moved += 1
    for o in m.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 13
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return {"moved_axes": n_moved, "dst": dst.name}


def calib_reader_cls(iname: str, size: int = 512, n: int = 14):
    from onnxruntime.quantization import CalibrationDataReader

    files = [C.ROOT / "web" / "samples" / x for x in CALIB_NAMES
             if (C.ROOT / "web" / "samples" / x).exists()]
    assert files, "校准集图找不到"

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{iname: C.platform_tensor(Image.open(files[i % len(files)]).convert("RGB"), size)}
                            for i in range(n)])

        def get_next(self):
            return next(self.it, None)

    return Reader


def quantize(src: Path, dst: Path, *, fmt: str, per_channel: bool, ops, exclude=None,
             reduce_range: bool = False) -> None:
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)

    s, nm, _ = C.load_session(src)
    reader = calib_reader_cls(nm)()
    quantize_static(
        str(src), str(dst), calibration_data_reader=reader,
        quant_format=getattr(QuantFormat, fmt), per_channel=per_channel,
        reduce_range=reduce_range,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=ops, nodes_to_exclude=exclude)


def quantize_dyn(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["Conv", "MatMul"], per_channel=True)


# --------------------------------------------------------------------------- #
def evaluate(dst: Path, ref, tensors, photos) -> dict:
    st = C.model_stats(dst)
    try:
        s, nm, _ = C.load_session(dst)
        got = [C.to_uint8(s.run(None, {nm: t})[0]) for t in tensors]
    except Exception as exc:  # noqa: BLE001
        return {"status": f"run_failed: {type(exc).__name__}: {str(exc)[:90]}",
                "size_mb": st["size_mb"], "nodes": st["nodes"]}
    lat = C.bench(s, nm, tensors)
    return {
        "status": "ok", "file": dst.name, "size_mb": st["size_mb"], "nodes": st["nodes"],
        "median_ms": lat["median_ms"], "p95_ms": lat["p95_ms"],
        "psnr_db": round(float(np.mean([C.psnr(a, b) for a, b in zip(ref, got)])), 2),
        "ssim": round(float(np.mean([C.ssim(a, b) for a, b in zip(ref, got)])), 4),
        "delta_e": round(float(np.mean([C.delta_e(a, b) for a, b in zip(ref, got)])), 3),
        "tone_delta_e": round(float(np.mean([C.tone_delta_e(a, b) for a, b in zip(ref, got)])), 3),
        "tone_delta_e_vs_photo": round(float(np.mean(
            [C.tone_delta_e(a, b) for a, b in zip(got, photos)])), 3),
        "sharpness": round(float(np.mean([C.sharpness(b) for b in got])), 2),
        "saturation": round(float(np.mean([C.saturation(b) for b in got])), 2),
        "maxdiff": int(max(C.maxdiff(a, b) for a, b in zip(ref, got))),
    }


def main() -> None:
    size = 512
    imgs = C.eval_images(6)
    tensors = [C.platform_tensor(im, size) for _, im in imgs]
    photos = [np.asarray(im.resize((size, size), Image.LANCZOS)) for _, im in imgs]

    s0, n0, _ = C.load_session(C.BASELINE)
    ref = [C.to_uint8(s0.run(None, {n0: t})[0]) for t in tensors]
    base_lat = C.bench(s0, n0, tensors)["median_ms"]
    base_st = C.model_stats(C.BASELINE)
    rows = [{"variant": "F1 fp32（baseline 原图）", "status": "ok",
             "size_mb": base_st["size_mb"], "nodes": base_st["nodes"],
             "median_ms": base_lat, "psnr_db": None, "ssim": 1.0, "delta_e": 0.0,
             "tone_delta_e": 0.0,
             "tone_delta_e_vs_photo": round(float(np.mean(
                 [C.tone_delta_e(a, b) for a, b in zip(ref, photos)])), 3),
             "sharpness": round(float(np.mean([C.sharpness(b) for b in ref])), 2),
             "saturation": round(float(np.mean([C.saturation(b) for b in ref])), 2),
             "maxdiff": 0, "graph": "baseline(opset9)"}]

    m1 = C.EXP_DIR / "m1_fused.onnx"
    opset13 = C.EXP_DIR / "m3_m1_opset13.onnx"
    info13 = bump_opset13(m1, opset13)
    print(f"opset13 变体: {info13}")

    plans = [
        ("F2 QDQ per-tensor Conv", m1, dict(fmt="QDQ", per_channel=False, ops=["Conv"])),
        ("F3 QDQ per-tensor all", m1, dict(fmt="QDQ", per_channel=False, ops=None)),
        ("F4 QDQ per-channel Conv", opset13, dict(fmt="QDQ", per_channel=True, ops=["Conv"])),
        ("F5 QDQ per-channel 保护首尾", opset13, dict(fmt="QDQ", per_channel=True, ops=["Conv"],
                                                  exclude=PROTECT)),
        ("F6 QOperator per-channel Conv", opset13, dict(fmt="QOperator", per_channel=True,
                                                        ops=["Conv"])),
    ]

    # 先在原图（opset 9）上试一次：ORT 会偷偷把 opset 升到 11 再量化，结果能不能用？
    try:
        tmp = C.EXP_DIR / "m3_baseline_dyn_probe.onnx"
        quantize_dyn(C.BASELINE, tmp)
        r = evaluate(tmp, ref, tensors, photos)
        r.update({"variant": "F0 baseline(opset9) dynamic int8", "graph": "baseline(opset9)"})
        rows.append(r)
    except Exception as exc:  # noqa: BLE001
        rows.append({"variant": "F0 baseline(opset9) dynamic int8",
                     "graph": "baseline(opset9)",
                     "status": f"build_failed: {type(exc).__name__}: {str(exc)[:90]}"})

    for tag, src, kw in plans:
        dst = C.EXP_DIR / ("m3_" + tag.split()[0].lower() + "_" + tag.split()[1].lower() +
                           ("_protect" if "保护" in tag else "") + ".onnx")
        try:
            quantize(src, dst, **kw)
            r = evaluate(dst, ref, tensors, photos)
        except Exception as exc:  # noqa: BLE001
            r = {"status": f"build_failed: {type(exc).__name__}: {str(exc)[:90]}"}
        r.update({"variant": tag, "graph": "m1_fused(opset11/13)"})
        rows.append(r)
        print(f"  {tag:30s} {r.get('status')[:60]:60s} {r.get('size_mb', '-')} MB "
              f"{r.get('median_ms', '-')} ms PSNR {r.get('psnr_db', '-')}")

    # F7 dynamic int8 on the fused graph
    try:
        dst = C.EXP_DIR / "m3_f7_dynamic_int8.onnx"
        quantize_dyn(m1, dst)
        r = evaluate(dst, ref, tensors, photos)
    except Exception as exc:  # noqa: BLE001
        r = {"status": f"build_failed: {type(exc).__name__}: {str(exc)[:90]}"}
    r.update({"variant": "F7 dynamic int8 (m1_fused)", "graph": "m1_fused(opset11)"})
    rows.append(r)
    print(f"  {'F7 dynamic int8':30s} {r.get('status', '')[:60]}")

    for r in rows:
        if r.get("median_ms"):
            r["speedup_vs_fp32"] = round(base_lat / r["median_ms"], 2)
            r["size_ratio_vs_fp32"] = round(r["size_mb"] / base_st["size_mb"], 2)

    C.write_json(C.OUT_DIR / "m3_quant.json", {
        "method": "M3 INT8 量化配方对比（F1-F7）",
        "calib_images": CALIB_NAMES, "eval_images": [n for n, _ in imgs],
        "calib_note": "校准集与评估集完全不相交（web/samples 里与 CelebA 重复的 face1-4 已排除）",
        "opset13": info13, "rows": rows})
    print(f"\nwrote {C.OUT_DIR / 'm3_quant.json'}")


if __name__ == "__main__":
    main()
