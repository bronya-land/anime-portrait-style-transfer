"""诊断：为什么上传平台判定模型的输入/输出形状为 null。

检查项：
  1. 输入/输出的 dim 到底是「具体整数」「符号名」「dim_param」还是「未设置」
  2. 跑 onnx.shape_inference（含 strict 模式），看是否有维度推不出来
  3. 检查 IR 版本 / opset 是否过旧（该模型 IR 4 / opset 9）
  4. 检查 onnxruntime 实际能否接受动态形状（对照：跑得通但不代表平台接受）
  5. 给出「静态化」修复方案

用法：
    python Anime_v3/scripts/03_diagnose_onnx_shapes.py --model models/AnimeCharacter.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIM_KIND = {
    0: "UNSET（未设置）",
    1: "dim_value（具体整数）",
    2: "dim_param（符号名，即动态）",
}
ELEM = {1: "float32", 2: "uint8", 3: "int8", 6: "int32", 7: "int64", 10: "float16", 11: "float64"}


def dim_report(dim) -> dict:
    which = dim.WhichOneof("value")
    return {
        "kind": DIM_KIND.get({"dim_value": 1, "dim_param": 2}.get(which, 0), "UNSET"),
        "raw": which,
        "value": getattr(dim, which) if which else None,
    }


def analyze(model_path: Path) -> bool:
    import onnx
    from onnx import TensorProto, shape_inference

    print("=" * 78)
    print(f"模型: {model_path.name}  ({model_path.stat().st_size/1024/1024:.2f} MB)")
    print("=" * 78)
    m = onnx.load(str(model_path))
    g = m.graph

    print(f"  IR 版本 : {m.ir_version}")
    print(f"  opset   : {[f'{o.domain or chr(97)+chr(105)}:{o.version}' for o in m.opset_import]}")
    print(f"  producer: {m.producer_name} {m.producer_version}")

    ok = True
    for role, values in (("输入", g.input), ("输出", g.output)):
        print(f"\n  --- {role} ---")
        for v in values:
            tt = v.type.tensor_type
            dims = [dim_report(d) for d in tt.shape.dim]
            print(f"    name = {v.name!r}")
            print(f"    dtype= {ELEM.get(tt.elem_type, tt.elem_type)}")
            shape_str = []
            for d in dims:
                if d["raw"] == "dim_value":
                    shape_str.append(str(d["value"]))
                elif d["raw"] == "dim_param":
                    shape_str.append(f"'{d['value']}'")
                else:
                    shape_str.append("?")
            print(f"    shape= [{', '.join(shape_str)}]")
            for i, d in enumerate(dims):
                print(f"      dim[{i}]: {d['kind']}  value={d['value']!r}")
            has_null = any(d["raw"] is None for d in dims)
            has_symbol = any(d["raw"] == "dim_param" for d in dims)
            if has_null:
                print(f"    ❌ 存在**未设置**的维度 -> 平台会报「形状 null」")
                ok = False
            elif has_symbol:
                print(f"    ⚠️  存在**符号化动态维度**（dim_param）-> 平台会报「形状 null」")
                ok = False
            else:
                print(f"    ✅ 全部为具体整数")

    # 形状推断
    print()
    print("  --- onnx.shape_inference ---")
    try:
        inferred = shape_inference.infer_shapes(m)
        print("    ✅ 推断成功（无致命错误）")
        print("    推断后的输入/输出：")
        for role, values in (("in", inferred.graph.input), ("out", inferred.graph.output)):
            for v in values:
                dims = []
                for d in v.type.tensor_type.shape.dim:
                    w = d.WhichOneof("value")
                    dims.append(getattr(d, w) if w else "?")
                print(f"      {role}  {v.name}  {dims}")
    except Exception as e:  # noqa: BLE001
        print(f"    ❌ 推断失败: {type(e).__name__}: {e}")
        ok = False

    print()
    print("  --- onnx.checker ---")
    try:
        onnx.checker.check_model(str(model_path))
        print("    ✅ 通过")
    except Exception as e:  # noqa: BLE001
        print(f"    ❌ 失败: {e}")
        ok = False

    # 运行期能否接受动态形状
    print()
    print("  --- onnxruntime 实际加载 ---")
    try:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(model_path), sess_options=so,
                                 providers=["CPUExecutionProvider"])
        i = s.get_inputs()[0]
        o = s.get_outputs()[0]
        print(f"    ✅ 加载成功  输入 {i.name} shape={i.shape} type={i.type}")
        print(f"                输出 {o.name} shape={o.shape} type={o.type}")
        for sz in (256, 512):
            try:
                s.run([o.name], {i.name: np.zeros((1, sz, sz, 3), np.float32)})
                print(f"    ✅ {sz}×{sz} 推理通过（说明 ORT 接受动态形状）")
            except Exception as e:  # noqa: BLE001
                print(f"    ❌ {sz}×{sz} 推理失败: {type(e).__name__}: {str(e)[:80]}")
    except Exception as e:  # noqa: BLE001
        print(f"    ❌ 加载失败: {type(e).__name__}: {e}")
        ok = False

    print()
    print("=" * 78)
    print("结论")
    print("=" * 78)
    if ok:
        print("  模型本身没有「未设置维度」，但仍可能因 dim_param（符号名）被平台判为动态形状。")
    else:
        print("  ⚠️ 模型声明了符号化/未设置的维度，平台校验会报「输入/输出形状 null」。")
        print("  这是**声明层面的问题**，与 onnxruntime 能否运行无关。")
        print("  解决：把它静态化为具体整数（见下一个脚本 04_fix_static_shapes.py）。")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeCharacter.onnx")
    args = ap.parse_args()
    p = Path(args.model)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        print(f"[FAIL] 找不到 {p}")
        sys.exit(1)
    sys.exit(0 if analyze(p) else 2)


if __name__ == "__main__":
    main()
