"""05 把 NHWC 接口的 ONNX 包装成标准 NCHW 接口。

背景：
  AnimeGANv3 由 tf2onnx 从 TensorFlow 导出，输入/输出都是 **NHWC** [1,H,W,3]。
  很多部署平台/校验器按 PyTorch 习惯假定 **NCHW** [1,3,H,W]，
  上传后推理会报：
      [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: input
      for the following indices index: 1 Got: 3 Expected: 512

做法（不碰原图内部，只在两端加转置）：
      新input [1,3,H,W] --Transpose(0,2,3,1)--> [1,H,W,3] --> 原图(含 Shape/Reshape) --> [1,H,W,3]
                                                                      --Transpose(0,3,1,2)--> 新output [1,3,H,W]

  这样原图内部所有 NHWC 假设都不变，等价性可逐元素验证。

用法：
    python Anime_v3/scripts/05_wrap_nchw.py --model models/AnimeCharacter.onnx --size 512
    python Anime_v3/scripts/05_wrap_nchw.py --model models/AnimeCharacter.onnx --size 512 768
    python Anime_v3/scripts/05_wrap_nchw.py --model models/AnimeCharacter.onnx --size 512 --value-range 0-255
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def show(vi, title):
    dims = []
    for d in vi.type.tensor_type.shape.dim:
        w = d.WhichOneof("value")
        dims.append(getattr(d, w) if w else "?")
    print(f"  {title} {vi.name}  {dims}")


def is_nhwc(vi) -> bool:
    dims = vi.type.tensor_type.shape.dim
    if len(dims) != 4:
        return False
    w = dims[3].WhichOneof("value")
    return w == "dim_value" and dims[3].dim_value == 3


def wrap(model_path: Path, size: int, out_path: Path, dry_run: bool = False) -> bool:
    import onnx
    from onnx import TensorProto, helper

    m = onnx.load(str(model_path))
    g = m.graph

    print("=" * 78)
    print(f"NCHW 包装：{model_path.name} -> {out_path.name}  ({size}×{size})")
    print("=" * 78)
    show(g.input[0], "改前输入：")
    show(g.output[0], "改前输出：")

    if not is_nhwc(g.input[0]):
        print("  ⚠️ 输入末维不是 3，可能已经是 NCHW，跳过包装")
        return False

    old_in = g.input[0].name
    old_out = g.output[0].name
    in_dtype = g.input[0].type.tensor_type.elem_type
    out_dtype = g.output[0].type.tensor_type.elem_type

    tin = "nchw_in_transpose"

    # 1) 入口转置：NCHW -> NHWC
    n_in = helper.make_node(
        "Transpose", inputs=[old_in], outputs=[tin], perm=[0, 2, 3, 1], name="nchw_to_nhwc"
    )
    # 2) 出口转置在下面构造（需要先把图输出改名）

    # 让原图内部节点读取转置后的输入名
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == old_in:
                node.input[i] = tin
    for node in g.node:
        for i, name in enumerate(node.output):
            if name == old_in:
                node.output[i] = tin

    # 关键：直接把**图输出**改名，再全图重写引用。
    # 不要"找产出 old_out 的节点"——该模型里有多个 Transpose，按名字匹配容易改错（踩过）。
    del g.output[:]                       # 先移除输出声明，避免重名冲突
    for node in g.node:
        for i, name in enumerate(node.output):
            if name == old_out:
                node.output[i] = "nchw_src"

    n_out = helper.make_node(
        "Transpose", inputs=["nchw_src"], outputs=["output"], perm=[0, 3, 1, 2], name="nhwc_to_nchw"
    )

    g.node.insert(0, n_in)
    g.node.append(n_out)

    # 重建输入/输出声明为 NCHW
    new_in = helper.make_tensor_value_info("input", in_dtype, [1, 3, size, size])
    new_out = helper.make_tensor_value_info("output", out_dtype, [1, 3, size, size])
    del g.input[:]
    g.input.append(new_in)
    del g.output[:]
    g.output.append(new_out)

    # 清理悬空的 value_info（避免与新的输入/输出名冲突）
    reserved = {"input", "output", tin, "nchw_src", "nchw_out"}
    keep = [vi for vi in g.value_info if vi.name not in reserved]
    del g.value_info[:]
    g.value_info.extend(keep)

    show(g.input[0], "改后输入：")
    show(g.output[0], "改后输出：")

    # 每步都做校验
    try:
        onnx.checker.check_model(m)
        print("  onnx.checker：✅ 通过")
    except Exception as e:  # noqa: BLE001
        print(f"  onnx.checker：❌ {e}")
        return False

    from onnx import shape_inference
    try:
        inf = shape_inference.infer_shapes(m)
        print("  形状推断：✅ 通过")
        show(inf.graph.input[0], "  推断输入：")
        show(inf.graph.output[0], "  推断输出：")
    except Exception as e:  # noqa: BLE001
        print(f"  形状推断：⚠️ {type(e).__name__}: {e}")

    if dry_run:
        print("  （dry-run，不写文件）")
        return True

    onnx.save(m, str(out_path))
    print(f"  已保存：{out_path}  ({out_path.stat().st_size/1024/1024:.2f} MB)")

    # 实测 NCHW 输入
    try:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        i, o = s.get_inputs()[0], s.get_outputs()[0]
        print(f"  ORT 输入 shape={i.shape}  输出 shape={o.shape}")
        x = np.zeros((1, 3, size, size), np.float32)
        y = s.run([o.name], {i.name: x})[0]
        print(f"  ✅ NCHW [1,3,{size},{size}] 推理通过，输出 shape={y.shape}")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ 推理验证失败：{type(e).__name__}: {str(e)[:140]}")
        return False
    return True


def verify_equivalence(src: Path, wrapped: Path, size: int) -> None:
    """逐元素对比：原模型(NHWC) 与 包装后(NCHW) 的输出是否等价。"""
    import numpy as np
    import onnxruntime as ort

    print()
    print("=" * 78)
    print("等价性验证（原 NHWC 模型 vs 包装后 NCHW 模型）")
    print("=" * 78)
    so = ort.SessionOptions()
    so.log_severity_level = 3

    a = ort.InferenceSession(str(src), sess_options=so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(wrapped), sess_options=so, providers=["CPUExecutionProvider"])

    x = (np.random.RandomState(0).rand(1, size, size, 3).astype(np.float32) * 2 - 1)   # NHWC
    ya = a.run([a.get_outputs()[0].name], {a.get_inputs()[0].name: x})[0]
    yb = b.run([b.get_outputs()[0].name], {b.get_inputs()[0].name: x.transpose(0, 3, 1, 2)})[0]
    print(f"  原模型输出 {ya.shape}   包装后输出 {yb.shape}")

    # 把 NHWC 输出转成 NCHW 后比较
    ya_nchw = ya.transpose(0, 3, 1, 2)
    d = np.abs(ya_nchw - yb)
    print(f"  原模型(NHWC) 输出 {ya.shape}  -> 转 NCHW {ya_nchw.shape}")
    print(f"  包装后(NCHW) 输出 {yb.shape}")
    print(f"  最大绝对差 {d.max():.3e}   平均绝对差 {d.mean():.3e}")
    if d.max() < 1e-5:
        print("  ✅ 数值等价")
    else:
        print("  ⚠️ 存在差异，请检查")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeCharacter.onnx")
    ap.add_argument("--size", type=int, nargs="+", default=[512])
    ap.add_argument("--suffix", default="nchw")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    src = Path(args.model)
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        print(f"[FAIL] 找不到 {src}")
        sys.exit(1)

    ok = True
    for size in args.size:
        dst = src.parent / f"{src.stem}_{args.suffix}{size}.onnx"
        r = wrap(src, size, dst, args.dry_run)
        ok = ok and r
        if r and not args.dry_run and not args.no_verify:
            verify_equivalence(src, dst, size)
        print()
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
