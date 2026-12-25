"""04 把 ONNX 的动态（符号化）维度固化成具体整数，以便上传到校验严格的平台。

问题：
  tf2onnx 导出的模型把 H/W 写成符号名（dim_param，如 'unk__1037'），
  很多模型托管平台（如 tinylightai.com）在校验时读不到具体整数，
  会提示「探测到输入形状 null / 输出形状 null」而拒绝上传。
  实测该模型 onnx.checker 通过、onnxruntime 也能跑 256/512，
  所以这纯粹是**声明层面**的问题。

做法：
  把 input/output 的每个 dim_param 直接改成 dim_value（整数）。
  图内部的 Shape/Reshape 仍按张量实际尺寸工作，所以功能不变，
  但模型从此**只接受该固定尺寸**的输入 —— 这正是平台校验想要的。

用法：
    # 生成 512×512 的静态版（推荐）
    python Anime_v3/scripts/04_fix_static_shapes.py --model models/AnimeCharacter.onnx --size 512

    # 一次生成多个尺寸
    python Anime_v3/scripts/04_fix_static_shapes.py --model models/AnimeCharacter.onnx --size 512 768

    # 同时把输入/输出名也改成常见的 input/output（有些平台按名字识别）
    python Anime_v3/scripts/04_fix_static_shapes.py --model models/AnimeCharacter.onnx --size 512 --rename-io

    # 只预览不写文件
    python Anime_v3/scripts/04_fix_static_shapes.py --model models/AnimeCharacter.onnx --size 512 --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def show(vals, title):
    print(f"  {title}")
    for v in vals:
        dims = []
        for d in v.type.tensor_type.shape.dim:
            w = d.WhichOneof("value")
            dims.append(getattr(d, w) if w else "?")
        print(f"    {v.name}  {dims}")


def fix(model_path: Path, size: int, out_path: Path, rename_io: bool,
        batch: int = 1, dry_run: bool = False) -> bool:
    import onnx

    m = onnx.load(str(model_path))
    g = m.graph

    print("=" * 78)
    print(f"静态化：{model_path.name}  ->  {out_path.name}   ({size}×{size})")
    print("=" * 78)
    show(g.input, "改前 输入：")
    show(g.output, "改前 输出：")

    # 输入是 NHWC：末维为 3 则按 [N,H,W,3] 填；否则按 NCHW [N,3,H,W]
    def fill(value_info, is_input: bool):
        tt = value_info.type.tensor_type
        dims = list(tt.shape.dim)
        last = dims[-1].dim_value if dims[-1].WhichOneof("value") == "dim_value" else None
        nhwc = (last == 3)
        new_vals = [batch, size, size, 3] if nhwc else [batch, 3, size, size]
        # 逐个覆写：清掉 dim_param，写入 dim_value
        for i, d in enumerate(dims):
            if i < len(new_vals):
                d.ClearField("dim_param")
                d.dim_value = new_vals[i]
        return new_vals, ("NHWC" if nhwc else "NCHW")

    in_vals, layout_in = fill(g.input[0], True)
    out_vals, layout_out = fill(g.output[0], False)
    print(f"  布局判定：输入 {layout_in} / 输出 {layout_out}")
    print(f"  写入输入 dim_value = {in_vals}")
    print(f"  写入输出 dim_value = {out_vals}")

    if rename_io:
        old_in, old_out = g.input[0].name, g.output[0].name
        # 必须同时改掉所有引用这两个名字的节点，否则图会断
        for node in g.node:
            for i, name in enumerate(node.input):
                if name == old_in:
                    node.input[i] = "input"
            for i, name in enumerate(node.output):
                if name == old_out:
                    node.output[i] = "output"
        g.input[0].name = "input"
        g.output[0].name = "output"
        print(f"  重命名 IO：{old_in!r} -> 'input'，{old_out!r} -> 'output'")

    show(g.input, "改后 输入：")
    show(g.output, "改后 输出：")

    # 校验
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
        show(inf.graph.input, "  推断输入：")
        show(inf.graph.output, "  推断输出：")
    except Exception as e:  # noqa: BLE001
        print(f"  形状推断：⚠️ {type(e).__name__}: {e}")

    if dry_run:
        print("  （dry-run，不写文件）")
        return True

    onnx.save(m, str(out_path))
    print(f"  已保存：{out_path}  ({out_path.stat().st_size/1024/1024:.2f} MB)")

    # 用 onnxruntime 实测该固定尺寸能否推理
    try:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        i, o = s.get_inputs()[0], s.get_outputs()[0]
        print(f"  ORT 读到的输入 shape = {i.shape}")
        print(f"  ORT 读到的输出 shape = {o.shape}")
        s.run([o.name], {i.name: np.zeros((1, size, size, 3), np.float32)})
        print(f"  ✅ {size}×{size} 实际推理通过")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ 推理验证失败：{type(e).__name__}: {str(e)[:120]}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeCharacter.onnx")
    ap.add_argument("--size", type=int, nargs="+", default=[512],
                    help="要固化的边长（可给多个）")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--rename-io", action="store_true", help="把输入/输出重命名为 input/output")
    ap.add_argument("--suffix", default="static", help="输出文件名后缀")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.model)
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        print(f"[FAIL] 找不到 {src}")
        sys.exit(1)

    all_ok = True
    for size in args.size:
        name = f"{src.stem}_{args.suffix}{size}.onnx"
        if args.rename_io:
            name = f"{src.stem}_{args.suffix}{size}_io.onnx"
        dst = src.parent / name
        ok = fix(src, size, dst, args.rename_io, args.batch, args.dry_run)
        all_ok = all_ok and ok
        print()
    sys.exit(0 if all_ok else 2)


if __name__ == "__main__":
    main()
