"""09 生成"输入探测"模型：把平台实际喂进来的张量特征原样吐出来。

为什么需要：
  平台版模型与原模型已实测**逐像素等价**（最大差 1），所以效果变差的原因不在模型，
  而在**平台喂进去的数据**。但我们看不到平台内部做了什么预处理。
  那就让模型自己把收到的数据"报告"出来。

原理：
  平台会把输入图片固定成 512×512 的那张图。任意非纯色图缩放到 512×512 后，
  其**四角像素**必然是不同的。于是：
    输出通道 0 = 收到张量在 (0,0) 的 R 值（复制满图）
    输出通道 1 = 收到张量在 (0,511) 的 R 值
    输出通道 2 = 收到张量在 (511,0) 的 R 值
  再配一张：
    输出全通道 = 收到张量的全局均值
  从这些"指纹"就能反推平台的预处理约定：
    · 值域是 [0,1] 还是 [0,255]（看数值量级）
    · 布局是 NCHW 还是 NHWC（看角点是否呈通道相关特征）
    · 是否做了 letterbox（四角是否接近同一个灰值）
    · 通道顺序是否被调换（GBR/RGB）

用法：
    python Anime_v3/scripts/09_make_input_probe.py --size 512
    # 生成两个探测模型：
    #   probe_corners.onnx  —— 输出四角像素
    #   probe_stats.onnx    —— 输出全局均值+极值
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_corners(size: int, layout: str, out: Path) -> bool:
    """把四个角点的**完整 RGB** 平铺到 12 个通道上，复制满图。

    输出布局（12 通道）：[TL.R TL.G TL.B | TR.R TR.G TR.B | BL.* | BR.*]
    这样不仅能看值域，还能看通道顺序是否被调换（RGB vs BGR）。
    """
    import onnx
    from onnx import TensorProto, helper

    def corner(tag, h, w):
        return [
            helper.make_node("Slice", ["input", f"{tag}_s", f"{tag}_e", "axes_hw"],
                             [f"px_{tag}"], name=f"px_{tag}"),
            helper.make_node("Reshape", [f"px_{tag}", "shp_3"], [f"c_{tag}"], name=f"c_{tag}"),
        ]

    nodes = []
    for tag, h, w in (("tl", 0, 0), ("tr", 0, size - 1), ("bl", size - 1, 0), ("br", size - 1, size - 1)):
        nodes += [
            helper.make_node("Slice", ["input", f"{tag}_s", f"{tag}_e", "axes_hw"],
                             [f"px_{tag}"], name=f"px_{tag}"),
            helper.make_node("Reshape", [f"px_{tag}", "shp_3"], [f"c_{tag}"], name=f"c_{tag}"),
        ]
    nodes += [
        helper.make_node("Concat", ["c_tl", "c_tr", "c_bl", "c_br"], ["quad"], name="quad", axis=1),
        # 把 (1,12,1,1) 铺满成 (1,12,H,W)：
        #   Reshape -> (1,12,1,1,1)
        #   Expand  -> (1,12,H,W,1)   ← 尺寸为 1 的维才能广播，所以额外加一个尾维
        #   Reshape -> (1,12,H,W)
        # 直接用 Expand 到 (1,12,H,W) 会报 ShapeInferenceError；
        # 用 Pad 则要求 rank 与 pads 数量严格对应，容易出错。
        helper.make_node("Reshape", ["quad", "shp5"], ["q5"], name="q5"),
        helper.make_node("Expand", ["q5", "shp_hw1"], ["qexp"], name="qexp"),
        helper.make_node("Reshape", ["qexp", "shp_out"], ["output"], name="flatten"),
    ]

    inits = [
        helper.make_tensor("axes_hw", TensorProto.INT64, [2], [2, 3]),
        helper.make_tensor("shp_3", TensorProto.INT64, [2], [1, 3]),
        helper.make_tensor("shp5", TensorProto.INT64, [5], [1, 12, 1, 1, 1]),
        helper.make_tensor("shp_hw1", TensorProto.INT64, [5], [1, 12, size, size, 1]),
        helper.make_tensor("shp_out", TensorProto.INT64, [4], [1, 12, size, size]),
    ]
    for tag, h, w in (("tl", 0, 0), ("tr", 0, size - 1), ("bl", size - 1, 0), ("br", size - 1, size - 1)):
        inits += [
            helper.make_tensor(f"{tag}_s", TensorProto.INT64, [2], [h, w]),
            helper.make_tensor(f"{tag}_e", TensorProto.INT64, [2], [h + 1, w + 1]),
        ]

    g = helper.make_graph(
        nodes, "probe_corners",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 12, size, size])],
        inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    try:
        onnx.checker.check_model(m)
    except Exception as e:  # noqa: BLE001
        print(f"  checker 失败: {e}")
        return False
    onnx.save(m, str(out))
    print(f"  已生成 {out.name}  ({out.stat().st_size/1024:.1f} KB)")
    return True


def build_stats(size: int, out: Path) -> bool:
    """输出 = 全局均值/最大/最小（放在 3 个通道上），复制满图。"""
    import onnx
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], name="mean", keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["x"], name="max", keepdims=1),
        helper.make_node("ReduceMin", ["input"], ["n"], name="min", keepdims=1),
        helper.make_node("Concat", ["m", "x", "n"], ["stats"], name="cat", axis=1),
        helper.make_node("Reshape", ["stats", "shp5"], ["q5"], name="q5"),
        helper.make_node("Expand", ["q5", "shp_hw1"], ["qexp"], name="qexp"),
        helper.make_node("Reshape", ["qexp", "shp_out"], ["output"], name="flatten"),
    ]
    inits = [
        helper.make_tensor("shp5", TensorProto.INT64, [5], [1, 3, 1, 1, 1]),
        helper.make_tensor("shp_hw1", TensorProto.INT64, [5], [1, 3, size, size, 1]),
        helper.make_tensor("shp_out", TensorProto.INT64, [4], [1, 3, size, size]),
    ]
    g = helper.make_graph(
        nodes, "probe_stats",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, size, size])],
        inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    try:
        onnx.checker.check_model(m)
    except Exception as e:  # noqa: BLE001
        print(f"  checker 失败: {e}")
        return False
    onnx.save(m, str(out))
    print(f"  已生成 {out.name}  ({out.stat().st_size/1024:.1f} KB)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--layout", default="nchw", choices=["nchw"])
    args = ap.parse_args()

    outdir = ROOT / "models"
    print("=" * 78)
    print(f"生成输入探测模型（{args.size}×{args.size}, {args.layout.upper()}）")
    print("=" * 78)
    ok = build_corners(args.size, args.layout, outdir / "probe_corners.onnx")
    ok = build_stats(args.size, outdir / "probe_stats.onnx") and ok
    print()
    print("用法：把 probe_corners.onnx 传到平台，看输出图的四个通道值，按下表解读：")
    print("  ┌────────────────────────┬──────────────────────────────────────────┐")
    print("  │ 观察到的现象            │ 结论                                      │")
    print("  ├────────────────────────┼──────────────────────────────────────────┤")
    print("  │ 数值都在 0~1 之间       │ 平台喂的是 [0,1]                          │")
    print("  │ 数值都在 0~255 之间     │ 平台喂的是 [0,255]                        │")
    print("  │ 数值在 -1~1 之间        │ 平台喂的是 [-1,1]（已经归一化过）          │")
    print("  │ 四个通道值几乎相同      │ 平台做了 letterbox（四角都是填充的灰边）   │")
    print("  │ 四个通道值差异明显      │ 平台是直接 resize 铺满（四角是真实图像内容）│")
    print("  │ 数值出现 NaN/Inf        │ 平台预处理异常，这会导致出黑图              │")
    print("  └────────────────────────┴──────────────────────────────────────────┘")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
