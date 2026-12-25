"""11 针对平台的 ImageNet 归一化约定，烘焙"逆变换"进模型。

平台公布的图像预处理约定：
    1. 自动缩放到模型要求的尺寸（按 ONNX 输入维度探测）
    2. 除以 255
    3. ImageNet 标准化： (x - mean) / std
       mean = [0.485, 0.456, 0.406]   std = [0.229, 0.224, 0.225]
    4. 整理成 NCHW

而本模型（AnimeGANv3 / DTGAN）是用 **[-1,1]** 训练的，即期望 x_net = (p/255)*2 - 1。
两者不匹配，导致：

    平台送入 x_in = (p/255 - mean) / std
    模型把它当作 x_net 使用 → 增益偏高约 2.2 倍、三通道增益/偏移各不相同
    → 输出出现暖色偏移、R 通道过曝、B 通道死黑、饱和度爆表

本脚本在 ONNX 图入口插入**逐通道仿射逆变换**，把 x_in 还原成 x_net：

    x_net = x_in * a + b
    a_c = 2 * std_c / 255
    b_c = 2 * mean_c / 255 - 1

推导：
    平台： x_in = (p/255 - mean) / std          (逐元素，c 表示通道)
    反解： p/255 = x_in * std + mean
    期望： x_net = (p/255) * 2 - 1 = x_in * (2*std) + (2*mean - 1)
    还需要把 p/255 = p_raw/255 这一层算进去…… 但平台的第 2 步"除以 255"
    已经把原始像素变成 [0,1]，所以第 3 步里的 p 就是 [0,1]，无需再除。
    → a_c = 2 * std_c
      b_c = 2 * mean_c - 1

    逐通道数值（用上面的 mean/std）：
      R: a = 0.458,  b = -0.030
      G: a = 0.448,  b = -0.088
      B: a = 0.450,  b = -0.188

等等——这里要小心。上面推导用的是 [0,1] 域的 mean/std 直接相乘，
但在 ONNX 里我们拿到的 x_in 已经是 (p/255 - mean)/std，所以：

    x_in * (2*std_c) + (2*mean_c - 1)
      = ((p/255 - mean_c)/std_c) * 2*std_c + 2*mean_c - 1
      = 2*(p/255 - mean_c) + 2*mean_c - 1
      = 2*(p/255) - 1                              ✅ 正是模型期望的

所以逆变换系数就是：
    a_c = 2 * std_c
    b_c = 2 * mean_c - 1

输出端再按平台约定把网络的 [-1,1] 映射成 [0,255]：
    out = (y + 1) * 127.5

用法：
    python Anime_v3/scripts/11_bake_imagenet_inverse.py --model models/AnimeCharacter.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# 平台公布的 ImageNet 统计量
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def dims_of(vi):
    return [getattr(d, d.WhichOneof("value")) if d.WhichOneof("value") else "?"
            for d in vi.type.tensor_type.shape.dim]


def bake(model_path: Path, out_path: Path, dry_run: bool = False) -> bool:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(model_path))
    g = m.graph

    in_dt = g.input[0].type.tensor_type.elem_type
    out_dt = g.output[0].type.tensor_type.elem_type
    shape = dims_of(g.input[0])
    if len(shape) != 4:
        print(f"  ❌ 输入不是 4 维: {shape}")
        return False

    # 逆变换系数
    a = (2.0 * IMAGENET_STD).astype(np.float32)          # 逐通道缩放
    b = (2.0 * IMAGENET_MEAN - 1.0).astype(np.float32)   # 逐通道偏移

    print("=" * 78)
    print(f"烘焙 ImageNet 逆变换：{model_path.name} -> {out_path.name}")
    print("=" * 78)
    print(f"  输入形状 {shape}")
    print("  逆变换 x_net = x_in * a + b  （逐通道）")
    print(f"    a = 2*std  = {a.tolist()}")
    print(f"    b = 2*mean-1 = {b.tolist()}")
    print(f"  改前 in  {g.input[0].name!r} {dims_of(g.input[0])}")
    print(f"  改前 out {g.output[0].name!r} {dims_of(g.output[0])}")

    old_in = g.input[0].name
    old_out = g.output[0].name

    # 入口：把 old_in 的引用改为 pre_out
    for node in g.node:
        for i, n in enumerate(node.input):
            if n == old_in:
                node.input[i] = "inv_out"
    # 出口改名（先删输出声明避免冲突）
    del g.output[:]
    for node in g.node:
        for i, n in enumerate(node.output):
            if n == old_out:
                node.output[i] = "core_out"

    def init(name, arr):
        g.initializer.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name=name))

    init("inv_a", a.reshape(1, 3, 1, 1))
    init("inv_b", b.reshape(1, 3, 1, 1))
    init("ONE", 1.0)
    init("POST_SCALE", 127.5)     # (y+1)*127.5 -> [0,255]

    n_mul = helper.make_node("Mul", ["input", "inv_a"], ["inv_mul"], name="inv_mul")
    n_add = helper.make_node("Add", ["inv_mul", "inv_b"], ["inv_out"], name="inv_add")
    n_p1 = helper.make_node("Add", ["core_out", "ONE"], ["post_add"], name="post_add")
    n_ps = helper.make_node("Mul", ["post_add", "POST_SCALE"], ["output"], name="post_mul")

    g.node.insert(0, n_add)
    g.node.insert(0, n_mul)
    g.node.append(n_p1)
    g.node.append(n_ps)

    del g.input[:]
    g.input.append(helper.make_tensor_value_info("input", in_dt, shape))
    g.output.append(helper.make_tensor_value_info("output", out_dt, shape))

    reserved = {"input", "output", "inv_mul", "inv_out", "core_out", "post_add",
                "inv_a", "inv_b", "ONE", "POST_SCALE"}
    keep = [vi for vi in g.value_info if vi.name not in reserved]
    del g.value_info[:]
    g.value_info.extend(keep)

    print(f"  改后 in  {g.input[0].name!r} {dims_of(g.input[0])}")
    print(f"  改后 out {g.output[0].name!r} {dims_of(g.output[0])}")

    try:
        onnx.checker.check_model(m)
        print("  onnx.checker：✅ 通过")
    except Exception as e:  # noqa: BLE001
        print(f"  onnx.checker：❌ {e}")
        return False

    if dry_run:
        print("  （dry-run）")
        return True

    onnx.save(m, str(out_path))
    print(f"  已保存：{out_path}  ({out_path.stat().st_size/1024/1024:.2f} MB)")

    # ---- 模拟平台完整链路做验证：p -> ImageNet 归一化 -> 模型 ----
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        i, o = s.get_inputs()[0], s.get_outputs()[0]
        size = shape[2] if isinstance(shape[2], int) else 512

        # 造一张有内容的测试图（彩色渐变，避免纯色导致统计无意义）
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        p = np.stack([xx, yy, 1 - xx], axis=2)                     # [0,1] HWC
        p_nchw = p.transpose(2, 0, 1)[None]                        # NCHW [0,1]

        # 复现平台预处理
        x_plat = (p_nchw - IMAGENET_MEAN.reshape(1, 3, 1, 1)) / IMAGENET_STD.reshape(1, 3, 1, 1)
        y = s.run([o.name], {i.name: x_plat.astype(np.float32)})[0]

        print()
        print("  --- 模拟平台链路验证 ---")
        print(f"  平台送入模型前 x 的范围 [{x_plat.min():+.3f}, {x_plat.max():+.3f}]  "
              f"（模型期望 [-1,1]，逆变换会把它还原）")
        print(f"  模型输出范围 [{y.min():.3f}, {y.max():.3f}]  均值 {y.mean():.2f}")
        if y.min() >= -0.5 and y.max() <= 255.5:
            print("  ✅ 输出落在 [0,255]，符合平台出图约定期望")
        else:
            print("  ⚠️ 输出超出 [0,255]，需检查")

        # 与"正确路径"比较（原模型是 NHWC，注意转置）
        core = ort.InferenceSession(str(ROOT / "models/AnimeGANv3_large_Ghibli_c1_e299.onnx"),
                                    sess_options=so, providers=["CPUExecutionProvider"])
        x_net = (p_nchw * 2.0 - 1.0)                  # NCHW, 模型期望值域
        x_net_nhwc = x_net.transpose(0, 2, 3, 1)      # 原模型要 NHWC
        yc = core.run([core.get_outputs()[0].name], {core.get_inputs()[0].name: x_net_nhwc})[0]
        # 原模型输出是 NHWC，转成 NCHW 才能和烘焙版（NCHW）比较
        yc_nchw = yc.transpose(0, 3, 1, 2)
        ref = np.clip((yc_nchw + 1.0) * 127.5, 0, 255)
        d = np.abs(ref - y)
        print(f"  参考(正确路径)输出范围 [{ref.min():.3f}, {ref.max():.3f}]")
        print(f"  与「正确路径」的最大差 {d.max():.3e}  平均差 {d.mean():.3e}")
        if d.max() < 1.0:
            print("  ✅ 与正确路径等价 —— 逆变换正确")
            return True
        print("  ⚠️ 与正确路径存在差异")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 验证失败：{type(e).__name__}: {str(e)[:140]}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--suffix", default="imnet")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = []
    if args.model:
        q = Path(args.model)
        targets = [q if q.is_absolute() else ROOT / q]
    else:
        for n in ("AnimeCharacter.onnx", "AnimeCharacter_nchw768.onnx"):
            p = ROOT / "models" / n
            if p.exists():
                targets.append(p)

    if not targets:
        print("[FAIL] 找不到可用模型")
        sys.exit(1)

    ok = True
    for src in targets:
        size = "512" if "768" not in src.name else "768"
        dst = src.parent / f"{src.stem}_{args.suffix}{size}.onnx"
        ok = bake(src, dst, args.dry_run) and ok
        print()
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
