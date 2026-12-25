"""06 把预处理/后处理烘焙进 ONNX 图，产出"免配置"模型。

问题（实测推断）：
  原模型期望输入值域 **[-1, 1]**（= (pixel-127.5)/127.5）。
  但部署平台通常按图片惯例喂 **[0, 1]**（或 [0,255]）。
  于是模型把 0~1 当成 -1~-0.992 处理，末端 Tanh 输出恒为 -1，
  还原后 (y+1)*127.5 = 0 → **全黑图**。

做法：在 DTGAN 图外面再包两层算子，把值域换算也放进模型：

  NCHW 输入 [0,1]
      └─ Mul(x,2) ─ Sub(·,1) ─────────────► 网络([-1,1] 语义)
                                              └─ Add(y,1) ─ Mul(·,0.5) ─► NCHW 输出 [0,1]

  这样平台**不需要知道任何归一化配置**，喂它就是喂图片。

  注意：该模型末端是 Tanh，输出恒在 [-1,1]，所以 y*0.5+0.5 必然落在 [0,1]，
  不会溢出。若平台按 [0,1] 直接乘 255 出图，结果就是正确的。

用法：
    python Anime_v3/scripts/06_bake_normalization.py --model models/AnimeCharacter_nchw512.onnx
    # 生成全部 4 种组合
    python Anime_v3/scripts/06_bake_normalization.py --model models/AnimeCharacter_nchw512.onnx --both
    # 平台若按 [0,255] 喂（不除 255）
    python Anime_v3/scripts/06_bake_normalization.py --model models/AnimeCharacter_nchw512.onnx --in-range 0-255
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 输入约定 -> (前置缩放, 前置偏移)，实现 x_out = x*a + b，把平台值域映射到 [-1,1]
IN_MAP = {
    "0-1": (2.0, -1.0),             # [0,1]   -> [-1,1]
    "0-255": (2.0 / 255.0, -1.0),   # [0,255] -> [-1,1]
}
# 输出约定 -> 缩放系数 a，实现输出 = (y + 1) * a
#   y 是网络末端 Tanh 的输出，范围 [-1,1]
#   a = 0.5   -> 输出 [0,1]
#   a = 127.5 -> 输出 [0,255]
#
# ⚠️ 不要写成 y*a + b 的通用仿射：早期版本用 (post_a=0.5, post_b=0.5) 得到
#   y*0.5+0.5 = (y+1)*0.5，形式上等价，但当 post_a 被误设为 0.5 同时
#   post_b 也被设成 0.5 之外的组合时会静默压错值域（本项目踩过，
#   输出被压成 [-0.25, 0.72]，平台出图全黑）。
#   固定成「先 +1 再乘 a」两步，语义唯一，不易出错。
OUT_SCALE = {
    "0-1": 0.5,          # [-1,1] -> [0,1]
    "0-255": 127.5,      # [-1,1] -> [0,255]
}
BAKE_KEYS = ("pre_a", "pre_b", "ONE", "post_scale")


def has_bake(g) -> bool:
    """检测是否已被本脚本烘焙过（避免叠加烘焙导致数值翻倍/溢出）。"""
    names = {i.name for i in g.initializer}
    return all(k in names for k in BAKE_KEYS) or "pre_out" in {n for node in g.node for n in node.output}


def strip_bake(g) -> None:
    """把上一次烘焙加的外层算子摘掉：input -> pre_out 直连、core_out -> output 直连。"""
    import onnx
    from onnx import helper

    print("  ⚠️ 检测到已有烘焙层，先剥离再重新烘焙")
    drop = {"pre_mul", "pre_add", "post_add", "post_mul"}
    keep_nodes = []
    for n in g.node:
        if n.name in drop:
            continue
        for i, nm in enumerate(n.input):
            if nm == "pre_out":
                n.input[i] = "input"
            elif nm == "core_out":
                n.input[i] = "output"
        keep_nodes.append(n)
    del g.node[:]
    g.node.extend(keep_nodes)
    keep_ini = [i for i in g.initializer if i.name not in BAKE_KEYS]
    del g.initializer[:]
    g.initializer.extend(keep_ini)


def dims_of(vi):
    out = []
    for d in vi.type.tensor_type.shape.dim:
        w = d.WhichOneof("value")
        out.append(getattr(d, w) if w else "?")
    return out


def bake(model_path: Path, in_range: str, out_range: str, out_path: Path,
         dry_run: bool = False) -> bool:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np

    m = onnx.load(str(model_path))
    g = m.graph

    in_dt = g.input[0].type.tensor_type.elem_type
    out_dt = g.output[0].type.tensor_type.elem_type
    shape = dims_of(g.input[0])
    if len(shape) != 4:
        print(f"  ❌ 输入不是 4 维：{shape}")
        return False
    print("=" * 78)
    print(f"烘焙归一化：{model_path.name} -> {out_path.name}")
    print(f"  输入约定 {in_range}  输出约定 {out_range}")
    print(f"  形状 {shape}")
    print("=" * 78)

    # 防叠加：已有烘焙层就先剥离，否则两次烘焙会把值域翻倍
    if has_bake(g):
        strip_bake(g)

    print(f"  改前 in  {g.input[0].name!r} {dims_of(g.input[0])}")
    print(f"  改前 out {g.output[0].name!r} {dims_of(g.output[0])}")

    old_in = g.input[0].name
    old_out = g.output[0].name

    ia, ib = IN_MAP[in_range]
    os_ = OUT_SCALE[out_range]

    def const(name, value):
        g.initializer.append(
            numpy_helper.from_array(np.array(value, dtype=np.float32), name=name)
        )

    # 入口：把 old_in 的引用改为内部张量 pre_out
    for node in g.node:
        for i, n in enumerate(node.input):
            if n == old_in:
                node.input[i] = "pre_out"
    # 出口：把产出 old_out 的节点改名（先删输出声明避免冲突）
    del g.output[:]
    for node in g.node:
        for i, n in enumerate(node.output):
            if n == old_out:
                node.output[i] = "core_out"

    const("pre_a", ia)
    const("pre_b", ib)
    const("ONE", 1.0)
    const("post_scale", os_)

    n_mul = helper.make_node("Mul", ["input", "pre_a"], ["pre_mul"], name="pre_mul")
    n_sub = helper.make_node("Add", ["pre_mul", "pre_b"], ["pre_out"], name="pre_add")
    # 后处理按 (y + 1) * a 组合：先加 1，再乘缩放系数
    n_add = helper.make_node("Add", ["core_out", "ONE"], ["post_add"], name="post_add")
    n_mul2 = helper.make_node("Mul", ["post_add", "post_scale"], ["output"], name="post_mul")

    g.node.insert(0, n_sub)
    g.node.insert(0, n_mul)
    g.node.append(n_add)
    g.node.append(n_mul2)

    del g.input[:]
    g.input.append(helper.make_tensor_value_info("input", in_dt, shape))
    g.output.append(helper.make_tensor_value_info("output", out_dt, shape))

    reserved = {"input", "output", "pre_mul", "pre_out", "core_out", "post_add",
                "pre_a", "pre_b", "ONE", "post_scale"}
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

    # 实测：喂 [0,1] 或 [0,255]，看输出的均值/范围是否符合预期
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        i, o = s.get_inputs()[0], s.get_outputs()[0]
        n, c, h, w = (d if isinstance(d, int) else 1 for d in o.shape) if len(o.shape) == 4 else (1, 3, 512, 512)
        if in_range == "0-1":
            x = (np.random.RandomState(0).rand(1, 3, h, w).astype(np.float32))
        else:
            x = (np.random.RandomState(0).rand(1, 3, h, w).astype(np.float32) * 255)
        y = s.run([o.name], {i.name: x})[0]
        print(f"  实测：输入范围 [{x.min():.2f}, {x.max():.2f}] -> "
              f"输出范围 [{y.min():.3f}, {y.max():.3f}]  均值 {y.mean():.4f}")
        exp_lo, exp_hi = (0.0, 1.0) if out_range == "0-1" else (0.0, 255.0)
        if y.min() >= exp_lo - 1e-4 and y.max() <= exp_hi + 1e-4:
            print(f"  ✅ 输出落在预期区间 [{exp_lo}, {exp_hi}]")
        else:
            print(f"  ⚠️ 输出超出预期区间 [{exp_lo}, {exp_hi}]，请检查")
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 实测失败：{type(e).__name__}: {str(e)[:120]}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="默认自动选：优先 AnimeCharacter_nchw512.onnx，否则 AnimeCharacter.onnx")
    ap.add_argument("--in-range", default="0-1", choices=list(IN_MAP))
    ap.add_argument("--out-range", default="0-1", choices=list(OUT_SCALE))
    ap.add_argument("--both", action="store_true",
                    help="生成 4 种组合：in{0-1,0-255} × out{0-1,0-255}")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.model:
        src = Path(args.model)
        if not src.is_absolute():
            src = ROOT / src
    else:
        cands = [ROOT / "models/AnimeCharacter_nchw512.onnx",
                 ROOT / "models/AnimeCharacter.onnx",
                 ROOT / "models/AnimeCharacter_nchw768.onnx"]
        src = next((c for c in cands if c.exists()), cands[0])
        print(f"自动选择输入模型：{src.name}")

    if not src.exists():
        print(f"[FAIL] 找不到 {src}")
        print("  可用模型：")
        for p in sorted((ROOT / "models").glob("*.onnx")):
            print(f"    {p.name}")
        sys.exit(1)

    combos = ([(i, o) for i in IN_MAP for o in OUT_SCALE] if args.both
              else [(args.in_range, args.out_range)])
    ok = True
    for in_r, out_r in combos:
        tag = f"in{in_r.replace('-', '')}_out{out_r.replace('-', '')}"
        dst = src.parent / f"{src.stem}_{tag}.onnx"
        ok = bake(src, in_r, out_r, dst, args.dry_run) and ok
        print()
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
