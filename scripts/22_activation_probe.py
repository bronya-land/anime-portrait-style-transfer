"""22 模型内部探针：把关键中间层临时加为输出，量「激活值域 + 稀疏度 + 色彩增益」。

回答三个"介绍模型"时绕不开的问题：
  1. 逆变换之后 `[-1,1]` 约定到位了吗？各层激活值域大致是多少（有没有爆掉）？
  2. 瓶颈块/解码器的激活稀疏度如何（LeakyReLU 斜率 0.2 → 负值被压平）？
  3. 输出相对原照片的**逐通道增益**是多少（R/G/B 各自被放大或压制多少）——这是"暖偏"的定量刻画。

注意：本脚本**只读原模型**，在内存里复制一份并追加中间输出，不改磁盘上的部署文件。

产物：outputs/probe/activation_probe.json + probe_report.txt
用法：python Anime_v3/scripts/22_activation_probe.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# 想看的节点：名字里包含这些子串的都取该节点输出
PROBES = [
    ("inv_out", "逆变换后(应≈[-1,1])"),
    ("generator/base/LeakyRelu", "base 第一个卷积后"),
    ("generator/base/Conv_3/Conv2D", "base 最重层之一(64ch@256²)"),
    ("generator/base/Conv_9/Conv2D", "编码器末端(128ch@64²)"),
    ("generator/base/LeakyRelu_27", "瓶颈块末端"),
    ("generator/main/Conv_2/Conv2D", "解码器(128ch@128²)"),
    ("generator/main/Conv_5/Conv2D", "解码器(64ch@256²)"),
    ("generator/main/Conv_8/Conv2D", "解码器 5×5 大核(32ch@512²)"),
    ("generator/main/out_layer", "Tanh 输出(应≈[-1,1])"),
    ("output", "最终输出(应≈[0,255])"),
]


def platform_tensor(p: Path, size: int) -> np.ndarray:
    img = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a.transpose(2, 0, 1) - IM_MEAN) / IM_STD
    return np.ascontiguousarray(a[None, ...], dtype=np.float32)


def pick(imgs: list[Path], n: int = 3) -> list[Path]:
    return imgs[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeCharacter.onnx")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    import onnxruntime as ort

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    src = res(args.model)
    m = onnx.load(str(src))
    g = m.graph

    # 缺省 value_info 不必补；直接追加中间张量作为图输出
    existing = {o.name for o in g.output}
    added = []
    # 图的真实输出也算一个探针点
    real_out = g.output[0].name
    for needle, desc in PROBES:
        if needle == "output":
            added.append((needle, real_out, desc))
            continue
        node = next((n for n in g.node if needle in n.name), None)
        if node is None:
            # 退一步：按张量名精确匹配
            node = next((n for n in g.node if any(o == needle for o in n.output)), None)
        if node is None:
            print(f"[skip] 找不到节点/张量 {needle}")
            continue
        t = next((o for o in node.output if o == needle), node.output[0])
        if t in existing:
            added.append((needle, t, desc))
            continue
        g.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
        existing.add(t)
        added.append((needle, t, desc))

    probe_path = ROOT / "models" / "opt" / "_probe_intermediate.onnx"
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(probe_path))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(probe_path), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    outnames = [o.name for o in sess.get_outputs()]
    print(f"探针模型: {probe_path.name}  输出 {len(outnames)} 个")

    cands = []
    for d in (ROOT / "web" / "samples", REPO / "data/raw/faces_run"):
        if d.exists():
            cands += sorted(f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    imgs = pick(cands, args.limit)

    rows, gains = [], []
    for p in imgs:
        x = platform_tensor(p, args.size)
        outs = sess.run(None, {iname: x})
        mapping = dict(zip(outnames, outs))
        per = {"image": p.name}
        for needle, t, desc in added:
            a = mapping.get(t)
            if a is None:
                continue
            per[needle] = {
                "shape": list(a.shape),
                "min": round(float(a.min()), 3),
                "max": round(float(a.max()), 3),
                "mean": round(float(a.mean()), 3),
                "std": round(float(a.std()), 3),
                "near_zero_frac": round(float(np.mean(np.abs(a) < 1e-3)), 3),
            }
        # 色彩增益：输出 vs 原照片（逐通道均值比）
        final = mapping.get([t for n, t, _ in added if n == "output"][0]) if any(
            n == "output" for n, _, _ in added) else None
        if final is not None:
            out_u8 = np.clip(final[0].transpose(1, 2, 0), 0, 255)
            src_u8 = np.asarray(Image.open(p).convert("RGB").resize((args.size, args.size), Image.LANCZOS))
            gm = out_u8.reshape(-1, 3).mean(0) / np.maximum(src_u8.reshape(-1, 3).mean(0), 1e-6)
            # 饱和度（HSV 的 S 均值）
            import cv2
            sat_out = float(cv2.cvtColor(out_u8.astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 1].mean())
            sat_in = float(cv2.cvtColor(src_u8, cv2.COLOR_RGB2HSV)[..., 1].mean())
            per["color"] = {
                "rgb_mean_out": [round(float(v), 1) for v in out_u8.reshape(-1, 3).mean(0)],
                "rgb_mean_in": [round(float(v), 1) for v in src_u8.reshape(-1, 3).mean(0)],
                "channel_gain_RGB": [round(float(v), 2) for v in gm],
                "saturation_out": round(sat_out, 1),
                "saturation_in": round(sat_in, 1),
            }
            gains.append(per["color"])
        rows.append(per)

    outdir = ROOT / "outputs" / "probe"
    outdir.mkdir(parents=True, exist_ok=True)
    lines = []
    if rows:
        lines.append(f"{'probe point':34s} {'shape':22s} {'min':>8s} {'max':>8s} {'mean':>8s} "
                     f"{'std':>7s} {'≈0占比':>7s}")
        r = rows[0]
        for needle, t, desc in added:
            if needle not in r:
                continue
            d = r[needle]
            lines.append(f"{needle[:34]:34s} {str(d['shape'])[:22]:22s} {d['min']:8.3f} {d['max']:8.3f} "
                         f"{d['mean']:8.3f} {d['std']:7.3f} {d['near_zero_frac']:7.2f}   {desc}")
    txt = "\n".join(lines)
    print("\n" + txt)
    if gains:
        print("\n色彩增益（输出/原照片，逐通道）：")
        for ginfo in gains:
            print(f"  RGB 增益 {ginfo['channel_gain_RGB']}   饱和度 "
                  f"{ginfo['saturation_in']} → {ginfo['saturation_out']}")

    (outdir / "activation_probe.json").write_text(
        json.dumps({"probes": [n for n, _, _ in added], "images": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (outdir / "probe_report.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\nwrote {outdir / 'activation_probe.json'} 与 probe_report.txt")


if __name__ == "__main__":
    main()
