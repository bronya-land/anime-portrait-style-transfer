"""38 以 m3_f5_qdq_protect.onnx（INT8 量化版 AnimeGANv3-Ghibli）为基准，横向对比 4 个模型的
核心算法与核心指标。

对比对象（全部是**本地真实权重、真跑**，不是引用论文数字）：
  A. m3_f5_qdq_protect.onnx        基准：AnimeGANv3(DTGAN) Ghibli-c1，INT8 per-channel QDQ
  B. AnimeCharacter.onnx           同算法 fp32 —— 用来隔离"量化"这一项的影响
  C. animeganv2_hayao.onnx         AnimeGANv2：更浅的编解码 + 倒残差，无 LADE/双尾（上一代同族）
  D. AnimeGANv3_PortraitSketch_25  同族更小模型、另一种风格（1.04M 参数）
  E. SD1.5(Counterfeit-V2.5) + IP-Adapter 扩散：多步采样 + CLIP 图像条件（完全不同的范式）

每个模型按自己的输入约定喂图（在 §配置里写死并注明来源），统一输出 512×512 后算同一套指标。

指标（没有 GT，只能拆成可量的代理指标）：
  色调 ΔE2000(输出,原照片)  整体色偏，越小越"像本人肤色"
  全分辨率 ΔE             含描边/纹理差异，仅参考
  edge_corr               梯度图相关，结构/五官位置是否保住
  SSIM(Y)                 与照片的亮度结构相似度
  锐度                    Sobel 均值
  饱和度                  Lab 平均 chroma（动漫化通常抬高）
  + 体积 / 参数量 / MACs / 延迟 / 采样步数

产物：outputs/exp_v3/compare_models.json / .md、compare_models_grid.png
用法：python Anime_v3/scripts/38_compare_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

SIZE = 512
DIFF_DIR = C.ROOT / "outputs" / "cmp_diffusion"   # scripts/10_*.py --out 指向这里
DIFF_META = DIFF_DIR / "run_meta.json"


# --------------------------------------------------------------------------- #
# 模型配置：输入约定 + 预处理/后处理（来源：各模型导出时的约定，已在 30/33 脚本里核过）
# --------------------------------------------------------------------------- #
def models() -> list[dict]:
    return [
        {
            "tag": "A", "name": "m3_f5（基准）", "algo": "AnimeGANv3/DTGAN · INT8 QDQ",
            "path": C.EXP_DIR / "m3_f5_qdq_protect.onnx",
            "size": 512, "layout": "NCHW", "pre": "imagenet", "post": "255", "backend": "CPU",
        },
        {
            "tag": "B", "name": "AnimeGANv3 fp32", "algo": "AnimeGANv3/DTGAN · fp32（量化对照）",
            "path": C.BASELINE,
            "size": 512, "layout": "NCHW", "pre": "imagenet", "post": "255", "backend": "CPU",
        },
        {
            "tag": "C", "name": "AnimeGANv2-hayao", "algo": "AnimeGANv2 · 浅编解码+倒残差",
            "path": C.REPO / "weights" / "onnx" / "animeganv2_hayao.onnx",
            "size": 256, "layout": "NHWC", "pre": "pm1", "post": "pm1", "backend": "CPU",
        },
        {
            "tag": "D", "name": "PortraitSketch-25", "algo": "AnimeGANv3 小号 · 线稿风 1.04M",
            "path": C.ROOT / "models" / "AnimeGANv3_PortraitSketch_25.onnx",
            "size": 512, "layout": "NHWC", "pre": "pm1", "post": "pm1", "backend": "CPU",
        },
    ]


def preprocess(im: Image.Image, size: int, layout: str, pre: str) -> np.ndarray:
    a = np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.float32)
    if pre == "imagenet":
        x = (a / 255.0 - np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)) / \
            np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
        x = x.transpose(2, 0, 1)[None]                       # NCHW
    elif pre == "pm1":
        x = a / 127.5 - 1.0
        x = x if layout == "NHWC" else x.transpose(2, 0, 1)
        x = x[None]
    else:
        raise ValueError(pre)
    return np.ascontiguousarray(x, dtype=np.float32)


def postprocess(y: np.ndarray, post: str) -> np.ndarray:
    t = y[0]
    if t.ndim == 3 and t.shape[0] == 3:
        t = t.transpose(1, 2, 0)
    v = (t + 1) * 127.5 if post == "pm1" else t
    img = np.clip(v, 0, 255).astype(np.uint8)
    if img.shape[0] != SIZE or img.shape[1] != SIZE:     # 256 的小模型统一放大到 512 再比
        img = np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS))
    return img


# --------------------------------------------------------------------------- #
def run_onnx(cfg: dict, imgs) -> dict:
    s, iname, _ = C.load_session(cfg["path"])
    outs, lats = [], []
    for _, im in imgs:
        x = preprocess(im, cfg["size"], cfg["layout"], cfg["pre"])
        lat = C.bench(s, iname, [x], reps=2, warmup=1)["median_ms"]
        y = s.run(None, {iname: x})[0]
        outs.append(postprocess(y, cfg["post"]))
        lats.append(lat)
    return {"outputs": outs, "latency_ms": round(float(np.median(lats)), 1), "hardware": "CPU"}


def count_safetensors(p: Path) -> int:
    from safetensors import safe_open

    n = 0
    with safe_open(str(p), framework="pt") as f:
        for k in f.keys():
            n += int(np.prod(f.get_slice(k).get_shape()))
    return n


def run_diffusion(imgs) -> dict | None:
    files = sorted(DIFF_DIR.glob("*_anime_seed*.png")) if DIFF_DIR.exists() else []
    if len(files) < len(imgs):
        return None
    outs = [np.asarray(Image.open(f).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))
            for f in files[:len(imgs)]]
    meta = {}
    if DIFF_META.exists():
        meta = json.loads(DIFF_META.read_text(encoding="utf-8"))
    runs = meta.get("runs") or []
    lat = round(float(np.median([r["seconds"] * 1000 for r in runs])), 0) if runs else None
    vram = max([r.get("peak_vram_gb", 0) for r in runs], default=0) or None
    base = C.REPO / "weights" / "base" / "Counterfeit-V2.5_fp16.safetensors"
    adapter = C.REPO / "weights" / "ip_adapter" / "ip-adapter-plus-face_sd15.safetensors"
    params = (count_safetensors(base) if base.exists() else 0)
    params += (count_safetensors(adapter) if adapter.exists() else 0)
    return {"outputs": outs, "latency_ms": lat, "hardware": "GPU(RTX 4050)",
            "peak_vram_gb": vram, "params": params, "steps": meta.get("steps")}


# --------------------------------------------------------------------------- #
def main() -> None:
    imgs = C.eval_images(6)
    photos = [np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS)) for _, im in imgs]
    rows, grids, meta_rows = [], {}, {}

    def measure(name, outs, extra):
        tone = [C.tone_delta_e(o, p) for o, p in zip(outs, photos)]
        full = [C.delta_e(o, p) for o, p in zip(outs, photos)]
        ec = [C.edge_corr(o, p) for o, p in zip(outs, photos)]
        ss = [C.ssim(o, p) for o, p in zip(outs, photos)]
        row = {
            "model": name,
            "tone_delta_e": round(float(np.mean(tone)), 2),
            "delta_e_full": round(float(np.mean(full)), 2),
            "edge_corr": round(float(np.mean(ec)), 4),
            "ssim_y_vs_photo": round(float(np.mean(ss)), 4),
            "sharpness": round(float(np.mean([C.sharpness(o) for o in outs])), 2),
            "saturation": round(float(np.mean([C.saturation(o) for o in outs])), 2),
            **extra,
        }
        rows.append(row)
        grids[name] = outs[-1]
        print(f"  {name:20s} 色调ΔE {row['tone_delta_e']:6.2f}  edge_corr {row['edge_corr']:.3f} "
              f"SSIMY {row['ssim_y_vs_photo']:.3f}  饱和 {row['saturation']:5.1f}  "
              f"锐度 {row['sharpness']:5.2f}  {extra.get('latency_ms')} ms")
        return row

    for cfg in models():
        if not Path(cfg["path"]).exists():
            print(f"  [跳过] {cfg['name']}：找不到 {cfg['path']}")
            continue
        st = C.model_stats(cfg["path"])
        r = run_onnx(cfg, imgs)
        meta_rows[cfg["name"]] = {
            "核心算法": cfg["algo"], "体积MB": st["size_mb"], "参数量": st["params_conv"],
            "GMACs@512": (st["macs_gmacs"] if st["macs_gmacs"] else "动态形状(—)"), "输入": f'{cfg["layout"]} {cfg["size"]}²',
            "前向次数": 1, "后端": r["hardware"],
        }
        measure(cfg["name"], r["outputs"], {
            "size_mb": st["size_mb"], "params": st["params_conv"],
            "macs_g": (st["macs_gmacs"] or None), "latency_ms": r["latency_ms"],
            "hardware": r["hardware"], "forward_passes": 1,
        })

    d = run_diffusion(imgs)
    if d:
        st_params = d["params"]
        meta_rows["SD1.5+IP-Adapter(扩散)"] = {
            "核心算法": "Latent Diffusion + CLIP 图像条件（IP-Adapter 交叉注意力）",
            "体积MB": round(2.13 * 1024 + 98, 1), "参数量": st_params,
            "GMACs@512": "≈ 数十 T（25 步 × UNet 前向，不可与单次前向同尺度比）",
            "输入": "文本提示 + 参考人脸(CLIP ViT)", "前向次数": "25 步 UNet + 编解码",
            "后端": d["hardware"],
        }
        measure("SD1.5+IP-Adapter(扩散)", d["outputs"], {
            "size_mb": 2230.0, "params": st_params, "macs_g": None,
            "latency_ms": d["latency_ms"], "hardware": d["hardware"],
            "peak_vram_gb": d["peak_vram_gb"], "forward_passes": 25,
        })
    else:
        print("  [跳过] 扩散模型：先跑 scripts/10_generate_anime.py 生成 "
              f"{DIFF_DIR}")

    # ---- 可视化 ----
    order = ["AnimeGANv2-hayao", "PortraitSketch-25", "m3_f5（基准）", "SD1.5+IP-Adapter(扩散)"]
    cells = [("原照片", photos[-1])] + [(k.split("（")[0], grids[k]) for k in order if k in grids]
    grid = C.make_grid([("样本 " + imgs[-1][0], cells)], C.OUT_DIR / "compare_models_grid.png", cell=300)
    print(f"wrote {grid}")

    # ---- 输出表格 ----
    lines = ["# 模型横向对比（`38_compare_models.py` 自动生成）", "",
             f"评估集：{', '.join(n for n, _ in imgs)}（6 张 CelebA 真人脸，统一输出 {SIZE}×{SIZE}）", "",
             C.md_table(["模型", "核心算法", "体积MB", "参数量", "GMACs", "前向次数", "后端"],
                        [[k, v["核心算法"], v["体积MB"], f'{v["参数量"]:,}' if isinstance(v["参数量"], int) else v["参数量"],
                          v["GMACs@512"], v["前向次数"], v["后端"]] for k, v in meta_rows.items()],
                        ["l", "l", "r", "r", "r", "r", "l"]),
             "", C.md_table(
                 ["模型", "色调ΔE↓", "全分辨ΔE↓", "edge_corr↑", "SSIM(Y)↑", "锐度", "饱和", "延迟ms"],
                 [[r["model"], r["tone_delta_e"], r["delta_e_full"], r["edge_corr"], r["ssim_y_vs_photo"],
                   r["sharpness"], r["saturation"], r["latency_ms"]] for r in rows],
                 ["l"] + ["r"] * 7)]
    (C.OUT_DIR / "compare_models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.write_json(C.OUT_DIR / "compare_models.json", {"images": [n for n, _ in imgs],
                                                     "meta": meta_rows, "rows": rows})
    print("\n" + "\n".join(lines[-8:]))
    print(f"wrote {C.OUT_DIR / 'compare_models.json'} {C.OUT_DIR / 'compare_models.md'}")


if __name__ == "__main__":
    main()
