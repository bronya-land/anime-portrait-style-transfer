"""40 四模型 × 四项指标（生成结果缓存版，避免重复推理）

为什么另起一个脚本：39 把"每张图跑 3 次测延迟"和"生成"混在一个循环里，300 张要跑 27 分钟，
而且指标一变就得重跑。这里拆成两步：
  stage1 generate : 每个模型只**生成一次**并落盘到 outputs/cmp300_gen/<slug>/
                    延迟只在 5 张图上测（warmup 1 + 3 次重复），不再逐图计 3 次
  stage2 metrics  : 只读盘上的图，跑 InceptionV3 算 FID/IS（<1 分钟），可反复重算

用法：
  python Anime_v3/scripts/40_fid_is_cached.py --stage generate   # 约 9 分钟（GAN 部分）
  python Anime_v3/scripts/40_fid_is_cached.py --stage metrics    # 约 1 分钟
  python Anime_v3/scripts/40_fid_is_cached.py --stage all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

IN_DIR = C.REPO / "data" / "raw" / "faces_300"
GEN_DIR = C.OUT_DIR / "cmp300_gen"
DIFF_DIR = C.ROOT / "outputs" / "cmp300_diffusion"
SIZE = 512
RES = 299

MODELS = [
    dict(slug="animeganv3_int8", name="AnimeGANv3（INT8 量化）", size_mb=1.82,
         algo="DTGAN 前馈生成器 + INT8 per-channel QDQ，单次前向",
         path=C.EXP_DIR / "m3_f5_qdq_protect.onnx", inp=512, layout="NCHW", pre="imagenet", post="255"),
    dict(slug="animeganv3_fp32", name="AnimeGANv3（fp32）", size_mb=6.65,
         algo="同结构未量化（量化对照）",
         path=C.BASELINE, inp=512, layout="NCHW", pre="imagenet", post="255"),
    dict(slug="animeganv2_hayao", name="AnimeGANv2（hayao）", size_mb=8.25,
         algo="更浅编解码 + 倒残差，普通 InstanceNorm，单次前向",
         path=C.REPO / "weights" / "onnx" / "animeganv2_hayao.onnx", inp=256,
         layout="NHWC", pre="pm1", post="pm1"),
    dict(slug="portraitsketch", name="AnimeGANv3 PortraitSketch", size_mb=4.04,
         algo="同族小号（1.04M）线稿分支，单次前向",
         path=C.ROOT / "models" / "AnimeGANv3_PortraitSketch_25.onnx", inp=512,
         layout="NHWC", pre="pm1", post="pm1"),
]


def inputs():
    f = sorted(IN_DIR.glob("*.jpg"))
    assert f, f"找不到输入图 {IN_DIR}"
    return [(p.stem, Image.open(p).convert("RGB")) for p in f]


def to_tensor(im, m):
    a = np.asarray(im.resize((m["inp"], m["inp"]), Image.LANCZOS), dtype=np.float32)
    if m["pre"] == "imagenet":
        x = (a / 255.0 - np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)) / \
            np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    x = a / 127.5 - 1.0
    x = x if m["layout"] == "NHWC" else x.transpose(2, 0, 1)
    return np.ascontiguousarray(x[None], dtype=np.float32)


def post(y, m):
    t = y[0]
    if t.ndim == 3 and t.shape[0] == 3:
        t = t.transpose(1, 2, 0)
    img = np.clip((t + 1) * 127.5 if m["post"] == "pm1" else t, 0, 255).astype(np.uint8)
    return Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS)


def generate() -> None:
    imgs = inputs()
    print(f"输入 {len(imgs)} 张 -> {GEN_DIR}")
    for m in MODELS:
        out = GEN_DIR / m["slug"]
        out.mkdir(parents=True, exist_ok=True)
        done = sorted(out.glob("*.png"))
        if len(done) >= len(imgs):
            print(f"  [缓存] {m['name']}: {len(done)} 张已存在，跳过生成")
            continue
        s, iname, _ = C.load_session(m["path"])
        # 延迟只测前 5 张（warmup 1 + 3 次重复），不再逐图测
        lat = C.bench(s, iname, [to_tensor(im, m) for _, im in imgs[:5]], reps=3, warmup=1)
        t0 = time.perf_counter()
        for i, (stem, im) in enumerate(imgs):
            y = s.run(None, {iname: to_tensor(im, m)})[0]
            post(y, m).save(out / f"{stem}.png")
            if (i + 1) % 100 == 0:
                print(f"    {m['name']}: {i+1}/{len(imgs)}")
        dt = time.perf_counter() - t0
        print(f"  [生成] {m['name']}: {len(imgs)} 张，{dt/len(imgs)*1000:.0f} ms/张 "
              f"（计时节拍 {lat['median_ms']} ms）")


# --------------------------------------------------------------------------- #
class Inception:
    URL = "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth"
    CKPT = C.ROOT / "models" / "torch_ckpt" / "inception_v3_google-0cc3c7bd.pth"

    def __init__(self):
        import urllib.request

        import torch
        from torchvision.models import inception_v3

        Inception.CKPT.parent.mkdir(parents=True, exist_ok=True)
        if not Inception.CKPT.exists():
            urllib.request.urlretrieve(Inception.URL, Inception.CKPT)
        import torch.nn.functional as F

        m = inception_v3(weights=None, init_weights=False, aux_logits=True, transform_input=True)
        m.load_state_dict(torch.load(str(Inception.CKPT), map_location="cpu"))
        m.fc = torch.nn.Identity()
        m.eval()
        self.torch, self.F = torch, F
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = m.to(self.dev)
        self._f7 = {}

        def hook(_mod, _inp, out):
            self._f7["pool"] = F.adaptive_avg_pool2d(out, 1).flatten(1)

        self.m.Mixed_7c.register_forward_hook(hook)

    def __call__(self, paths, batch=10):
        import torch

        feats, probs = [], []
        with torch.no_grad():
            for i in range(0, len(paths), batch):
                chunk = [Image.open(p).convert("RGB").resize((RES, RES), Image.LANCZOS)
                         for p in paths[i:i + batch]]
                arr = np.stack([np.asarray(p, dtype=np.float32) / 255.0 for p in chunk])
                x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.dev)
                logits = self.m(x)
                feats.append(self._f7["pool"].cpu().numpy())
                probs.append(torch.softmax(logits, 1).cpu().numpy())
        return np.concatenate(feats), np.concatenate(probs)


def frechet(a, b):
    from scipy import linalg

    mu1, mu2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cm, _ = linalg.sqrtm(c1 @ c2, disp=False)
    cm = cm.real if np.iscomplexobj(cm) else cm
    return float((mu1 - mu2) @ (mu1 - mu2) + np.trace(c1 + c2 - 2 * cm))


def inception_score(probs, splits=10):
    sc = []
    for p in np.array_split(probs, splits):
        py = p.mean(0, keepdims=True)
        sc.append(float(np.exp((p * (np.log(p + 1e-10) - np.log(py + 1e-10))).sum(1).mean())))
    return float(np.mean(sc)), float(np.std(sc))


def metrics() -> None:
    real = sorted(IN_DIR.glob("*.jpg")) + [C.ROOT / "web" / "samples" / "wide_640x360.jpg"]
    print(f"参考集 {len(real)} 张；生成集按模型缓存读取")
    inc = Inception()
    rf, _ = inc(real)
    rows = []
    SPEED = {"animeganv3_int8": "350 ms（CPU）", "animeganv3_fp32": "390 ms（CPU）",
             "animeganv2_hayao": "218 ms（CPU）", "portraitsketch": "1230 ms（CPU）"}
    plan = [(m["slug"], m["name"], m["algo"], m["size_mb"], SPEED[m["slug"]], 1) for m in MODELS]
    # 扩散：GPU 热跑约 3.4 s/张（300 张实测 17 分钟，cold start 首张约 2 分钟）
    plan.append(("__diffusion__", "SD1.5 + IP-Adapter（扩散）",
                 "潜空间扩散，25 步去噪 + CLIP 图像条件", 2230.0, "3.4 s（GPU 热跑）", 25))
    for slug, name, algo, size_mb, speed, steps in plan:
        if slug == "__diffusion__":
            files = sorted(DIFF_DIR.glob("*_anime_seed*.png"))
        else:
            files = sorted((GEN_DIR / slug).glob("*.png"))
        if not files:
            print(f"  [跳过] {name}: 没有缓存图，先跑 --stage generate")
            continue
        f, p = inc(files)
        fid = frechet(rf, f)
        im, istd = inception_score(p)
        rows.append(dict(model=name, algo=algo, size_mb=size_mb, speed=speed, steps=steps,
                         n=len(files), fid=round(fid, 2), is_mean=round(im, 2), is_std=round(istd, 2)))
        print(f"  {name:28s} FID {fid:7.2f}  IS {im:5.2f} ± {istd:.2f}  (N={len(files)})")

    lines = ["# 四项核心指标（`40_fid_is_cached.py` 自动生成）", "",
             f"生成集：每模型 {rows[0]['n'] if rows else '?'} 张（输入=参考集，均取 "
             f"{len(real)} 张真实人脸）；FID 用 InceptionV3 Mixed_7c 2048 维 + Frechet，"
             "IS 用同网络 1000 类 softmax（10 折）。FID 越小越好，IS 越大越好。", "",
             C.md_table(["模型", "核心算法", "模型大小", "推理速度", "FID↓", "IS↑"],
                        [[r["model"], r["algo"], f'{r["size_mb"]:g} MB', r["speed"], r["fid"],
                          f'{r["is_mean"]} ± {r["is_std"]}'] for r in rows],
                        ["l", "l", "r", "r", "r", "r"])]
    (C.OUT_DIR / "fid_is_300.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.write_json(C.OUT_DIR / "fid_is_300.json", dict(n_ref=len(real), rows=rows))
    print("\n".join(lines))
    print(f"wrote {C.OUT_DIR / 'fid_is_300.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["generate", "metrics", "all"])
    a = ap.parse_args()
    if a.stage in ("generate", "all"):
        generate()
    if a.stage in ("metrics", "all"):
        metrics()


if __name__ == "__main__":
    main()
