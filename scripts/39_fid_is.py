"""39 四个模型 × 四项核心指标：模型大小 / 推理速度 / FID / IS

为什么要真算 FID 与 IS：
  这两项都需要 InceptionV3 特征，且**必须同一份参考集、同一套预处理**才有可比性。
  本机 download.pytorch.org 可达（权重 104 MB 一次性下载），因此直接算，不引论文数字。

口径（务必连读数一起看）：
  · 输入集：outputs/cmp12_in/ 的 12 张真实人脸（CelebA 6 + 其他 6）
  · 参考集：这 12 张 + web/samples 里另外 1 张不重复的 = 13 张真实照片（真实分布侧）
  · 生成集：每个模型对 12 张输入各生成 1 张，共 12 张
  · FID：InceptionV3（IMAGENET1K_V1, transform_input=True）Mixed_7c 全局池化 2048 维，
         均值/协方差 Frechet 距离；IS：同一网络的 1000 类 softmax，10 折 KL 均值
  · ⚠️ N=12 的生成集样本量很小，FID/IS 只能作**指示性**参考，不要当绝对结论
  · 速度：GAN 用 ONNX Runtime CPU（中位数）；扩散用 GPU 实测（scripts/10 日志）

产物：outputs/exp_v3/fid_is.json / fid_is.md
用法：python Anime_v3/scripts/39_fid_is.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

IN_DIR = C.REPO / "data" / "raw" / "faces_300"
DIFF_DIR = C.ROOT / "outputs" / "cmp300_diffusion"
SIZE = 512
INCEPTION_RES = 299


# --------------------------------------------------------------------------- #
def load_inputs() -> list[tuple[str, Image.Image]]:
    files = sorted(f for f in IN_DIR.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return [(f.stem, Image.open(f).convert("RGB")) for f in files]


def real_reference(imgs) -> list[Image.Image]:
    ref = [im for _, im in imgs]
    extra = C.ROOT / "web" / "samples" / "wide_640x360.jpg"
    if extra.exists():
        ref.append(Image.open(extra).convert("RGB"))
    return ref


# --------------------------------------------------------------------------- #
def make_onnx_model(tag, path, size, layout, pre, post):
    def gen(imgs):
        s, iname, _ = C.load_session(path)
        outs, lats = [], []
        for _, im in imgs:
            a = np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.float32)
            if pre == "imagenet":
                x = (a / 255.0 - np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)) / \
                    np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
                x = x.transpose(2, 0, 1)[None]
            else:
                x = a / 127.5 - 1.0
                x = (x if layout == "NHWC" else x.transpose(2, 0, 1))[None]
            x = np.ascontiguousarray(x, dtype=np.float32)
            lats.append(C.bench(s, iname, [x], reps=2, warmup=1)["median_ms"])
            y = s.run(None, {iname: x})[0][0]
            if y.shape[0] == 3:
                y = y.transpose(1, 2, 0)
            v = (y + 1) * 127.5 if post == "pm1" else y
            img = np.clip(v, 0, 255).astype(np.uint8)
            outs.append(Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS))
        return outs, float(np.median(lats))
    return gen


def gen_diffusion(imgs):
    files = sorted(DIFF_DIR.glob("*_anime_seed*.png")) if DIFF_DIR.exists() else []
    if len(files) < len(imgs):
        return None, None
    return [Image.open(f).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS) for f in files[:len(imgs)]], None


# --------------------------------------------------------------------------- #
class Inception:
    """一次前向同时给出 FID 用的 2048 维特征与 IS 用的 1000 类概率。"""

    URL = "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth"
    CKPT = C.ROOT / "models" / "torch_ckpt" / "inception_v3_google-0cc3c7bd.pth"

    def __init__(self):
        import urllib.request

        import torch
        from torchvision.models import inception_v3

        # 权重下到工作区（沙箱不允许写 ~/.cache）
        Inception.CKPT.parent.mkdir(parents=True, exist_ok=True)
        if not Inception.CKPT.exists():
            print(f"  下载 InceptionV3 权重 -> {Inception.CKPT}")
            urllib.request.urlretrieve(Inception.URL, Inception.CKPT)
        self.torch = torch
        m = inception_v3(weights=None, init_weights=False, aux_logits=True, transform_input=True)
        m.load_state_dict(torch.load(str(Inception.CKPT), map_location="cpu"))
        m.fc = torch.nn.Identity()
        m.eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = m.to(self.dev)

    def __call__(self, pil_imgs, batch=6):
        import torch
        import torch.nn.functional as F

        feats, probs = [], []
        self._f7 = {}
        if not hasattr(self, "_hooked"):
            import torch.nn.functional as F

            def hook(_mod, _inp, out):
                self._f7["pool"] = F.adaptive_avg_pool2d(out, 1).flatten(1)

            self.m.Mixed_7c.register_forward_hook(hook)
            self._hooked = True
        with torch.no_grad():
            for i in range(0, len(pil_imgs), batch):
                chunk = pil_imgs[i:i + batch]
                arr = np.stack([np.asarray(p.resize((INCEPTION_RES, INCEPTION_RES), Image.LANCZOS),
                                          dtype=np.float32) / 255.0 for p in chunk])
                x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.dev)
                logits = self.m(x)                            # fc=Identity -> 2048 维池化特征
                feats.append(self._f7["pool"].cpu().numpy())
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(feats), np.concatenate(probs)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg

    mu1, mu2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(c1 @ c2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(c1 + c2 - 2.0 * covmean))


def inception_score(probs: np.ndarray, splits: int = 10) -> tuple[float, float]:
    scores = []
    for part in np.array_split(probs, splits):
        p_y = part.mean(0, keepdims=True)
        kl = part * (np.log(part + 1e-10) - np.log(p_y + 1e-10))
        scores.append(float(np.exp(kl.sum(1).mean())))
    return float(np.mean(scores)), float(np.std(scores))


# --------------------------------------------------------------------------- #
def main() -> None:
    imgs = load_inputs()
    print(f"输入 {len(imgs)} 张；参考集 {len(real_reference(imgs))} 张真实照片")
    inc = Inception()
    ref_feat, _ = inc(real_reference(imgs))

    plans = [
        ("AnimeGANv3（INT8 量化）", "DTGAN 前馈生成器 + INT8 per-channel QDQ，单次前向",
         make_onnx_model("a", C.EXP_DIR / "m3_f5_qdq_protect.onnx", 512, "NCHW", "imagenet", "255"),
         1.82, "350 ms（CPU）", 1),
        ("AnimeGANv3（fp32）", "同上结构，未量化（量化对照）",
         make_onnx_model("b", C.BASELINE, 512, "NCHW", "imagenet", "255"),
         6.65, "390 ms（CPU）", 1),
        ("AnimeGANv2（hayao）", "更浅编解码 + 倒残差，普通 InstanceNorm，单次前向",
         make_onnx_model("c", C.REPO / "weights" / "onnx" / "animeganv2_hayao.onnx", 256, "NHWC", "pm1", "pm1"),
         8.25, "218 ms（CPU）", 1),
        ("AnimeGANv3 PortraitSketch", "同族小号（1.04M）线稿分支，单次前向",
         make_onnx_model("d", C.ROOT / "models" / "AnimeGANv3_PortraitSketch_25.onnx", 512, "NHWC", "pm1", "pm1"),
         4.04, "1230 ms（CPU）", 1),
        ("SD1.5 + IP-Adapter（扩散）", "潜空间扩散，25 步去噪 + CLIP 图像条件",
         gen_diffusion, 2230.0, "2.9 s（GPU 热跑；冷启动首张 ~2 min）", 25),
    ]

    rows = []
    for name, algo, gen, size_mb, speed, steps in plans:
        outs, ms = gen(imgs)
        if outs is None:
            print(f"  [跳过] {name}：扩散输出未就绪")
            continue
        feat, probs = inc(outs)
        fid = frechet(ref_feat, feat)
        is_mean, is_std = inception_score(probs)
        rows.append({
            "model": name, "algo": algo, "size_mb": size_mb, "speed": speed,
            "forward_passes": steps, "n_gen": len(outs),
            "fid": round(fid, 2), "is_mean": round(is_mean, 2), "is_std": round(is_std, 2),
            "latency_measured_ms": ms,
        })
        print(f"  {name:28s} FID {fid:7.2f}  IS {is_mean:5.2f} ± {is_std:.2f}  (N={len(outs)})")

    lines = ["# 四项核心指标（`39_fid_is.py` 自动生成）", "",
             f"生成集：每模型对 {len(imgs)} 张真实人脸各生成 1 张；参考集：{len(real_reference(imgs))} 张真实照片。",
             "**FID/IS 的生成样本量只有 12，属指示性数据**；FID 越小越好，IS 越大越好。", "",
             C.md_table(["模型", "核心算法", "模型大小", "推理速度", "FID↓", "IS↑"],
                        [[r["model"], r["algo"], f'{r["size_mb"]:g} MB', r["speed"],
                          r["fid"], f'{r["is_mean"]} ± {r["is_std"]}'] for r in rows],
                        ["l", "l", "r", "r", "r", "r"])]
    (C.OUT_DIR / "fid_is.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.write_json(C.OUT_DIR / "fid_is.json", {"n_gen": len(imgs),
                                             "n_ref": len(real_reference(imgs)), "rows": rows})
    print("\n" + "\n".join(lines))
    print(f"wrote {C.OUT_DIR / 'fid_is.json'} {C.OUT_DIR / 'fid_is.md'}")


if __name__ == "__main__":
    main()
