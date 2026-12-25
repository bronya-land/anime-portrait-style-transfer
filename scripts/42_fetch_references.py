"""42 抓取本项目相关的参考文献（PDF），下载到独立文件夹并生成清单。

设计原则：
  · 每个条目都写明"为什么和本项目有关"，便于写论文/报告时引用
  · 下载失败不静默跳过：清单里保留状态与可访问的下载地址（用户可手动取）
  · 先探测可达性（arXiv / J-STAGE / CVF / OpenReview），再决定是否真的下载

产物：Anime_v3/docs/references/
        *.pdf
        README.md   （表：编号 / 标题 / 年份 / 出处 / 状态 / 地址 / 与项目的关系）
用法：python Anime_v3/scripts/42_fetch_references.py [--dry]
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "references"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# (编号, 短标题, 年, 出处, 直链, 备用地址, 与本项目的关系)
REFS = [
    ("01", "AnimeGANv3 / DTGAN（双尾生成器）", 2024, "IEICE Trans. Inf. Syst. E107.D(1):72-82",
     "https://www.jstage.jst.go.jp/article/transinf/E107.D/1/E107.D_2023EDP7061/_pdf/-char/en",
     "https://www.jstage.jst.go.jp/article/transinf/E107.D/1/E107.D_2023EDP7061/_article",
     "本系统所用生成器（AnimeGANv3 Ghibli-c1）的原始论文：双尾结构、区域平滑损失、细粒度修正损失"),
    ("02", "AnimeGAN（轻量 GAN 照片动画）", 2020, "arXiv:1907.13625",
     "https://arxiv.org/pdf/1907.13625", "https://github.com/TachibanaYoshino/AnimeGAN",
     "同族上一代；本实验中 AnimeGANv2(hayao) 的算法出处（浅编解码 + 倒残差、灰度风格损失）"),
    ("03", "AnimeGANv2 官方实现与权重说明", 2021, "GitHub: TachibanaYoshino/AnimeGANv2",
     "https://raw.githubusercontent.com/TachibanaYoshino/AnimeGANv2/master/README.md", "",
     "AnimeGANv2 的模型结构与 8.25MB ONNX/权重来源（对比模型之一）"),
    ("04", "U-GAT-IT（AdaLIN + CAM 注意力）", 2020, "ICLR 2020 / arXiv:1907.10830",
     "https://arxiv.org/pdf/1907.10830", "",
     "身份保持 + 注意力形变的代表工作；解释本模型为何无法像它那样改脸型"),
    ("05", "White-box Cartoonization（白盒三表示）", 2020, "CVPR 2020",
     "https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_White-Box_Cartoonization_CVPR_2020_paper.pdf",
     "https://arxiv.org/pdf/2107.04551",
     "本项目细节档位（引导滤波）与「可控抽象」思想的来源"),
    ("06", "CartoonGAN", 2018, "CVPR 2018",
     "https://openaccess.thecvf.com/content_cvpr_2018/papers/Chen_CartoonGAN_Generative_Adversarial_CVPR_2018_paper.pdf",
     "https://arxiv.org/pdf/1806.01186",
     "语义内容损失（VGG 高层稀疏正则）的出处；对比表中的基线之一"),
    ("07", "StyleGAN2-ADA（小样本 GAN 训练）", 2020, "NeurIPS 2020 / arXiv:2006.06676",
     "https://arxiv.org/pdf/2006.06676", "",
     "老师点名的对照路线；ADA 的自适应增广是小样本训练的关键工程手段"),
    ("08", "StyleGAN2", 2020, "CVPR 2020 / arXiv:1912.04958",
     "https://arxiv.org/pdf/1912.04958", "",
     "StyleGAN 系（DualStyleGAN / JoJoGAN / VToonify）的共同主干"),
    ("09", "JoJoGAN（单样本风格迁移）", 2022, "CVPR 2022 / arXiv:2112.11641",
     "https://arxiv.org/pdf/2112.11641", "",
     "只给一张风格图即可迁移 + identity loss；对比表中「身份保持」一列的参照"),
    ("10", "DualStyleGAN / Pastiche Master", 2022, "CVPR 2022 / arXiv:2203.13215",
     "https://arxiv.org/pdf/2203.13215", "",
     "双层风格码（intrinsic/extrinsic）+ 结构夸张度可控，是「换风格」路线的代表"),
    ("11", "Latent Diffusion（Stable Diffusion 基础）", 2022, "CVPR 2022 / arXiv:2112.10752",
     "https://arxiv.org/pdf/2112.10752", "",
     "对比模型 SD1.5+IP-Adapter 的生成范式：潜空间多步去噪"),
    ("12", "DDPM（扩散概率模型）", 2020, "NeurIPS 2020 / arXiv:2006.11239",
     "https://arxiv.org/pdf/2006.11239", "",
     "扩散范式的理论基础（前向加噪 + 逆向去噪目标）"),
    ("13", "IP-Adapter（图像提示适配器）", 2023, "arXiv:2308.06721",
     "https://arxiv.org/pdf/2308.06721", "",
     "对比模型的人格条件注入方式：解耦交叉注意力，把参考人脸 CLIP 嵌入送进 UNet"),
    ("14", "ControlNet（条件控制）", 2023, "ICCV 2023 / arXiv:2302.05543",
     "https://arxiv.org/pdf/2302.05543", "",
     "结构条件（canny/pose）的注入方案，本项目 README 中的可选分支"),
    ("15", "CLIP（图文对比预训练）", 2021, "ICML 2021 / arXiv:2103.00020",
     "https://arxiv.org/pdf/2103.00020", "",
     "IP-Adapter 的图像编码器与风格相似度评估的基础模型"),
    ("16", "FID（生成图像分布距离）", 2017, "NeurIPS 2017 / arXiv:1706.08500",
     "https://arxiv.org/pdf/1706.08500", "",
     "本项目四项核心指标之一（InceptionV3 特征 + Fréchet 距离）的原始定义"),
    ("17", "Inception Score（IS）", 2016, "arXiv:1606.03498",
     "https://arxiv.org/pdf/1606.03498", "",
     "四项核心指标之一；本实验中 IS 在动漫化域上判别力弱，需结合 FID 解读"),
    ("18", "LPIPS（感知相似度）", 2018, "CVPR 2018 / arXiv:1801.03924",
     "https://arxiv.org/pdf/1801.03924", "",
     "图像到图像任务常用的感知指标（本项目未启用，可作为后续补充）"),
    ("19", "CelebA 数据集（评测数据来源）", 2015, "ICCV 2015 / arXiv:1411.7766",
     "https://arxiv.org/pdf/1411.7766", "",
     "本系统 300 张评测/参考人脸的来源数据集"),
    ("20", "LoRA（低秩适配微调）", 2021, "ICLR 2022 / arXiv:2106.09685",
     "https://arxiv.org/pdf/2106.09685", "",
     "6GB 显存下微调扩散底模的方案（README 中 T3 阶段）"),
]


def probe(url: str) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            ct = (r.headers.get("Content-Type") or "").lower()
            return True, ct
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}"


def download(url: str, dst: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        if len(data) < 20_000 or (data[:5] != b"%PDF" and b"%PDF" not in data[:2048]):
            return False
        dst.write_bytes(data)
        return True
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="只探测可达性，不下载")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_ok = [], 0
    for no, title, year, venue, url, alt, why in REFS:
        name = f"{no}_{title.split('（')[0].replace('/', '_').replace(' ', '_')}.pdf"
        dst = OUT / name
        if dst.exists() and dst.stat().st_size > 20_000:
            st, info = "已存在", "-"
        elif a.dry:
            ok, info = probe(url)
            st = "可达" if ok else "不可达"
        else:
            ok, info = probe(url)
            if ok and download(url, dst):
                st, n_ok = "✅ 已下载", n_ok + 1
            else:
                st = f"❌ 下载失败（{info}）"
        print(f"  [{no}] {st:14s} {title[:36]}")
        rows.append((no, title, year, venue, st, url, alt, why))
        time.sleep(0.4)

    lines = ["# 参考文献清单（项目相关）", "",
             f"目录：`Anime_v3/docs/references/`　共 {len(REFS)} 项，成功下载 **{sum(1 for r in rows if '已下载' in r[4] or r[4] == '已存在')}** 项。",
             "", "| # | 文献 | 年 | 出处 | 状态 | 下载地址 | 与本项目的关系 |",
             "| ---: | :--- | ---: | :--- | :--- | :--- | :--- |"]
    for no, title, year, venue, st, url, alt, why in rows:
        addr = f"[PDF]({url})" + (f" · [备用]({alt})" if alt else "")
        lines.append(f"| {no} | {title} | {year} | {venue} | {st} | {addr} | {why} |")
    lines += ["", "> 说明：下载失败项多为出版社/镜像站的人机校验或跳转，表里保留了可点击的原文地址；",
              "> 校园网或浏览器直接访问通常可获取。下载成功的 PDF 仅用于本地阅读与研究引用。"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n成功 {n_ok} 项；清单写入 {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
