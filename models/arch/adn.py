"""ADN 系列：以 AnimeGANv3（DTGAN）部署结构为基线的五个"结构级"变体

为什么写这个文件：
  课程设计要求"手动修改神经网络结构 + 每个结构合理命名 + 多组新结构对比"。
  部署产物是 ONNX（无训练代码），因此这里用 PyTorch 复写生成器的**结构骨架**，
  使"改结构"变成可命名、可导出、可统计参数量/MACs 的工程对象。

命名规则：ADN-<X> = Anime Dual-tail Network 的变体，X 为结构特征首字母
  ADN-B  Baseline        按实测通道/分辨率复原的基线（对照用）
  ADN-S  Separable       深度可分离卷积 + 入口核降为 3×3 + 通道 0.75×
  ADN-A  Attention       在解码器各级与瓶颈块插入 SE 通道注意力
  ADN-D  Dilated         去掉 128² 下采样级，瓶颈改为 256² 空洞卷积（保细节）
  ADN-M  Multi-tail      推理期保留 support tail 并与 main 特征融合（原模型推理期丢弃它）

说明：
  · LADE 用"逐样本逐通道归一化 + 可学习线性调制"近似实现（与原论文一致的部分是
    "用可学习系数调制反归一化"，具体参数化不追求逐位复刻）。
  · 输入约定与原部署模型一致：输入为 [0,255] 的 ImageNet 标准化张量，输出 [0,255]。
  · 只有结构，不含损失函数与训练流程（课程设计第二阶段接入）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_MEAN = (0.485, 0.456, 0.406)
INPUT_STD = (0.229, 0.224, 0.225)


def conv_bn(ch_in: int, ch_out: int, k: int = 3, s: int = 1, d: int = 1, p: int | None = None):
    p = (k - 1) // 2 * d if p is None else p
    return nn.Conv2d(ch_in, ch_out, k, s, p, dilation=d)


class LADE(nn.Module):
    """逐样本归一化 + 可学习线性调制：y = γ·(x−μ)/√(σ²+ε) + β"""

    def __init__(self, ch: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        return self.gamma * (x - mu) / torch.sqrt(var + self.eps) + self.beta


class CB(nn.Module):
    """Conv + LADE + LeakyReLU"""

    def __init__(self, ci, co, k=3, s=1, d=1, act=True):
        super().__init__()
        self.conv = conv_bn(ci, co, k, s, d)
        self.norm = LADE(co)
        self.act = nn.LeakyReLU(0.2, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DSep(nn.Module):
    """深度可分离卷积块（ADN-S 用）"""

    def __init__(self, ci, co, k=3, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ci, ci, k, s, (k - 1) // 2, groups=ci)
        self.pw = nn.Conv2d(ci, co, 1)
        self.norm = LADE(co)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.pw(self.dw(x))))


class SE(nn.Module):
    """Squeeze-Excitation 通道注意力（ADN-A 用）"""

    def __init__(self, ch, r=4):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(1, ch // r), 1)
        self.fc2 = nn.Conv2d(max(1, ch // r), ch, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class ResBlock(nn.Module):
    """瓶颈残差块，可选 SE、可选空洞"""

    def __init__(self, ch, d=1, se=False):
        super().__init__()
        self.c1 = conv_bn(ch, ch, 3, 1, d)
        self.n1 = LADE(ch)
        self.c2 = conv_bn(ch, ch, 3, 1, d)
        self.n2 = LADE(ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.se = SE(ch) if se else nn.Identity()

    def forward(self, x):
        h = self.act(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        h = self.se(h)
        return self.act(x + h)


class ADNBase(nn.Module):
    """公共骨架：stem → down1 → down2 → body → up1 → up2 → refine → out

    分辨率：512 → 256 → 128 →(body)→ 256 → 512；通道：32 → 64 → 128 → 64 → 32
    """

    stem_k = 5
    refine_ks = (5, 5)
    body_blocks = 3          # 对齐部署模型：实测 43.57 GMACs 对应 128² 级约 3 个残差块
    width = 1.0

    def __init__(self, ch: int = 32):
        super().__init__()
        c1, c2, c3, c4, c5 = (int(ch * self.width), int(ch * 2 * self.width),
                              int(ch * 4 * self.width), int(ch * 2 * self.width),
                              int(ch * self.width))
        self.channels = (c1, c2, c3, c4, c5)
        self.stem = self._block(3, c1, self.stem_k)
        self.down1 = self._block(c1, c2, 3, s=2)
        self.down2 = self._block(c2, c3, 3, s=2) if self.with_down2 else nn.Identity()
        self.body = nn.Sequential(*[self._res(c3) for _ in range(self.body_blocks)])
        self.up1 = self._block(c3, c4, 3)
        self.skip1 = nn.Conv2d(c2, c4, 1) if c2 != c4 else nn.Identity()
        self.up2 = self._block(c4, c5, 3)
        self.skip2 = nn.Conv2d(c1, c5, 1) if c1 != c5 else nn.Identity()
        self.refine = nn.Sequential(*[self._block(c5, c5, k) for k in self.refine_ks])
        self.out = nn.Conv2d(c5, 3, 3, 1, 1)
        self.register_buffer("mean", torch.tensor(INPUT_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(INPUT_STD).view(1, 3, 1, 1))

    # --- 可被子类覆盖的构造器 -------------------------------------------- #
    with_down2 = True

    def _block(self, ci, co, k=3, s=1, d=1):
        return CB(ci, co, k, s, d)

    def _res(self, ch):
        return ResBlock(ch)

    # --- 前向 ------------------------------------------------------------- #
    def forward(self, x):
        x = (x - self.mean) / self.std                 # ImageNet 反标准化回 [0,1] 量级
        s1 = self.stem(x)                              # 512², c1
        s2 = self.down1(s1)                            # 256², c2
        x = self.down2(s2)                             # 128², c3
        x = self.body(x)
        x = self.up1(F.interpolate(x, scale_factor=2, mode="nearest"))   # 256², c4
        x = x + self.skip1(s2)
        x = self.up2(F.interpolate(x, scale_factor=2, mode="nearest"))   # 512², c5
        x = x + self.skip2(s1)
        x = self.refine(x)
        return self.out(x) * 127.5 + 127.5             # [0,255]


# --------------------------------------------------------------------------- #
class ADN_B(ADNBase):
    """准确率/结构基线：5×5 入口 + 3 个瓶颈残差块 + 两个 5×5 细化层（对齐部署模型实测 43.57 GMACs）"""


class ADN_S(ADNBase):
    """轻量变体：入口核 5×5→3×3，全部 3×3 换深度可分离，通道 0.75×，瓶颈块 4 个

    动机：M2 的谱分析显示"低秩截断会掉画质"，说明该模型没有冗余秩；
          那么降算力更现实的路径是**换卷积形态**（可分离卷积）+ 减少通道数，
          而不是在同形态内做低秩近似。
    """

    stem_k = 3
    body_blocks = 4
    width = 0.75

    def _block(self, ci, co, k=3, s=1, d=1):
        return DSep(ci, co, k, s)


class ADN_A(ADNBase):
    """注意力变体：瓶颈块与解码器各级插入 SE（通道重标定）

    动机：M4 观测到输出存在系统性色偏、平面区域有伪影，
          通道注意力可在不增加分辨率的代价下重分配"颜色/结构"通道的权重。
    """

    def _res(self, ch):
        return ResBlock(ch, se=True)

    def _block(self, ci, co, k=3, s=1, d=1):
        return nn.Sequential(CB(ci, co, k, s, d), SE(co))


class ADN_D(nn.Module):
    """空洞卷积变体：去掉 128² 下采样级，瓶颈在 256² 上用 d=1/2/4 交替的空洞 3×3

    动机：下采样到 1/8 会损失脸部细节与描边锐度（PortraitSketch 对照实验也提示
          "分辨率层级影响线条质量"）。用空洞卷积在 1/4 分辨率上扩大感受野，
          可以少一次下采样而保持同等视野。
    """

    def __init__(self, ch: int = 32):
        super().__init__()
        c1, c2 = int(ch), int(ch * 2)                      # 32, 64
        self.channels = (c1, c2)
        self.stem = CB(3, c1, 3)                           # 512², 32
        self.down1 = CB(c1, c2, 3, s=2)                    # 256², 64
        self.body = nn.Sequential(*[ResBlock(c2, d=[1, 2, 4][i % 3]) for i in range(6)])
        self.up = CB(c2, c1, 3)                            # 256², 32（随后上采样到 512²）
        self.refine = nn.Sequential(CB(c1, c1, 5), CB(c1, c1, 5))
        self.out = nn.Conv2d(c1, 3, 3, 1, 1)
        self.register_buffer("mean", torch.tensor(INPUT_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(INPUT_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        s1 = self.stem(x)                                  # 512², 32
        x = self.down1(s1)                                 # 256², 64
        x = self.body(x)                                   # 256², 64（空洞感受野 ≈ 原 128² 级）
        x = F.interpolate(x, scale_factor=2, mode="nearest")   # 512², 64
        x = self.up(x) + s1                                # 512², 32
        x = self.refine(x)
        return self.out(x) * 127.5 + 127.5


class ADN_M(ADNBase):
    """多尾融合变体：推理期保留 support tail（粗粒度），上采样后与 main 特征融合

    动机：原 DTGAN 的 support tail 只在训练期提供监督、推理期被丢弃。
          本变体把它作为"低分辨率风格先验"在 512² 上融合，等价于给网络一个
          "粗到细"的内部引导，可能减少大色块的抖动（伪影）。
    """

    def __init__(self, ch=32):
        super().__init__(ch)
        c1, c2, c3, c4, c5 = self.channels
        self.support = nn.Sequential(CB(c4, c4 // 2, 3), nn.Conv2d(c4 // 2, 3, 3, 1, 1))
        self.fuse = nn.Conv2d(c5 + 3, c5, 1)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        s1 = self.stem(x)
        s2 = self.down1(s1)
        x = self.down2(s2)
        x = self.body(x)
        u1 = self.up1(F.interpolate(x, scale_factor=2, mode="nearest"))
        u1 = u1 + self.skip1(s2)
        coarse = self.support(u1)                                     # 256², 3
        x = self.up2(F.interpolate(u1, scale_factor=2, mode="nearest"))
        x = x + self.skip2(s1)
        coarse_up = F.interpolate(coarse, size=x.shape[-2:], mode="bicubic", align_corners=False)
        x = x + torch.sigmoid(self.gate) * self.fuse(torch.cat([x, coarse_up], 1))
        x = self.refine(x)
        return self.out(x) * 127.5 + 127.5


REGISTRY = {
    "ADN-B": ADN_B,   # Baseline
    "ADN-S": ADN_S,   # Separable
    "ADN-A": ADN_A,   # Attention
    "ADN-D": ADN_D,   # Dilated
    "ADN-M": ADN_M,   # Multi-tail
}


def build(name: str, **kw) -> nn.Module:
    return REGISTRY[name](**kw)


if __name__ == "__main__":
    for k, cls in REGISTRY.items():
        m = cls()
        print(f"{k:6s} {cls.__name__:8s} params {sum(p.numel() for p in m.parameters())/1e6:7.3f} M")
