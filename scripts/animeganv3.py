"""AnimeGANv3 肖像风格 ONNX 推理模块（纯 ONNX Runtime，不依赖 torch）。

与 AnimeGANv2 的关键差异（均为本机实测）：
  ┌──────────────┬────────────────────┬────────────────────┐
  │              │ AnimeGANv2         │ AnimeGANv3 portrait│
  ├──────────────┼────────────────────┼────────────────────┤
  │ 布局         │ NHWC [1,H,W,3]     │ NHWC [1,H,W,3]     │
  │ 输入尺寸     │ 固定 256×256       │ **动态**（H/W 未固定）│
  │ 输入归一化   │ [-1,1]             │ [-1,1]             │
  │ 输出         │ [-1,1]             │ [-1,1]（末端 Tanh）│
  │ 体积         │ 8.25 MB            │ 6.65 MB            │
  │ opset        │ 13                 │ 9                  │
  │ 节点数       │ 387                │ 200                │
  └──────────────┴────────────────────┴────────────────────┘

归一化配置是通过 3×4 穷举对照实验确定的（见 scripts/01_normalization_ablation.py）：
只有 in=[-1,1] + out=(y+1)*127.5 这一组能还原出自然光照，
其余组合要么黑屏、要么全白、要么明显偏色。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

MEAN = 127.5
STD = 127.5
DEFAULT_SIZE = 512


class AnimeGanV3:
    """AnimeGANv3 肖像风格模型封装（Ghibli / PortraitSketch / 未来可换 comic）。"""

    def __init__(self, model_path: str | Path, providers: list[str] | None = None,
                 size: int = DEFAULT_SIZE):
        import onnxruntime as ort

        self.path = Path(model_path)
        if not self.path.exists():
            raise FileNotFoundError(f"模型不存在: {self.path}")
        self.size = size

        avail = ort.get_available_providers()
        if providers is None:
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3          # 抑制 CUDA EP 加载失败的告警刷屏
        self.sess = ort.InferenceSession(str(self.path), sess_options=so, providers=providers)
        self.providers = self.sess.get_providers()

        inp = self.sess.get_inputs()[0]
        out = self.sess.get_outputs()[0]
        self.input_name, self.output_name = inp.name, out.name
        self.input_shape, self.output_shape = inp.shape, out.shape
        # 末维为 3 -> NHWC（AnimeGANv3 与 v2 都是 NHWC）
        self.nhwc = (inp.shape[-1] == 3) if inp.shape else True
        self.dynamic_size = not all(isinstance(d, int) and d > 0 for d in inp.shape[1:3])

    # ------------------------------------------------------------------ #
    def describe(self) -> dict:
        return {
            "file": self.path.name,
            "size_bytes": self.path.stat().st_size,
            "size_mb": round(self.path.stat().st_size / 1024 / 1024, 2),
            "providers": self.providers,
            "input": {"name": self.input_name, "shape": self.input_shape},
            "output": {"name": self.output_name, "shape": self.output_shape},
            "layout": "NHWC" if self.nhwc else "NCHW",
            "dynamic_size": self.dynamic_size,
            "infer_size": self.size,
        }

    def _letterbox(self, img: Image.Image):
        """等比缩放 + 灰边填充，返回 (张量, 裁回框)。保持人脸不变形。"""
        size = self.size
        w, h = img.size
        scale = size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = Image.new("RGB", (size, size), (128, 128, 128))
        left, top = (size - nw) // 2, (size - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.LANCZOS), (left, top))

        arr = (np.asarray(canvas, dtype=np.float32) - MEAN) / STD      # -> [-1,1]
        if self.nhwc:
            tensor = arr[None, ...]
        else:
            tensor = arr.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(tensor), (left, top, left + nw, top + nh)

    @staticmethod
    def _to_image(y: np.ndarray, nhwc: bool = True) -> Image.Image:
        a = y[0]
        if not nhwc:
            a = a.transpose(1, 2, 0)
        a = (a + 1.0) * 127.5        # 固定仿射还原：tanh 输出 [-1,1] -> [0,255]
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))

    # ------------------------------------------------------------------ #
    def run(self, tensor: np.ndarray) -> np.ndarray:
        return self.sess.run([self.output_name], {self.input_name: tensor})[0]

    def warmup(self, times: int = 2) -> float:
        dummy = np.zeros((1, self.size, self.size, 3), dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(times):
            self.run(dummy)
        return (time.perf_counter() - t0) / max(times, 1)

    def convert(self, img: Image.Image, keep_size: bool = True):
        """单张转换，返回 (结果图, 耗时秒)。keep_size=True 时裁回原尺寸。"""
        img = img.convert("RGB")
        tensor, box = self._letterbox(img)
        t0 = time.perf_counter()
        y = self.run(tensor)
        dt = time.perf_counter() - t0
        res = self._to_image(y, self.nhwc)
        if keep_size:
            res = res.crop(box).resize(img.size, Image.LANCZOS)
        return res, dt

    def convert_batch(self, imgs: list[Image.Image]):
        out = []
        t0 = time.perf_counter()
        for im in imgs:
            r, _ = self.convert(im)
            out.append(r)
        return out, time.perf_counter() - t0


def side_by_side(src: Image.Image, dst: Image.Image, gap: int = 8) -> Image.Image:
    w = max(src.width, dst.width)
    h = max(src.height, dst.height)
    c = Image.new("RGB", (w * 2 + gap, h), (24, 24, 28))
    c.paste(src, (0, 0))
    c.paste(dst, (w + gap, 0))
    return c
