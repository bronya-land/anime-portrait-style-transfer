"""36 为前端自检准备参考数据（Python 侧真值）。

前端 playground_core.js 里的预处理/后处理/布局映射如果写错，浏览器里只会表现为
"颜色怪怪的"，很难定位。所以先用 Python + onnxruntime 算一份真值，再用 Node
跑同一份 JS 核心做逐像素对账（37_selftest_playground.mjs）。

产物（outputs/exp_v3/selftest/）：
  rgba512.bin        512×512 RGBA 字节（模拟 canvas getImageData）
  nchw_in.bin        AnimeCharacter.onnx 的输入张量（ImageNet 标准化）
  nchw_out.bin       AnimeCharacter.onnx 的输出张量
  nchw_out_u8.bin    后处理 [0,255] 后的 RGBA 字节
  nhwc_in.bin        原始模型（NHWC 动态）的输入张量 [-1,1]
  nhwc_out.bin       原始模型的输出张量
  meta.json

用法：python Anime_v3/scripts/36_prep_selftest.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as C  # noqa: E402

OUT = C.OUT_DIR / "selftest"
SIZE = 512


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    name, img = C.eval_images(1)[0]
    im = img.resize((SIZE, SIZE), Image.LANCZOS)
    rgba = np.dstack([np.asarray(im), np.full((SIZE, SIZE), 255, np.uint8)]).astype(np.uint8)
    (OUT / "rgba512.bin").write_bytes(rgba.tobytes())

    meta = {"image": name, "size": SIZE}

    # ---- NCHW 部署版：ImageNet 标准化 -> [0,255] ----
    x = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    x = ((x - np.asarray(C.IM_MEAN).reshape(1, 3, 1, 1)) /
         np.asarray(C.IM_STD).reshape(1, 3, 1, 1)).astype(np.float32)
    (OUT / "nchw_in.bin").write_bytes(np.ascontiguousarray(x).tobytes())

    s, nm, on = C.load_session(C.BASELINE)
    y = s.run(None, {nm: x})[0].astype(np.float32)
    (OUT / "nchw_out.bin").write_bytes(np.ascontiguousarray(y).tobytes())
    u8 = np.clip(np.rint(y[0].transpose(1, 2, 0)), 0, 255).astype(np.uint8)
    (OUT / "nchw_out_u8.bin").write_bytes(
        np.dstack([u8, np.full((SIZE, SIZE), 255, np.uint8)]).astype(np.uint8).tobytes())
    meta["nchw"] = {"model": C.BASELINE.name, "in_dims": list(x.shape), "out_dims": list(y.shape),
                    "in_range": [float(x.min()), float(x.max())],
                    "out_range": [float(y.min()), float(y.max())]}

    # ---- NHWC 原始版：[-1,1] ----
    raw_path = C.ROOT / "models" / "AnimeGANv3_large_Ghibli_c1_e299.onnx"
    xr = (np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] * (2.0 / 255.0) - 1.0)
    xr = np.ascontiguousarray(xr.transpose(0, 2, 3, 1))            # NHWC
    (OUT / "nhwc_in.bin").write_bytes(xr.tobytes())
    sr, nr, _ = C.load_session(raw_path)
    yr = sr.run(None, {nr: xr})[0].astype(np.float32)               # NHWC
    (OUT / "nhwc_out.bin").write_bytes(np.ascontiguousarray(yr).tobytes())
    meta["nhwc"] = {"model": raw_path.name, "in_dims": list(xr.shape), "out_dims": list(yr.shape),
                    "in_range": [float(xr.min()), float(xr.max())],
                    "out_range": [float(yr.min()), float(yr.max())]}

    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
