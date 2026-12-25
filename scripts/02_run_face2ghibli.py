"""02 Face to Ghibli-c1 批量复现 + 输入尺寸基准。

用法：
    python Anime_v3/scripts/02_run_face2ghibli.py                    # 用工程里的人脸图
    python Anime_v3/scripts/02_run_face2ghibli.py --limit 6
    python Anime_v3/scripts/02_run_face2ghibli.py --input <目录或图片>
    python Anime_v3/scripts/02_run_face2ghibli.py --benchmark        # 尺寸基准
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))

from animeganv3 import AnimeGanV3, side_by_side  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(inp: Path | None, limit: int) -> list[Path]:
    if inp and inp.exists():
        if inp.is_file():
            return [inp]
        return sorted(f for f in inp.rglob("*") if f.suffix.lower() in EXTS)[:limit]
    # 默认：优先用主工程已下载的人脸图
    for sub in ("data/raw/faces_run", "data/raw/faces_input"):
        d = REPO / sub
        if d.exists():
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in EXTS)
            if files:
                return files[:limit]
    d = ROOT / "inputs"
    return sorted(f for f in d.iterdir() if f.suffix.lower() in EXTS)[:limit]


def make_grid(pairs: list[tuple[Path, Image.Image, Image.Image]], out: Path, cell: int = 360):
    """输入 | 输出 两列，每行一个样本。"""
    if not pairs:
        return
    rows = len(pairs)
    canvas = Image.new("RGB", (2 * (cell + 8) + 8, rows * (cell + 26) + 8), (18, 18, 22))
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), "INPUT (real face)", fill=(255, 220, 120))
    d.text((cell + 16, 6), "OUTPUT (AnimeGANv3 Ghibli-c1)", fill=(150, 210, 255))
    for i, (src_p, src, res) in enumerate(pairs):
        y = 24 + i * (cell + 26)
        canvas.paste(src.resize((cell, cell), Image.LANCZOS), (8, y))
        canvas.paste(res.resize((cell, cell), Image.LANCZOS), (cell + 16, y))
        d.text((8, y + cell + 2), src_p.name[:48], fill=(150, 150, 160))
    canvas.save(out)


def benchmark(model_path: Path, sizes: list[int]) -> dict:
    """测试模型对输入尺寸的敏感性（动态 H/W）。"""
    print()
    print("=" * 78)
    print("输入尺寸基准（模型是动态 shape，实测不同尺寸的成本与画质）")
    print("=" * 78)
    out = {}
    dummy = None
    for s in sizes:
        m = AnimeGanV3(model_path, size=s)
        m.warmup(2)
        if dummy is None:
            faces = collect_images(None, 1)
            dummy = Image.open(faces[0]).convert("RGB") if faces else Image.new("RGB", (s, s), (180, 150, 130))
        ts = []
        for _ in range(5):
            _, dt = m.convert(dummy)
            ts.append(dt)
        ts.sort()
        out[s] = {"median_ms": round(ts[len(ts) // 2] * 1000, 1),
                  "mean_ms": round(sum(ts) / len(ts) * 1000, 1),
                  "min_ms": round(ts[0] * 1000, 1)}
        print(f"  {s}×{s}:  中位 {out[s]['median_ms']:7.1f} ms   平均 {out[s]['mean_ms']:7.1f} ms")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/AnimeGANv3_large_Ghibli_c1_e299.onnx")
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default="outputs/ghibli")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        print(f"[FAIL] 模型不存在: {model_path}")
        sys.exit(1)

    print("=" * 78)
    print("AnimeGANv3 · Face to Ghibli-c1 复现")
    print("=" * 78)
    model = AnimeGanV3(model_path, size=args.size)
    info = model.describe()
    for k in ("file", "size_mb", "providers", "layout", "dynamic_size", "infer_size"):
        print(f"  {k:14s}: {info[k]}")
    w = model.warmup(3)
    print(f"  预热          : {w*1000:.1f} ms/次")

    report = {"model": info, "warmup_ms": round(w * 1000, 1), "runs": []}

    if args.benchmark:
        report["benchmark"] = benchmark(model_path, [256, 384, 512, 768])
        rp = ROOT / "outputs/benchmark.json"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告: {rp}")
        return

    inp = Path(args.input) if args.input else None
    faces = collect_images(inp, args.limit)
    if not faces:
        print("[WARN] 没有输入图片")
        sys.exit(0)
    print(f"  输入图片      : {len(faces)} 张")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("-" * 78)
    pairs = []
    for f in faces:
        src = Image.open(f).convert("RGB")
        res, dt = model.convert(src)
        res.save(out_dir / f"{f.stem}_ghibli.png")
        side_by_side(src, res).save(out_dir / f"{f.stem}_compare.png")
        pairs.append((f, src, res))
        print(f"  {f.name:26s} {dt*1000:7.1f} ms  {src.size} -> {res.size}")
        report["runs"].append({"input": str(f), "seconds": round(dt, 4), "size": list(src.size)})

    grid = out_dir / "ghibli_grid.png"
    make_grid(pairs, grid)
    print("-" * 78)
    if report["runs"]:
        avg = sum(r["seconds"] for r in report["runs"]) / len(report["runs"])
        print(f"  平均 {avg*1000:.1f} ms/张")
        report["avg_ms"] = round(avg * 1000, 1)
    print(f"  输出目录: {out_dir}")
    print(f"  汇总大图: {grid}")

    rp = ROOT / "outputs/report.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  数据报告: {rp}")


if __name__ == "__main__":
    main()
