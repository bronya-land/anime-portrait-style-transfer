"""41 启动「人像动漫化系统」

做三件事：
  1. 检查模型与前端资源是否齐全（缺了直接说清缺哪个）
  2. 用 serve_web.py 起本地静态服务（HTTP + wasm MIME + COOP/COEP）
  3. 可选自动打开浏览器到 /anime.html

为什么要用服务而不是双击 html：
  file:// 下浏览器禁止加载 .wasm（MIME 错误），且 ORT 多线程需要 COOP/COEP 响应头；
  这两个问题 serve_web.py 都已经处理。

用法：
    python Anime_v3/scripts/41_start_system.py            # 默认 127.0.0.1:8090
    python Anime_v3/scripts/41_start_system.py --open      # 起服务并打开浏览器
    python Anime_v3/scripts/41_start_system.py --port 9000
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # Anime_v3/
WEB = ROOT / "web"
NEED = {
    "页面": WEB / "anime.html",
    "前端逻辑": WEB / "anime.js",
    "数学核心": WEB / "playground_core.js",
    "模型": WEB / "models" / "int8_protect.onnx",
    "ORT 运行时": WEB / "vendor" / "ort" / "ort.webgpu.bundle.min.mjs",
    "ORT wasm": WEB / "vendor" / "ort" / "ort-wasm-simd-threaded.jsep.wasm",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()

    print("=" * 70)
    print("人像动漫化系统 · 启动检查")
    print("=" * 70)
    missing = []
    for name, p in NEED.items():
        ok = p.exists()
        size = f"{p.stat().st_size/1048576:.2f} MB" if ok else "-"
        print(f"  {'OK  ' if ok else 'MISS'} {name:10s} {p.relative_to(ROOT)}  {size}")
        if not ok:
            missing.append(str(p))
    if missing:
        print("\n[FAIL] 缺少资源，请先补齐：")
        for m in missing:
            print("   -", m)
        return 1

    url = f"http://127.0.0.1:{a.port}/anime.html"
    print("-" * 70)
    print(f"  打开: {url}")
    print("  · 首次推理会下载并初始化 WASM/WebGPU（1–3 秒），之后每张 0.3–1 秒")
    print("  · Ctrl+C 停止服务")
    print("=" * 70)
    if a.open:
        webbrowser.open(url)

    cmd = [sys.executable, str(ROOT / "scripts" / "serve_web.py"), "--port", str(a.port)]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
