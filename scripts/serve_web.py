"""Anime_v3 前端静态服务器。

为什么不能直接双击 index.html：
  1. `file://` 下浏览器禁止加载 .wasm 与 ES module（CORS 限制）
  2. WebAssembly 要求 Content-Type 为 `application/wasm`，否则报
     "Incorrect response MIME type"
  3. 若将来要加摄像头功能，getUserMedia 需要 secure context，
     `http://localhost` 视为安全

用法：
    python Anime_v3/scripts/serve_web.py                 # 默认 127.0.0.1:8090
    python Anime_v3/scripts/serve_web.py --port 9000
    python Anime_v3/scripts/serve_web.py --open
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import socket
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # Anime_v3/
WEB = ROOT / "web"
LOG_FILE = ROOT / "outputs" / "web_selftest.log"

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".onnx")


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        # WebAssembly 多线程（onnxruntime-web 的 numThreads>1）要求"跨源隔离"，
        # 否则 ORT 会自动退回单线程（512² 推理会慢 3–4 倍）。
        # 本服务只在本机提供同源静态文件，开 COOP/COEP 是安全的。
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def guess_type(self, path):
        if str(path).endswith(".onnx"):
            return "application/octet-stream"
        return super().guess_type(path)

    def do_POST(self):
        # 前端自检日志回传：无头浏览器截图不可靠，用文本验证
        if self.path.startswith("/api/debug/log"):
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(n) if n > 0 else b""
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            LOG_FILE.write_bytes(body)
            payload = json.dumps({"ok": True, "bytes": len(body)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        line = fmt % args
        if "/api/" in line or "POST" in line:
            sys.stderr.write(f"  {line}\n")


def free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    print("=" * 74)
    print("AnimeGANv3 · 吉卜力风格转换 · 前端服务器")
    print("=" * 74)
    if not (WEB / "index.html").exists():
        print(f"[FAIL] 找不到 {WEB / 'index.html'}")
        return 1
    models = sorted((WEB / "models").glob("*.onnx")) if (WEB / "models").exists() else []
    ort = WEB / "vendor" / "ort"
    print(f"  页面目录 : {WEB}")
    print(f"  模型     : {[m.name for m in models]}")
    if not ort.exists():
        print(f"  [WARN] 缺少前端依赖 {ort}")
    for f in ("ort.webgpu.bundle.min.mjs", "ort-wasm-simd-threaded.jsep.wasm"):
        p = ort / f
        print(f"    {'OK  ' if p.exists() else 'MISS'} {f}")

    port = args.port
    while not free(args.host, port) and port < args.port + 20:
        print(f"  端口 {port} 被占用，改用 {port + 1}")
        port += 1

    httpd = ThreadingHTTPServer((args.host, port), partial(Handler, directory=str(WEB)))
    url = f"http://{args.host}:{port}/"
    print("-" * 74)
    print(f"  已启动: {url}")
    print("  · 用 localhost 访问（不要用局域网 IP）")
    print("  · Ctrl+C 停止")
    print("=" * 74)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止…")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
