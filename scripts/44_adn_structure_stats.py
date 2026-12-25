"""44 统计 ADN 五个结构的参数量、MACs 与 CPU 延迟（结构对比的定量依据）

课程设计第一阶段只要"结构"，但结构之间的差异必须量化才有说服力，因此这里给
每个变体算三个数：参数量（体积）、MACs@512²（算力）、CPU 延迟（实测）。

用法：python Anime_v3/scripts/44_adn_structure_stats.py
产物：outputs/exp_v3/adn_structures.{json,md}
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models" / "arch"))
sys.path.insert(0, str(ROOT / "scripts"))
import adn  # noqa: E402
import exp_common as C  # noqa: E402

SIZE = 512
REPS = 3


class MacCounter:
    """按 Conv2d 输出尺寸统计乘加次数（MACs）。"""

    def __init__(self):
        self.macs = 0
        self.handles = []

    def attach(self, model: nn.Module):
        def hook(mod, inp, out):
            h, w = out.shape[-2:]
            k = mod.kernel_size[0] * mod.kernel_size[1]
            cin = mod.in_channels // mod.groups
            self.macs += k * cin * mod.out_channels * h * w
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(hook))
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def main() -> None:
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    rows = []
    x = torch.rand(1, 3, SIZE, SIZE)
    for name, cls in adn.REGISTRY.items():
        model = cls().eval()
        n_params = sum(p.numel() for p in model.parameters())
        counter = MacCounter().attach(model)
        with torch.no_grad():
            y = model(x)
        counter.detach()
        out_shape = tuple(y.shape)
        lats = []
        with torch.no_grad():
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(x)
                lats.append((time.perf_counter() - t0) * 1000)
        lats.sort()
        rows.append({
            "name": name, "class": cls.__name__,
            "params_m": round(n_params / 1e6, 3),
            "macs_g": round(counter.macs / 1e9, 2),
            "latency_ms": round(lats[len(lats) // 2], 1),
            "out": str(out_shape),
            "doc": (cls.__doc__ or "").strip().splitlines()[0],
        })
        print(f"{name:6s} {cls.__name__:8s} params {rows[-1]['params_m']:6.3f}M  "
              f"MACs {rows[-1]['macs_g']:7.2f}G  {rows[-1]['latency_ms']:7.1f} ms  out {out_shape}")

    header = ["结构", "参数量", "MACs@512²", "CPU 延迟", "首句说明"]
    body = [[r["name"], f'{r["params_m"]:.2f} M', f'{r["macs_g"]:.1f} G',
             f'{r["latency_ms"]:.0f} ms', r["doc"]] for r in rows]
    md = ["# ADN 五个结构的规模对比（`44_adn_structure_stats.py` 实测）", "",
          "计时为单线程 PyTorch CPU 前向中位数（3 次），仅作**结构间相对比较**，",
          "与 ONNX Runtime 的绝对延迟不可直接比。", "",
          C.md_table(header, body, ["l", "r", "r", "r", "l"])]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / "adn_structures.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    C.write_json(C.OUT_DIR / "adn_structures.json", {"input": [1, 3, SIZE, SIZE], "rows": rows})
    print("\n" + "\n".join(md))
    print(f"wrote {C.OUT_DIR / 'adn_structures.json'}")


if __name__ == "__main__":
    main()
