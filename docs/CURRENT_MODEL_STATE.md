# 当前模型状态（修改前必读）

> **这份文档记录 `AnimeCharacter.onnx` 的确切规格。任何后续修改都必须保持这里的约定，
> 否则在平台上又会出偏色/过曝。**
>
> 最后更新：2026-10-07　状态：**平台测试通过 ✅**

---

## 1. 文件现状

```
D:\intelligence_system\Anime_v3\models\
├── AnimeCharacter.onnx                    6,971,907 字节  ★ 部署用（唯一保留的部署版）
├── AnimeGANv3_large_Ghibli_c1_e299.onnx   6,971,598 字节    原始未改动模型（本地参考用）
├── Resnet50_Final.onnx                    109 MB           人脸检测（备用，未用）
└── parsing_parsenet.onnx                  85 MB            人脸解析（备用，未用）
```

**用户已删除所有中间变体**（`_in01_out01` / `_in01_out0255` / `_in0255_*` / `_nchw*` / `_static*` /
`probe_*`），并**把 imnet512 版重命名为 `AnimeCharacter.onnx`**。

⚠️ **因此：`AnimeCharacter.onnx` 不是"原始模型"，而是"已完成平台适配的部署版"。**
不要再假设它是干净的 NCHW 包装版。

---

## 2. `AnimeCharacter.onnx` 的确切规格（实测）

| 项目 | 值 |
|---|---|
| 文件大小 | 6,971,907 字节 |
| 输入 | `input`，`[1, 3, 512, 512]` float32，**NCHW** |
| 输出 | `output`，`[1, 3, 512, 512]` float32，**NCHW** |
| 节点数 | **206**（原始模型 202 + 入口 2 + 出口 2） |
| `onnx.checker` | ✅ 通过 |
| 平台测试 | ✅ **通过** |

### 完整数据通路（实测节点）

```
平台喂入：raw 图片
  │  平台自动缩放到 512×512、除以 255、ImageNet 标准化
  ▼
input  [1,3,512,512]  =  (p/255 − mean) / std      值域约 [-2.05, +2.57]
  │
  │  Mul(input, inv_a)                     ← 逐通道缩放
  │  Add(·, inv_b)                         ← 逐通道偏移
  ▼
inv_out  =  2*(p/255) − 1                          值域 [-1,1]  ✅ 模型期望值域
  │
  │  Transpose → Pad → Conv ... → Tanh              核心 DTGAN 网络
  ▼
core_out  =  [-1, 1]
  │
  │  Add(core_out, ONE)                    ONE = 1.0
  │  Mul(·, POST_SCALE)                    POST_SCALE = 127.5
  ▼
output  [1,3,512,512]  =  (y + 1) * 127.5          值域 [0,255]  ✅ 平台直接出图
```

### 关键常量（改动时不要动这两个）

```python
inv_a = [0.458, 0.448, 0.450]        # = 2 × [0.229, 0.224, 0.225]      逐通道
inv_b = [-0.030, -0.088, -0.188]     # = 2 × [0.485, 0.456, 0.406] − 1  逐通道
ONE        = 1.0                     # 标量
POST_SCALE = 127.5                   # 标量
```

**推导**（为什么这样可以还原）：

```
平台：  x_in = (p/255 − mean) / std
目标：  x_net = 2*(p/255) − 1          （模型训练时的归一化）
代入：  x_in*(2*std) + (2*mean − 1)
      = ((p/255 − mean)/std)*(2*std) + 2*mean − 1
      = 2*(p/255 − mean) + 2*mean − 1
      = 2*(p/255) − 1                  ✅ 恒等
```

---

## 3. 修改这份模型时必须遵守的三条

### ① 输入约定：`[0,1]` 的 NCHW

平台的预处理是**固定的**（自动缩放 + `/255` + ImageNet 标准化），不会因为你换模型而改变。
所以**任何新模型的入口都必须能吃掉 `(p/255 − mean)/std` 这个值域**。

- 若网络是 `[-1,1]` 训练的 → 入口必须带 `inv_a` / `inv_b` 这对逆变换
- 若网络是 `[0,1]` 训练的 → 入口要带 `Mul(x, std) + Add(·, mean)` 把值域还原到 `[0,1]`

### ② 输出约定：`[0,255]`

平台把模型输出**直接当像素**用（不额外归一化），所以出口必须是 `(y+1)*127.5`。

### ③ 形状：固定 `[1,3,512,512]`

平台的"自动探测输入维度"依赖**具体整数**。**绝不能改回符号维度**（`unk__*` 之类），
否则又会报「探测到输入形状 null」。

---

## 4. 如果要改，改哪里

| 需求 | 做法 | 注意 |
|---|---|---|
| **换风格模型**（比如 face2comic） | 对新模型依次执行 `05_wrap_nchw.py` → `11_bake_imagenet_inverse.py` | 两个脚本都要跑，缺一不可 |
| **换尺寸**（如 768、1024） | 用 `05_wrap_nchw.py --size 768` 后再 `11_bake_imagenet_inverse.py` | 尺寸必须是 **32 的倍数** |
| **只换压缩/量化** | 在**最后**做，不要破坏入口/出口那 4 个节点 | 量化前先跑一次 `onnx.checker` |
| **本地前端用** | 用 `AnimeGANv3_large_Ghibli_c1_e299.onnx`（原始动态尺寸版），**不要**用部署版 | 部署版输入是给平台归一化过的，前端喂 `[0,1]` 会偏色 |

**验证命令**（改完必跑）：

```powershell
cd D:\intelligence_system\Anime_v3

# 1) 结构自检：应看到 inv_a=[0.458,0.448,0.45]、inv_b=[-0.03,-0.088,-0.188]
python -c "import onnx,numpy as np;from onnx import numpy_helper;m=onnx.load('models/AnimeCharacter.onnx');g=m.graph;ini={i.name:numpy_helper.to_array(i).flatten().tolist() for i in g.initializer if i.name in ('inv_a','inv_b','ONE','POST_SCALE')};print(ini)"

# 2) 模拟平台链路，确认输出落在 [0,255] 且与正确路径等价
python scripts\11_bake_imagenet_inverse.py --model models\AnimeGANv3_large_Ghibli_c1_e299.onnx
```

---

## 5. 一句话备忘

> **`AnimeCharacter.onnx` = 原始 AnimeGANv3 Ghibli-c1 + NCHW 包装 + ImageNet 逆变换 + `[0,255]` 输出。**
> 输入给 `[0,1]` 的 NCHW（平台会自己做成 `(p/255−mean)/std`），输出直接是 `[0,255]` 像素。
> 尺寸固定 512×512，必须能被 32 整除。**平台已测试通过。**

---

## 6. 相关的改进实验（2026 本次）

| 变体 | 文件 | 接口是否变 | 用途 |
|---|---|---|---|
| `models/exp/m1_fused.onnx` | 206→132 节点、opset11、静态形状、原生 InstanceNormalization | **不变**（maxdiff ≤1/255、ΔE ≤0.0002） | 图规范化基线；也是量化的前置图 |
| `models/exp/m3_f5_qdq_protect.onnx` | INT8 per-channel QDQ，**保护首尾卷积** | **不变** | 体积 1.82 MB（0.27×）、延迟 346–361 ms、PSNR 33.8 dB |
| `models/exp/m2_*.onnx` | 低秩 SVD 分解 | 不变 | 压缩实验（结论：无微调不可用） |

完整方法与数值见 **`IMPROVEMENT_EXPERIMENTS_V3.md`**（五种方法的算法对比 + 实测），
复现脚本 `scripts/30_*.py` ~ `scripts/35_*.py`，产物在 `outputs/exp_v3/`。
