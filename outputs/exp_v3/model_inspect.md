# 模型文件读出来的事实（`30_inspect_models.py` 自动生成）

| 变体 | 文件 | 体积 MB | 节点 | 参数量(全部) | 卷积参数 | MACs(G)@512 | opset |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| v1_baseline | AnimeCharacter.onnx | 6.65 | 206 | 1,734,100 | 1,731,783 | 43.57 | ai.onnx:9,ai.onnx.ml:2 |
| raw_dynamic | AnimeGANv3_large_Ghibli_c1_e299.onnx | 6.65 | 200 | 1,734,092 | 1,731,777 | —（输入动态，不可静态推导） | ai.onnx:9,ai.onnx.ml:2 |
| portrait_sketch | AnimeGANv3_PortraitSketch_25.onnx | 4.04 | 414 | 1,043,969 | 1,043,905 | —（输入动态，不可静态推导） | ai.onnx:13,ai.onnx.ml:2 |

## v1 的权重分布（决定低秩分解能压多少）

| 项 | 值 |
| :--- | :--- |
| 卷积核数量 | 42 |
| 权元素总数 | 1,731,783 |
| 5×5 / 3×3 / 1×1 核数 | 2 / 24 / 16 |
| 均值 / 标准差 | -0.001723 / 0.076245 |
| |w|max | 2.588944 |
| 近零权重占比 | 0.000% |

## v1 最贵的 12 个卷积层（71% 算力在 main 解码器）

| 层名 | 核 | 通道 | 输出 | GMACs | 参数量 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| generator/main/Conv_8/Conv2D | 5x5 | 32->32 | 512x512 | 6.711 | 25600 |
| generator/main/Conv_3/Conv2D | 3x3 | 128->64 | 256x256 | 4.832 | 73728 |
| generator/main/Conv_6/Conv2D | 3x3 | 64->32 | 512x512 | 4.832 | 18432 |
| generator/base/Conv_3/Conv2D | 3x3 | 64->64 | 256x256 | 2.416 | 36864 |
| generator/base/Conv_6/Conv2D | 3x3 | 128->128 | 128x128 | 2.416 | 147456 |
| generator/main/Conv/Conv2D | 3x3 | 128->128 | 128x128 | 2.416 | 147456 |
| generator/main/Conv_1/Conv2D | 3x3 | 128->128 | 128x128 | 2.416 | 147456 |
| generator/main/Conv_2/Conv2D | 3x3 | 128->128 | 128x128 | 2.416 | 147456 |
| generator/main/Conv_4/Conv2D | 3x3 | 64->64 | 256x256 | 2.416 | 36864 |
| generator/main/Conv_5/Conv2D | 3x3 | 64->64 | 256x256 | 2.416 | 36864 |
| generator/main/Conv_7/Conv2D | 3x3 | 32->32 | 512x512 | 2.416 | 9216 |
| generator/base/Conv_2/Conv2D | 3x3 | 32->64 | 256x256 | 1.208 | 18432 |
