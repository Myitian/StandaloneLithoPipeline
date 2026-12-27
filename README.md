# LithoBench 独立推理：版图 → 掩膜 → 光刻仿真

输入一张版图（layout）图像，使用 **LithoBench** 的预训练模型或仓库自带的
`pyilt` / `pylitho` 简单参考方法，输出：

- 优化后的光刻掩膜（mask）
- 光刻仿真结果（resist，最终二值化的显影图形）
- 空中像（aerial）和连续取值的中间结果

整个程序的网络结构、权重加载、光刻光学仿真和 `pyilt` 优化循环都在
[`litho_pipeline.py`](litho_pipeline.py) 中独立实现，**不导入 LithoBench
仓库内的任何 `.py` 文件**。程序只读取仓库中的数据和权重：

- `lithobench/saved/`：预训练权重
- `lithobench/kernel/`：`pylitho` / `pyilt` 使用的光学核

![示例：输入、预训练模型结果与 pyilt/pylitho 结果](examples/preview.png)

> 图中依次为输入版图、`NeuralILT` 掩膜、`DOINN` 仿真结果，以及
> `pyilt` 掩膜和 `pylitho` 仿真结果。示例输入取自 LithoBench 的
> ICCAD2013 `M1_test1` 测试版图（中心 1024×1024 区域）。

## 文件与依赖

| 文件 | 说明 |
| --- | --- |
| `litho_pipeline.py` | 完整程序：模型、权重加载、pylitho 仿真、pyilt 优化、CLI 与 Python API |
| `sample_input.png` | 示例输入版图，1024×1024 二值图 |
| `examples/default/` | 默认组合 `NeuralILT + DOINN` 的示例输出 |
| `examples/pyilt_pylitho/` | `pyilt + pylitho` 的示例输出 |
| `examples/preview.png` | README 和交付预览图 |
| `requirements.txt` | Python 依赖 |
| `THIRD_PARTY_NOTICES.md` | LithoBench 的 MIT 许可与归属说明 |
| `render_video.py` | 基于《Bad Apple!!》视频帧的整活向使用例，脚本中包含较多本地内容依赖，需要运行的话请适当进行调整。输出效果见 Bilibili 视频： |
| `frame_defination.svg` | 导出视频帧的设计稿 |

运行环境：Python ≥ 3.9，PyTorch、NumPy、Pillow。不需要安装
OpenCV、einops、torchvision 或 LithoBench 本身的其他依赖。

```bash
pip install -r requirements.txt
```

`render_video.py` 在 `requirements.txt` 的基础上还额外需要 scikit-image 用于计算 SSIM。

本机验证环境：Python 3.12.10、PyTorch 2.15.0+cu134、NumPy 2.5.5、
Pillow 13.0.0；在 RTX 4050 Laptop（6 GB 显存）和 CPU 上都测试过。

## 快速开始

从当前目录运行：

```bash
python litho_pipeline.py sample_input.png
```

默认配置：

- 掩膜模型：`NeuralILT`
- 仿真模型：`DOINN`
- 权重数据集：`MetalSet`
- 设备：`auto`（有 CUDA 用 CUDA，否则 CPU）
- 输出目录：`outputs/`

默认会在 `outputs/` 下生成：

- `sample_input_mask.png`：二值化掩膜
- `sample_input_aerial.png`：空中像
- `sample_input_resist.png`：最终光刻仿真结果

指定模型、数据集和输出目录：

```bash
# 金属层：用 MetalSet 权重
python litho_pipeline.py layout.png \
  --ilt CFNOILT --litho DOINN --dataset MetalSet -o outputs/metal

# 通孔/接触孔层：用 ViaSet 权重
python litho_pipeline.py contact.png \
  --ilt NeuralILT --litho CFNOLitho --dataset ViaSet -o outputs/via

# 参考方法：pyilt 做掩膜优化，pylitho 做仿真
python litho_pipeline.py layout.png \
  --ilt pyilt --litho pylitho \
  --pyilt-size 1024 --pyilt-iterations 50 \
  --save-soft -o outputs/reference

# 强制使用 CPU
python litho_pipeline.py layout.png --device cpu

# 查看全部选项
python litho_pipeline.py --help
```

也可以从任意工作目录调用，只要传入正确的输入/输出路径即可；权重和光学核默认
按**脚本所在目录**解析，而不是按当前工作目录解析：

```bash
python path/to/litho_pipeline.py path/to/data/layout.png -o path/to/results
```

如果权重或仓库被移动，用以下选项覆盖：

- `--lithobench-root`：LithoBench 仓库根目录
- `--weights-root`：包含 `MetalSet_*/`、`ViaSet_*/` 的权重目录，默认是
  `<lithobench-root>/saved`

## 适用范围与尺度说明

LithoBench 的训练和评估以 **2048×2048 的版图 tile** 为单位：图案通常位于
tile 内部，四周留有空白。预训练网络实际看到的是缩放到各自原生尺寸后的图。
本程序可以处理任意尺寸的自定义图像，但请把输入理解为“一个版图 tile”。只有
输入尺度、留白和图案尺寸与 LithoBench benchmark 一致时，结果才与该 benchmark
的数值设置等价。README 和 `examples/` 中使用的 1024×1024 示例图是 benchmark
测试版图的中心裁剪，只用于演示接口和流程，**不是 benchmark 等价输入**。
`pylitho` 在任意输入分辨率下直接仿真，也是便捷使用模式。

网络原生尺寸见下表。对任意输入，程序会自动缩放到原生尺寸，再缩回输入分辨率。

## 支持的模型

### 掩膜优化（layout → mask）

| `--ilt` | 权重文件 | 内部工作尺寸 | 说明 |
| --- | --- | --- | --- |
| `GANOPC` | `saved/<Set>_GANOPC/netG.pth` | 256×256 | 生成器；不加载判别器 |
| `NeuralILT` | `saved/<Set>_NeuralILT/net.pth` | 512×512 | U-Net |
| `DAMOILT` | `saved/<Set>_DAMOILT/netG.pth` | 1024×1024 | 生成器；不加载判别器 |
| `CFNOILT` | `saved/<Set>_CFNOILT/net.pth` | 1024×1024 | 复数傅里叶网络 |
| `pyilt` | 不需要预训练权重 | `--pyilt-size`，默认 1024×1024 | `pyilt/simpleilt.py` 的独立重实现 |

### 光刻仿真（mask → aerial / resist）

| `--litho` | 权重文件 | 内部工作尺寸 | 说明 |
| --- | --- | --- | --- |
| `LithoGAN` | `saved/<Set>_LithoGAN/netG.pth` | 256×256 | 生成器；不加载判别器 |
| `DOINN` | `saved/<Set>_DOINN/net.pth` | 1024×1024 | 傅里叶神经算子 |
| `DAMOLitho` | `saved/<Set>_DAMOLitho/netG.pth` | 1024×1024 | 生成器；不加载判别器 |
| `CFNOLitho` | `saved/<Set>_CFNOLitho/net.pth` | 1024×1024 | 复数傅里叶网络 |
| `pylitho` | 不需要预训练权重 | 输入图像分辨率 | 光学核/FFT 仿真；`pylitho/simple.py` 的独立重实现 |

说明：

- 模型名不区分大小写；`simpleilt` 是 `pyilt` 的别名，`simplelitho` /
  `simple-litho` 是 `pylitho` 的别名。
- 任意掩膜模型和任意仿真模型都可以组合。预训练模型各自使用原生工作尺寸，
  因此不同尺寸的模型组合会在内部做最近邻缩放。
- `<Set>` 由 `--dataset` 决定：
  - `MetalSet`、`StdMetal` → `MetalSet`
  - `ViaSet`、`StdContact` → `ViaSet`
  - 其中 `StdMetal`、`StdContact` 没有单独的权重；按 LithoBench 官方
    README 的约定分别复用 MetalSet、ViaSet 的权重。`--dataset` 对
    `pyilt` / `pylitho` 无影响。
- 对 GAN 类模型只加载生成器权重；`netD.pth` 在推理中不需要。
- 输入目标与输出 mask 的二值化阈值固定为 0.5；`pylitho` 最终使用
  nominal 条件（dose = 1.0、focus），`pyilt` 的目标函数会同时使用
  nominal/max/min 三个条件。
- 为保持 API 简洁，程序内置了官方 `config/lithosimple.txt` 和
  `config/simpleilt.txt` 的默认参数（核数量、dose、阈值、pyilt 超参数），
  运行时**不读取**这两个配置文件；如果仓库被修改过，需要相应修改
  `litho_pipeline.py` 顶部的常量。

## 输出文件与数值约定

给定输入 `path/layout.png`，CLI 默认生成：

| 文件 | 内容 |
| --- | --- |
| `layout_mask.png` | 二值掩膜；在 ILT 原生尺寸上按 0.5 阈值二值化，再最近邻放大到输入分辨率 |
| `layout_aerial.png` | 连续空中像，双线性缩放到输入分辨率 |
| `layout_resist.png` | 最终二值化显影图形：连续 resist 双线性缩放到输入分辨率后按 0.5 阈值二值化 |
| `layout_mask_soft.png` | 仅 `--save-soft`：连续取值掩膜（双线性放大到输入分辨率） |
| `layout_resist_soft.png` | 仅 `--save-soft`：连续取值 resist |

- 输出分辨率始终等于输入图像分辨率。网络内部会先把输入缩放到上表中的工作
  尺寸，再把结果缩回输入分辨率。
- 二值掩膜与 `pylitho`/预训练仿真输入使用的是**在 ILT 原生尺寸上二值化后的
  掩膜**；仿真前按最近邻缩放到仿真模型的工作尺寸。
- `layout_aerial.png` 对预训练仿真模型是网络预测的 aerial 值，对 `pylitho`
  是光学核计算的强度值（量级通常低于 1，因此看起来比 resist 暗）。
- 非正方形输入会被缩放到网络的正方形工作尺寸，再缩回原尺寸；输出尺寸不变，
  但几何在内部被统一拉伸。对版图 tile 建议使用正方形图像。
- 连续场（aerial、resist、soft mask）输出时使用双线性缩放；二值 mask 使用
  最近邻缩放。当输入分辨率不等于模型原生分辨率时，这是一种以输入分辨率为准
  的显示/渲染策略，和 LithoBench 官方评估里统一用最近邻放大的路径在边缘可能
  有细微差异。输入与模型原生尺寸一致时没有这种重采样差异。
- 所有连续图像保存时都被裁剪到 `[0, 1]`。

## 输入约定

- 输入可以是 PNG/JPG/TIFF/BMP 等图像文件，也可以是 `PIL.Image` 或
  `numpy.ndarray`（2D 灰度或 HxWx3 / HxWx4 彩色；numpy 也接受 0/1、
  0..255、0..65535 的整数图和 [0,1] 浮点图）。对 8 位标准图像使用常规
  0..255 缩放；对 16 位灰度 PNG/TIFF 和 `uint16` / 浮点 numpy 图也做相应
  归一化，不会把 16 位值直接截断。
- 图像按灰度读取；彩色图按常用亮度权重转灰度（不是 LithoBench 原代码中取
  蓝色通道的做法）。
- **极性：白色（≥0.5）是图形，黑色是背景。** 程序不会自动识别反色图像；
  黑白反相的版图请加 `--invert` 或在 API 中传 `invert_input=True`。
- 默认将灰度图按 0.5 阈值二值化，以匹配 LithoBench 的二值版图输入。
  如果输入是灰度/连续图像并希望保留灰度，使用 `--no-binarize-target`。
- 掩膜、resist 和 aerial 的范围见上一节。`pyilt` 优化的是整幅图；对于
  版图 tile，建议四周保留一定空白边缘。

## pyilt / pylitho 参考方法

### pylitho

`pylitho` 是 LithoBench `pylitho/simple.py` 光学模型的独立重实现：

- 从 `kernel/kernels/{focus,defocus}.pt` 和
  `kernel/scales/{focus,defocus}.pt` 读取光学核与权重；
- 使用 FFT 卷积、sum-of-squares aerial 强度和 sigmoid 显影模型；
- 参数与 `config/lithosimple.txt` 一致：24 个核、TargetDensity 0.225、
  PrintSteepness 50、dose 1.00/1.02/0.98；这些值内置在程序中，不读取配置文件；
- 对小尺寸图像自动零填充到至少一个光学核的范围再裁回，避免自定义小图失败。

`pylitho.simple` 和 `pylitho.exact` 的前向公式相同，区别只在原仓库的自定义
反向传播。本程序的内部光学仿真与它们的 nominal/max/min 前向结果一致；本程序
最终仿真不需要梯度，`pyilt` 内部使用普通 PyTorch 自动微分。公开的 CLI/API
入口是整条“图像 → 掩膜 → 仿真”管线，不单独暴露光学仿真张量接口。

### pyilt

`pyilt` 按 LithoBench `pyilt/simpleilt.py` 的目标函数和超参数实现：

- 参数初始化：`params = 2 * target - 1`
- 掩膜参数化：`mask = sigmoid(4 * params)`
- Adam，学习率 0.32
- `loss = L2(nominal) + 1.0 * (L2(max) + L2(min))`，默认 50 次迭代
- 返回历史最优 loss 对应的连续掩膜

和原仓库相比有两个有意为之的差别：

1. 原 `simpleilt.py` 的默认配置在 2048×2048 tile 上只优化中心
   1280×1280 的 ROI，ROI 外固定为初始值；本程序直接优化整幅
   `--pyilt-size` 图像，以适配任意自定义输入。即使输入本身是 2048×2048
   tile 并使用 `--pyilt-size 2048`，本程序仍是全图优化且使用普通自动微分，
   因此不能视为对官方 benchmark 的逐像素或逐指标复现；2048 也会需要更多显存。
2. 本程序使用普通 PyTorch 自动微分求梯度，而不是原仓库中节省显存的
   自定义光学反向函数；因此优化轨迹/结果不会与参考实现逐像素完全相同，
   但目标函数、参数化和优化器一致。

`pyilt` 在 6 GB 显存的 RTX 4050 Laptop 上，1024×1024、50 次迭代的
完整优化（含最终 `pylitho` 仿真）约十几秒；CPU 会慢很多。显存不足时把
`--pyilt-size` 降到 512 或 256。

## Python API

```python
from litho_pipeline import LithoPipeline

pipe = LithoPipeline(
    ilt="NeuralILT",       # 或 GANOPC / DAMOILT / CFNOILT / pyilt
    litho="DOINN",         # 或 LithoGAN / DAMOLitho / CFNOLitho / pylitho
    dataset="MetalSet",    # 或 ViaSet / StdMetal / StdContact
    device="auto",         # 或 cpu / cuda / cuda:0
    invert_input=False,    # 黑底白图形；反色版图传 True
)
result = pipe.run("layout.png")

print(result.mask.shape)          # (H, W)，float32，连续掩膜 [0,1]
print(result.mask_binary.dtype)  # uint8，取值 {0,1}
print(result.printed.dtype)      # uint8，取值 {0,1}
print(result.info["timings_seconds"])
files = result.save("outputs", prefix="layout", save_soft=True)
```

`InferenceResult` 的字段：

| 字段 | 形状/类型 | 含义 |
| --- | --- | --- |
| `mask` | HxW float32 | 连续掩膜，双线性缩放到输入分辨率 |
| `mask_binary` | HxW uint8 | 二值掩膜，{0,1} |
| `aerial` | HxW float32 | 空中像，[0,1] |
| `resist` | HxW float32 | 连续 resist，[0,1] |
| `printed` | HxW uint8 | 最终二值显影图形，{0,1} |
| `target` | HxW float32 | 实际使用的目标图像（若二值化则为 0/1） |
| `info` | dict | 模型名、数据集、工作尺寸、设备、耗时等 |

单次调用可以使用：

```python
from litho_pipeline import infer

result = infer(
    "layout.png",
    ilt="pyilt", litho="pylitho",
    pyilt_size=1024, pyilt_iterations=50,
)
```

也可以直接调用 `pipe.run_and_save(image, output_dir, prefix=..., save_soft=...)`。
同一个 `LithoPipeline` 实例会复用已加载的模型，适合处理多张图像。

## 实现说明与验证

- 全部 8 个预训练网络的网络结构、层命名与权重键在本目录独立重建；不依赖
  LithoBench 的 `lithobench`、`pyilt`、`pylitho` 或 `pycommon` Python 包。
- 在本机与 LithoBench 原始网络做了相同输入的前向对比：`GANOPC`、
  `NeuralILT`、`DAMOILT`、`LithoGAN`、`DOINN`、`DAMOLitho` 输出逐元素
  一致；`CFNOILT` / `CFNOLitho` 因复数运算顺序和 CUDA FFT 算法差异，
  最大绝对差低于 5e-4，CPU 上约 1e-6。
- `pylitho` 的 nominal/max/min 输出与参考 `pylitho.simple` /
  `pylitho.exact` 前向对比，在 256、512、1024 图像、2D 输入和 B>1 批量输入
  （尺寸大于光学核）上最大差异为 0。B=1 批量在参考 `pylitho.simple` 中会
  触发其自身的 batch 维压缩行为；本程序内部保留 batch 维，并与
  `pylitho.exact` 的对应行为一致。该内部仿真接口不直接暴露为公开 API。
- `--weights-root`、`--lithobench-root`、CPU 推理和从其他工作目录运行均已
  测试。示例输出由本程序直接生成。
- 本程序只做推理，没有训练代码，也不加载或使用 GAN 判别器。

随机性说明：全部验证性模型都使用 `eval()` 模式，推理没有 dropout；不同
CUDA / cuFFT 版本下 CFNO 类复数模型仍可能存在极小的浮点差异。

## 许可与归属

本仓库使用 MIT License。

网络结构和光学仿真逻辑改写自 LithoBench（MIT License，
Copyright (c) 2023 Su Zheng）。完整许可文本见
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
