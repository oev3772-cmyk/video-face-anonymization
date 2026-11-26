# 视频人脸隐私匿名化系统 V2

本程序用于对视频中的人脸进行自动匿名化处理。

完整流程：

```mermaid
flowchart TD
    A[输入视频] --> B[25 FPS 规范化与逐帧提取]
    B --> C[人脸检测与隐私跟踪]
    C --> D[Split 与 Stitch 轨迹修正]
    D --> E[提取三个粗粒度属性]
    E --> F[SDXL 生成匿名人脸]
    F --> G[匿名人脸验证]
    G --> H[V3.5 视频匿名化]
    H --> I[输出最终视频]
```


## 1. 推荐运行环境

推荐：

- Ubuntu 22.04 / 24.04
- 或 Windows 11 + WSL2 Ubuntu
- NVIDIA 独立显卡
- 推荐 RTX 3090 / RTX 4090 或同等级显卡
- 推荐显存 24GB
- NVIDIA 驱动
- Miniconda 或 Miniforge
- FFmpeg
- 建议至少预留 35GB 磁盘空间


## 2. 项目目录

项目根目录为 `automation_v2_release/`：

| 路径 | 用途 |
| --- | --- |
| `run_pipeline.sh` | 主程序 |
| `setup.sh` | 第一次安装环境 |
| `check_gpu.sh` | 环境与 GPU 检查 |
| `README.md` | 使用说明 |
| `env/` | Python 环境配置与依赖版本记录 |
| `models/` | 下载后放置模型权重 |
| `templates/` | 核心程序 |
| `inputs/` | 输入视频 |
| `runs/` | 每次运行结果 |

`env/` 中的 `scrfd310.yml`、`anon_sdxl.yml`、`runtime_versions.txt`、
`scrfd310_pip_freeze.txt`、`sdxl_pip_freeze.txt` 是环境配置和版本记录，
应与源码一起保留。


## 3. 模型下载与放置

模型权重体积较大，需要单独下载。请把下载后的文件放入**项目根目录下的
`models/` 文件夹**，保留下面列出的目录层级和文件名。模型配置文件也需要一并保留。

### 3.1 模型清单

以下路径均相对于项目根目录。

| 用途 | 模型或具体文件 | 下载入口 | 放置位置 |
| --- | --- | --- | --- |
| 人脸检测、身份特征提取 | InsightFace `buffalo_l`；本项目使用 `det_10g.onnx` 和 `w600k_r50.onnx` | [下载 buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip) · [官方发布页](https://github.com/deepinsight/insightface/releases/tag/model-zoo) | 解压至 `models/insightface/buffalo_l/` |
| 将生成的匿名身份映射到视频人脸 | INSwapper `inswapper_128.onnx` | [下载 inswapper_128.onnx](https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx) · [官方使用说明](https://github.com/deepinsight/insightface/tree/master/examples/in_swapper) | `models/insightface/inswapper/inswapper_128.onnx` |
| 生成匿名人脸 | SDXL Inpainting；目录结构对应的上游入口为 `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`，与原包的对应关系见下方版本说明 | [SDXL Inpainting 0.1 模型页](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) · [模型文件列表](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/tree/main) | `models/sdxl-inpainting/` |
| 年龄、性别属性提取 | 原配套 `privacy_age_gender` ONNX 模型，使用 `onnx/model.onnx`；原始仓库与版本待核对 | 下载链接待从该模型自带的 `README.md` 和配置中补全 | `models/privacy_age_gender/` |

### 3.2 InsightFace 模型

下载并解压 `buffalo_l.zip`，使本项目使用的文件位于：

- `models/insightface/buffalo_l/det_10g.onnx`
- `models/insightface/buffalo_l/w600k_r50.onnx`

模型包中的其他文件可一并保留。检查解压层级，避免多出一层 `buffalo_l/`。

INSwapper 使用原流程中的 **`inswapper_128.onnx` 文件**，下载后放到：

```text
models/insightface/inswapper/inswapper_128.onnx
```

### 3.3 SDXL Inpainting 模型

匿名人脸生成使用 SDXL Inpainting 管线。上述 **SDXL Inpainting 0.1** 仓库
与现有模型文件夹的组件布局一致，可通过模型页进入 “Files” 查看下载文件。

下载后，`models/sdxl-inpainting/` 中应直接包含以下配置和组件目录：

| 配置或组件 | 项目内路径 |
| --- | --- |
| 管线配置 | `models/sdxl-inpainting/model_index.json` |
| 调度器 | `models/sdxl-inpainting/scheduler/` |
| 两个文本编码器 | `models/sdxl-inpainting/text_encoder/`、`models/sdxl-inpainting/text_encoder_2/` |
| 两个分词器 | `models/sdxl-inpainting/tokenizer/`、`models/sdxl-inpainting/tokenizer_2/` |
| UNet | `models/sdxl-inpainting/unet/` |
| VAE | `models/sdxl-inpainting/vae/` |

保留各组件内部的配置与实际权重文件。原配套目录包含常规和 `fp16` 权重；
实际加载哪组文件取决于生成脚本中的 `variant`、`torch_dtype` 等参数。
仅有 `model_index.json` 和配置文件不能完成推理。

### 3.4 模型版本核对说明

- `buffalo_l` 和 `inswapper_128.onnx` 的名称、使用文件与发布包目录已确认。
- SDXL 的上游入口目前依据目录结构匹配；仍需对照原配套的
  `models/sdxl-inpainting/README.md` 核对仓库名称和所用权重精度。
- `privacy_age_gender` 是本项目中的本地目录名。该模型的准确名称、下载地址和
  版本需从原配套 `models/privacy_age_gender/README.md`、`config.json` 等文件核对，
  当前保留此项待补全。
- 原运行模型的具体下载 commit 和 SHA256 尚未记录，因此这里不声称新下载文件
  与原运行权重逐字节一致。模型来源核对完成后，应补充相应的版本与校验记录。

模型准备完成后，按照下一节安装环境，再执行 `bash check_gpu.sh` 检查文件和运行环境。


## 4. 第一次安装

打开 Ubuntu 终端，进入程序目录。

例如：

```bash
cd /你的路径/automation_v2_release
```

然后给脚本运行权限：

```bash
chmod +x setup.sh
chmod +x check_gpu.sh
chmod +x run_pipeline.sh
```

第一次安装环境：

```bash
bash setup.sh
```


程序会建立两个环境：

scrfd310

用于：

- SCRFD 人脸检测
- 人脸跟踪
- Split + Stitch
- 属性提取
- V3.5 匿名化


anon_sdxl

用于：

- SDXL 匿名人脸生成


## 5. 安装 FFmpeg

如果没有安装 FFmpeg：

```bash
sudo apt update
sudo apt install -y ffmpeg
```

如果电脑已经安装，则不需要重复安装。


## 6. 检查运行环境

安装完成后执行：

```bash
bash check_gpu.sh
```

该脚本会自动检查：

- NVIDIA 显卡
- NVIDIA 驱动
- FFmpeg
- 模型文件
- ONNX Runtime CUDA
- SCRFD CUDA
- PyTorch CUDA
- SDXL 环境

如果最后显示：

```text
[ALL PASS]
```

说明环境正常。


## 7. 运行一个视频

把待处理视频复制到：

inputs/

例如：

inputs/test.mp4

然后运行：

```bash
bash run_pipeline.sh inputs/test.mp4
```

程序会自动完成整个处理流程。

不需要手动运行各个 Python 文件。


## 8. 输出结果

每次运行都会在：

runs/

下面建立独立目录。

例如：

runs/test_20260830_120000/

不同视频和不同运行之间不会互相覆盖。


## 9. 主要输出文件

privacy_face_tracks_provisional.json

原始跟踪器产生的临时 person_id。


privacy_face_tracks_split_stitched.json

经过 Split + Stitch 修正后的跟踪结果。


privacy_face_tracks.json

后续匿名化真正使用的最终跟踪结果。


privacy_coarse_attributes.json

只保留三个粗粒度属性：

- gender
- age_group
- skin_tone


anonymous_sources_privacy_final/

保存 SDXL 生成并通过验证的匿名人脸。


logs/

保存各阶段运行日志。


同时还会生成：

- 匿名化帧
- 处理报告
- 最终匿名化视频


## 10. 完整处理流程

1. 读取输入视频

2. 规范化为 25 FPS

3. 视频逐帧提取

4. SCRFD 人脸检测与隐私跟踪

5. Split + Stitch 轨迹修正

主要用于：

- 同一个人在视频前后被分成不同 person_id
- 某个跟踪 ID 中途发生人物切换

采用保守策略：

宁可少合并，也不允许把两个不同的人错误合并。


6. 提取三个粗粒度属性

只提取：

- 性别
- 大致年龄组
- 肤色


7. SDXL 生成匿名人脸

8. 匿名人脸验证

9. V3.5 视频匿名化

10. 输出最终匿名化视频


## 11. 隐私说明

对于原始视频中的真实人物：

不会把身份 embedding 永久保存到磁盘。

Split + Stitch 阶段会临时使用人脸 embedding，
用于判断不同时间段是否属于同一个人。

这些 embedding：

- 只存在于运行内存中
- 程序结束后不会保存

长期保存的是：

- person_id
- gender
- age_group
- skin_tone

以及匿名化处理产生的结果。


## 12. RTX 4090 是否需要修改代码

不需要。

程序没有写死 RTX 3090。

RTX 4090 会自动通过：

- CUDA
- PyTorch
- ONNX Runtime

识别并使用。


如果使用 RTX 4090 显卡：

先执行：

```bash
bash check_gpu.sh
```

如果最后显示：

```text
[ALL PASS]
```

即可直接运行：

```bash
bash run_pipeline.sh inputs/test.mp4
```


## 13. 最简单使用方法

第一次：

```bash
bash setup.sh
```

然后：

```bash
bash check_gpu.sh
```

确认出现：

```text
[ALL PASS]
```

以后每次只需要：

1. 把视频放入 inputs 文件夹

2. 执行：

```bash
bash run_pipeline.sh inputs/视频文件名.mp4
```

3. 到 runs 文件夹查看结果


## 14. 注意事项

1. 不要删除 models 文件夹。

2. 不要单独移动 templates 文件夹中的 Python 文件。

3. 每个输入视频建议使用不同文件名。

4. 每次运行都会自动建立独立结果目录。

5. 如果某个人没有生成合格匿名 source，
程序会采用安全降级处理，
不会直接暴露原始人脸。

6. RTX 4090 不需要修改算法代码。

7. 正式运行前建议先执行：

```bash
bash check_gpu.sh
```

确认全部检查通过后再处理视频。
