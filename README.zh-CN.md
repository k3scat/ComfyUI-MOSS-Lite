# ComfyUI-MOSS-Lite

[English](README.md) | 简体中文

用 2B 或 4B 文本编码器代替原版 9B 来运行 [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)。在一般提示词上，图片符合提示词的比例与 9B 基本相同。

本项目只替换文本编码器，仍然需要下载 MOSS-Image 模型。这是非官方项目，与 OpenMOSS 无关。

**[下载编码器](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B)**（[Civitai](https://civitai.com/models/3095803)） · [安装](#安装) · [测试结果](#测试结果) · [局限](#局限)

![原版 9B、Lite 4B 和 Lite 2B 编码器在相同提示词和种子下的对比](docs/comparison.webp)

*每行使用相同的提示词和种子，由人工挑选；4B 把招牌上的一个字写错了。更难的提示词见[局限](#局限)。*

**v2.0 更新：** 所有编码器都用 192,000 条提示词重新训练（之前 2B 为 75,000 条，4B 为 25,000 条），并新增了更小的 4-bit 2B。

## 选哪个？

| 编码器 | 文件大小 | 显存峰值 | 适合 |
|---|---:|---:|---|
| **2B，8-bit** | 2.6 GB | 7.8 GB | 大多数用途，建议先用这个 |
| **2B，4-bit** | 2.0 GB | 7.3 GB | 显存最紧张时 |
| **4B，4-bit** | 3.5 GB | 8.4 GB | 少见的事物和中文文字 |
| 0.8B，8-bit（实验性） | 1.1 GB | 比 4-bit 2B 少 0.3 GB | 做实验，或其他版本都放不下时 |
| 原版 9B，4-bit | 7.3 GB | 9.9 GB（已到上限） | 显存更大的显卡，不需要额外节点 |

显存峰值为整个 ComfyUI 进程的占用，在限制为 10 GB 的 RTX 5090 上测得，1024×1024，4 步。0.8B 是在真正的 RTX 3080 10 GB 上对比的：占用 6.5 GB，4-bit 2B 为 6.8 GB，两者每张图都约 2.5 秒。

## 安装

1. 把本仓库克隆到 `ComfyUI/custom_nodes/`，然后重启 ComfyUI。不需要安装额外的依赖。

   ```sh
   git clone https://github.com/k3scat/ComfyUI-MOSS-Lite
   ```

2. 下载以下文件：

   | 文件 | `ComfyUI/models/` 下的文件夹 |
   |---|---|
   | [任选一个 MOSS Lite 编码器](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B/tree/main)，例如 `moss_lite_encoder_2b_int8.safetensors` | `text_encoders` |
   | [`moss_image_sft_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `diffusion_models` |
   | [`flux2-vae_small.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `vae` |
   | [`moss_sft_4step_rank_64_lora_comfyui.safetensors`](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) | `loras` |

3. 打开 `workflow.json`。如果使用自己的工作流，把 **Load CLIP** 换成 **Load MOSS Lite Encoder** 即可。

这个 4 步 LoRA 需要 CFG 1、euler 采样器，并在 **ManualSigmas** 节点中填写 `1.0, 0.91, 0.717, 0.024, 0.0`。附带的工作流已经填好。

**提示：** 角色名请写英文或罗马音，并带上作品名，例如 `Maomao from Kusuriya no Hitorigoto`。中文角色名大多画不对，9B 也一样。

已在 ComfyUI 0.50.0 上测试。

## 测试结果

图片符合提示词的比例：

| 测试 | 原版 9B | Lite 4B | Lite 2B | Lite 0.8B |
|---|---:|---:|---:|---:|
| 一般提示词（284 条） | 94.8% | 93.8% | 94.7% | 93.7% |
| 热门角色（231 个） | 98.7% | 97.0% | 97.8% | 94.4% |
| 海报、漫画、图表、长文字（136 条） | 74.5% | 71.3% | 70.8% | 未测试 |
| 少见的事物，训练中出现过（200 条） | 87.0% | 86.0% | 80.2% | 65.5% |
| 少见的事物，训练中没有出现过（100 条） | 81.7% | 73.0% | 62.0% | 47.0% |

- 前三行中，4B 和 2B 与 9B 没有明显差距。后两行中，2B 明显落后；4B 只在最后一行明显落后。0.8B 只有在一般提示词上能跟上。
- 在 33 条简短的中文招牌和标签上，4B 写对 86%，9B 为 78%，2B 为 71%，0.8B 为 69%。
- 测试提示词没有参与训练，但热门角色的名字大多在训练中出现过。对于 84 个没有出现过的角色，9B 画对 56 个，4B 画对 50 个，2B 画对 46 个，0.8B 画对 38 个。
- 由 Claude Haiku 评分，每条提示词 3 或 4 张图，每次只看一个编码器的图片。角色由[动漫标签模型](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)判断，每个角色一张图。
- 9B 为全精度，2B 和 0.8B 为 8-bit。4-bit 的 2B 只用 20 条提示词肉眼对比过，看起来和 8-bit 一样好。
- 所有图片都使用 lvladikov 的 [4 步 LoRA](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA)。

![9B、Lite 4B 和 Lite 2B 编码器画角色的对比](docs/characters.webp)

## 局限

![Lite 编码器画错的例子](docs/misses.webp)

*上：午夜空冰场上的 Zamboni 磨冰车，2B 画成了冰球运动员。中：雪山上的百叶箱（Stevenson screen），两个 Lite 编码器都没画出来。下：四轮朝天的玩具卡车，两个 Lite 编码器都没有把车翻过来。*

- 少见的事物可能会画成别的东西，如上图所示。可以描述它的外观，或改用 4B。
- 0.8B 更容易出现这种情况：让它画鞍马上的体操运动员，它画了一匹真马。
- 图中的长文字经常拼错，9B 也一样。2B 画标志和图表也较弱（正确率 53%，9B 为 66%）。
- MOSS-Image 本身不认识的角色（例如最近才出现的角色），换任何编码器都画不出来。
- 图像编辑需要 [Moss-Image-Edit LoRA](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/loras)、`Moss-Image-Edit` 格式，并连接 VAE。只用较早的 2B 测试过两次编辑。`ai-toolkit` 格式无法使用。
- 会修改文本编码器的 LoRA 没有测试过。

## 工作原理

训练小型 Qwen3.5，让它复现 9B 的输出。连接器读取其中六层，并转换成 MOSS-Image 需要的格式。连接器和词表保留在内存中，以节省显存。

## 许可证与致谢

采用 Apache-2.0 许可证，与 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) 相同。训练数据来源见[模型页面](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B#training-data)。

更早的 MOSS-Image 小型编码器项目：[moss-image-mini-encoder](https://github.com/1cyberlangke1/moss-image-mini-encoder) 和 [moss-image-smaller-encoder](https://github.com/bakapotatolord/moss-image-smaller-encoder)。
