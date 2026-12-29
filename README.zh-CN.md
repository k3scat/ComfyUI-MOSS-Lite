# ComfyUI-MOSS-Lite

[English](README.md) | 简体中文

用 2B 或 4B 文本编码器代替原版 9B 来运行 [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)，画质几乎不变。

本项目只替换文本编码器，仍然需要下载 MOSS-Image 模型本身，模型没有任何改动。这是非官方项目，与 OpenMOSS 无关。

**[下载编码器](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B)**（[Civitai](https://civitai.com/models/3095803)） · [安装](#安装) · [测试结果](#测试结果) · [局限](#局限)

![原版 9B、Lite 4B 和 Lite 2B 编码器在相同提示词和种子下的对比](docs/comparison.webp)

*每行使用相同的提示词和种子，图中的说明文字有删减。这几行是人工挑选的，用来展示不同风格；典型的失误见[下文](#局限)。*

## 测试结果

| 文本编码器 | 文件大小 | 显存峰值 | 细节正确率 | 英文文字正确率 | 中文文字正确率 | 角色正确率 |
|---|---:|---:|---:|---:|---:|---:|
| 原版 9B，全精度 | 19.3 GB | – | 87.7% | 89.5% | 49.6% | 98% |
| 原版 9B，4-bit | 7.3 GB | 9.9 GB（已到上限） | – | – | – | – |
| **Lite 4B**，4-bit | 3.5 GB | 8.4 GB | 87.4% | 84.1% | 53.8% | 86% |
| **Lite 2B**，8-bit（默认） | 2.6 GB | 7.8 GB | 87.5% | 83.3% | 50.8% | 94% |

- **画质：** 使用 [OneIG-Bench](https://github.com/OneIG-Bench/OneIG-Benchmark) 和 [DPG-Bench](https://github.com/TencentQQGYLab/ELLA) 的 1,007 条提示词，其中 44% 为中文，每条用相同的种子各生成一张图。由 Qwen3-VL-4B 回答 4,903 个关于图片的问题，并识别 503 处文字。
- **误差范围：** 在细节上，两个 Lite 编码器与 9B 的总体差距都在约 1 个百分点以内。在人物类提示词上，2B 为 85.6%，4B 为 85.7%，9B 为 86.7%，差距在随机误差范围内。在英文文字上，两个 Lite 编码器明显不如 9B。
- **中文文字：** 要求写中文时，三个编码器都经常写成其他语言，它们之间的差距在随机误差范围内。
- **角色：** 选取 177 个 9B 只凭名字就能画对的热门动漫和游戏角色，换成新场景，由[动漫标签模型](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)判断是否画对。2B 训练时学习了 5,000 个热门角色的名字，几乎包括这里的所有角色；4B 没有。对于 89 个没有参与训练的角色，2B 画对 55%，9B 画对 67%。
- **生成设置：** 这里的所有图片和分数都使用 lvladikov 的 [4 步 LoRA](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA)，CFG 为 1。与 v1.0 使用的 8 步 LoRA 相比，细节正确率高约 3 个百分点，但 2B 的英文文字正确率低约 4 个百分点。另外用其中 40 条提示词在 MOSS-Image 的官方设置（50 步，CFG 3，不加 LoRA）下做了小规模测试，2B（87.0%）与 9B（85.4%）没有明显差距。
- **真正的 10 GB 显卡：** 在 RTX 3080 10 GB 上使用 2B，第一张图之后每张约 2.5 秒，ComfyUI 显存峰值为 7,660 MiB（约占 10 GB 中的 7.5 GB）。
- **表中的显存峰值：** 在限制为 10 GB 的 RTX 5090 上测得，使用 Lite 编码器时，第一张图之后每张约 0.9 秒。4-bit 的 9B 也能运行，但会占满显存，ComfyUI 需要把一部分内容移出显存；不限制显存时，它的纯文本版本峰值为 11.2 GB。两张显卡都使用 1024×1024、4 步，峰值均为整个 ComfyUI 进程的占用。

![9B、Lite 4B 和 Lite 2B 编码器画角色的对比](docs/characters.webp)

## 安装

1. 把本仓库克隆到 `ComfyUI/custom_nodes/`，然后重启 ComfyUI。不需要安装额外的依赖。

   ```sh
   git clone https://github.com/k3scat/ComfyUI-MOSS-Lite
   ```

2. 下载以下文件：

   | 文件 | `ComfyUI/models/` 下的文件夹 |
   |---|---|
   | [`moss_lite_encoder_2b_int8.safetensors`](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B) 或 `moss_lite_encoder_4b_w4a8.safetensors` | `text_encoders` |
   | [`moss_image_sft_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `diffusion_models` |
   | [`flux2-vae_small.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `vae` |
   | [`moss_sft_4step_rank_64_lora_comfyui.safetensors`](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) | `loras` |

3. 打开 `workflow.json`。如果使用自己的工作流，把 **Load CLIP** 换成 **Load MOSS Lite Encoder** 即可。

这个 4 步 LoRA 需要 CFG 1、euler 采样器和它专用的噪声值，在 **ManualSigmas** 节点中填写：`1.0, 0.91, 0.717, 0.024, 0.0`。附带的工作流已经填好。`simple` 调度器不适用于这个 LoRA。

**提示：** 角色名请写英文或罗马音，并带上作品名，例如 `Maomao from Kusuriya no Hitorigoto`。在一次肉眼判断的小测试中（24 个热门角色，只写名字，每个两个种子），英文提示词下 2B 和原版 9B 全部画对，中文提示词下两者大多画错。

已在 ComfyUI 0.50.0 上测试。

## 选哪个？

建议使用 **2B**。它更小，认识的角色更多，其他方面与 **4B** 得分相近。在这些测试中，4B 没有明显优势。

## 局限

![Lite 2B 画错的例子](docs/misses.webp)

*上：提示词里只有一只小白狗，2B 画了两只。中：兽医、猫和担心的男孩的照片，两个 Lite 编码器都把男孩的脸画成了卡通风格。下：黑崎一护，2B 把橙发画成了白发。*

- Lite 编码器有时会多画、画错位置，或把照片里的人画成卡通风格，如上图所示。
- 部分角色会画错，例如上图中的黑崎一护。MOSS-Image 本身不认识的角色（例如最近才出现的角色），换任何编码器都画不出来。
- 图中的文字比 9B 更容易拼错，小字尤其明显。
- 图像编辑只能配合 [Moss-Image-Edit LoRA](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/loras) 使用，需要选择 `Moss-Image-Edit` 格式并连接 VAE。使用之前的 8 步 LoRA 做了两次编辑测试，2B 的结果与 9B 接近。`ai-toolkit` 格式需要把图片送入编码器，因此无法使用。
- 测试过一个文生图 LoRA，可以正常使用。会修改文本编码器的 LoRA 没有测试过。

## 工作原理

训练小型 Qwen3.5，让它复现 9B 的输出。4B 使用 25,000 条提示词，2B 使用 75,000 条。连接器读取其中六层，并转换成 MOSS-Image 需要的格式。连接器和词表保留在内存中，以节省显存。

## 许可证与致谢

采用 Apache-2.0 许可证，与 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) 相同。训练数据来源见[模型页面](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B#training-data)。

更早的 MOSS-Image 小型编码器项目：[moss-image-mini-encoder](https://github.com/1cyberlangke1/moss-image-mini-encoder) 和 [moss-image-smaller-encoder](https://github.com/bakapotatolord/moss-image-smaller-encoder)。
