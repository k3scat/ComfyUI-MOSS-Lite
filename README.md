# ComfyUI-MOSS-Lite

English | [简体中文](README.zh-CN.md)

Run [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) with a 2B or 4B text encoder instead of the original 9B, at nearly the same image quality.

This replaces only the text encoder. You still need the MOSS-Image model, which is unchanged. Unofficial project, not affiliated with OpenMOSS.

**[Download the encoders](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B)** · [Install](#install) · [Results](#results) · [Limits](#limits)

![The same prompts and seeds with the original 9B, Lite 4B and Lite 2B encoders](docs/comparison.webp)

*Same prompt and seed in each row; captions are shortened. Rows chosen by hand to cover different styles; typical misses are [below](#limits).*

## Results

| Text encoder | File size | Peak GPU memory | Details right | English text right | Chinese text right | Characters right |
|---|---:|---:|---:|---:|---:|---:|
| Original 9B, full precision | 19.3 GB | – | 84.7% | 90.8% | 43.2% | 94% |
| Original 9B, 4-bit | 7.3 GB | 10.2 GB | – | – | – | – |
| **Lite 4B**, 4-bit | 3.5 GB | 8.6 GB | 84.7% | 88.7% | 50.4% | 82% |
| **Lite 2B**, 8-bit (default) | 2.6 GB | 8.0 GB | 84.4% | 87.4% | 50.4% | 92% |

- **Quality:** 1,007 prompts from [OneIG-Bench](https://github.com/OneIG-Bench/OneIG-Benchmark) and [DPG-Bench](https://github.com/TencentQQGYLab/ELLA), 44% of them Chinese, one image each with the same seeds. Qwen3-VL-4B answered 4,903 questions about the images and read back 503 phrases.
- **Margin of error:** on details, both Lite encoders are within about 1 point of the 9B overall. On prompts about people, the 2B scores 81.1%, the 4B 83.5% and the 9B 83.0%. The gaps in English text are within chance.
- **Chinese text:** all three often write other languages where Chinese was asked for. The 9B does it most, which is why it scores lower.
- **Characters:** 177 popular anime and game characters that the 9B draws correctly from the name alone, in new scenes, checked by an [anime tagger](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3). The 2B was trained on the names of 5,000 popular characters, including nearly all of these; the 4B was not. On 89 characters left out of its training, the 2B got 40% right and the 9B 62%.
- **Settings:** all images and scores here use the 8-step turbo LoRA at CFG 1. At MOSS-Image's official settings (50 steps, CFG 3, no LoRA), a smaller test on 40 of the prompts found no clear difference: details right were 87.0% for the 2B and 85.4% for the 9B. The 4B was not tested there.
- **Memory:** the whole ComfyUI process at 1024×1024 and 8 steps, on an RTX 5090 limited to 10 GB. Not yet tried on a real 10 GB card.

![Named characters with the 9B, Lite 4B and Lite 2B encoders](docs/characters.webp)

## Install

1. Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI. No extra packages are needed.

   ```sh
   git clone https://github.com/k3scat/ComfyUI-MOSS-Lite
   ```

2. Download the files:

   | File | Folder in `ComfyUI/models/` |
   |---|---|
   | [`moss_lite_encoder_2b_int8.safetensors`](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B) or `moss_lite_encoder_4b_w4a8.safetensors` | `text_encoders` |
   | [`moss_image_sft_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `diffusion_models` |
   | [`flux2-vae_small.safetensors`](https://huggingface.co/Comfy-Org/MOSS-Image) | `vae` |
   | [`moss_image_sft_8step_dmd_rank4.safetensors`](https://huggingface.co/PotatoForge/moss-image-sft-mini-turbo-loras) (in `rank4`) | `loras` |

3. Open `workflow.json`. In your own workflow, replace **Load CLIP** with **Load MOSS Lite Encoder**.

Tested with ComfyUI 0.50.0.

## Which one?

Start with the **2B**. It is smaller and better with character names. Use the **4B** if you have the memory and mostly make realistic pictures of people, where it scored slightly higher.

## Limits

![Prompts the Lite 2B gets wrong](docs/misses.webp)

- The Lite encoders sometimes add or misplace a detail, as above.
- Some characters come out wrong, such as Ichigo above. Characters that MOSS-Image itself doesn't know, such as very recent ones, won't work with any encoder.
- Small text around a title is often misspelled, as with the 9B.
- Text prompts only. Image editing does not work, because it sends pictures through the encoder.
- One text-to-image LoRA was tested and worked. LoRAs that change the text encoder were not tested.

## How it works

A small Qwen3.5 was trained to reproduce the 9B's output, on 25,000 prompts for the 4B and 75,000 for the 2B. A connector reads six of its layers and converts them to the format MOSS-Image expects. The connector and the word table stay in system RAM to save GPU memory.

## Licence and credits

Apache-2.0, like [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) and [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT). Training data sources are listed on the [model card](https://huggingface.co/k3scat/MOSS-Image-Lite-Encoder-2B-4B#training-data).

Earlier small encoders for MOSS-Image: [moss-image-mini-encoder](https://github.com/1cyberlangke1/moss-image-mini-encoder) and [moss-image-smaller-encoder](https://github.com/bakapotatolord/moss-image-smaller-encoder).
