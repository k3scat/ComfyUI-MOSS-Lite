"""ComfyUI node: a small Qwen3.5 that stands in for MOSS-Image's 9B text encoder."""

import json

import comfy.sd
import comfy.utils
import folder_paths
import torch
import torch.nn.functional as F
from comfy import sd1_clip
from comfy.text_encoders.hunyuan_video import llama_detect
from comfy.text_encoders.moss_image import MOSSImageTokenizer
from comfy.text_encoders.qwen35 import Qwen35ClipModel, Qwen35ImageTokenizer


class RamWordTable(torch.nn.Module):
    """Token lookup from system RAM; a plain attribute, so ComfyUI never moves it to the GPU."""

    def __init__(self, table):
        super().__init__()
        self.weight = table

    def forward(self, tokens, out_dtype=None):
        return F.embedding(tokens.to(self.weight.device), self.weight).to(tokens.device, out_dtype)


class Connector:
    """Turns six layers of the small model into the 9B's output."""

    def __init__(self, tensors, final_norm):
        self.t = {k: v.float() for k, v in tensors.items()}
        self.final_scale = 1 + final_norm.float()

    def __call__(self, layers):
        t = self.t
        x = layers.permute(0, 2, 1, 3).to(t["mean"].device).float()
        x[:, :, -1] *= self.final_scale  # ComfyUI returns the last layer without its final norm
        x = F.rms_norm(x, x.shape[-1:]).flatten(2)
        y = F.linear(x, t["linear.weight"], t["linear.bias"])
        gated = F.silu(F.linear(x, t["gate.weight"], t["gate.bias"])) * F.linear(x, t["up.weight"], t["up.bias"])
        y = (y + F.linear(gated, t["down.weight"], t["down.bias"])) * t["std"] + t["mean"]
        y[:, : len(t["prefix"])] = t["prefix"]
        return y


def encoder_target(info, table, connector, quantization, norm_dtype):
    model_type = f"qwen35_{info['size']}"

    class Tokenizer(MOSSImageTokenizer):
        def __init__(self, embedding_directory, tokenizer_data):
            Qwen35ImageTokenizer.__init__(self, embedding_directory, tokenizer_data, model_type)

    class Encoder(sd1_clip.SD1ClipModel):
        def __init__(self, device, dtype, model_options):
            super().__init__(
                device=device,
                dtype=norm_dtype,
                name=model_type,
                clip_model=lambda **kw: Qwen35ClipModel(**kw, layer=info["layers"], layer_idx=None, model_type=model_type),
                model_options={**model_options, "quantization_metadata": quantization},
            )
            qwen = getattr(self, self.clip).transformer
            qwen.model.embed_tokens = RamWordTable(table)
            qwen.visual = torch.nn.Identity()

        def encode_token_weights(self, tokens):
            layers, _, *extra = super().encode_token_weights(tokens)
            return (connector(layers).to(layers.device), None, *extra)

    target = type("Target", (), {})()
    target.params, target.clip, target.tokenizer = {}, Encoder, Tokenizer
    return target


def load_encoder(path):
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    if "moss_small_encoder" not in (metadata or {}):
        raise ValueError(f"{path} is not a MOSS Lite encoder file")
    info = json.loads(metadata["moss_small_encoder"])
    trained = {k.removeprefix("connector."): sd.pop(k) for k in list(sd) if k.startswith("connector.")}
    sd = comfy.utils.state_dict_prefix_replace(sd, {"model.language_model.": "model."})
    connector = Connector(trained, sd["model.norm.weight"])
    table = sd.pop("model.embed_tokens.weight")
    detected = llama_detect(sd)
    target = encoder_target(info, table, connector, detected.get("llama_quantization_metadata"), detected["dtype_llama"])
    return comfy.sd.CLIP(
        target,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        parameters=comfy.utils.calculate_parameters(sd),
        state_dict=[sd],
    )


class MossLiteEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"encoder": (folder_paths.get_filename_list("text_encoders"),)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = "Loads a small text encoder for MOSS-Image. Use its CLIP output with the normal text encode node."

    def load(self, encoder):
        return (load_encoder(folder_paths.get_full_path_or_raise("text_encoders", encoder)),)


NODE_CLASS_MAPPINGS = {"MossLiteEncoderLoader": MossLiteEncoderLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"MossLiteEncoderLoader": "Load MOSS Lite Encoder"}
