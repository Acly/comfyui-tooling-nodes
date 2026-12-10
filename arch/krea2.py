"""Krea2 ControlNet Plus adapter for the tooling control nodes.

Adapted from comfyui-krea2-controlnetPlus. Based on:
- https://huggingface.co/tori29umai/krea2-controlnet by @tori29umai
- https://github.com/facok/comfyui-krea2-controlnet by @facok
- https://github.com/tori29umai0123/comfyui-krea2-controlnetPlus

The adapter adds a VAE-encoded
control image through the expanded input projection, alongside block LoRAs.
Only independent images at the sampling resolution are supported.
"""

from __future__ import annotations

from dataclasses import dataclass

import comfy.ldm.common_dit
import comfy.lora
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import torch
import torch.nn.functional as F
from comfy.model_patcher import ModelPatcher
from comfy.sd import VAE

WRAPPER_KEY = "tooling_krea2_control"


@dataclass
class ControlNet:
    control_weight: torch.Tensor
    patches: dict


def load_control_net(model: ModelPatcher, weights_path: str) -> ControlNet:
    state = comfy.utils.load_torch_file(weights_path, safe_load=True)
    first = model.get_model_object("diffusion_model.first")
    expected_shape = (first.out_features, first.in_features * 2)
    weight = next(
        (
            value
            for key, value in state.items()
            if key.endswith(("first.weight", "img_in.weight"))
            and tuple(value.shape) == expected_shape
        ),
        None,
    )
    if weight is None:
        raise ValueError(
            f"Krea2 ControlNet Plus requires an expanded first projection of shape "
            f"{expected_shape} in the selected LoRA file."
        )

    # ComfyUI handles LoRA parsing and patching. The original Krea2 training
    # format uses bare .A/.B names, which need translating to standard LoRA keys.
    lora = {}
    for key, value in state.items():
        if key.endswith(".A"):
            key = key[:-2] + ".lora_A.weight"
        elif key.endswith(".B"):
            key = key[:-2] + ".lora_B.weight"
        lora[key] = value

    # Only the block LoRAs are used. In particular, do not apply the expanded
    # first.weight as a replacement for the base image projection: the reference
    # uses its control half additively and preserves the original image half.
    key_map = {}
    for key in model.model.state_dict():
        if key.startswith("diffusion_model.blocks.") and key.endswith(".weight"):
            base = key[: -len(".weight")]
            bare = base.removeprefix("diffusion_model.")
            for prefix in (
                "",
                "diffusion_model.",
                "model.diffusion_model.",
                "transformer.",
                "model.",
            ):
                key_map[prefix + bare] = key
    patches = comfy.lora.load_lora(lora, key_map, log_missing=False)
    if not patches:
        raise ValueError(
            "No compatible Krea2 control LoRA block weights found in the selected file."
        )
    return ControlNet(weight[:, first.in_features :].contiguous(), patches)


def _encode_image(model: ModelPatcher, vae: VAE, image: torch.Tensor) -> torch.Tensor:
    # Video VAEs must encode each batch item separately, not as successive frames.
    if getattr(vae, "latent_dim", None) == 3 and not getattr(vae, "not_video", False):
        samples = torch.cat([vae.encode(item.unsqueeze(0)) for item in image], dim=0)
    else:
        samples = vae.encode(image)
    latent_format = model.get_model_object("latent_format")
    if samples.shape[1] != latent_format.latent_channels:
        raise ValueError("Krea2 control image must be encoded with the Krea2/Qwen image VAE.")
    if latent_format.latent_dimensions == 3 and samples.ndim == 4:
        samples = samples.unsqueeze(2)
    return model.model.process_latent_in(samples)


def _control_tokens(samples: torch.Tensor, x: torch.Tensor, patch: int) -> torch.Tensor:
    if samples.ndim == 5:
        # Match Krea2's flattening of independent image/temporal batches.
        b, c, t, h, w = samples.shape
        samples = samples.reshape(b * t, c, h, w)
    if samples.shape[-2:] != x.shape[-2:]:
        raise ValueError(
            "Krea2 control image must have the same size as the sampled latent "
            f"(encoded control: {tuple(samples.shape[-2:])}, latent: {tuple(x.shape[-2:])})."
        )
    batch = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
    samples = comfy.utils.repeat_to_batch_size(samples, batch)
    samples = comfy.model_management.cast_to_device(samples, x.device, x.dtype)
    samples = comfy.ldm.common_dit.pad_to_patch_size(samples, (patch, patch))
    b, c, h, w = samples.shape
    return (
        samples
        .reshape(b, c, h // patch, patch, w // patch, patch)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, (h // patch) * (w // patch), c * patch * patch)
    )


class _ControlProjection(torch.nn.Module):
    def __init__(self, original, tokens: torch.Tensor, weight: torch.Tensor):
        super().__init__()
        # Do not register the base projection as a child of this temporary module.
        object.__setattr__(self, "original", original)
        self.tokens = tokens
        self.control_weight = weight

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:
        if image_tokens.shape[1:] != self.tokens.shape[1:]:
            raise ValueError(
                "Krea2 control token shape does not match the image tokens. "
                "Check the VAE and control image resolution; reference latents are not supported."
            )
        tokens = comfy.utils.repeat_to_batch_size(self.tokens, image_tokens.shape[0])
        weight = comfy.model_management.cast_to_device(
            self.control_weight, image_tokens.device, image_tokens.dtype
        )
        return self.original(image_tokens) + F.linear(tokens.to(image_tokens), weight)


def apply_control_net(
    model: ModelPatcher,
    control_net: ControlNet,
    image: torch.Tensor,
    strength: float,
    start_percent: float,
    end_percent: float,
    mask: torch.Tensor | None = None,
    vae: VAE | None = None,
) -> ModelPatcher:
    if strength == 0 or start_percent >= end_percent:
        return model
    if vae is None:
        raise ValueError("Krea2 ControlNet Plus requires a VAE input to encode the control image.")
    if mask is not None:
        raise ValueError("Krea2 ControlNet Plus does not support a mask input.")
    if model.get_attachment(WRAPPER_KEY) is not None:
        raise ValueError("Only one Krea2 ControlNet Plus adapter can be applied per model path.")

    samples = _encode_image(model, vae, image)
    sampling = model.get_model_object("model_sampling")
    start_sigma = sampling.percent_to_sigma(start_percent)
    end_sigma = sampling.percent_to_sigma(end_percent)

    def wrapper(executor, *args, **kwargs):
        # Krea2.forward: x, timesteps, context, attention_mask, ref_latents,
        # transformer_options. ComfyUI supplies the sampling sigmas in options.
        options = kwargs.get("transformer_options")
        if options is None:
            options = args[5] if len(args) > 5 else {}
        sigmas = options.get("sigmas")
        if sigmas is not None:
            sigma = float(sigmas.flatten()[0])
            if not end_sigma <= sigma <= start_sigma:
                return executor(*args, **kwargs)

        diffusion = executor.class_obj
        original = diffusion.first
        x = args[0] if args else kwargs["x"]
        tokens = _control_tokens(samples, x, diffusion.patch)
        # Install only for this forward call, so cached clones and the base model
        # remain untouched, including when sampling raises or is interrupted.
        diffusion.first = _ControlProjection(original, tokens, control_net.control_weight)
        try:
            return executor(*args, **kwargs)
        finally:
            diffusion.first = original

    result = model.clone()
    if not result.add_patches(control_net.patches, strength_patch=strength):
        raise ValueError("The selected model did not accept any Krea2 control LoRA patches.")
    # As in ControlNet Plus, strength scales the block LoRAs; the added control
    # projection is active at full strength within the selected sigma range.
    result.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, wrapper
    )
    result.set_attachments(WRAPPER_KEY, control_net)
    return result
