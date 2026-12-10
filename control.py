"""ComfyUI nodes for loading and applying ControlNet models."""

from __future__ import annotations

import os

import folder_paths
import torch
from comfy.model_base import Anima, Krea2
from comfy.model_patcher import ModelPatcher
from comfy.sd import VAE
from comfy_api.latest import io

from .arch import anima, krea2

ETNControlNet = io.Custom("ETN_CONTROL_NET")


def _architecture(model: ModelPatcher):
    if isinstance(model.model, Krea2):
        return krea2
    if isinstance(model.model, Anima):
        return anima
    raise ValueError(
        f"ControlNet tooling nodes only support Anima and Krea2, got {type(model.model).__name__}."
    )


class ControlLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ETN_control_load",
            display_name="Load ControlNet (tooling-nodes)",
            description="Loads Anima LLLite (controlnet folder) or Krea2 ControlNet Plus (loras folder).",
            category="external_tooling",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "weights",
                    sorted(
                        set(
                            folder_paths.get_filename_list("controlnet")
                            + folder_paths.get_filename_list("loras")
                        )
                    ),
                ),
            ],
            outputs=[
                io.Model.Output("out_model", "model"),
                ETNControlNet.Output("control_net"),
            ],
        )

    @classmethod
    def execute(cls, model: ModelPatcher, weights: str):  # type: ignore[override]
        arch = _architecture(model)
        folder = "loras" if arch is krea2 else "controlnet"
        weights_path = folder_paths.get_full_path(folder, weights)
        if weights_path is None or not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Control weights not found in {folder}: {weights}")

        control_net = arch.load_control_net(model, weights_path)
        return io.NodeOutput(model, control_net)


class ControlApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ETN_control_apply",
            display_name="Apply ControlNet (tooling-nodes)",
            description="Applies Anima LLLite or Krea2 ControlNet Plus conditioning. Krea2 requires a VAE.",
            category="external_tooling",
            inputs=[
                io.Model.Input("model"),
                ETNControlNet.Input("control_net"),
                io.Image.Input("image"),
                io.Mask.Input("mask", optional=True),
                io.Vae.Input("vae", optional=True),
                io.Float.Input("strength", default=1.0, min=-10.0, max=10.0, step=0.01),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.001),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.001),
            ],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(  # type: ignore[override]
        cls,
        model: ModelPatcher,
        control_net: anima.ControlNetLLLiteDiT | krea2.ControlNet,
        image: torch.Tensor,
        strength: float,
        start_percent: float,
        end_percent: float,
        mask: torch.Tensor | None = None,
        vae: VAE | None = None,
    ):
        arch = _architecture(model)
        expected_type = krea2.ControlNet if arch is krea2 else anima.ControlNetLLLiteDiT
        if not isinstance(control_net, expected_type):
            raise TypeError("Control weights do not match the model architecture.")
        kwargs = {"vae": vae} if arch is krea2 else {}
        return (
            arch.apply_control_net(
                model, control_net, image, strength, start_percent, end_percent, mask, **kwargs
            ),
        )
