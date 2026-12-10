"""ComfyUI nodes for loading and applying ControlNet models."""

from __future__ import annotations

import os

import folder_paths
import torch
from comfy.model_patcher import ModelPatcher
from comfy_api.latest import io

from .arch import anima

ETNControlNet = io.Custom("ETN_CONTROL_NET")


class ControlLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ETN_control_load",
            display_name="Load ControlNet (tooling-nodes)",
            description="Loads ControlNet weights. Currently only supports Anima LLLite weights.",
            category="external_tooling",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("weights", folder_paths.get_filename_list("controlnet")),
            ],
            outputs=[
                io.Model.Output("out_model", "model"),
                ETNControlNet.Output("control_net"),
            ],
        )

    @classmethod
    def execute(cls, model: ModelPatcher, weights: str):  # type: ignore[override]
        weights_path = folder_paths.get_full_path("controlnet", weights)
        if weights_path is None or not os.path.isfile(weights_path):
            raise FileNotFoundError(f"LLLite weights not found: {weights}")

        lllite = anima.load_control_net(model, weights_path)
        return io.NodeOutput(model, lllite)


class ControlApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ETN_control_apply",
            display_name="Apply ControlNet (tooling-nodes)",
            description="Applies ControlNet conditioning. Currently only supports Anima LLLite weights.",
            category="external_tooling",
            inputs=[
                io.Model.Input("model"),
                ETNControlNet.Input("control_net"),
                io.Image.Input("image"),
                io.Mask.Input("mask", optional=True),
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
        control_net: anima.ControlNetLLLiteDiT,
        image: torch.Tensor,
        strength: float,
        start_percent: float,
        end_percent: float,
        mask: torch.Tensor | None = None,
    ):
        return (
            anima.apply_control_net(
                model, control_net, image, strength, start_percent, end_percent, mask
            ),
        )
