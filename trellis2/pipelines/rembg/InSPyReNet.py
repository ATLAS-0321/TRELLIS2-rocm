"""
InSPyReNet wrapper using the `transparent-background` PyPI package.
Matches the interface of BiRefNet (the existing fallback) so the
pipeline.json `rembg_model.name == "InSPyReNet"` config loads cleanly
on AMD ROCm without requiring a custom HF model load.
"""
from typing import *
from PIL import Image
import io


class InSPyReNet:
    def __init__(self, model_name: str = "base"):
        # transparent-background ships InSPyReNet with two modes: "base" and
        # "fast". Mirror the model_name arg to its `mode`.
        from transparent_background import Remover
        mode = "fast" if model_name == "fast" else "base"
        self._remover = Remover(mode=mode, jit=False, device="cuda")

    def to(self, device: str):
        # Remover stores its own model; switch device explicitly.
        self._remover.model.to(device)

    def cuda(self):
        self.to("cuda")

    def cpu(self):
        self.to("cpu")

    def __call__(self, image: Image.Image) -> Image.Image:
        # transparent-background returns RGBA PIL by default with type='rgba'.
        return self._remover.process(image, type="rgba")
