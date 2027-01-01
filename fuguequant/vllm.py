"""Opt-in vLLM general plugin. Importing the SDK does not load a serving engine."""

import os
from threading import RLock

from .layout import need

_lock = RLock()


def register():
    """Register both hooks in this process, without replacing an unrelated plugin."""
    from vllm.model_executor import model_loader
    from vllm.model_executor.layers import quantization

    from ._vllm_impl import FQConfig, FQLoader

    name = "fuguequant"
    with _lock:
        current = model_loader._LOAD_FORMAT_TO_MODEL_LOADER.get(name)
        config = quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG.get(name)
        need(current in (None, FQLoader), "vLLM FQ loader name already taken")
        need(
            config is FQConfig
            or (config is None and name not in quantization.QUANTIZATION_METHODS),
            "vLLM FQ quantization name already taken",
        )
        if config is None:
            quantization.register_quantization_config(name)(FQConfig)
        if current is None:
            model_loader.register_model_loader(name)(FQLoader)
    return FQLoader


def plugin():
    """Workers opt in before vLLM loads plugins. Do nothing by default."""
    if os.getenv("FQ_ENABLE_VLLM") == "1":
        register()
