"""Integration for the vLLM v0.36.0 Python loader/linear interfaces."""

import copy
import time

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

from .engines import LoaderMixin, PackedMethod, bind_linears
from .layout import need


class FQMethod(PackedMethod, LinearMethodBase):
    """Keep the engine's parallel wrappers. Replace only the multiplication."""


class FQConfig(QuantizationConfig):
    @classmethod
    def get_name(cls):
        return "fuguequant"

    def get_supported_act_dtypes(self):
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls):
        return 80

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        config = get_current_vllm_config_or_none()
        need(
            config is not None and config.load_config.load_format == self.get_name(),
            "use the FQ loader with the FQ method",
        )
        if isinstance(layer, LinearBase):
            # Architecture-specific name mapping and row fusion happen first.
            return UnquantizedLinearMethod()
        return None


class FQLoader(LoaderMixin, DefaultModelLoader):
    def __init__(self, load_config):
        self._init_fq(load_config)
        base = copy.copy(load_config)
        base.model_loader_extra_config = {"enable_weights_track": True}
        super().__init__(base)

    def get_all_weights(self, model_config, model):
        yield from self._iter_fq(model_config, model)

    def load_model(self, vllm_config, model_config, prefix=""):
        if self._fq.linears:
            p = vllm_config.parallel_config
            need(
                model_config.enforce_eager
                and p.tensor_parallel_size == 1
                and p.pipeline_parallel_size == 1,
                "packed FQ requires eager mode, TP=PP=1",
            )
        return super().load_model(vllm_config, model_config, prefix=prefix)

    def load_weights(self, model, model_config):
        self._check_load(model_config)
        need(
            model_config.quantization == ("fuguequant" if self._fq.linears else None),
            "set quantization='fuguequant' exactly when linears are specified",
        )
        with self._fq.open() as reader:
            self._reader = reader
            try:
                self.counter_before_loading_weights = time.perf_counter()
                super().load_weights(model, model_config)
                self.fq_bound = bind_linears(
                    model,
                    reader,
                    self._fq,
                    linear_base=LinearBase,
                    unquantized=UnquantizedLinearMethod,
                    method_factory=FQMethod,
                )
            finally:
                self._reader = None

    def reload_model(self, *args, **kwargs):
        raise RuntimeError("create a fresh FQ loader and model instead of reloading")
