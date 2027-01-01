"""SGLang v1.0.1 Python-side loader. No change to the CLI format enumeration."""

import copy

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.loader import DefaultModelLoader

from .engines import LoaderMixin, PackedMethod, bind_linears
from .layout import need


class FQMethod(PackedMethod, LinearMethodBase):
    """Compute in compressed form on explicitly named local projections."""


class FQLoader(LoaderMixin, DefaultModelLoader):
    def __init__(self, load_config):
        self._init_fq(load_config)
        base = copy.copy(load_config)
        base.model_loader_extra_config = {}
        super().__init__(base)

    def _get_all_weights(self, model_config, model):
        yield from self._iter_fq(model_config, model)

    def load_model(self, *, model_config, device_config):
        self._check_load(model_config)
        need(getattr(model_config, "quantization", None) is None, "disable other quantizers")
        return super().load_model(model_config=model_config, device_config=device_config)

    def load_weights(self, *, model, model_config, device_config):
        self._check_load(model_config)
        need(getattr(model_config, "quantization", None) is None, "disable other quantizers")
        with self._fq.open() as reader:
            self._reader = reader
            try:
                return super().load_weights(
                    model=model, model_config=model_config, device_config=device_config
                )
            finally:
                self._reader = None

    def load_weights_and_postprocess(self, model, weights, target_device):
        need(self._reader is not None, "use FQLoader.load_weights to stage the FQ archive")
        self.load_weights_only(model, weights, target_device)
        self.fq_bound = bind_linears(
            model,
            self._reader,
            self._fq,
            linear_base=LinearBase,
            unquantized=UnquantizedLinearMethod,
            method_factory=FQMethod,
        )
        self.postprocess_weights(model, target_device)


def make_load_config(path, **options):
    """Pass this object to sglang.srt.model_loader.loader.get_model_loader."""
    return LoadConfig(
        load_format=FQLoader, model_loader_extra_config={"path": str(path), **options}
    )
