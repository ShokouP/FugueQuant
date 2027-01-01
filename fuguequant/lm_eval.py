"""Optional, process-local lm-evaluation-harness adapter for FQ causal LMs."""

from __future__ import annotations

import sys
from threading import RLock

from .layout import need
from .transformers import from_pretrained, load_tokenizer

_LOCK = RLock()
_REGISTERED = None


class _LocalModel:
    """Mixin for the harness's HFLM. Import the harness only on registration."""

    def __init__(
        self,
        pretrained,
        *,
        config,
        tokenizer,
        expected_sha256=None,
        dtype=None,
        device="cpu",
        batch_size=1,
        max_batch_size=None,
        max_length=None,
        truncation=False,
        logits_cache=True,
        add_bos_token=None,
        prefix_token_id=None,
        softmax_dtype=None,
        trust_remote_code=False,
    ):
        need(device is None or str(device) == "cpu", "the FQ harness adapter requires device=cpu")
        need(trust_remote_code is False, "remote code is disabled for FQ")
        if isinstance(batch_size, str) and batch_size.isdecimal():
            batch_size = int(batch_size)
        need(type(batch_size) is int and batch_size >= 1, "use a fixed positive batch size")
        need(
            max_length is None or (type(max_length) is int and max_length >= 2),
            "max_length must be at least two",
        )
        tok = load_tokenizer(tokenizer)
        need(tok.eos_token_id is not None, "a tokenizer with an EOS token is required")
        model = from_pretrained(
            pretrained, config=config, dtype=dtype, expected_sha256=expected_sha256
        )
        need(not model.config.is_encoder_decoder, "expected a decoder-only causal LM")
        input_size = model.get_input_embeddings().weight.size(0)
        output_size = model.get_output_embeddings().weight.size(0)
        ids = tok.get_vocab().values()
        need(
            ids and min(ids) >= 0 and max(ids) < min(input_size, output_size),
            "tokenizer ID outside the model vocabulary",
        )
        need(
            prefix_token_id is None
            or (type(prefix_token_id) is int and 0 <= prefix_token_id < input_size),
            "invalid prefix_token_id",
        )
        self._fq_sha256 = expected_sha256.lower() if expected_sha256 else ""
        super().__init__(
            pretrained=model,
            tokenizer=tok,
            backend="causal",
            device="cpu",
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            max_length=max_length,
            truncation=truncation,
            logits_cache=logits_cache,
            add_bos_token=add_bos_token,
            prefix_token_id=prefix_token_id,
            softmax_dtype=softmax_dtype,
            trust_remote_code=False,
        )

    def get_model_info(self):
        """Report local metadata without querying the Hub or claiming a Hub revision."""
        return {
            "model_num_parameters": sum(p.numel() for p in self.model.parameters()),
            "model_dtype": str(self.model.dtype),
            "model_revision": "local",
            "model_sha": "",
            "fq_sha256": self._fq_sha256,
        }


def register():
    """Register 'fuguequant' once in the current Python process and return its class."""
    global _REGISTERED
    with _LOCK:
        if _REGISTERED is None:
            from lm_eval.api.registry import register_model
            from lm_eval.models.huggingface import HFLM

            @register_model("fuguequant")
            class FugueQuantLM(_LocalModel, HFLM):
                """Single-process, CPU-only local FQ model for the evaluation harness."""

            _REGISTERED = FugueQuantLM
        return _REGISTERED


def create_lm(pretrained, *, config, tokenizer, **kwargs):
    """Construct an HFLM from local FQ, config, and tokenizer paths."""
    return register()(pretrained, config=config, tokenizer=tokenizer, **kwargs)


def main():
    """Register the adapter and forward explicit evaluation arguments to the harness."""
    if len(sys.argv) == 1 or sys.argv[1:] in (["--help"], ["-h"], ["run"]):
        print(
            "Usage: python -m fuguequant.lm_eval run --model fuguequant "
            "--model_args pretrained=weights.fq,config=cfg,tokenizer=tok "
            "--device cpu --batch_size 1 --tasks TASK\n"
            "Use 'run --help' for the harness options. Tasks and datasets are supplied separately."
        )
        return 0
    register()
    from lm_eval.__main__ import cli_evaluate

    # Avoid the upstream "hf" and "cuda:0" defaults on this local CPU entry point.
    argv = sys.argv
    args = argv[1:]
    if args[0] not in ("ls", "validate") and not set(args) & {"-h", "--help"}:
        if not any(arg in ("--model", "-M") or arg.startswith("--model=") for arg in args):
            args.extend(["--model", "fuguequant"])
        if not any(arg == "--device" or arg.startswith("--device=") for arg in args):
            args.extend(["--device", "cpu"])
    try:
        sys.argv = [argv[0], *args]
        cli_evaluate()
    finally:
        sys.argv = argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
