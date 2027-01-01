"""Local, randomly initialized miniature Transformer. No pretrained artifacts."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import fuguequant as fq
from fuguequant.transformers import from_pretrained, load_tokenizer

HAS_TRANSFORMERS = all(find_spec(k) for k in ("torch", "transformers", "tokenizers"))


def tiny_checkpoint(test, *, bf16=False):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, GPT2Config, PreTrainedTokenizerFast

    base = Path(__file__).resolve().parents[1] / "work" / "hf-next"
    base.mkdir(parents=True, exist_ok=True)
    tmp = TemporaryDirectory(dir=base)
    test.addCleanup(tmp.cleanup)
    root = Path(tmp.name)
    cfg = GPT2Config(
        n_layer=1,
        n_head=2,
        n_embd=24,
        n_positions=32,
        vocab_size=8,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(root / "cfg")
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "a": 3, "b": 4, "c": 5, "d": 6, "<unk>": 7}
    raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tok.save_pretrained(root / "tok")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1701)
        model = AutoModelForCausalLM.from_config(cfg).eval()
    if bf16:
        model.bfloat16()
    receipt = fq.compress(model, root / "m.fq")
    return root, cfg, model, receipt


@unittest.skipUnless(HAS_TRANSFORMERS, "install the transformers extra")
class TransformersSDK(unittest.TestCase):
    def test_native_logits_and_independent_assets(self):
        import torch

        root, cfg, prototype, receipt = tiny_checkpoint(self)
        checkpoint = root / "m.fq"
        self.assertEqual(receipt["aliases"], {"transformer.wte.weight": "lm_head.weight"})
        self.assertGreater(receipt["split"]["code"], 0)
        self.assertFalse((root / "cfg" / "tokenizer.json").exists())
        tok = load_tokenizer(root / "tok")
        self.assertEqual(tok.encode("a b"), [3, 4])
        ref = fq.load_into(prototype, checkpoint)
        before = torch.random.get_rng_state()
        model = from_pretrained(checkpoint, config=root / "cfg", expected_sha256=receipt["sha256"])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(model.training)
        self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
        ids = torch.tensor([[3, 4, 5]])
        with torch.inference_mode():
            torch.testing.assert_close(model(ids).logits, ref(ids).logits, atol=0, rtol=0)
        self.assertEqual(model.config.vocab_size, cfg.vocab_size)
        self.assertEqual({p.device.type for p in model.parameters()}, {"cpu"})

    def test_bf16_bytes_config_object_and_explicit_dtype(self):
        import torch

        root, cfg, _, _ = tiny_checkpoint(self, bf16=True)
        data = (root / "m.fq").read_bytes()
        original = cfg.to_dict()
        model = from_pretrained(data, config=cfg)
        self.assertEqual(cfg.to_dict(), original)
        self.assertEqual(model.dtype, torch.bfloat16)
        self.assertIs(model.lm_head.weight, model.transformer.wte.weight)
        with fq.Reader(data) as reader:
            state = model.state_dict()
            for name in reader:
                bits = state[name].view(torch.uint16).numpy()
                self.assertEqual(bits.tobytes(), reader.tensor(name, native=True).tobytes())
        with self.assertRaisesRegex(ValueError, "dtype mismatch"):
            from_pretrained(data, config=root / "cfg" / "config.json", dtype="float32")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            from_pretrained(data, config=cfg, expected_sha256="0" * 64)

    def test_native_key_validation_and_ties(self):
        root, cfg, model, _ = tiny_checkpoint(self)
        path = root / "m.fq"
        untied = deepcopy(cfg)
        untied.tie_word_embeddings = False
        with self.assertRaisesRegex(ValueError, "missing FQ tensor"):
            from_pretrained(path, config=untied)
        state = model.state_dict()
        del state["lm_head.weight"]
        embedding_only = root / "alt.fq"
        fq.compress(state, embedding_only)
        alt = from_pretrained(embedding_only, config=cfg)
        self.assertIs(alt.lm_head.weight, alt.transformer.wte.weight)
        w = state["transformer.wte.weight"]
        w[0, 0] = 0.0
        other = w.clone()
        other[0, 0] = -0.0
        for n, (edits, reason) in enumerate(
            [
                ({"lm_head.weight": other}, "conflicting tied weights"),
                ({"unexpected.weight": w.clone()}, "unexpected FQ tensor"),
                ({"transformer.wte.weight": w[:-1]}, "shape or dtype mismatch"),
            ]
        ):
            bad = root / f"bad{n}.fq"
            fq.compress(dict(state) | edits, bad)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                from_pretrained(bad, config=cfg)

    def test_local_only_and_alternate_auto_class(self):
        from transformers import AutoModel

        root, cfg, model, _ = tiny_checkpoint(self)
        path = root / "base.fq"
        fq.compress(model.transformer, path)
        base = from_pretrained(path, config=cfg, auto_class=AutoModel, dtype="float32")
        self.assertEqual(set(base.state_dict()), set(model.transformer.state_dict()))
        with self.assertRaisesRegex(ValueError, "missing local"):
            from_pretrained(path, config=root / "absent")
        with self.assertRaisesRegex(ValueError, "missing local"):
            load_tokenizer(root / "absent")
        with self.assertRaisesRegex(ValueError, "missing local"):
            from_pretrained(root / "absent.fq", config=cfg)
