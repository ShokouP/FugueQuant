"""Exercise the real harness registry and inference on a tiny offline checkpoint."""

import io
import math
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from unittest.mock import patch

from fuguequant.lm_eval import create_lm, main, register
from tests.test_sdk_transformers import HAS_TRANSFORMERS, tiny_checkpoint


def _toy_docs(**kwargs):
    from datasets import Dataset

    return {"test": Dataset.from_dict({"prompt": ["a", "c"], "target": [" b", " d"]})}


class EntryPoint(unittest.TestCase):
    def test_no_default_evaluation(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["fq-lm-eval"]), redirect_stdout(output):
            self.assertEqual(main(), 0)
        self.assertIn("--model fuguequant", output.getvalue())


@unittest.skipUnless(HAS_TRANSFORMERS and find_spec("lm_eval"), "install the lm-eval extra")
class HarnessSDK(unittest.TestCase):
    def test_harness_evaluator_on_memory_only_documents(self):
        import torch
        from lm_eval.api.task import ConfigurableTask
        from lm_eval.evaluator import evaluate

        root, _, _, _ = tiny_checkpoint(self)
        lm = create_lm(
            root / "m.fq", config=root / "cfg", tokenizer=root / "tok", add_bos_token=False
        )
        task = ConfigurableTask(
            config={
                "task": "fq_tiny",
                "custom_dataset": _toy_docs,
                "test_split": "test",
                "num_fewshot": 0,
                "output_type": "loglikelihood",
                "doc_to_text": "{{prompt}}",
                "doc_to_target": "{{target}}",
                "metric_list": [
                    {
                        "metric": "perplexity",
                        "aggregation": "perplexity",
                        "higher_is_better": False,
                    }
                ],
            }
        )
        report = evaluate(lm=lm, task_dict={"fq_tiny": task}, bootstrap_iters=0, log_samples=False)
        with torch.inference_mode():
            logits = lm.model(torch.tensor([[3], [5]])).logits[:, -1].log_softmax(dim=-1)
            expected = math.exp(-0.5 * (logits[0, 4].item() + logits[1, 6].item()))
        self.assertAlmostEqual(report["results"]["fq_tiny"]["perplexity,none"], expected, places=4)

    def test_real_registry_score_rolling_and_generate(self):
        import torch
        from lm_eval.api.instance import Instance
        from lm_eval.api.registry import get_model
        from lm_eval.models.huggingface import HFLM

        root, _, _, receipt = tiny_checkpoint(self)
        self.assertIs(register(), register())
        cls = get_model("fuguequant")
        self.assertIs(cls, register())
        self.assertTrue(issubclass(cls, HFLM))
        args = (
            f"pretrained={root / 'm.fq'},config={root / 'cfg'},tokenizer={root / 'tok'},"
            f"expected_sha256={receipt['sha256']},add_bos_token=false"
        )
        lm = cls.create_from_arg_string(args, {"batch_size": 1, "device": "cpu"})
        self.assertEqual(lm.get_model_info()["fq_sha256"], receipt["sha256"])
        self.assertEqual(lm.tokenizer.encode("a b"), [3, 4])
        request = Instance("loglikelihood", {}, ("a", " b"), 0)
        [(score, greedy)] = lm.loglikelihood([request], disable_tqdm=True)
        with torch.inference_mode():
            logits = lm.model(torch.tensor([[3]])).logits[0, -1]
            reference = logits.log_softmax(dim=-1)[4].item()
        self.assertAlmostEqual(score, reference, places=5)
        self.assertEqual(greedy, logits.argmax().item() == 4)
        doc = Instance("loglikelihood_rolling", {}, ("a b",), 0)
        [rolling] = lm.loglikelihood_rolling([doc], disable_tqdm=True)
        self.assertTrue(math.isfinite(rolling) and rolling < 0)
        opts = {"until": ["<eos>"], "max_gen_toks": 1, "do_sample": False}
        request = Instance("generate_until", {}, ("a", opts), 0)
        [generated] = lm.generate_until([request], disable_tqdm=True)
        self.assertIsInstance(generated, str)

    def test_factory_and_rejected_options(self):
        root, _, _, _ = tiny_checkpoint(self)
        options = {"pretrained": root / "m.fq", "config": root / "cfg", "tokenizer": root / "tok"}
        lm = create_lm(**options)
        self.assertEqual(str(lm.device), "cpu")
        self.assertFalse(lm.model.training)
        for bad in (
            {"device": "cuda"},
            {"trust_remote_code": True},
            {"batch_size": "auto"},
            {"max_length": -1},
            {"prefix_token_id": 999},
            {"expected_sha256": "0" * 64},
            {"tokenizer": root / "absent"},
        ):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                create_lm(**(options | bad))
