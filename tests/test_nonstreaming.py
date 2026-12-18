import json
import os
from pathlib import Path
import sys
import tempfile
from types import MethodType
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import eval as evaluation
import merge_nonstreaming_results as merge
from constants import dialogue_prompt
from data.collator import DataCollatorForDualChannelQwen3ASRFinetuning as Collator
from inference.channel_emb import ChannelASR, dual_channel_forward
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig


def small_model():
    return ChannelASR(Qwen3ASRConfig(thinker_config=dict(
        audio_token_id=3, audio_start_token_id=2,
        audio_config=dict(encoder_layers=1, encoder_attention_heads=2, d_model=16,
                          encoder_ffn_dim=32, output_dim=16, downsample_hidden_size=4),
        text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         head_dim=8, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
    ))).eval()


class NonStreamingTests(unittest.TestCase):
    def test_cached_generation(self):
        model = small_model()
        thinker = model.thinker
        thinker.forward = MethodType(dual_channel_forward, thinker)
        positions = []
        def capture(module, args, kwargs):
            positions.append(kwargs["position_ids"].tolist())
        thinker.model.register_forward_pre_hook(capture, with_kwargs=True)
        ids = torch.tensor([[1, 2, 3, 4, 2, 3, 4, 5]])
        model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            shared_positions=torch.tensor([[0, 1, 2, 3, 1, 2, 3, 4]]),
            input_features=torch.zeros(2, 128, 8),
            feature_attention_mask=torch.ones(2, 8, dtype=torch.long),
            audio_channel_ids=torch.tensor([0, 1]), max_new_tokens=3,
            eos_token_id=63, pad_token_id=0, min_new_tokens=3,
        )
        self.assertEqual(positions, [[[0, 1, 2, 3, 1, 2, 3, 4]], [[5]], [[6]]])

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            model = small_model()
            model.thinker.audio_channel_embed.weight.data.fill_(0.375)
            model.save_pretrained(root)
            loaded = ChannelASR.load_checkpoint(root)
            self.assertTrue(torch.equal(loaded.thinker.audio_channel_embed.weight,
                                        model.thinker.audio_channel_embed.weight))
            del model.thinker.audio_channel_embed
            model.save_pretrained(root)
            with self.assertRaisesRegex(ValueError, "audio_channel_embed"):
                ChannelASR.load_checkpoint(root)
            fresh = ChannelASR.load_checkpoint(root, allow_new=True)
            self.assertTrue(torch.isfinite(fresh.thinker.audio_channel_embed.weight).all())

    def test_padding_and_inference(self):
        class Processor:
            calls = 0
            audio_token, audio_bos_token, audio_eos_token = 3, 2, 4
            tokenizer = property(lambda self: self)
            convert_tokens_to_ids = staticmethod(int)

            def __call__(self, text, **kwargs):
                self.calls += 1
                full = text[0].endswith("<|im_end|>")
                rows = [[2, 3, 4, 2, 3, 4], [1, 1, 2, 3, 4, 2, 3, 4]]
                if full:
                    rows = [r + [8, 9] for r in rows]
                rows[0] = ([0, 0] + rows[0]) if left else (rows[0] + [0, 0])
                ids = torch.tensor(rows)
                return dict(input_ids=ids, attention_mask=ids.ne(0).long())

        features = [dict(prefix_text="p", target="t", conv_id=i, audios=[0, 1]) for i in range(2)]
        for left in (False, True):
            processor = Processor()
            full = Collator(True, True, processor)(features)
            labels = full["labels"]
            self.assertEqual(labels[labels != -100].tolist(), [8, 9, 8, 9])
            self.assertEqual(full["position_ids"].shape, full["input_ids"].shape)
            processor.calls = 0
            batch = Collator(True, True, processor, inference_mode=True)(features)
            self.assertEqual(processor.calls, 1)
            self.assertNotIn("labels", batch)
            prefix = batch["prefix_inputs"]
            self.assertEqual(prefix["position_ids"].shape, (2, 8))
            self.assertEqual(prefix["position_ids"][1].tolist(), [0, 1, 2, 3, 4, 2, 3, 4])
            self.assertEqual(prefix["audio_channel_ids"].tolist(), [0, 1, 0, 1])

    def test_merge_integrity(self):
        for size in (1, 2, 5):
            shards = [[dict(sample_idx=i, dataset_size=size, num_shards=2, shard_id=r)
                       for i in range(r, size, 2)] for r in range(2)]
            rows = merge.ordered_rows(shards)
            self.assertEqual([row["sample_idx"] for row in rows], list(range(size)))
            shards[0].pop()
            with self.assertRaises(ValueError):
                merge.ordered_rows(shards)
        legacy = [[{"sample_idx": 0}], [{"sample_idx": 0}]]
        self.assertEqual(len(merge.ordered_rows(legacy, legacy_size=2)), 2)
        self.assertEqual(len(merge.ordered_rows(legacy, legacy_size=1)), 1)

    def test_evaluation_and_merge(self):
        with tempfile.TemporaryDirectory() as root:
            for pure in (False, True):
                text = "<speaker_A>abc</speaker_A>" + ("" if pure else "<te>")
                class Wrapper:
                    model = torch.nn.Linear(1, 1)
                    def batch_decode(self, ids, **kwargs):
                        return [text] * len(ids)
                wrapper = Wrapper()
                wrapper.model.generate = lambda **kwargs: kwargs["input_ids"]
                wrapper.processor = wrapper
                def collate(items):
                    return dict(target_texts=[text] * len(items), conv_ids=items,
                                prefix_texts=[""] * len(items),
                                prefix_inputs={"input_ids": torch.ones(len(items), 2, dtype=torch.long)})
                for rank in range(2):
                    argv = ["eval", "--data_dir", root, "--num_workers", "0", "--batch_size", "2",
                            "--output_jsonl", str(Path(root, "eval.jsonl"))]
                    if pure:
                        argv.append("--disable_events")
                    with (
                        patch.object(sys, "argv", argv),
                        patch.dict(os.environ, RANK=str(rank), WORLD_SIZE="2"),
                        patch.object(torch.cuda, "is_available", return_value=False),
                        patch.object(evaluation.Qwen3ASRModel, "from_pretrained", return_value=wrapper),
                        patch.object(evaluation, "expand_annotation_paths", return_value=[]),
                        patch.object(evaluation, "DualChannelConvDataset", return_value=list(range(5))) as ds,
                        patch.object(evaluation, "DataCollatorForDualChannelQwen3ASRFinetuning", return_value=collate),
                    ):
                        evaluation.main()
                        self.assertEqual(ds.call_args.kwargs["query"], dialogue_prompt(pure))
                        self.assertEqual(ds.call_args.kwargs["disable_events"], pure)
                out = Path(root, "merged.jsonl")
                with patch.object(sys, "argv", ["merge", "--input_glob", str(Path(root, "eval.rank*.jsonl")),
                                                "--output_jsonl", str(out)]):
                    merge.main()
                rows = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual([r["conv_ids"] for r in rows], list(range(5)))
                summary = json.loads(out.with_suffix(".summary.json").read_text())["overall"]
                self.assertEqual(summary["num_samples"], 5)
                self.assertEqual("special_sequence" in summary, not pure)
                self.assertEqual("special_token_classification" in summary, not pure)

    def test_channel_lora_merge(self):
        try:
            from peft import get_peft_model, LoraConfig
        except ModuleNotFoundError as exc:
            if exc.name != "peft":
                raise
            self.skipTest("PEFT is optional")
        import merge_lora
        class TestProcessor:
            tokenizer = range(64)

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def save_pretrained(self, path):
                pass

        with tempfile.TemporaryDirectory() as root:
            base, adapter, output = [str(Path(root, name)) for name in ("base", "adapter", "out")]
            model = small_model()
            model.save_pretrained(base)
            model.thinker.audio_channel_embed.weight.data.fill_(0.375)
            config = LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM",
                                modules_to_save=["audio_channel_embed", "embed_tokens", "lm_head"])
            get_peft_model(model, config).save_pretrained(adapter)
            argv = ["merge", "--base_model", base, "--lora_path", adapter,
                    "--save_path", output, "--dtype", "fp32"]
            with patch.object(sys, "argv", argv), patch("transformers.AutoProcessor.from_pretrained",
                                                        return_value=TestProcessor()):
                merge_lora.main()
            restored = ChannelASR.load_checkpoint(output)
            self.assertTrue((restored.thinker.audio_channel_embed.weight == 0.375).all())
