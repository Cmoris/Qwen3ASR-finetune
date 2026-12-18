import sys
import numpy as np
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import mock_open, patch, call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import streaming_infer_mm as entry
import merge_streaming_results
from constants import dialogue_prompt


class StreamingEvalTests(unittest.TestCase):
    def test_normalize_transcript(self):
        text = "<speaker_A>こんにちは</speaker_A><te>"
        for prefix in ("", "language Japanese<asr_text>", "text="):
            self.assertEqual(entry.normalize_text_for_eval(prefix + text), text)
        self.assertEqual(entry.normalize_text_for_eval(None), "")

    def test_only_local_samples_are_loaded(self):
        wav = np.zeros(1600, dtype=np.float32)
        text = "<speaker_A>abc</speaker_A>"
        for rank, expected in enumerate(([0, 3], [1, 4], [2])):
            argv = ["eval", "--num_shards", "3", "--shard_id", str(rank),
                    "--max_samples", "5", "--disable_events"]
            with (
                self.subTest(rank=rank),
                patch.object(sys, "argv", argv),
                patch.object(entry.Qwen3ASRModel, "LLM", return_value=SimpleNamespace(processor=object())),
                patch.object(Path, "glob", return_value=[Path("b.jsonl"), Path("a.jsonl")]),
                patch.object(Path, "open", mock_open()),
                patch.object(entry, "DualChannelConvDataset") as build,
                patch.object(entry, "run_streaming_case", return_value=text),
            ):
                dataset = build.return_value
                dataset.__len__.return_value = 9
                dataset.__getitem__.return_value = {"audios": [wav, wav], "target": text}
                entry.main()
                self.assertEqual(build.call_args.kwargs["annotation_paths"], ["a.jsonl", "b.jsonl"])
                self.assertEqual(dataset.__getitem__.call_args_list, [call(i) for i in expected])

    def test_checkpoint_and_prompt(self):
        for pure in (True, False):
            processor = object()
            asr = SimpleNamespace(processor=processor)
            argv = ["eval", "--model_path", "checkpoint-42"]
            if pure:
                argv.append("--disable_events")
            with (
                self.subTest(pure=pure),
                patch.object(sys, "argv", argv),
                patch.object(entry.Qwen3ASRModel, "LLM", return_value=asr) as load,
                patch.object(entry, "DualChannelConvDataset", side_effect=StopIteration) as dataset,
            ):
                with self.assertRaises(StopIteration):
                    entry.main()
                self.assertEqual(load.call_args.kwargs["model"], "checkpoint-42")
                self.assertIs(asr.processor, processor)
                kwargs = dataset.call_args.kwargs
                self.assertIs(kwargs["processor"], processor)
                self.assertEqual(kwargs["query"], dialogue_prompt(pure))
                self.assertEqual(kwargs["disable_events"], pure)
                self.assertEqual("<te>" in kwargs["query"], not pure)

    def test_chunk_and_packet_intervals(self):
        wav = np.zeros(17600, dtype=np.float32)
        calls = []

        def generate(inputs, **kwargs):
            a, b = inputs[0]["multi_modal_data"]["audio"]
            self.assertEqual(len(a), len(b))
            calls.append(len(a))
            target = "language Japanese<asr_text>abc"
            suffix = target.removeprefix(inputs[0]["prompt"])
            return [SimpleNamespace(outputs=[SimpleNamespace(text=suffix)])]

        asr = SimpleNamespace(
            backend="vllm", model=SimpleNamespace(generate=generate), sampling_params=None,
            processor=SimpleNamespace(tokenizer=SimpleNamespace(encode=list, decode="".join)),
            _build_text_prompt=lambda **kwargs: "",
        )
        asr.init_streaming_state = MethodType(entry.init_dialogue_streaming_state, asr)
        asr.streaming_transcribe = MethodType(entry.streaming_transcribe_dialogue, asr)
        asr.finish_streaming_transcribe = MethodType(entry.finish_streaming_transcribe_dialogue, asr)
        for packet in (100, 300):
            for interval, expected in [(500, [8000, 16000, 17600]), (1000, [16000, 17600])]:
                calls.clear()
                result = entry.run_streaming_case(asr, wav, wav, interval, "", packet)
                self.assertEqual(result, "abc")
                self.assertEqual(calls, expected)

    def test_cli_and_metrics(self):
        text = "<speaker_A>abc</speaker_A>"
        for flag in ("--steps_ms", "--chunk_ms"):
            with patch.object(sys, "argv", ["eval", flag, "500", "1000"]):
                self.assertEqual(entry.parse_args().steps_ms, [500, 1000])
        with patch.object(sys, "argv", ["eval"]):
            self.assertEqual(entry.parse_args().steps_ms, [500])
        metrics = entry.compute_metrics(text, text, disable_events=True)
        self.assertEqual(set(metrics), {"speaker_cer"})
        for summary_module in (entry, merge_streaming_results):
            summary = {}
            summary_module.update_summary(summary, 500, metrics)
            result = summary_module.finalize_summary(summary)["500"]
            self.assertEqual(set(result), {"speaker", "num_samples"})
        metrics = entry.compute_metrics(text + "<te>", text + "<te>")
        self.assertEqual(metrics["special_token_f1_sequence"]["f1"], 1.0)
