import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from data.dataset import DualChannelConvDataset
from data.streaming_dataset import IncrementalDualChannelConvDataset
from train import make_dialogue_module, parse_args


EVENTS = ("<ts>", "<te>", "<bc>", "<pause>", "<silence>")
TRANSCRIPT = "<speaker_A>firstoverlap</speaker_A><speaker_B>other</speaker_B>"


class Processor:
    def apply_chat_template(self, conversation, **kwargs):
        # Render assistant contents too, so leaked answers fail the prefix assertion.
        return json.dumps(conversation)


class ASROnlyDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "sample.json"
        for speaker in ("a", "b"):
            sf.write(self.root / f"sample_{speaker}.wav", np.zeros(48000), 16000)
        flags = dict(is_turn_taking=True, is_turn_ending=True,
                     is_back_channel=True, is_pause=True, is_silence=True)
        self.record = [
            {"role": "user", "content": [
                {"utterances": [
                    dict(speaker="B", start=1.0, end=2.5, text="other", **flags),
                    dict(speaker="A", start=0.0, end=2.0, text="firstoverlap", **flags),
                ]},
                {"id": "sample"},
            ]},
            {"role": "assistant", "content": [{"text_stream": [
                dict(speaker="A", start=0.0, end=0.5, token="first", kind="asr"),
                dict(speaker="A", start=1.2, end=1.8, token="overlap", kind="overlap"),
                dict(speaker="B", start=1.0, end=1.3, token="other", kind="asr"),
                dict(speaker="B", start=2.5, end=3.0, token="<te>", kind="te"),
            ]}]},
        ]
        self.write_record()

    def write_record(self):
        self.path.write_text(json.dumps(self.record), encoding="utf-8")

    def dataset(self, streaming=False, **kwargs):
        cls = IncrementalDualChannelConvDataset if streaming else DualChannelConvDataset
        if streaming:
            kwargs.setdefault("chunk_secs", 1.0)
        return cls(annotation_paths=[str(self.path)], processor=Processor(),
                   audio_root_a=str(self.root), audio_root_b=str(self.root),
                   query="Transcribe both speakers.", **kwargs)

    def assert_no_events(self, sample):
        for token in EVENTS:
            self.assertNotIn(token, sample["target"])
        self.assertEqual(len(sample["audios"]), 2)
        self.assertEqual(len(sample["audios"][0]), len(sample["audios"][1]))

    def test_nonstreaming_ignores_existing_event_labels_and_hides_answer(self):
        sample = self.dataset(disable_events=True)[0]
        self.assert_no_events(sample)
        self.assertEqual(sample["target"], "language Japanese<asr_text>" + TRANSCRIPT)
        self.assertNotIn("firstoverlap", sample["prefix_text"])
        self.assertNotIn('"role": "assistant"', sample["prefix_text"])
        self.assertIn("Transcribe both speakers.", sample["prefix_text"])

    def test_nonstreaming_needs_no_event_fields_or_text_stream(self):
        self.record = self.record[:1]
        for u in self.record[0]["content"][0]["utterances"]:
            for name in list(u):
                if name.startswith("is_"):
                    del u[name]
        self.write_record()
        self.assert_no_events(self.dataset(disable_events=True)[0])

    def test_event_mode_is_preserved_by_default(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                sample = self.dataset(streaming=streaming)[-1]
                for token in EVENTS:
                    self.assertIn(token, sample["target"])

    def test_streaming_keeps_overlap_and_ignores_event_timing(self):
        dataset = self.dataset(streaming=True, disable_events=True)
        self.assertEqual([s["cutoff"] for s in dataset.samples], [1.0, 2.0, 2.5])
        sample = dataset[-1]
        self.assert_no_events(sample)
        self.assertEqual(sample["target"], "language Japanese<asr_text>" + TRANSCRIPT)

    def test_streaming_partial_target_has_no_future_text(self):
        sample = self.dataset(streaming=True, disable_events=True)[0]
        self.assert_no_events(sample)
        self.assertEqual(sample["target"],
                         "language Japanese<asr_text><speaker_A>first</speaker_A>")

    def test_streaming_accepts_asr_only_text_stream(self):
        self.record[1]["content"][0]["text_stream"].pop()
        self.write_record()
        self.assertEqual(self.dataset(streaming=True, disable_events=True)[-1]["target"],
                         "language Japanese<asr_text>" + TRANSCRIPT)

    def test_streaming_requires_alignment(self):
        self.record[1]["content"][0].pop("text_stream")
        self.write_record()
        with self.assertRaisesRegex(ValueError, "time-aligned text_stream"):
            self.dataset(streaming=True, disable_events=True)

    def test_seek_indexed_jsonl(self):
        self.path = self.root / "samples.jsonl"
        self.path.write_text(json.dumps(self.record) + "\n[0]\n", encoding="utf-8")
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                sample = self.dataset(streaming=streaming, disable_events=True)[-1]
                self.assertEqual(sample["target"], "language Japanese<asr_text>" + TRANSCRIPT)

    def test_training_builder_wires_both_splits_and_modes(self):
        for version in ("nonstreaming", "streaming"):
            with self.subTest(version=version):
                args = SimpleNamespace(
                    data_dir=str(self.path), validate_dir=str(self.path),
                    data_version=version, audio_root_a=str(self.root),
                    audio_root_b=str(self.root), disable_events=True,
                    chunk_secs=0.5, use_channel_emb=False, use_pos_emb=False,
                )
                module = make_dialogue_module(Processor(), args, "ASR only")
                for split in ("train_dataset", "eval_dataset"):
                    self.assertTrue(module[split].disable_events)
                    self.assertEqual(module[split].query, "ASR only")
                    self.assert_no_events(module[split][-1])
                args.validate_dir = ""
                self.assertIsNone(make_dialogue_module(Processor(), args, "ASR only")["eval_dataset"])

    def test_cli_supports_asr_only_and_fractional_chunks(self):
        with patch.object(sys, "argv", ["train.py", "--disable_events", "--chunk_secs", "0.5"]):
            args = parse_args()
        self.assertTrue(args.disable_events)
        self.assertEqual(args.chunk_secs, 0.5)
        with patch.object(sys, "argv", ["train.py"]):
            self.assertFalse(parse_args().disable_events)


if __name__ == "__main__":
    unittest.main()
