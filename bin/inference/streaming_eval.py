import argparse

import numpy as np
from qwen_asr import Qwen3ASRModel

from constants import DEFAULT_CHUNK_SECS, DEFAULT_SAMPLE_RATE


def positive_ms(value):
    ms = int(value)
    if ms <= 0:
        raise argparse.ArgumentTypeError("expected a positive duration in milliseconds")
    return ms


def add_streaming_arguments(parser):
    parser.add_argument(
        "--chunk_ms", "--steps_ms", dest="steps_ms", type=positive_ms, nargs="+",
        default=[round(DEFAULT_CHUNK_SECS * 1000)],
        help="Decode intervals in milliseconds, one evaluation per interval.",
    )
    parser.add_argument("--packet_ms", type=positive_ms, default=100,
                        help="Duration of each input PCM packet in milliseconds.")
    parser.add_argument("--disable_events", action="store_true",
                        help="Use the ASR-only training prompt and speaker-only references.")


def run_streaming_case(
    asr: Qwen3ASRModel,
    wav16k_a: np.ndarray,
    wav16k_b: np.ndarray,
    step_ms: int,
    query: str,
    packet_ms: int = 100,
) -> str:
    step = round(packet_ms * DEFAULT_SAMPLE_RATE / 1000)

    print(f"\n===== chunk = {step_ms} ms, packet = {packet_ms} ms =====")

    state = asr.init_streaming_state(
        unfixed_chunk_num=2,
        unfixed_token_num=5,
        chunk_size_sec=step_ms / 1000,
        context=query,
    )

    for pos in range(0, len(wav16k_a), step):
        asr.streaming_transcribe(
            wav16k_a[pos:pos + step], wav16k_b[pos:pos + step], state
        )

    asr.finish_streaming_transcribe(state)

    print(f"[final] language={state.language!r} text={state.text!r}")

    return state.text
