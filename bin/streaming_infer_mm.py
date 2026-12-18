import argparse
import json
import numpy as np
import soundfile as sf
from pathlib import Path
from collections import defaultdict
from types import MethodType

from qwen_asr import Qwen3ASRModel

from constants import dialogue_prompt
from inference.streaming_eval import add_streaming_arguments, run_streaming_case
from data import DualChannelConvDataset
from infer_utils import speaker_cer, special_token_f1_sequence
from inference import (
        _build_dialogue_messages,
        _build_dialogue_text_prompt,
        init_dialogue_streaming_state,
        streaming_transcribe_dialogue,
        finish_streaming_transcribe_dialogue
    ) 


def _resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Simple resample to 16k if needed."""
    if sr == 16000:
        return wav.astype(np.float32, copy=False)

    wav = wav.astype(np.float32, copy=False)
    dur = wav.shape[0] / float(sr)
    n16 = int(round(dur * 16000))

    if n16 <= 0:
        return np.zeros((0,), dtype=np.float32)

    x_old = np.linspace(0.0, dur, num=wav.shape[0], endpoint=False)
    x_new = np.linspace(0.0, dur, num=n16, endpoint=False)

    return np.interp(x_new, x_old, wav).astype(np.float32)


def normalize_text_for_eval(text: str) -> str:
    """
    根据你的 target 格式做一点清洗。
    例如:
    language Japanese<asr_text><speaker_B>...
    """
    if text is None:
        return ""

    text = str(text).strip()

    if "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]

    # 防止有些输出带类似前缀
    if "text=" in text and "<speaker_" in text:
        idx = text.find("<speaker_")
        text = text[idx:]

    return text.strip()


def make_json_serializable(obj):
    """
    防止 numpy 类型不能 json.dump。
    """
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(make_json_serializable(v) for v in obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def compute_metrics(pred_text: str, ref_text: str, disable_events=False):
    pred_text = normalize_text_for_eval(pred_text)
    ref_text = normalize_text_for_eval(ref_text)

    cer_res = speaker_cer(pred_text, ref_text)
    if disable_events:
        return {"speaker_cer": cer_res}
    f1_res = special_token_f1_sequence(pred_text, ref_text)

    return {
        "speaker_cer": cer_res,
        "special_token_f1_sequence": f1_res,
    }


def update_summary(summary, step_ms: int, metrics: dict):
    """
    累积 corpus-level 统计。
    这里 speaker CER 用 edits/ref_chars 做 micro 统计。
    special sequence F1 用 tp_lcs/fp/fn 累积。
    """
    step_key = str(step_ms)

    if step_key not in summary:
        summary[step_key] = {
            "num_samples": 0,
            "speaker": {
                "speaker_A": {"edits": 0, "ref_chars": 0},
                "speaker_B": {"edits": 0, "ref_chars": 0},
                "micro_avg": {"edits": 0, "ref_chars": 0},
            },
            "special_sequence": {
                "tp": 0,
                "fp": 0,
                "fn": 0,
            },
        }

    item = summary[step_key]
    item["num_samples"] += 1

    cer = metrics["speaker_cer"]

    for spk in ["speaker_A", "speaker_B", "micro_avg"]:
        if spk in cer:
            item["speaker"][spk]["edits"] += int(cer[spk].get("edits", 0))
            item["speaker"][spk]["ref_chars"] += int(cer[spk].get("ref_chars", 0))

    if "special_token_f1_sequence" not in metrics:
        item.pop("special_sequence", None)
        item.pop("special_token_classification", None)
        return
    f1 = metrics["special_token_f1_sequence"]

    # 兼容你之前那个函数的字段名
    tp = f1.get("tp_lcs", f1.get("tp", 0))
    fp = f1.get("fp", 0)
    fn = f1.get("fn", 0)

    item["special_sequence"]["tp"] += int(tp)
    item["special_sequence"]["fp"] += int(fp)
    item["special_sequence"]["fn"] += int(fn)


def finalize_summary(summary):
    """
    把累计的 edits/ref_chars/tp/fp/fn 转成 CER / P / R / F1。
    """
    for step_key, item in summary.items():
        for spk, stat in item["speaker"].items():
            edits = stat["edits"]
            ref_chars = stat["ref_chars"]
            stat["cer"] = edits / max(ref_chars, 1)

        if "special_sequence" not in item:
            continue
        s = item["special_sequence"]
        tp, fp, fn = s["tp"], s["fp"], s["fn"]

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        s["precision"] = precision
        s["recall"] = recall
        s["f1"] = f1

    return summary


def rank_output_path(base_path: str | Path, shard_id: int, num_shards: int) -> Path:
    base_path = Path(base_path)

    if num_shards <= 1:
        return base_path

    return base_path.with_name(
        f"{base_path.stem}.rank{shard_id}{base_path.suffix}"
    )


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR Streaming Evaluation")

    p.add_argument("--data_dir", type=str, default="train.jsonl")
    p.add_argument(
        "--audio_root_a",
        type=str,
        default="/n/work6/yizhang/Moris/zoom2025/audios/A_gd",
    )
    p.add_argument(
        "--audio_root_b",
        type=str,
        default="/n/work6/yizhang/Moris/zoom2025/audios/B_gd",
    )

    p.add_argument(
        "--model_path",
        type=str,
        default="/n/work6/yizhang/Moris/Models/StreamingSpeechLLM/ASR_CONV_pre/qwen3-asr-sft-l3/checkpoint-12000",
    )

    p.add_argument(
        "--output_jsonl",
        type=str,
        default="streaming_eval_results.jsonl",
    )

    add_streaming_arguments(p)

    p.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="For debugging. -1 means use all samples.",
    )
    
    p.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Number of parallel inference shards.",
    )

    p.add_argument(
        "--shard_id",
        type=int,
        default=0,
        help="Current shard id, in [0, num_shards).",
    )

    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="vLLM dtype, e.g. bfloat16, float16, auto.",
    )

    p.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.8,
    )

    return p.parse_args()


def main():
    data_args = parse_args()

    num_shards = int(data_args.num_shards)
    shard_id = int(data_args.shard_id)

    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id must be in [0, {num_shards}), got {shard_id}")

    ASR_MODEL_PATH = data_args.model_path

    print(f"[init] shard_id={shard_id}, num_shards={num_shards}")
    print(f"[init] model_path={ASR_MODEL_PATH}")

    asr = Qwen3ASRModel.LLM(
        model=ASR_MODEL_PATH,
        gpu_memory_utilization=data_args.gpu_memory_utilization,
        max_new_tokens=256,
        dtype=data_args.dtype,
        limit_mm_per_prompt={"audio": 2},
        tensor_parallel_size=1,
    )

    asr._build_messages = MethodType(_build_dialogue_messages, asr)
    asr._build_text_prompt = MethodType(_build_dialogue_text_prompt, asr)
    asr.init_streaming_state = MethodType(init_dialogue_streaming_state, asr)
    asr.streaming_transcribe = MethodType(streaming_transcribe_dialogue, asr)
    asr.finish_streaming_transcribe = MethodType(finish_streaming_transcribe_dialogue, asr)

    query = dialogue_prompt(data_args.disable_events)

    # 所有进程必须使用相同的全局样本顺序。
    annotation_paths = sorted(str(path) for path in Path(data_args.data_dir).glob("*.jsonl"))

    dataset = DualChannelConvDataset(
        annotation_paths=annotation_paths,
        processor=asr.processor,
        audio_root_a=data_args.audio_root_a,
        audio_root_b=data_args.audio_root_b,
        query=query,
        disable_events=data_args.disable_events,
    )

    output_path = rank_output_path(
        data_args.output_jsonl,
        shard_id=shard_id,
        num_shards=num_shards,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {}
    total = len(dataset)
    if data_args.max_samples > 0:
        total = min(total, data_args.max_samples)
    indices = range(shard_id, total, num_shards)

    with output_path.open("w", encoding="utf-8") as fout:
        for processed, sample_idx in enumerate(indices, start=1):
            data = dataset[sample_idx]

            print(
                f"\n\n========== shard {shard_id}/{num_shards}, "
                f"sample {sample_idx}, local_processed {processed} =========="
            )

            wav_a = data["audios"][0]
            wav_b = data["audios"][1]

            wav16k_a = _resample_to_16k(wav_a, 16000)
            wav16k_b = _resample_to_16k(wav_b, 16000)

            ref_text = normalize_text_for_eval(data["target"])

            sample_id = data.get("id", sample_idx)
            audio_path_a = data.get("audio_path_a", None)
            audio_path_b = data.get("audio_path_b", None)

            for step_ms in data_args.steps_ms:
                pred_text = run_streaming_case(
                    asr=asr,
                    wav16k_a=wav16k_a,
                    wav16k_b=wav16k_b,
                    step_ms=step_ms,
                    packet_ms=data_args.packet_ms,
                    query=query,
                )

                pred_text = normalize_text_for_eval(pred_text)

                metrics = compute_metrics(
                    pred_text=pred_text,
                    ref_text=ref_text,
                    disable_events=data_args.disable_events,
                )

                update_summary(summary, step_ms, metrics)

                result = {
                    "sample_idx": sample_idx,
                    "sample_id": sample_id,
                    "shard_id": shard_id,
                    "num_shards": num_shards,
                    "step_ms": step_ms,
                    "packet_ms": data_args.packet_ms,
                    "disable_events": data_args.disable_events,
                    "audio_path_a": audio_path_a,
                    "audio_path_b": audio_path_b,
                    "pred_text": pred_text,
                    "ref_text": ref_text,
                    "metrics": metrics,
                }

                result = make_json_serializable(result)

                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

                spk_micro_cer = metrics["speaker_cer"]["micro_avg"]["cer"]
                event_info = ""
                if not data_args.disable_events:
                    event_info = f" special_seq_F1={metrics['special_token_f1_sequence']['f1']:.4f}"

                print(
                    f"[metrics] shard={shard_id} "
                    f"step={step_ms}ms "
                    f"speaker_micro_CER={spk_micro_cer:.4f} "
                    f"{event_info}"
                )

    summary = finalize_summary(summary)

    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            make_json_serializable(summary),
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n[done] shard {shard_id}/{num_shards}")
    print(f"Saved jsonl results to: {output_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
