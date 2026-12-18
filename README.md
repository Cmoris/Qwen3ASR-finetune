# 双通道 ASR 训练

训练入口为 `bin/train.py`。添加 `--disable_events` 可只训练双通道语音转写，
保留 `<speaker_A>...</speaker_A>` 和 `<speaker_B>...</speaker_B>` 标签。
此模式忽略标注中的 `is_turn_taking`、`is_turn_ending`、`is_back_channel`、
`is_pause`、`is_silence`，不添加对应的事件 token，也不在提示词中要求预测事件。
不添加该选项时继续使用原有的事件训练模式。

## 启动

在项目根目录运行（Bash，已安装 PyTorch、qwen_asr、transformers、音频处理依赖）：

```bash
bash bin/scripts/dual_channel_asr_train.sh \
  --data_dir /path/to/train_labels \
  --audio_root_a /path/to/audio_A \
  --audio_root_b /path/to/audio_B \
  --output_dir /path/to/new_asr_output
```

该脚本默认非流式、单 GPU、全量微调，无需 DeepSpeed 配置文件。
可通过 `CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2` 设置双 GPU，
通过 `MODEL_PATH` 设置模型目录，或追加训练参数覆盖默认值。
验证集可选：`--validate_dir /path/to/validation_labels`。
`--use_channel_emb` 和 `--use_pos_emb` 保持可选；不启用它们时依然输入两路音频。
LoRA 训练可追加 `--lora_enable true`，并安装 `peft`。

已有的 `train.sh`、`streaming_train.sh`、`lora.sh` 也支持追加参数，
例如在 `bin` 目录执行 `bash scripts/lora.sh --disable_events --output_dir /path/to/new_output`。
这些原有脚本仍使用其原有路径和 DeepSpeed 配置，需要按环境修改。
切换任务模式时请使用新的输出目录，避免恢复旧的事件训练 checkpoint。

## 标注格式

`--data_dir` / `--validate_dir` 支持包含 `*.jsonl` 的目录或单个 `.json` / `.jsonl` 文件。
JSONL 沿用项目格式：每行一条 record，最后一行是各 record 的 seek 偏移列表，
不是普通的逐行 JSONL。单个 `.json` 文件可直接保存以下 record：

```json
[
  {
    "role": "user",
    "content": [
      {"utterances": [
        {"speaker": "A", "start": 0.0, "end": 1.0, "text": "你好"},
        {"speaker": "B", "start": 0.8, "end": 1.5, "text": "你好呀"}
      ]},
      {"id": "conversation_001"}
    ]
  }
]
```

音频分别对应 `audio_root_a/conversation_001_a.wav` 和
`audio_root_b/conversation_001_b.wav`，两路时间轴应对齐，时间单位为秒。
输出按 utterance 起始时间排列，保留重叠语音的完整转写。
当前语言前缀沿用项目原设定 `language Japanese<asr_text>`。

## 流式纯 ASR

追加 `--data_version streaming --chunk_secs 0.5`。
流式训练还需要 record 的第二条消息包含时间对齐的 `text_stream`，例如：

```json
{
  "role": "assistant",
  "content": [{"text_stream": [
    {"speaker": "A", "start": 0.0, "end": 1.0, "token": "你好", "kind": "asr"},
    {"speaker": "B", "start": 0.8, "end": 1.5, "token": "你好呀", "kind": "overlap"}
  ]}]
}
```

将该消息作为上述 record 数组的第二个元素。实际使用时应按需要的转写粒度提供时间对齐。
无 event 模式只按音频时间步长和对话结束时间切分，不使用事件时间点。
只含 utterance 文本、没有时间对齐结果的数据请使用非流式模式。

## 双通道非流式评测

在 `bin` 目录执行。脚本按可见 GPU 数量启动进程，每次运行单独保存分片。

```bash
CUDA_VISIBLE_DEVICES=0,1 OUTDIR=./results_eval/asr bash scripts/eval.sh \
  --model_path /path/to/checkpoint --data_dir /path/to/jsonl_dir \
  --audio_root_a /path/to/A --audio_root_b /path/to/B \
  --batch_size 4 --disable_events
```

使用与训练相同的可选参数。纯 ASR 加 `--disable_events`，事件模型省略此项。
训练启用了共享时间位置或通道向量时，评测也应分别传入 `--use_pos_emb` 或
`--use_channel_emb`。后者要求 checkpoint 包含已训练的通道权重。LoRA 请先合并。

合并结果为 `$OUTDIR/eval.merged.jsonl` 和 `$OUTDIR/eval.merged.summary.json`。
新版分片按全局样本编号检查完整性。合并旧版 DistributedSampler 分片时，
向 `merge_nonstreaming_results.py` 传入 `--dataset_size N` 指定原始样本总数，
否则保留所有旧记录，可能包含补齐的重复样本。

## 双通道流式评测

在 `bin` 目录运行，按实际环境替换模型和数据路径。

```bash
python streaming_infer_mm.py --model_path /path/to/checkpoint \
  --data_dir /path/to/jsonl_dir --audio_root_a /path/to/A --audio_root_b /path/to/B \
  --packet_ms 100 --chunk_ms 500 1000 --disable_events
```

直接运行 Python 入口默认使用单卡，每 100 ms 送包、每 500 ms 解码。若训练使用了自定义
`--chunk_secs`，评测时请将它换算成毫秒传给 `--chunk_ms`。传入多个值会分别评测。
旧参数 `--steps_ms` 现在是 `--chunk_ms` 的别名，结果中的 `step_ms` 记录解码间隔。
旧版结果中的同名字段记录送包间隔，不能直接与新版按该字段比较。

事件模型省略 `--disable_events`。纯 ASR 模式只统计说话人 CER。
多卡运行使用 `bash scripts/streaming_infer_mm.sh`，可在末尾追加上述参数。
各进程按文件名排序标注文件，再按全局样本索引分片，只读取本分片的音频。
`--max_samples N` 限制所有分片合计评测前 N 条样本。

## 验证

```bash
python -m unittest discover -s tests -v
```

测试使用临时 WAV 和标注，覆盖两种数据集、事件忽略、重叠保留、部分转写、
prompt 答案隔离、JSONL seek 读取和默认事件模式。
