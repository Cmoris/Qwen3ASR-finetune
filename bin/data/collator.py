from dataclasses import dataclass
from typing import Any, Dict, List

import torch

def find_contiguous_spans(mask: torch.Tensor):
    """
    mask: [L] bool
    return: list of (start, end), end exclusive
    """
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return []

    spans = []
    start = idx[0].item()
    prev = idx[0].item()

    for x in idx[1:].tolist():
        if x == prev + 1:
            prev = x
        else:
            spans.append((start, prev + 1))
            start = x
            prev = x

    spans.append((start, prev + 1))
    return spans


def build_dual_channel_position_ids(
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    audio_pad_id: int,
    *,
    audio_start_id: int | None = None,
    audio_end_id: int | None = None,
    num_channels: int = 2,
    include_audio_boundary_tokens: bool = True,
):
    """
    Build shared-time position_ids for dual-channel audio.

    input_ids: [B, L]
    attention_mask: [B, L]
    audio_pad_id: token id of <|audio_pad|>, e.g. 151676

    Returns:
        position_ids: [B, L]
    """

    device = input_ids.device
    B, L = input_ids.shape

    position_ids = torch.zeros_like(input_ids, dtype=torch.long)

    for b in range(B):
        valid = attention_mask[b].bool()
        audio_pad_mask = (input_ids[b] == audio_pad_id) & valid

        pad_spans = find_contiguous_spans(audio_pad_mask)

        # Optional: extend each audio pad span to include audio start/end tokens.
        # For your example:
        #   151669 <|audio_pad|> ... <|audio_pad|> 151670
        # becomes one complete audio block.
        audio_blocks = []
        for s, e in pad_spans:
            block_s, block_e = s, e

            if include_audio_boundary_tokens:
                if audio_start_id is not None and s - 1 >= 0:
                    if input_ids[b, s - 1].item() == audio_start_id:
                        block_s = s - 1

                if audio_end_id is not None and e < L:
                    if input_ids[b, e].item() == audio_end_id:
                        block_e = e + 1

            audio_blocks.append((block_s, block_e))

        cur_pos = 0
        ptr = 0
        i = 0

        while i < len(audio_blocks):
            group = audio_blocks[i : i + num_channels]
            group_start = min(s for s, _ in group)
            group_end = max(e for _, e in group)

            # 1. Normal text before this audio group
            for t in range(ptr, group_start):
                if valid[t]:
                    position_ids[b, t] = cur_pos
                    cur_pos += 1
                else:
                    position_ids[b, t] = 1

            # 2. Shared-time positions for A/B audio blocks
            max_block_len = max(e - s for s, e in group)

            for s, e in group:
                block_len = e - s
                position_ids[b, s:e] = (
                    cur_pos + torch.arange(block_len, device=device)
                )

            # Audio group consumes time only once, not num_channels times
            cur_pos += max_block_len

            ptr = group_end
            i += num_channels

        # 3. Text after the last audio group
        for t in range(ptr, L):
            if valid[t]:
                position_ids[b, t] = cur_pos
                cur_pos += 1
            else:
                position_ids[b, t] = 1

    return position_ids

@dataclass
class DataCollatorForDualChannelQwen3ASRFinetuning:
    use_pos_emb: bool
    use_channel_emb: bool
    processor: Any
    eos_text: str = "<|im_end|>"

    inference_mode: bool = False

    def _encode(self, texts, audios):
        inputs = self.processor(
            text=texts, audio=audios, return_tensors="pt", padding=True, truncation=False,
        )
        if self.use_pos_emb:
            tokenizer = self.processor.tokenizer
            inputs["position_ids"] = build_dual_channel_position_ids(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                audio_pad_id=tokenizer.convert_tokens_to_ids(tokenizer.audio_token),
                audio_start_id=tokenizer.convert_tokens_to_ids(tokenizer.audio_bos_token),
                audio_end_id=tokenizer.convert_tokens_to_ids(tokenizer.audio_eos_token),
            )
        if self.use_channel_emb:
            inputs["audio_channel_ids"] = torch.arange(len(audios)) % 2
        return inputs

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        prefixes = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        audios = [audio for f in features for audio in f["audios"]]
        prefix_inputs = self._encode(prefixes, audios)
        meta = dict(prefix_texts=prefixes, target_texts=targets,
                    conv_ids=[f["conv_id"] for f in features])
        if self.inference_mode:
            return dict(prefix_inputs=prefix_inputs, **meta)

        full = self._encode([p + t + self.eos_text for p, t in zip(prefixes, targets)], audios)
        # Count only real tokens, independently of the padding side and EOS token ID.
        valid = full["attention_mask"].bool()
        lengths = prefix_inputs["attention_mask"].sum(dim=1, keepdim=True)
        supervised = valid & (valid.long().cumsum(dim=1) > lengths)
        full["labels"] = full["input_ids"].masked_fill(~supervised, -100)
        full.update(meta)
        return full
