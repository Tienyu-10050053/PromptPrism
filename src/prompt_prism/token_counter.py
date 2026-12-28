"""Real LLM tokenizer-based token counting utilities for PromptPrism.

Provides fast, deterministic BPE token counts (via ``tiktoken`` when installed,
with automatic fallback to HuggingFace tokenizers or a bilingual regex estimator)
so compression benchmarks can report both real token reduction and character
reduction rates.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any, Dict, Tuple

_BILINGUAL_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]")


@lru_cache(maxsize=8)
def _load_tiktoken_encoding(encoding_name: str):
    import tiktoken

    return tiktoken.get_encoding(encoding_name)


@lru_cache(maxsize=4)
def _load_hf_tokenizer(model_name_or_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name_or_path)


def count_tokens(text: str, tokenizer: str = "cl100k_base") -> Tuple[int, str]:
    """Return ``(token_count, resolved_tokenizer_name)`` for *text*.

    Args:
        text: Input string to tokenize.
        tokenizer: Either a ``tiktoken`` encoding name (e.g. ``"cl100k_base"``,
            ``"o200k_base"``) or a HuggingFace tokenizer repo/path prefixed with
            ``"hf:"`` (e.g. ``"hf:Qwen/Qwen2.5-7B-Instruct"``).
    """
    if not text:
        return 0, f"tiktoken:{tokenizer}" if not tokenizer.startswith("hf:") else tokenizer

    if tokenizer.startswith("hf:"):
        repo = tokenizer[3:]
        try:
            tok = _load_hf_tokenizer(repo)
            ids = tok.encode(text, add_special_tokens=False)
            return len(ids), f"hf:{repo}"
        except Exception:
            pass

    for enc_name in (tokenizer, "cl100k_base", "o200k_base"):
        if enc_name.startswith("hf:"):
            continue
        try:
            enc = _load_tiktoken_encoding(enc_name)
            return len(enc.encode(text, disallowed_special=())), f"tiktoken:{enc_name}"
        except Exception:
            continue

    # Offline fallback when neither tiktoken nor HF tokenizer is available
    return len(_BILINGUAL_TOKEN_RE.findall(text)), "regex_fallback"


def compute_token_stats(
    origin_text: str,
    compressed_text: str,
    tokenizer: str = "cl100k_base",
) -> Dict[str, Any]:
    """Compute real tokenizer-level token savings between original and compressed text."""
    origin_tokens, tok_name = count_tokens(origin_text, tokenizer=tokenizer)
    compressed_tokens, _ = count_tokens(compressed_text, tokenizer=tokenizer)
    saved_tokens = origin_tokens - compressed_tokens
    token_reduction_rate = (
        (saved_tokens / origin_tokens * 100.0) if origin_tokens > 0 else 0.0
    )
    return {
        "origin_tokens": origin_tokens,
        "compressed_tokens": compressed_tokens,
        "saved_tokens": saved_tokens,
        "token_reduction_rate": token_reduction_rate,
        "tokenizer_name": tok_name,
    }
