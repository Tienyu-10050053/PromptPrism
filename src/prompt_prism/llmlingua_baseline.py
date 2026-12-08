import gc
import time
from typing import Any, Dict, Optional

import torch
from llmlingua import PromptCompressor

_GLOBAL_COMPRESSOR: Optional[PromptCompressor] = None


def init_llmlingua2_compressor(
    model_name: str = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
    device: Optional[str] = "cuda",
) -> PromptCompressor:
    global _GLOBAL_COMPRESSOR
    target_device = (
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if _GLOBAL_COMPRESSOR is not None:
        if hasattr(_GLOBAL_COMPRESSOR, "model"):
            _GLOBAL_COMPRESSOR.model.to(target_device)
        return _GLOBAL_COMPRESSOR

    print(
        f"[*] 正在初始化 LLMLingua-2 模型 ({model_name}) 於裝置: {target_device}..."
    )
    _GLOBAL_COMPRESSOR = PromptCompressor(
        model_name=model_name,
        use_llmlingua2=True,
        device_map=target_device,
        model_config={"torch_dtype": torch.float16}
        if target_device == "cuda"
        else {},
    )
    print("[+] LLMLingua-2 初始化完成。")
    return _GLOBAL_COMPRESSOR


def release_llmlingua2_compressor(offload_to_cpu: bool = False) -> None:
    """徹底釋放 LLMLingua-2 在 GPU 上佔用的 ~1.2GB 顯存，避免干擾後續 Ollama 推論"""
    global _GLOBAL_COMPRESSOR
    if _GLOBAL_COMPRESSOR is not None:
        if offload_to_cpu and hasattr(_GLOBAL_COMPRESSOR, "model"):
            _GLOBAL_COMPRESSOR.model.to("cpu")
        else:
            del _GLOBAL_COMPRESSOR
            _GLOBAL_COMPRESSOR = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compress_text_llmlingua2(
    text: str,
    rate: float = 0.5,
    target_token: Optional[int] = None,
    compressor: Optional[PromptCompressor] = None,
    device: Optional[str] = "cuda",
    force_tokens: Optional[list] = None,
    drop_consecutive: bool = True,
) -> Dict[str, Any]:
    if compressor is None:
        compressor = init_llmlingua2_compressor(device=device)

    if force_tokens is None:
        force_tokens = ["\n", ".", "?", "!", ":", ";"]

    actual_target_token = (
        target_token if (target_token is not None and target_token > 0) else -1
    )
    cjk_chunk_end_tokens = [
        ".",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "…",
        "\n\n",
        "!",
        "?",
        ";",
    ]

    start_time = time.perf_counter()
    compression_result = compressor.compress_prompt_llmlingua2(
        text,
        rate=rate,
        target_token=actual_target_token,
        force_tokens=force_tokens,
        drop_consecutive=drop_consecutive,
        chunk_end_tokens=cjk_chunk_end_tokens,
    )
    compression_time = time.perf_counter() - start_time

    origin_tokens = compression_result.get("origin_tokens", 0)
    compressed_tokens = compression_result.get("compressed_tokens", 0)
    actual_rate = (
        (compressed_tokens / origin_tokens) if origin_tokens > 0 else 0.0
    )

    return {
        "compressed_prompt": compression_result.get("compressed_prompt", ""),
        "origin_tokens": origin_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_rate": actual_rate,
        "compression_time_sec": compression_time,
        "raw_response": compression_result,
    }


def print_compression_stats(comp_stats: Dict[str, Any]) -> None:
    print("\n" + "=" * 18 + " [LLMLingua-2 壓縮統計] " + "=" * 17)
    origin_tok = comp_stats.get("origin_tokens", 0)
    comp_tok = comp_stats.get("compressed_tokens", 0)
    comp_rate = comp_stats.get("compression_rate", 0.0)
    comp_time = comp_stats.get("compression_time_sec", 0.0)
    throughput = (origin_tok / comp_time) if comp_time > 0 else 0

    print(f"原始 Token 數      : {origin_tok}")
    print(f"壓縮後 Token 數    : {comp_tok}")
    print(f"Token 保留率 (Rate): {comp_rate * 100:.2f}% (壓縮減少 {(1 - comp_rate) * 100:.2f}%)")
    print(f"壓縮耗時 (Latency) : {comp_time:.3f} 秒")
    print(f"壓縮吞吐速度       : {throughput:.2f} tokens/s")
    print("=" * 57)