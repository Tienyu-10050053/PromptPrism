"""PromptPrism: Structure-Aware Adaptive Prompt Compression for LLM Agents."""

from .adaptive_compressor import (
    ACTIVE_PROFILE,
    COMPRESSOR_CHANGELOG,
    COMPRESSOR_VERSION,
    PRUNING_PROFILES,
    BlockType,
    NarrativeDataProtector,
    NeuralBoundaryTagger,
    ProcessedBlock,
    StructuralCompressors,
    compress_prompt_adaptive,
    print_adaptive_compression_stats,
    resolve_tagger_model_dir,
)
from .api import (
    PrismResult,
    PromptPrism,
    compress,
    compress_file,
    compress_messages,
)
from .token_counter import (
    compute_token_stats,
    count_tokens,
)

__all__ = [
    # Recommended high-level API
    "PromptPrism",
    "PrismResult",
    "compress",
    "compress_file",
    "compress_messages",
    # Core & low-level components
    "ACTIVE_PROFILE",
    "COMPRESSOR_CHANGELOG",
    "COMPRESSOR_VERSION",
    "PRUNING_PROFILES",
    "BlockType",
    "NarrativeDataProtector",
    "NeuralBoundaryTagger",
    "ProcessedBlock",
    "StructuralCompressors",
    "compress_prompt_adaptive",
    "compute_token_stats",
    "count_tokens",
    "print_adaptive_compression_stats",
    "resolve_tagger_model_dir",
]
