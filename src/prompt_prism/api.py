"""High-level ergonomic API and CLI for PromptPrism."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union, overload

from . import adaptive_compressor as _ac
from .doc_loader import extract_text_from_file


@dataclass
class PrismResult:
    """Structured compression output returned when ``return_stats=True``."""

    text: str
    origin_chars: int
    compressed_chars: int
    reduction_pct: float
    elapsed_ms: float
    tagger_mode: str
    profile: str
    blocks: Dict[str, int]
    raw_stats: Dict[str, Any]
    origin_tokens: int = 0
    compressed_tokens: int = 0
    token_reduction_pct: float = 0.0
    tokenizer_name: str = "tiktoken:cl100k_base"
    neural_fallback_blocks: Optional[Dict[str, int]] = None
    no_harm_reverted_blocks: int = 0
    no_harm_reverted_full: bool = False

    @property
    def saved_chars(self) -> int:
        return self.origin_chars - self.compressed_chars

    @property
    def saved_tokens(self) -> int:
        return self.origin_tokens - self.compressed_tokens

    @property
    def compression_ratio(self) -> float:
        """Fraction of real LLM tokens removed (e.g., 0.195 for -19.5%)."""
        return self.reduction_pct / 100.0

    @property
    def token_compression_ratio(self) -> float:
        """Alias of ``compression_ratio`` (real LLM token reduction fraction)."""
        return self.token_reduction_pct / 100.0

    def __str__(self) -> str:
        return self.text

    def summary(self) -> str:
        b = self.blocks
        return (
            f"[PromptPrism | {self.profile} | {self.tagger_mode}] "
            f"{self.origin_tokens} -> {self.compressed_tokens} tokens "
            f"(-{self.reduction_pct:.1f}% | {self.tokenizer_name}) "
            f"in {self.elapsed_ms:.1f} ms | "
            f"blocks: CODE={b.get('codes', 0)}, SCHEMA={b.get('schemas', 0)}, "
            f"DATA={b.get('data_instances', 0)}, NARRATIVE={b.get('narratives', 0)}"
        )

    def print_stats(self) -> None:
        _ac.print_adaptive_compression_stats(self.raw_stats)


@contextmanager
def _temporary_profile(profile: Optional[str]):
    if not profile or profile == _ac.ACTIVE_PROFILE:
        yield
        return

    if profile not in _ac.PRUNING_PROFILES:
        valid = ", ".join(sorted(_ac.PRUNING_PROFILES.keys()))
        raise ValueError(f"Unknown profile '{profile}'. Available profiles: {valid}")

    prev_profile = _ac.ACTIVE_PROFILE
    prev_weights = _ac.GLOBAL_POS_WEIGHTS
    prev_lam = _ac.GLOBAL_LAM
    prev_tok = _ac.GLOBAL_TOKEN_THRESHOLD
    prev_cls = _ac.GLOBAL_CLAUSE_THRESHOLD

    cfg = _ac.PRUNING_PROFILES[profile]
    _ac.ACTIVE_PROFILE = profile
    _ac.GLOBAL_POS_WEIGHTS = tuple(cfg["pos_weights"])
    _ac.GLOBAL_LAM = float(cfg["lam"])
    _ac.GLOBAL_TOKEN_THRESHOLD = float(cfg["token_threshold"])
    _ac.GLOBAL_CLAUSE_THRESHOLD = float(cfg["clause_threshold"])
    try:
        yield
    finally:
        _ac.ACTIVE_PROFILE = prev_profile
        _ac.GLOBAL_POS_WEIGHTS = prev_weights
        _ac.GLOBAL_LAM = prev_lam
        _ac.GLOBAL_TOKEN_THRESHOLD = prev_tok
        _ac.GLOBAL_CLAUSE_THRESHOLD = prev_cls


class PromptPrism:
    """Callable, zero-VRAM structure-aware adaptive prompt compressor.

    Example:
        >>> from prompt_prism import PromptPrism
        >>> prism = PromptPrism()
        >>> compact = prism("Your mixed prompt with JSON schema, data, code, and prose...")
    """

    def __init__(
        self,
        profile: str = "calibrated_60_40",
        *,
        use_neural: bool = True,
        model_dir: Optional[Union[str, Path]] = None,
        protection_mode: str = "clause_anchor",
        pos_weights: Optional[Tuple[float, float, float, float]] = None,
        tokenizer: str = "cl100k_base",
        no_harm_guard: bool = True,
    ) -> None:
        if profile not in _ac.PRUNING_PROFILES:
            valid = ", ".join(sorted(_ac.PRUNING_PROFILES.keys()))
            raise ValueError(f"Unknown profile '{profile}'. Available profiles: {valid}")
        self.profile = profile
        self.use_neural = use_neural
        self.model_dir = model_dir
        self.protection_mode = protection_mode
        self.pos_weights = pos_weights
        self.tokenizer = tokenizer
        self.no_harm_guard = no_harm_guard

    @overload
    def __call__(self, text: str, *, return_stats: Literal[False] = False) -> str: ...

    @overload
    def __call__(self, text: str, *, return_stats: Literal[True]) -> PrismResult: ...

    def __call__(self, text: str, *, return_stats: bool = False) -> Union[str, PrismResult]:
        return self.compress(text, return_stats=return_stats)  # type: ignore[call-overload]

    @overload
    def compress(self, text: str, *, return_stats: Literal[False] = False) -> str: ...

    @overload
    def compress(self, text: str, *, return_stats: Literal[True]) -> PrismResult: ...

    def compress(self, text: str, *, return_stats: bool = False) -> Union[str, PrismResult]:
        """Compress a prompt string and return the compact text (or a ``PrismResult``)."""
        if not text:
            empty_res = PrismResult(
                text="",
                origin_chars=0,
                compressed_chars=0,
                reduction_pct=0.0,
                elapsed_ms=0.0,
                tagger_mode="Skipped (Empty Input)",
                profile=self.profile,
                blocks={"schemas": 0, "data_instances": 0, "narratives": 0, "codes": 0},
                raw_stats={},
            )
            return empty_res if return_stats else ""

        with _temporary_profile(self.profile):
            raw = _ac.compress_prompt_adaptive(
                text,
                protection_mode=self.protection_mode,
                use_neural=self.use_neural,
                model_path=self.model_dir,
                pos_weights=self.pos_weights,
                tokenizer=self.tokenizer,
                no_harm_guard=self.no_harm_guard,
            )

        if not return_stats:
            return raw["compressed_prompt"]

        return PrismResult(
            text=raw["compressed_prompt"],
            origin_chars=int(raw["origin_chars"]),
            compressed_chars=int(raw["compressed_chars"]),
            reduction_pct=float(raw["token_reduction_rate"]),
            elapsed_ms=float(raw["compression_time_sec"]) * 1000.0,
            tagger_mode=str(raw["tagger_mode"]),
            profile=str(raw["profile_name"]),
            blocks=dict(raw["blocks_detected"]),
            raw_stats=raw,
            origin_tokens=int(raw.get("origin_tokens", 0)),
            compressed_tokens=int(raw.get("compressed_tokens", 0)),
            token_reduction_pct=float(raw.get("token_reduction_rate", 0.0)),
            tokenizer_name=str(raw.get("tokenizer_name", "tiktoken:cl100k_base")),
            neural_fallback_blocks=dict(raw.get("neural_fallback_blocks", {})),
            no_harm_reverted_blocks=int(raw.get("no_harm_reverted_blocks", 0)),
            no_harm_reverted_full=bool(raw.get("no_harm_reverted_full", False)),
        )

    @overload
    def compress_file(
        self, path: Union[str, Path], *, return_stats: Literal[False] = False
    ) -> str: ...

    @overload
    def compress_file(
        self, path: Union[str, Path], *, return_stats: Literal[True]
    ) -> PrismResult: ...

    def compress_file(
        self, path: Union[str, Path], *, return_stats: bool = False
    ) -> Union[str, PrismResult]:
        """Extract text from PDF/DOCX/ODT/XLSX/TXT/JSON and compress it."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")
        extracted = extract_text_from_file(str(file_path))
        return self.compress(extracted, return_stats=return_stats)  # type: ignore[call-overload]

    def compress_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        roles: Iterable[str] = ("system", "tool"),
        min_chars: int = 80,
    ) -> List[Dict[str, Any]]:
        """Return a new OpenAI/Ollama-style messages list with selected roles compressed.

        By default compresses ``system`` (policies/schemas) and ``tool`` (tool outputs)
        messages while leaving short turns and ``tool_calls`` metadata untouched.
        """
        target_roles = set(roles)
        out: List[Dict[str, Any]] = []
        for msg in messages:
            new_msg = dict(msg)
            content = new_msg.get("content")
            if (
                new_msg.get("role") in target_roles
                and isinstance(content, str)
                and len(content) >= min_chars
            ):
                new_msg["content"] = self.compress(content)
            out.append(new_msg)
        return out


_DEFAULT_PRISM: Optional[PromptPrism] = None


def _get_default_prism() -> PromptPrism:
    global _DEFAULT_PRISM
    if _DEFAULT_PRISM is None:
        _DEFAULT_PRISM = PromptPrism()
    return _DEFAULT_PRISM


@overload
def compress(
    text: str,
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: Literal[False] = False,
) -> str: ...


@overload
def compress(
    text: str,
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: Literal[True],
) -> PrismResult: ...


def compress(
    text: str,
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: bool = False,
) -> Union[str, PrismResult]:
    """One-line structure-aware prompt compression.

    Example:
        >>> import prompt_prism
        >>> compact = prompt_prism.compress("Your mixed prompt...")
    """
    if profile == "calibrated_60_40" and use_neural and model_dir is None:
        prism = _get_default_prism()
    else:
        prism = PromptPrism(profile=profile, use_neural=use_neural, model_dir=model_dir)
    return prism.compress(text, return_stats=return_stats)  # type: ignore[call-overload]


@overload
def compress_file(
    path: Union[str, Path],
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: Literal[False] = False,
) -> str: ...


@overload
def compress_file(
    path: Union[str, Path],
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: Literal[True],
) -> PrismResult: ...


def compress_file(
    path: Union[str, Path],
    *,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
    return_stats: bool = False,
) -> Union[str, PrismResult]:
    """One-line document extraction + compression (PDF/DOCX/ODT/XLSX/TXT/JSON)."""
    prism = PromptPrism(profile=profile, use_neural=use_neural, model_dir=model_dir)
    return prism.compress_file(path, return_stats=return_stats)  # type: ignore[call-overload]


def compress_messages(
    messages: Sequence[Dict[str, Any]],
    *,
    roles: Iterable[str] = ("system", "tool"),
    min_chars: int = 80,
    profile: str = "calibrated_60_40",
    use_neural: bool = True,
    model_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """One-line compression for OpenAI/Ollama-style multi-turn agent messages."""
    prism = PromptPrism(profile=profile, use_neural=use_neural, model_dir=model_dir)
    return prism.compress_messages(messages, roles=roles, min_chars=min_chars)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: ``prompt-prism`` or ``python -m prompt_prism``."""
    parser = argparse.ArgumentParser(
        prog="prompt-prism",
        description="PromptPrism: Structure-aware adaptive prompt compression (CPU ONNX Int8).",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Prompt text to compress. Omit to read from --file or stdin.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Input file to extract and compress (PDF/DOCX/ODT/XLSX/TXT/JSON).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write compressed prompt to a file instead of stdout.",
    )
    parser.add_argument(
        "-p",
        "--profile",
        default="calibrated_60_40",
        choices=sorted(_ac.PRUNING_PROFILES.keys()),
        help="Narrative pruning profile (default: calibrated_60_40).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional path to prompt_boundary_tagger ONNX directory.",
    )
    parser.add_argument(
        "--no-neural",
        action="store_true",
        help="Disable ONNX tagger and force heuristic fallback.",
    )
    parser.add_argument(
        "-s",
        "--stats",
        action="store_true",
        help="Print compression summary statistics to stderr.",
    )
    args = parser.parse_args(argv)

    prism = PromptPrism(
        profile=args.profile,
        use_neural=not args.no_neural,
        model_dir=args.model_dir,
    )

    if args.file is not None:
        res = prism.compress_file(args.file, return_stats=True)
    elif args.text is not None:
        res = prism.compress(args.text, return_stats=True)
    elif not sys.stdin.isatty():
        res = prism.compress(sys.stdin.read(), return_stats=True)
    else:
        parser.print_help(sys.stderr)
        return 1

    if args.output is not None:
        args.output.write_text(res.text, encoding="utf-8")
    else:
        print(res.text)

    if args.stats:
        print(res.summary(), file=sys.stderr)

    return 0
