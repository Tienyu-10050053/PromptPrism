"""Unit tests verifying PromptPrism v3.1 fixes:
1. ONNX SCHEMA / DATA neural fallback recovery & verbatim lossless protection.
2. Exact per-character char_salience alignment through document pre-cleaning.
3. Real tokenizer-level token counting & reporting in core + high-level API.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import prompt_prism
from prompt_prism.adaptive_compressor import (
    BlockType,
    NarrativeDataProtector,
    _extract_blocks_co_guided,
    _try_recover_structured_payload,
    compress_prompt_adaptive,
)
from prompt_prism.token_counter import compute_token_stats, count_tokens


class _StubNeuralTagger:
    """Deterministic tagger stub that returns controlled BIO labels & salience."""

    def __init__(self, tag_label: str, salience_val: float = 0.85):
        self.is_available = True
        self._tag_label = tag_label
        self._sal = salience_val

    def predict_char_tags_and_salience(self, text: str):
        return [self._tag_label] * len(text), [self._sal] * len(text)


def test_fix1_recover_single_quoted_python_schema_to_ts():
    """Single-quoted Python dict schema (fails json.loads) should be recovered via
    ONNX SCHEMA fallback and compiled cleanly to TypeScript DSL."""
    py_schema = (
        "{'name': 'cancel_order', 'description': 'Cancel an order', "
        "'parameters': {'type': 'object', 'properties': {'order_id': {'type': 'string'}}, "
        "'required': ['order_id']}}"
    )
    recovered = _try_recover_structured_payload(py_schema, BlockType.SCHEMA)
    assert isinstance(recovered, dict)
    assert recovered["name"] == "cancel_order"

    fb_stats = {"schema_recovered": 0, "data_recovered": 0, "schema_protected_raw": 0, "data_protected_raw": 0}
    blocks = _extract_blocks_co_guided(
        py_schema, _StubNeuralTagger("SCHEMA"), use_neural=True, fallback_stats=fb_stats
    )
    assert fb_stats["schema_recovered"] == 1
    assert any(bt == BlockType.SCHEMA and isinstance(payload, dict) for bt, _, payload in blocks)


def test_fix1_recover_single_quoted_python_data_to_csv():
    """Single-quoted Python list of flat dicts should recover via ONNX DATA fallback."""
    py_data = "[{'id': 'N1', 'temp': -4.2, 'ok': True}, {'id': 'N2', 'temp': -18.5, 'ok': False}]"
    fb_stats = {"schema_recovered": 0, "data_recovered": 0, "schema_protected_raw": 0, "data_protected_raw": 0}
    blocks = _extract_blocks_co_guided(
        py_data, _StubNeuralTagger("DATA"), use_neural=True, fallback_stats=fb_stats
    )
    assert fb_stats["data_recovered"] == 1
    assert any(bt == BlockType.DATA_INSTANCE and isinstance(payload, list) for bt, _, payload in blocks)


def test_fix1_unparseable_onnx_data_protected_verbatim():
    """Custom object repr (cannot be parsed by json or ast.literal_eval) flagged as DATA
    by ONNX MUST be preserved verbatim instead of being pruned as narrative prose."""
    custom_obj = "CustomerRecord(user_id='u_8842', tier='gold', is_active=True, note=the very important field)"
    fb_stats = {"schema_recovered": 0, "data_recovered": 0, "schema_protected_raw": 0, "data_protected_raw": 0}
    blocks = _extract_blocks_co_guided(
        custom_obj, _StubNeuralTagger("DATA"), use_neural=True, fallback_stats=fb_stats
    )
    assert fb_stats["data_protected_raw"] == 1
    assert len(blocks) == 1
    bt, content, payload = blocks[0]
    assert bt == BlockType.DATA_INSTANCE
    assert payload is None
    assert content == custom_obj


def test_fix2_char_salience_alignment_survives_precleaning():
    """Removing blank lines, extra spaces, page numbers, and foreign parens must
    preserve exact per-character salience alignment (never collapsing to flat mean)."""
    text = (
        "第一行測試（Long English Translation Here）   結束。\n"
        "\n"
        "12\n"
        "第二行  包含  關鍵詞_token  保留。\n"
    )
    # Assign high salience (0.95) strictly to "關鍵詞_token" and low (0.05) elsewhere
    sal = [0.05] * len(text)
    target = "關鍵詞_token"
    t_idx = text.index(target)
    for i in range(t_idx, t_idx + len(target)):
        sal[i] = 0.95

    cleaned, aligned_sal = NarrativeDataProtector._preprocess_document_redundancy_with_salience(text, sal)
    assert aligned_sal is not None
    assert len(cleaned) == len(aligned_sal), f"Length mismatch: {len(cleaned)} != {len(aligned_sal)}"

    # Confirm per-character salience did NOT flatten to a uniform mean!
    new_idx = cleaned.index(target)
    target_sals = aligned_sal[new_idx : new_idx + len(target)]
    other_sals = aligned_sal[:3]
    assert min(target_sals) >= 0.94, f"Expected preserved high salience, got {target_sals}"
    assert max(other_sals) <= 0.06, f"Expected preserved low salience, got {other_sals}"


def test_fix3_real_token_metrics_in_core_and_api():
    """Core compressor & high-level API must expose real tokenizer-level token counts."""
    sample = (
        "Please carefully review the following tool specification and sensor readings.\n"
        '{"name": "dispatch_alert", "description": "Send alert", '
        '"parameters": {"type": "object", "properties": {"node_id": {"type": "string"}, '
        '"severity": {"type": "string", "enum": ["low", "high"]}}, "required": ["node_id"]}}\n'
        '[{"node_id": "A1", "temp_c": -18.4, "status": "OK"}, '
        '{"node_id": "B2", "temp_c": -4.2, "status": "ALERT"}]\n'
    )

    c_orig, tok_name = count_tokens(sample)
    assert c_orig > 0
    assert tok_name.startswith(("tiktoken:", "hf:", "regex"))

    raw_stats = compress_prompt_adaptive(sample)
    assert raw_stats["origin_tokens"] == c_orig
    assert raw_stats["compressed_tokens"] > 0
    assert raw_stats["compressed_tokens"] < raw_stats["origin_tokens"]
    assert raw_stats["token_reduction_rate"] > 10.0
    assert raw_stats["reduction_rate"] == raw_stats["token_reduction_rate"]

    res = prompt_prism.compress(sample, return_stats=True)
    assert res.origin_tokens == raw_stats["origin_tokens"]
    assert res.compressed_tokens == raw_stats["compressed_tokens"]
    assert res.saved_tokens == res.origin_tokens - res.compressed_tokens
    assert res.reduction_pct == res.token_reduction_pct
    assert "tokens" in res.summary()

    # Cross-check standalone helper
    tstats = compute_token_stats(sample, res.text)
    assert tstats["saved_tokens"] == res.saved_tokens


def test_end_to_end_real_onnx_on_mixed_prompt():
    """End-to-end smoke check with the real CPU ONNX Int8 model."""
    mixed = (
        "You are an operations assistant. Always check the code and payload carefully.\n\n"
        "def verify_temp(t: float) -> bool:\n"
        "    return t < -15.0\n\n"
        '[{"id": "N1", "temp": -18.2}, {"id": "N2", "temp": -3.5}]\n'
    )
    res = prompt_prism.compress(mixed, return_stats=True)
    assert "def verify_temp(t: float) -> bool:" in res.text
    assert "return t < -15.0" in res.text
    assert "id,temp" in res.text
    assert res.token_reduction_pct > 0
    assert res.blocks["codes"] >= 1
    assert res.blocks["data_instances"] >= 1


def test_no_harm_token_guard_prevents_inflation():
    """Already-compact JSON / tight tables must never inflate real token counts."""
    compact_json = '{"id":"A1","ok":true}'
    res_json = prompt_prism.compress(compact_json, return_stats=True)
    assert res_json.compressed_tokens <= res_json.origin_tokens
    assert res_json.reduction_pct >= 0.0
    assert res_json.text == compact_json
    assert res_json.raw_stats["no_harm_reverted_blocks"] >= 1

    # Also test a compact markdown pipe table that would otherwise bloat with ```csv fences
    compact_table = "| id | val |\n|---|---|\n| 1 | 2 |\n"
    res_tbl = prompt_prism.compress(compact_table, return_stats=True)
    assert res_tbl.compressed_tokens <= res_tbl.origin_tokens
    assert res_tbl.reduction_pct >= 0.0


def test_fix1_multiline_pyrepr_schemas_recover_each_line():
    """Consecutive newline-separated Python dict tool schemas must each recover to TS DSL."""
    s1 = "{'name': 'get_weather', 'description': 'Get weather', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}"
    s2 = "{'name': 'book_flight', 'description': 'Book flight', 'parameters': {'type': 'object', 'properties': {'flight_id': {'type': 'string'}}, 'required': ['flight_id']}}"
    multi = f"{s1}\n{s2}\n"
    fb_stats = {"schema_recovered": 0, "data_recovered": 0, "schema_protected_raw": 0, "data_protected_raw": 0}
    blocks = _extract_blocks_co_guided(
        multi, _StubNeuralTagger("SCHEMA"), use_neural=True, fallback_stats=fb_stats
    )
    assert fb_stats["schema_recovered"] == 2
    assert sum(1 for bt, _, payload in blocks if bt == BlockType.SCHEMA and isinstance(payload, dict)) == 2


if __name__ == "__main__":
    for fn in [
        test_fix1_recover_single_quoted_python_schema_to_ts,
        test_fix1_recover_single_quoted_python_data_to_csv,
        test_fix1_unparseable_onnx_data_protected_verbatim,
        test_fix1_multiline_pyrepr_schemas_recover_each_line,
        test_fix2_char_salience_alignment_survives_precleaning,
        test_fix3_real_token_metrics_in_core_and_api,
        test_end_to_end_real_onnx_on_mixed_prompt,
        test_no_harm_token_guard_prevents_inflation,
    ]:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nAll v3.1 verification tests passed!")
