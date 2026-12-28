"""Rule-Only vs. Rule + ONNX Int8 Ablation Benchmark (Pure CPU, 0 MB VRAM)
(benchmarks/ablation_rule_vs_onnx.py)

Quantifies the exact contribution of the CPU ONNX Int8 boundary tagger over pure
deterministic rules (`use_neural=False`) across 4 suites:
  Suite 1: Unfenced bare code embedded in natural-language agent prompts (AST & verbatim survival)
  Suite 2: Non-standard structured payloads (single-quoted Python dict schemas, single-quoted
           record lists, and Telecom-style custom Python object reprs)
  Suite 3: Adversarial prose containing pseudo-code keywords (`class`, `import`, `return`, `for`)
  Suite 4: τ²-bench static policies & multi-format sample documents (token cut, diff & latency)

Run from repository root (pure CPU, no GPU required):
    python benchmarks/ablation_rule_vs_onnx.py
"""

from __future__ import annotations

import ast
import csv
import difflib
import json
import random
import re
import sys
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="jieba")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_prism import PromptPrism  # noqa: E402
from prompt_prism.doc_loader import extract_text_from_file  # noqa: E402


# =====================================================================
# Suite 1: Unfenced Bare Code Embedded in Prose (MBPP / Real Python)
# =====================================================================
def _load_bare_code_samples(n_samples: int = 120, seed: int = 42) -> List[Tuple[str, str]]:
    """Return list of (prompt_with_unfenced_code, raw_code_snippet)."""
    rng = random.Random(seed)
    code_snippets: List[str] = []

    # 1. Prefer Google MBPP (isolated benchmark; auto-download if cached or reachable)
    mbpp_path = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "code_1k" / "mbpp.jsonl"
    if not mbpp_path.exists():
        mbpp_path.parent.mkdir(parents=True, exist_ok=True)
        for url in [
            "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
            "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/mbpp.jsonl",
        ]:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 100 * 1024:
                    mbpp_path.write_bytes(data)
                    break
            except Exception:
                continue

    if mbpp_path.exists():
        with mbpp_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    code = str(obj.get("code", "")).strip()
                    if 60 <= len(code) <= 600 and "\n" in code:
                        ast.parse(code)
                        code_snippets.append(code)
                except Exception:
                    continue

    # 2. Fallback to tracked pool if offline and MBPP not cached
    if len(code_snippets) < n_samples:
        pool_path = PROJECT_ROOT / "training" / "tagger" / "data" / "CODE.jsonl"
        if pool_path.exists():
            with pool_path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        code = str(obj.get("text", obj.get("code", ""))).strip()
                        if 60 <= len(code) <= 600 and "\n" in code:
                            ast.parse(code)
                            code_snippets.append(code)
                    except Exception:
                        continue

    rng.shuffle(code_snippets)
    selected = code_snippets[:n_samples]

    # Wrap each snippet WITHOUT ``` markdown fences and include non-def top-level lines
    # (assignments, comments, multi-line expressions) that simple regexes frequently miss.
    intros = [
        "Please carefully review the following diagnostic Python snippet before invoking any tool:",
        "Below is the reference implementation provided by the engineering team for validation:",
        "請仔細檢查以下無圍欄程式碼邏輯，確認無誤後再呼叫工具：",
    ]
    outros = [
        "Please make sure you do not alter any variable names or indentation when reasoning.",
        "Return only the verified status after inspecting every line above.",
        "請務必完整保留上述變數名稱與縮排邏輯。",
    ]

    samples: List[Tuple[str, str]] = []
    for i, code in enumerate(selected):
        # Add realistic top-level assignment / setup lines (no def/class keyword on those lines!)
        bare_block = (
            f"DEFAULT_LIMIT = {10 + (i % 90)}\n"
            f"active_flags = ['strict', 'verify_v{i % 5}']\n"
            f"{code}\n"
            f"result_val = DEFAULT_LIMIT * 2\n"
        )
        prompt = f"{intros[i % len(intros)]}\n\n{bare_block}\n{outros[i % len(outros)]}\n"
        samples.append((prompt, bare_block))
    return samples


def _check_code_survival(compressed: str, bare_block: str) -> Tuple[bool, float]:
    """Check whether all non-empty code lines survive verbatim inside compressed output."""
    code_lines = [ln.rstrip() for ln in bare_block.splitlines() if ln.strip()]
    comp_lines = [ln.rstrip() for ln in compressed.splitlines()]
    matched = sum(1 for ln in code_lines if ln in comp_lines)
    ratio = matched / max(len(code_lines), 1)
    return matched == len(code_lines), ratio


# =====================================================================
# Suite 2: Non-Standard Structured Payloads (Single-Quoted / Custom Repr)
# =====================================================================
def _build_nonstandard_payload_samples() -> List[Dict[str, Any]]:
    """Build 60 realistic non-standard structured prompts where strict json.loads() fails."""
    samples: List[Dict[str, Any]] = []

    # 2A: 20 Single-quoted Python dict tool schemas (common in Python logs / LangChain reprs)
    tools = [
        ("cancel_order", "order_id", "reason_code", ["damaged", "wrong_item", "late_delivery"]),
        ("modify_flight", "reservation_id", "cabin_class", ["economy", "business", "first"]),
        ("reset_esim", "customer_id", "apn_profile", ["ipv4_only", "dual_stack", "roaming"]),
        ("issue_refund", "transaction_id", "payment_method", ["original_card", "gift_card"]),
        ("dispatch_technician", "ticket_id", "priority_level", ["low", "medium", "critical"]),
    ]
    for i in range(20):
        fn, k1, k2, enums = tools[i % len(tools)]
        fn_name = f"{fn}_v{i + 1}"
        py_schema = (
            f"{{'name': '{fn_name}', "
            f"'description': 'Execute the {fn} workflow safely for the requested customer record', "
            f"'parameters': {{'type': 'object', 'properties': {{"
            f"'{k1}': {{'type': 'string', 'description': 'The unique identifier for the target record'}}, "
            f"'{k2}': {{'type': 'string', 'enum': {enums!r}}}, "
            f"'dry_run': {{'type': 'boolean', 'description': 'Whether to validate without committing'}}}}, "
            f"'required': ['{k1}', '{k2}']}}}}"
        )
        prompt = (
            f"You are a support assistant. Please carefully inspect the tool schema below before acting.\n"
            f"{py_schema}\n"
            f"Always verify required arguments before submitting."
        )
        must_keep = [fn_name, k1, k2, enums[0], enums[-1], "dry_run"]
        samples.append({"subtype": "py_dict_schema", "prompt": prompt, "must_keep": must_keep})

    # 2B: 20 Single-quoted Python list of records
    for i in range(20):
        rid1, rid2, rid3 = f"ORD-{1000 + i}", f"ORD-{2000 + i}", f"ORD-{3000 + i}"
        py_data = (
            f"[{{'order_id': '{rid1}', 'status': 'pending_review', 'amount': {49.5 + i:.1f}, 'express': True}}, "
            f"{{'order_id': '{rid2}', 'status': 'delivered_late', 'amount': {120.0 + i:.1f}, 'express': False}}, "
            f"{{'order_id': '{rid3}', 'status': 'the_special_hold', 'amount': {15.25 + i:.2f}, 'express': True}}]"
        )
        prompt = (
            f"Here are the recent order records returned by the backend service:\n"
            f"{py_data}\n"
            f"Please summarize any express orders that are still pending."
        )
        must_keep = [rid1, rid2, rid3, "pending_review", "the_special_hold", "express"]
        samples.append({"subtype": "py_list_data", "prompt": prompt, "must_keep": must_keep})

    # 2C: 20 Telecom-style custom Python object reprs (unparseable by both json & ast.literal_eval)
    for i in range(20):
        uid = f"user_{8800 + i}"
        sim_id = f"ICCID-8901410321111851{i:02d}"
        obj_repr = (
            f"CustomerDeviceState(customer_id='{uid}', sim_card='{sim_id}', "
            f"airplane_mode=False, mobile_data_enabled=True, roaming_enabled=False, "
            f"network_preference=NetworkMode.FIVE_G_AUTO, "
            f"apn_note=the primary carrier gateway is active and the fallback is idle)"
        )
        prompt = (
            f"Tool output from get_device_diagnostics:\n"
            f"{obj_repr}\n"
            f"Please check whether roaming or airplane mode is causing the outage."
        )
        # Strict verbatim check on the unparseable object repr!
        samples.append({
            "subtype": "custom_obj_repr",
            "prompt": prompt,
            "must_keep": [obj_repr],
        })

    return samples


# =====================================================================
# Suite 3: Adversarial Prose with Pseudo-Code Keywords (Zero Actual Code)
# =====================================================================
def _build_adversarial_prose_samples() -> List[str]:
    base_sentences = [
        "Please make sure that passengers in business class receive priority boarding before departure.",
        "When processing an import declaration, always return the original receipt to the customer.",
        "We should def-initely check for any pending refund requests from the previous billing cycle.",
        "If the customer asks for a refund, try to offer a voucher while explaining the return policy.",
        "Our airline class upgrade rules import the latest fare table from the central tariff guide.",
        "Before you return a damaged item, please verify that the order is eligible for free shipping.",
        "For all gold class members, the return window is extended from 14 days to 30 days.",
        "The compliance team will import new regulations and review every class of service annually.",
        "Please do not pass confidential tokens while escalating the ticket for manual review.",
        "If an exception occurs during delivery, return the parcel to the nearest distribution hub.",
    ]
    samples = []
    for i in range(40):
        s1 = base_sentences[i % len(base_sentences)]
        s2 = base_sentences[(i + 3) % len(base_sentences)]
        s3 = base_sentences[(i + 7) % len(base_sentences)]
        samples.append(f"{s1}\n{s2}\n{s3}\n")
    return samples


# =====================================================================
# Main Runner
# =====================================================================
def run_ablation() -> None:
    prism_rule = PromptPrism(profile="calibrated_60_40", use_neural=False)
    prism_onnx = PromptPrism(profile="calibrated_60_40", use_neural=True)

    summary_rows: List[Dict[str, Any]] = []
    report_lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        report_lines.append(msg)

    log("=" * 84)
    log("PromptPrism Ablation: Rule-Only (use_neural=False) vs. Rule + ONNX Int8 (CPU)")
    log("=" * 84)

    # -----------------------------------------------------------------
    # Suite 1: Unfenced Bare Code Embedded in Prose
    # -----------------------------------------------------------------
    code_samples = _load_bare_code_samples(n_samples=120)
    s1_stats = {}
    for name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
        exact_ok = 0
        line_ratios = []
        tok_cuts = []
        lat_ms = []
        code_detected = 0
        for prompt, bare_block in code_samples:
            res = engine.compress(prompt, return_stats=True)
            ok, l_ratio = _check_code_survival(res.text, bare_block)
            exact_ok += int(ok)
            line_ratios.append(l_ratio * 100.0)
            tok_cuts.append(res.token_reduction_pct)
            lat_ms.append(res.elapsed_ms)
            code_detected += int(res.blocks.get("codes", 0) > 0)
        s1_stats[name] = {
            "exact_pct": exact_ok / len(code_samples) * 100.0,
            "line_pct": sum(line_ratios) / len(line_ratios),
            "code_det_pct": code_detected / len(code_samples) * 100.0,
            "tok_cut_pct": sum(tok_cuts) / len(tok_cuts),
            "avg_ms": sum(lat_ms) / len(lat_ms),
        }
        summary_rows.append({
            "suite": "S1_Unfenced_Bare_Code",
            "n_samples": len(code_samples),
            "mode": name,
            "primary_metric_name": "Exact_Code_Verbatim_Survival_%",
            "primary_metric_val": round(s1_stats[name]["exact_pct"], 2),
            "secondary_metric_name": "Code_Line_Retention_%",
            "secondary_metric_val": round(s1_stats[name]["line_pct"], 2),
            "token_reduction_cl100k_pct": round(s1_stats[name]["tok_cut_pct"], 2),
            "avg_latency_ms": round(s1_stats[name]["avg_ms"], 2),
        })

    log(f"\n[Suite 1] Unfenced Bare Code Embedded in Prose (N={len(code_samples)})")
    log(f"  {'Mode':<12} | {'Exact Verbatim':>14} | {'Line Retention':>14} | {'Token Cut':>9} | {'Avg Lat':>9}")
    log("  " + "-" * 68)
    for name in ("Rule-Only", "Rule+ONNX"):
        st = s1_stats[name]
        log(
            f"  {name:<12} | {st['exact_pct']:>13.1f}% | {st['line_pct']:>13.1f}% | "
            f"{st['tok_cut_pct']:>8.2f}% | {st['avg_ms']:>7.1f} ms"
        )

    # -----------------------------------------------------------------
    # Suite 2: Non-Standard Structured Payloads
    # -----------------------------------------------------------------
    ns_samples = _build_nonstandard_payload_samples()
    log(f"\n[Suite 2] Non-Standard Structured Payloads (N={len(ns_samples)}: py_dict_schema / py_list_data / custom_obj_repr)")
    log(f"  {'Subtype':<16} | {'Mode':<10} | {'Exact Intact':>12} | {'Fallback Hit':>12} | {'Token Cut':>9} | {'Avg Lat':>8}")
    log("  " + "-" * 78)
    for subtype in ("py_dict_schema", "py_list_data", "custom_obj_repr"):
        sub = [x for x in ns_samples if x["subtype"] == subtype]
        for name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
            intact = 0
            fb_hits = 0
            tok_cuts = []
            lat_ms = []
            for item in sub:
                res = engine.compress(item["prompt"], return_stats=True)
                ok = all(tok in res.text for tok in item["must_keep"])
                intact += int(ok)
                fb = res.neural_fallback_blocks or {}
                fb_hits += int(sum(fb.values()) > 0)
                tok_cuts.append(res.token_reduction_pct)
                lat_ms.append(res.elapsed_ms)
            intact_pct = intact / len(sub) * 100.0
            fb_pct = fb_hits / len(sub) * 100.0
            avg_cut = sum(tok_cuts) / len(tok_cuts)
            avg_ms = sum(lat_ms) / len(lat_ms)
            log(
                f"  {subtype:<16} | {name:<10} | {intact_pct:>11.1f}% | {fb_pct:>11.1f}% | "
                f"{avg_cut:>8.2f}% | {avg_ms:>6.1f} ms"
            )
            summary_rows.append({
                "suite": f"S2_{subtype}",
                "n_samples": len(sub),
                "mode": name,
                "primary_metric_name": "Exact_Structure_Intact_%",
                "primary_metric_val": round(intact_pct, 2),
                "secondary_metric_name": "ONNX_Fallback_Triggered_%",
                "secondary_metric_val": round(fb_pct, 2),
                "token_reduction_cl100k_pct": round(avg_cut, 2),
                "avg_latency_ms": round(avg_ms, 2),
            })

    # -----------------------------------------------------------------
    # Suite 3: Adversarial Prose with Pseudo-Code Keywords
    # -----------------------------------------------------------------
    prose_samples = _build_adversarial_prose_samples()
    log(f"\n[Suite 3] Adversarial Prose with Pseudo-Code Keywords (N={len(prose_samples)})")
    log(f"  {'Mode':<12} | {'Zero False-Code':>15} | {'Token Cut':>9} | {'Avg Lat':>9}")
    log("  " + "-" * 54)
    for name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
        clean_pass = 0
        tok_cuts = []
        lat_ms = []
        for p in prose_samples:
            res = engine.compress(p, return_stats=True)
            clean_pass += int(res.blocks.get("codes", 0) == 0)
            tok_cuts.append(res.token_reduction_pct)
            lat_ms.append(res.elapsed_ms)
        cp_pct = clean_pass / len(prose_samples) * 100.0
        avg_cut = sum(tok_cuts) / len(tok_cuts)
        avg_ms = sum(lat_ms) / len(lat_ms)
        log(f"  {name:<12} | {cp_pct:>14.1f}% | {avg_cut:>8.2f}% | {avg_ms:>7.1f} ms")
        summary_rows.append({
            "suite": "S3_Adversarial_Prose",
            "n_samples": len(prose_samples),
            "mode": name,
            "primary_metric_name": "Zero_False_Code_%",
            "primary_metric_val": round(cp_pct, 2),
            "secondary_metric_name": "N/A",
            "secondary_metric_val": 0.0,
            "token_reduction_cl100k_pct": round(avg_cut, 2),
            "avg_latency_ms": round(avg_ms, 2),
        })

    # -----------------------------------------------------------------
    # Suite 4: τ²-bench Static Policies & Multi-Format Sample Docs
    # -----------------------------------------------------------------
    docs_to_test: List[Tuple[str, str]] = []
    pol_dir = PROJECT_ROOT / "results" / "tau2_qwen27b_iq4" / "policy_snapshots"
    for dom in ("retail", "airline", "telecom"):
        p = pol_dir / f"policy_{dom}_raw.md"
        if p.exists():
            docs_to_test.append((f"policy_{dom}", p.read_text(encoding="utf-8")))

    sample_dir = PROJECT_ROOT / "benchmarks" / "sample_docs"
    if sample_dir.exists():
        for doc_path in sorted(sample_dir.iterdir()):
            if doc_path.is_file():
                try:
                    docs_to_test.append((doc_path.name, extract_text_from_file(str(doc_path))))
                except Exception:
                    continue

    log(f"\n[Suite 4] τ²-bench Static Policies & Sample Docs (N={len(docs_to_test)})")
    log(
        f"  {'Document':<36} | {'Rule Cut':>8} | {'ONNX Cut':>8} | "
        f"{'Text Diff':>9} | {'Rule ms':>7} | {'ONNX ms':>7}"
    )
    log("  " + "-" * 90)
    for dname, dtext in docs_to_test:
        r_rule = prism_rule.compress(dtext, return_stats=True)
        r_onnx = prism_onnx.compress(dtext, return_stats=True)
        sim = difflib.SequenceMatcher(None, r_rule.text, r_onnx.text).ratio()
        diff_pct = (1.0 - sim) * 100.0
        log(
            f"  {dname[:36]:<36} | {r_rule.token_reduction_pct:>7.2f}% | "
            f"{r_onnx.token_reduction_pct:>7.2f}% | {diff_pct:>8.2f}% | "
            f"{r_rule.elapsed_ms:>7.1f} | {r_onnx.elapsed_ms:>7.1f}"
        )
        for mname, res in [("Rule-Only", r_rule), ("Rule+ONNX", r_onnx)]:
            summary_rows.append({
                "suite": f"S4_{dname}",
                "n_samples": 1,
                "mode": mname,
                "primary_metric_name": "Text_Diff_vs_Other_%",
                "primary_metric_val": round(diff_pct, 2),
                "secondary_metric_name": "Detected_Codes",
                "secondary_metric_val": res.blocks.get("codes", 0),
                "token_reduction_cl100k_pct": round(res.token_reduction_pct, 2),
                "avg_latency_ms": round(res.elapsed_ms, 2),
            })

    # Save outputs
    out_dir = PROJECT_ROOT / "results" / "ablation_rule_vs_onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ablation_summary.csv"
    txt_path = out_dir / "ablation_report.txt"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    txt_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\n[+] Saved CSV summary : {csv_path}")
    print(f"[+] Saved TXT report  : {txt_path}")


if __name__ == "__main__":
    run_ablation()
