"""Offline real-tokenizer token audit on saved τ²-bench trajectories (0 GPU calls).

Computes exact BPE token savings (tiktoken cl100k_base & o200k_base) in two ways:
  Part A — Paired 150-Task Full-Chain Replay (Policy + Every Real Tool Output):
      Takes all 150 real uncompressed trajectories from the Raw group, runs
      PromptPrism (pure CPU) on each static policy and dynamic tool observation,
      and reports exact paired Char Reduction % vs. Real Token Reduction % per domain.
  Part B — Common-Success Intersection Real LLM Input Token Audit:
      Directly tokenizes the actual saved `messages` across the shared-success
      intersection (Raw ∩ LLMLingua-2 r=0.85 ∩ PromptPrism calibrated_60_40),
      measuring both unique context tokens (system + tool) and cumulative
      multi-turn prompt tokens billed across every assistant turn.

Usage:
    python benchmarks/tau2/audit_real_tokens_from_trajectories.py \
        --raw-dir /path/to/raw/trajectories \
        --prism-dir /path/to/calibrated_60_40/trajectories \
        --llmlingua-dir /path/to/llmlingua2_r085/trajectories \
        --out-dir results/tau2_qwen27b_iq4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import prompt_prism
from prompt_prism.token_counter import count_tokens


def load_trajectories(traj_dir: Path) -> Dict[Tuple[str, int], dict]:
    """Load all traj_*.json files keyed by (domain, task_id)."""
    out: Dict[Tuple[str, int], dict] = {}
    for p in sorted(traj_dir.glob("traj_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        meta = data["metadata"]
        key = (str(meta["domain"]).lower(), int(meta["task_id"]))
        out[key] = data
    return out


def extract_policy_and_tools(traj: dict) -> Tuple[str, List[str]]:
    """Extract the policy portion of the system prompt and all tool observations."""
    msgs = traj.get("messages", [])
    policy_text = ""
    tool_obs: List[str] = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "system" and not policy_text:
            # Strip tau2 wrapper header before the dashed divider if present
            if "--------------------------------------------------\n\n" in content:
                policy_text = content.split("--------------------------------------------------\n\n", 1)[1]
            else:
                policy_text = content
        elif role == "tool" and isinstance(content, str):
            tool_obs.append(content)
    return policy_text, tool_obs


def measure_trajectory_tokens(traj: dict, enc: str) -> Tuple[int, int, int]:
    """Return (system_plus_tool_tokens, all_unique_msg_tokens, cumulative_input_tokens)."""
    msgs = traj.get("messages", [])
    sys_tool_tok = 0
    all_msg_tok = 0
    cum_input_tok = 0
    running_prefix = 0

    for m in msgs:
        role = m.get("role")
        content = m.get("content") or ""
        # Include serialized tool_calls arguments on assistant turns for cumulative accounting
        tc = m.get("tool_calls")
        tc_str = json.dumps(tc, ensure_ascii=False) if tc else ""
        t_content, _ = count_tokens(content, tokenizer=enc)
        t_tc, _ = count_tokens(tc_str, tokenizer=enc) if tc_str else (0, "")
        msg_tok = t_content + t_tc

        if role == "assistant":
            # Before generating this assistant turn, the LLM reads the entire prefix so far
            cum_input_tok += running_prefix
        if role in ("system", "tool"):
            sys_tool_tok += t_content
        all_msg_tok += msg_tok
        running_prefix += msg_tok

    return sys_tool_tok, all_msg_tok, cum_input_tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline real-tokenizer audit on saved τ²-bench trajectories.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--prism-dir", type=Path, required=True)
    parser.add_argument("--llmlingua-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--profile", default="calibrated_60_40")
    args = parser.parse_args()

    raw_trajs = load_trajectories(args.raw_dir)
    prism_trajs = load_trajectories(args.prism_dir)
    llm2_trajs = load_trajectories(args.llmlingua_dir)

    prism = prompt_prism.PromptPrism(profile=args.profile)

    # ------------------------------------------------------------------
    # Part A: Exact Paired 150-Task Static + Dynamic Replay on Raw Inputs
    # ------------------------------------------------------------------
    policy_cache: Dict[str, str] = {}
    domains = ("retail", "airline", "telecom")

    part_a_agg = {
        d: {
            "tasks": 0,
            "raw_pol_c": 0, "comp_pol_c": 0,
            "raw_dyn_c": 0, "comp_dyn_c": 0,
            "raw_pol_t100": 0, "comp_pol_t100": 0,
            "raw_dyn_t100": 0, "comp_dyn_t100": 0,
            "raw_pol_t200": 0, "comp_pol_t200": 0,
            "raw_dyn_t200": 0, "comp_dyn_t200": 0,
        }
        for d in (*domains, "overall")
    }

    for (dom, tid), traj in sorted(raw_trajs.items()):
        if dom not in domains:
            continue
        raw_pol, tool_obs_list = extract_policy_and_tools(traj)
        if raw_pol not in policy_cache:
            policy_cache[raw_pol] = prism.compress(raw_pol)
        comp_pol = policy_cache[raw_pol]

        # Compress every dynamic tool output with PromptPrism (pure CPU, matching benchmark logic)
        comp_obs_list = [
            prism.compress(obs) if len(obs) >= 80 else obs
            for obs in tool_obs_list
        ]

        rp_c, cp_c = len(raw_pol), len(comp_pol)
        rd_c = sum(len(x) for x in tool_obs_list)
        cd_c = sum(len(x) for x in comp_obs_list)

        rp_100, _ = count_tokens(raw_pol, "cl100k_base")
        cp_100, _ = count_tokens(comp_pol, "cl100k_base")
        rd_100 = sum(count_tokens(x, "cl100k_base")[0] for x in tool_obs_list)
        cd_100 = sum(count_tokens(x, "cl100k_base")[0] for x in comp_obs_list)

        rp_200, _ = count_tokens(raw_pol, "o200k_base")
        cp_200, _ = count_tokens(comp_pol, "o200k_base")
        rd_200 = sum(count_tokens(x, "o200k_base")[0] for x in tool_obs_list)
        cd_200 = sum(count_tokens(x, "o200k_base")[0] for x in comp_obs_list)

        for bucket in (dom, "overall"):
            b = part_a_agg[bucket]
            b["tasks"] += 1
            b["raw_pol_c"] += rp_c; b["comp_pol_c"] += cp_c
            b["raw_dyn_c"] += rd_c; b["comp_dyn_c"] += cd_c
            b["raw_pol_t100"] += rp_100; b["comp_pol_t100"] += cp_100
            b["raw_dyn_t100"] += rd_100; b["comp_dyn_t100"] += cd_100
            b["raw_pol_t200"] += rp_200; b["comp_pol_t200"] += cp_200
            b["raw_dyn_t200"] += rd_200; b["comp_dyn_t200"] += cd_200

    def pct_cut(orig: int, comp: int) -> float:
        return round((1.0 - comp / orig) * 100.0, 2) if orig > 0 else 0.0

    csv_rows = []
    report = [
        "==========================================================================================================",
        f"PromptPrism τ²-bench Offline Real-Tokenizer Token Audit (Profile: {args.profile}, 0 GPU calls)",
        "==========================================================================================================",
        "",
        "### Part A: Paired 150-Task Full-Chain Compression (Exact Raw Trajectories -> PromptPrism v3.1)",
        f"{'Domain':<10} | {'N':>3} | {'Policy (Char / cl100k / o200k)':<30} | {'Dynamic Tool (Char / cl100k / o200k)':<36} | {'Full-Chain (Char / cl100k / o200k)'}",
        "-" * 122,
    ]

    for d in (*domains, "overall"):
        b = part_a_agg[d]
        pol_c = pct_cut(b["raw_pol_c"], b["comp_pol_c"])
        pol_100 = pct_cut(b["raw_pol_t100"], b["comp_pol_t100"])
        pol_200 = pct_cut(b["raw_pol_t200"], b["comp_pol_t200"])

        dyn_c = pct_cut(b["raw_dyn_c"], b["comp_dyn_c"])
        dyn_100 = pct_cut(b["raw_dyn_t100"], b["comp_dyn_t100"])
        dyn_200 = pct_cut(b["raw_dyn_t200"], b["comp_dyn_t200"])

        tot_c = pct_cut(b["raw_pol_c"] + b["raw_dyn_c"], b["comp_pol_c"] + b["comp_dyn_c"])
        tot_100 = pct_cut(b["raw_pol_t100"] + b["raw_dyn_t100"], b["comp_pol_t100"] + b["comp_dyn_t100"])
        tot_200 = pct_cut(b["raw_pol_t200"] + b["raw_dyn_t200"], b["comp_pol_t200"] + b["comp_dyn_t200"])

        report.append(
            f"{d.capitalize():<10} | {b['tasks']:>3} | "
            f"-{pol_c:5.2f}% / -{pol_100:5.2f}% / -{pol_200:5.2f}%   | "
            f"-{dyn_c:5.2f}% / -{dyn_100:5.2f}% / -{dyn_200:5.2f}%         | "
            f"-{tot_c:5.2f}% / -{tot_100:5.2f}% / -{tot_200:5.2f}%"
        )
        csv_rows.append(
            {
                "section": "part_a_paired_150",
                "group_or_domain": d,
                "n_tasks": b["tasks"],
                "policy_char_cut_pct": pol_c,
                "policy_cl100k_cut_pct": pol_100,
                "policy_o200k_cut_pct": pol_200,
                "dynamic_char_cut_pct": dyn_c,
                "dynamic_cl100k_cut_pct": dyn_100,
                "dynamic_o200k_cut_pct": dyn_200,
                "full_chain_char_cut_pct": tot_c,
                "full_chain_cl100k_cut_pct": tot_100,
                "full_chain_o200k_cut_pct": tot_200,
                "avg_sys_tool_cl100k_tokens": round((b["comp_pol_t100"] + b["comp_dyn_t100"]) / max(b["tasks"], 1), 1),
                "avg_cum_prompt_cl100k_tokens": "",
            }
        )

    # ------------------------------------------------------------------
    # Part B: 71-Task Common-Success Intersection Actual Saved Messages
    # ------------------------------------------------------------------
    shared_keys = sorted(
        k
        for k in raw_trajs
        if k in prism_trajs
        and k in llm2_trajs
        and raw_trajs[k]["metadata"].get("success") is True
        and prism_trajs[k]["metadata"].get("success") is True
        and llm2_trajs[k]["metadata"].get("success") is True
    )

    report.extend(
        [
            "",
            f"### Part B: Actual Saved Messages Token Consumption on Common-Success Intersection (N = {len(shared_keys)} shared tasks)",
            f"{'Strategy':<28} | {'Avg Sys+Tool (cl100k)':>21} | {'Δ vs Raw':>9} | {'Avg Cumulative Input (cl100k)':>29} | {'Δ vs Raw':>9}",
            "-" * 108,
        ]
    )

    group_maps = [
        ("Raw (Uncompressed)", raw_trajs),
        ("LLMLingua-2 (r=0.85, GPU)", llm2_trajs),
        ("PromptPrism (cal_60_40, CPU)", prism_trajs),
    ]
    raw_ref_st = None
    raw_ref_cum = None
    for label, tmap in group_maps:
        st_list, cum_list = [], []
        for k in shared_keys:
            st, _, cum = measure_trajectory_tokens(tmap[k], "cl100k_base")
            st_list.append(st)
            cum_list.append(cum)
        avg_st = sum(st_list) / len(st_list)
        avg_cum = sum(cum_list) / len(cum_list)
        if raw_ref_st is None:
            raw_ref_st, raw_ref_cum = avg_st, avg_cum
        d_st = (avg_st - raw_ref_st) / raw_ref_st * 100.0
        d_cum = (avg_cum - raw_ref_cum) / raw_ref_cum * 100.0
        report.append(
            f"{label:<28} | {avg_st:>21.1f} | {d_st:>+8.2f}% | {avg_cum:>29.1f} | {d_cum:>+8.2f}%"
        )
        csv_rows.append(
            {
                "section": "part_b_shared_intersection",
                "group_or_domain": label,
                "n_tasks": len(shared_keys),
                "policy_char_cut_pct": "",
                "policy_cl100k_cut_pct": "",
                "policy_o200k_cut_pct": "",
                "dynamic_char_cut_pct": "",
                "dynamic_cl100k_cut_pct": "",
                "dynamic_o200k_cut_pct": "",
                "full_chain_char_cut_pct": "",
                "full_chain_cl100k_cut_pct": round(-d_st, 2),
                "full_chain_o200k_cut_pct": "",
                "avg_sys_tool_cl100k_tokens": round(avg_st, 1),
                "avg_cum_prompt_cl100k_tokens": round(avg_cum, 1),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "tau2_real_token_audit.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    out_txt = args.out_dir / "tau2_real_token_audit_report.txt"
    out_txt.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(report))
    print(f"\n[+] Saved CSV   : {out_csv}")
    print(f"[+] Saved Report: {out_txt}")


if __name__ == "__main__":
    main()
