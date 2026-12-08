import json
from typing import Any, Dict, Optional, Union
import unicodedata
import requests


def _display_width(text: str) -> int:
    """計算字串在等寬終端機中的實際顯示格數 (全形/中文字算 2 格，半形算 1 格)"""
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        for ch in str(text)
    )


def _pad_cjk(text: str, width: int, align: str = "left") -> str:
    """支援中英混排之精準終端機寬度對齊函式"""
    s = str(text)
    pad_len = max(0, width - _display_width(s))
    if align == "right":
        return " " * pad_len + s
    if align == "center":
        left = pad_len // 2
        return " " * left + s + " " * (pad_len - left)
    return s + " " * pad_len


def stream_ollama_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_content: str,
) -> Dict[str, Any]:
    """發送請求至 Ollama chat API 並即時串流輸出，回傳結算封包與生成全文"""
    chat_url = f"{base_url}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": True,
        "options": {
            "temperature": 0.0,
            "seed": 42,
        },
    }

    response = requests.post(chat_url, json=payload, stream=True, timeout=(10, 600))
    if response.status_code != 200:
        print(f"\n[!] Ollama 錯誤詳情: {response.text}")
    response.raise_for_status()

    final_stats: Dict[str, Any] = {}
    chunks = []
    for line in response.iter_lines():
        if line:
            data = json.loads(line.decode("utf-8"))
            msg = data.get("message", {}).get("content", "")
            print(msg, end="", flush=True)
            chunks.append(msg)

            if data.get("done"):
                final_stats = data

    final_stats["response_text"] = "".join(chunks)
    return final_stats


def print_performance_stats(final_stats: Dict[str, Any]) -> None:
    """解析並格式化印出 Ollama 最終回傳的 Token 與推論效能指標"""
    print("\n" + "=" * 16 + " [模型推論與 Token 統計] " + "=" * 15)
    if not final_stats:
        print("未取得結算封包。")
        print("=" * 56)
        return

    prompt_tokens = final_stats.get("prompt_eval_count", 0)
    prompt_dur = final_stats.get("prompt_eval_duration", 1) / 1e9
    eval_tokens = final_stats.get("eval_count", 0)
    eval_dur = final_stats.get("eval_duration", 1) / 1e9
    total_dur = final_stats.get("total_duration", 1) / 1e9

    eval_rate = eval_tokens / eval_dur if eval_dur > 0 else 0
    prompt_rate = prompt_tokens / prompt_dur if prompt_dur > 0 else 0

    print(f"總耗時              : {total_dur:.3f} s")
    print(f"輸入 Token 數 (GPU) : {prompt_tokens} token(s) ({prompt_dur:.3f} s, {prompt_rate:.2f} t/s)")
    print(f"輸出 Token 數       : {eval_tokens} token(s) ({eval_dur:.3f} s)")
    print(f"Token 輸出速度      : {eval_rate:.2f} tokens/s")
    print("=" * 56 + "\n")


def print_experiment_comparison_summary(
    stats_raw: Dict[str, Any],
    stats_b: Dict[str, Any],
    comp_b: Union[Dict[str, Any], float] = 0.0,
    stats_c: Optional[Dict[str, Any]] = None,
    comp_c: Union[Dict[str, Any], float] = 0.0,
    name_a: str = "A (原始基準)",
    name_b: str = "B (LLMLingua-2 GPU)",
    name_c: str = "C (自適應三級)",
) -> None:
    """格式化印出實驗組別與原始基準之對照結算總表與標準改善幅度"""

    def _extract(stats: Dict[str, Any], comp_val: Union[Dict[str, Any], float]):
        comp_time = (
            comp_val.get("compression_time_sec", 0.0)
            if isinstance(comp_val, dict)
            else float(comp_val or 0.0)
        )
        gpu_prefill_t = stats.get("prompt_eval_duration", 1) / 1e9
        ttft_t = gpu_prefill_t + comp_time
        total_t = stats.get("total_duration", 1) / 1e9 + comp_time
        prefill_tok = stats.get("prompt_eval_count", 0)
        out_tok = stats.get("eval_count", 0)
        return total_t, gpu_prefill_t, ttft_t, prefill_tok, out_tok, comp_time

    t_a, gpu_a, ttft_a, in_a, out_a, c_a = _extract(stats_raw, 0.0)
    t_b, gpu_b, ttft_b, in_b, out_b, c_b = _extract(stats_b, comp_b)

    has_c = stats_c is not None
    if has_c:
        t_c, gpu_c, ttft_c, in_c, out_c, c_c = _extract(stats_c, comp_c)

    col_widths = [20, 10, 10, 11, 10, 10, 12]
    headers = [
        "實驗組別",
        "前置開銷",
        "輸入 Token",
        "GPU Prefill",
        "總 TTFT",
        "輸出 Token",
        "端到端總耗時",
    ]

    def _format_row(vals, aligns) -> str:
        return " | ".join(
            _pad_cjk(v, w, a) for v, w, a in zip(vals, col_widths, aligns)
        )

    header_line = _format_row(headers, ["left"] * len(headers))
    table_width = _display_width(header_line)
    title_str = " [實驗對照結算總表] "
    side_eq = max(4, (table_width - _display_width(title_str)) // 2)
    top_border = (
        "=" * side_eq
        + title_str
        + "=" * (table_width - side_eq - _display_width(title_str))
    )

    row_aligns = ["left", "right", "right", "right", "right", "right", "right"]

    print("\n" + top_border)
    print(header_line)
    print("-" * table_width)
    print(
        _format_row(
            [
                name_a,
                f"{c_a:.3f} s",
                in_a,
                f"{gpu_a:.3f} s",
                f"{ttft_a:.3f} s",
                out_a,
                f"{t_a:.3f} s",
            ],
            row_aligns,
        )
    )
    print(
        _format_row(
            [
                name_b,
                f"{c_b:.3f} s",
                in_b,
                f"{gpu_b:.3f} s",
                f"{ttft_b:.3f} s",
                out_b,
                f"{t_b:.3f} s",
            ],
            row_aligns,
        )
    )
    if has_c:
        print(
            _format_row(
                [
                    name_c,
                    f"{c_c:.3f} s",
                    in_c,
                    f"{gpu_c:.3f} s",
                    f"{ttft_c:.3f} s",
                    out_c,
                    f"{t_c:.3f} s",
                ],
                row_aligns,
            )
        )
    print("=" * table_width)

    print("\n[效能改善幅度 (vs. 基準組 A)] (標準統計: 負值代表縮減/變少，正值代表增加):")

    def _print_diff_line(
        name: str,
        in_x: int,
        gpu_x: float,
        ttft_x: float,
        out_x: int,
        total_x: float,
    ):
        # 1. 輸入 Token 壓縮率 (節省百分比，以正值表示節省)
        tok_saved_pct = ((in_a - in_x) / in_a * 100) if in_a > 0 else 0.0

        # 2. GPU Prefill 耗時變化率 ((New - Old) / Old)
        gpu_time_change_pct = (
            ((gpu_x - gpu_a) / gpu_a * 100) if gpu_a > 0 else 0.0
        )
        gpu_speedup = (gpu_a / gpu_x) if gpu_x > 0 else 0.0

        # 3. 總 TTFT 耗時變化率 ((New - Old) / Old)
        ttft_change_pct = (
            ((ttft_x - ttft_a) / ttft_a * 100) if ttft_a > 0 else 0.0
        )

        # 4. 輸出 Token 變化率
        out_change_pct = ((out_x - out_a) / out_a * 100) if out_a > 0 else 0.0

        # 5. 端到端總耗時變化率
        e2e_change_pct = ((total_x - t_a) / t_a * 100) if t_a > 0 else 0.0

        name_col = _pad_cjk(name, 20, "left")

        # 格式化輸出
        tok_str = f"{tok_saved_pct:5.2f}%"
        gpu_str = f"{gpu_time_change_pct:+6.2f}% ({gpu_speedup:.2f}x)"
        ttft_str = f"{ttft_change_pct:+6.2f}%"
        e2e_str = f"{e2e_change_pct:+6.2f}%"
        out_str = f"{out_change_pct:+6.2f}%"

        print(
            f"* {name_col} | Token 節省: {tok_str} | Prefill 耗時: {gpu_str} | TTFT 變化: {ttft_str} | 端到端耗時: {e2e_str} | 輸出 Token: {out_str}"
        )

    _print_diff_line(name_b, in_b, gpu_b, ttft_b, out_b, t_b)
    if has_c:
        _print_diff_line(name_c, in_c, gpu_c, ttft_c, out_c, t_c)