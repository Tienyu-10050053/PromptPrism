# PromptPrism τ²-bench LLMLingua-2 多壓縮率掃描腳本
# 檔案位置：D:\RTX4000\PromptPrism\benchmarks\tau2\run_llmlingua2_rate_sweep.py
#
# 設計原則：
#   1. 完全獨立新檔，不修改原工作站腳本與 PromptPrism 主腳本，也不覆蓋既有比對結果資料夾。
#   2. 自動適配「RTX4000 工作站環境 (C:\Users\lab414\t114318087\CausalAgent\func)」與
#      「本機/GitHub PromptPrism 環境 (src/prompt_prism)」，搬回整合零修改即可執行。
#   3. 除既有 Raw (1.00)、PromptPrism 自適應與對等基準 LLMLingua-2 (rate=0.85) 外，
#      內建 5 組跨「領域對齊區間 + LLMLingua-2 ACL 2024 論文標準倍率 (2×/3×/5×)」的獨立實驗組：
#        [1] llmlingua2_r090 : rate=0.90 (~1.1×, 壓縮 ~10%，對齊電信保守區間)
#        [2] llmlingua2_r075 : rate=0.75 (~1.33×, 壓縮 ~25%，對齊電商深壓區間與斷崖拐點)
#        [3] llmlingua2_r050 : rate=0.50 (2×, 官方論文標準低壓縮基準)
#        [4] llmlingua2_r033 : rate=0.33 (3×, 官方論文/GitHub 推薦 RAG 甜蜜點)
#        [5] llmlingua2_r020 : rate=0.20 (5×, 官方論文常規測試上限)
#
# 使用範例：
#   1) 直接執行 (跑全部 5 組預設壓縮率，支援每題斷點續跑)：
#      python run_llmlingua2_rate_sweep.py
#   2) 互動式選單挑選組別：
#      python run_llmlingua2_rate_sweep.py -i
#   3) 指定部分組別 (支援編號 1~5、組別名稱、all)：
#      python run_llmlingua2_rate_sweep.py --groups 1 2 3
#      python run_llmlingua2_rate_sweep.py --groups llmlingua2_r090 llmlingua2_r075
#   4) 自訂任意壓縮率清單 (自動生成對應組別與獨立資料夾)：
#      python run_llmlingua2_rate_sweep.py --rates 0.90 0.75 0.65 0.50 0.33 0.20
#   5) 指定裝置或模型：
#      python run_llmlingua2_rate_sweep.py --device cuda:1 --model qwen27b-iq4:latest
import argparse
import builtins
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata
import warnings

# ==========================================
# 0. 全域強制 UTF-8 補丁 (解決 tau2-bench 在 Windows cp950 讀取崩潰)
# ==========================================
os.environ["PYTHONUTF8"] = "1"
_ORIG_OPEN = builtins.open


def _utf8_safe_open(
    file,
    mode="r",
    buffering=-1,
    encoding=None,
    errors=None,
    newline=None,
    closefd=True,
    opener=None,
):
    if "b" not in mode and encoding is None:
        encoding = "utf-8"
        if errors is None:
            errors = "replace"
    return _ORIG_OPEN(
        file, mode, buffering, encoding, errors, newline, closefd=closefd, opener=opener
    )


builtins.open = _utf8_safe_open

from openai import OpenAI
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=UserWarning, module="jieba")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# ==========================================
# 1. 雙環境自動偵測 (RTX4000 工作站 CausalAgent vs. PromptPrism 專案)
# ==========================================
WORKSTATION_ROOT = Path(r"C:\Users\lab414\t114318087\CausalAgent")
SCRIPT_PATH = Path(__file__).resolve()
REPO_CANDIDATE = (
    SCRIPT_PATH.parents[2]
    if len(SCRIPT_PATH.parents) >= 3 and (SCRIPT_PATH.parents[2] / "src" / "prompt_prism").exists()
    else None
)

if (WORKSTATION_ROOT / "func" / "llmlingua_baseline.py").exists():
    ENV_MODE = "workstation"
    PROJECT_ROOT = WORKSTATION_ROOT
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from func.llmlingua_baseline import (
        compress_text_llmlingua2,
        release_llmlingua2_compressor,
    )
elif REPO_CANDIDATE is not None:
    ENV_MODE = "prompt_prism_repo"
    PROJECT_ROOT = REPO_CANDIDATE
    SRC_DIR = PROJECT_ROOT / "src"
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from prompt_prism.llmlingua_baseline import (
        compress_text_llmlingua2,
        release_llmlingua2_compressor,
    )
else:
    # 備援：嘗試從當前工作目錄或已安裝套件載入
    ENV_MODE = "package"
    PROJECT_ROOT = Path.cwd()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from func.llmlingua_baseline import (
            compress_text_llmlingua2,
            release_llmlingua2_compressor,
        )
    except ImportError:
        from prompt_prism.llmlingua_baseline import (
            compress_text_llmlingua2,
            release_llmlingua2_compressor,
        )

try:
    from prompt_prism.token_counter import count_tokens
except ImportError:
    def count_tokens(text: str, tokenizer: str = "cl100k_base"):
        try:
            import tiktoken
            return len(tiktoken.get_encoding(tokenizer).encode(text, disallowed_special=())), f"tiktoken:{tokenizer}"
        except Exception:
            return len(text), "char_fallback"


def resolve_default_device() -> str:
    """工作站雙卡優先使用 cuda:1 (RTX 2080 Ti) 避開 Ollama 主卡；單卡用 cuda:0；無 GPU 用 cpu"""
    env_dev = os.getenv("LLMLINGUA_DEVICE", "").strip()
    if env_dev:
        return env_dev
    if torch.cuda.is_available():
        return "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
    return "cpu"


DEFAULT_DEVICE = resolve_default_device()


# ==========================================
# 2. LLMLingua-2 五組多壓縮率掃描定義 (各自獨立資料夾與 CSV，絕不覆蓋舊結果)
# ==========================================
def build_rate_group_cfg(
    index: int,
    rate: float,
    device: str,
    note: str = "",
) -> dict:
    rate_code = f"{int(round(rate * 100)):03d}"
    group_id = f"llmlingua2_r{rate_code}"
    mult_str = f"{(1.0 / rate):.2f}x" if rate > 0 else "N/A"
    suffix = f" | {note}" if note else ""
    return {
        "index": index,
        "group_id": group_id,
        "mode": "llmlingua2",
        "category": "rate_sweep",
        "rate": float(rate),
        "target_multiplier": mult_str,
        "device": device,
        "display_name": f"LLMLingua-2 (rate={rate:.2f} / {mult_str}{suffix})",
        "profile_name": f"llmlingua2_r{rate_code}",
        "export_csv_name": f"tau_all_domains_{group_id}_details.csv",
    }


DEFAULT_RATE_SPECS: list[tuple[float, str]] = [
    (0.90, "保守對齊電信"),
    (0.75, "深壓對齊電商"),
    (0.50, "論文標準 2×"),
    (0.33, "論文標準 3×"),
    (0.20, "論文上限 5×"),
]


def create_sweep_groups(
    rate_specs: list[tuple[float, str]], device: str
) -> tuple[dict[str, dict], list[str]]:
    groups: dict[str, dict] = {}
    order: list[str] = []
    for idx, (r_val, note) in enumerate(rate_specs, start=1):
        cfg = build_rate_group_cfg(idx, r_val, device=device, note=note)
        groups[cfg["group_id"]] = cfg
        order.append(cfg["group_id"])
    return groups, order


ALL_SWEEP_GROUPS, GROUP_ORDER = create_sweep_groups(DEFAULT_RATE_SPECS, DEFAULT_DEVICE)

# ★ 若不加命令列參數直接按執行，將依此清單依序執行 (不需要跑的倍率可直接註解掉)
DEFAULT_GROUPS_TO_RUN = [
    "llmlingua2_r090",  # [1] rate=0.90 (~1.1×, 壓縮 ~10%，對齊電信保守區間)
    "llmlingua2_r075",  # [2] rate=0.75 (~1.33×, 壓縮 ~25%，對齊電商與斷崖拐點)
    "llmlingua2_r050",  # [3] rate=0.50 (2×, 官方論文標準低壓縮基準)
    "llmlingua2_r033",  # [4] rate=0.33 (3×, 官方論文推薦 RAG 甜蜜點)
    "llmlingua2_r020",  # [5] rate=0.20 (5×, 官方論文常規測試上限)
]

# ==========================================
# 3. 全域評測與控制變數設定 (與主實驗 100% 公平對齊)
# ==========================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen27b-iq4:latest")

os.environ["OPENAI_API_BASE"] = f"{OLLAMA_HOST}/v1"
os.environ["OPENAI_BASE_URL"] = f"{OLLAMA_HOST}/v1"
os.environ["OPENAI_API_KEY"] = "ollama"

import tau2  # noqa: F401
from tau2.registry import registry as tau2_registry

BENCHMARK_VERSION = "tau2"
DOMAINS_TO_RUN = ["retail", "airline", "telecom"]

TASKS_PER_DOMAIN = 50        # 每領域評測 50 題 (每組 150 題，五組共 750 題)
MAX_TURNS = 30               # 官方標準 max_num_steps = 30 步
TURN_TIMEOUT = 110.0         # 單步推論超時門檻 (秒)
MIN_OBS_COMPRESS_LEN = 80    # >= 80 字元之工具回傳才進入壓縮
ENABLE_RESUME = True         # 支援每組每領域斷點續跑

TASK_COOL_SEC = 0.0
GROUP_SWITCH_COOL_SEC = 20.0
TRIGGER_COOL_TEMP = 72       # 任意一張 GPU >= 72°C 時啟動溫控保護
TARGET_COOL_TEMP = 62        # 降回 <= 62°C 後恢復

STANDARD_AGENT_INSTRUCTION = (
    "You are a customer service agent that helps the user according to the policy provided below.\n"
    "In each turn you can either:\n"
    "- Send a message to the user.\n"
    "- Make a tool call.\n"
    "You cannot do both at the same time. Keep internal thinking brief (<2 sentences) and respond directly. "
    "Always follow the policy. /no_think\n"
    "--------------------------------------------------\n\n"
)

DOMAIN_DISPLAY_NAMES = {
    "retail": "Retail (電商零售)",
    "airline": "Airline (航空訂票)",
    "telecom": "Telecom (電信客服)",
}

openai_client: OpenAI | None = None


def init_openai_client(model_name: str, timeout_sec: float):
    global OLLAMA_MODEL, TURN_TIMEOUT, openai_client
    OLLAMA_MODEL = model_name
    TURN_TIMEOUT = timeout_sec
    openai_client = OpenAI(
        base_url=f"{OLLAMA_HOST}/v1",
        api_key="ollama",
        timeout=TURN_TIMEOUT,
        max_retries=0,
    )


def get_output_root(model_name: str, custom_out_dir: str | None = None) -> Path:
    """獨立輸出資料夾，確保與既有主實驗結果 (raw / r=0.85 / adaptive) 100% 隔離不覆蓋"""
    if custom_out_dir:
        out_root = Path(custom_out_dir)
    else:
        safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_")
        if ENV_MODE == "workstation":
            out_root = PROJECT_ROOT / "整體架構測試" / f"比對結果_{safe_tag}_llmlingua2_sweep"
        else:
            out_root = PROJECT_ROOT / "results" / f"tau2_{safe_tag}_llmlingua2_sweep"
    out_root.mkdir(parents=True, exist_ok=True)
    return out_root


# ==========================================
# 4. 多卡相容智慧溫度感知散熱控制器
# ==========================================
_LAST_TEMP_VAL = None
_LAST_TEMP_TS = 0.0


def get_gpu_temp() -> int | None:
    global _LAST_TEMP_VAL, _LAST_TEMP_TS
    now = time.time()
    if now - _LAST_TEMP_TS < 3.0 and _LAST_TEMP_VAL is not None:
        return _LAST_TEMP_VAL
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        temps = [
            int(line.strip())
            for line in out.decode("utf-8").strip().splitlines()
            if line.strip().isdigit()
        ]
        if temps:
            _LAST_TEMP_VAL = max(temps)
            _LAST_TEMP_TS = now
        return _LAST_TEMP_VAL
    except Exception:
        return _LAST_TEMP_VAL


def smart_thermal_guard(reason: str, base_wait_sec: float = 0.0):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    remaining = int(base_wait_sec)
    while remaining > 0:
        temp = get_gpu_temp()
        temp_str = f"{temp}°C" if temp is not None else "N/A"
        print(
            f"    [散熱保護] {reason} | 剩餘 {remaining:3d}s | GPU 最高溫: {temp_str}      ",
            end="\r",
            flush=True,
        )
        step = min(5, remaining)
        time.sleep(step)
        remaining -= step

    temp = get_gpu_temp()
    if temp is not None and temp >= TRIGGER_COOL_TEMP:
        print(
            f"\n    [!] 偵測到 GPU 最高溫達 {temp}°C (>= {TRIGGER_COOL_TEMP}°C)，啟動智慧降溫保護..."
        )
        waited = 0
        while temp is not None and temp > TARGET_COOL_TEMP and waited < 300:
            print(
                f"    [智慧降溫] 等待降回 {TARGET_COOL_TEMP}°C 以下 | 當前最高溫: {temp}°C (已冷卻 {waited}s)   ",
                end="\r",
                flush=True,
            )
            time.sleep(5)
            waited += 5
            temp = get_gpu_temp()
        print(
            f"\n    [散熱完成] GPU 溫度已安全降回 {get_gpu_temp()}°C，繼續執行評測！                        "
        )
    elif base_wait_sec > 0:
        final_t = get_gpu_temp()
        print(
            f"    [切換就緒] {reason}結束 (當前 GPU 最高溫: {final_t if final_t is not None else 'N/A'}°C)                  "
        )


def clean_gpu_and_wait(wait_seconds: float = 2.0):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    time.sleep(wait_seconds)


def warmup_ollama(model: str):
    try:
        openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "ping /no_think"}],
            max_tokens=8,
        )
    except Exception as e:
        print(f"[!] Ollama 預熱提示: {e}")


def strip_thinking_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
    if not cleaned and text.strip():
        lines = [
            ln.strip()
            for ln in text.replace("<think>", "").replace("</think>", "").splitlines()
            if ln.strip()
        ]
        if lines:
            cleaned = lines[-1]
    return cleaned


def extract_fallback_tool_call(
    content_text: str, valid_tool_names: set[str]
) -> tuple[str | None, dict | None]:
    if not content_text:
        return None, None
    tc_match = re.search(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content_text, flags=re.DOTALL
    )
    candidates = [tc_match.group(1)] if tc_match else []
    if not candidates:
        candidates.extend(
            re.findall(r"(\{\s*\"name\"\s*:\s*\"[^\"]+\".*?\})", content_text, flags=re.DOTALL)
        )
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                fn_name = obj.get("name") or obj.get("function")
                fn_args = obj.get("arguments") or obj.get("parameters") or {}
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args)
                if fn_name in valid_tool_names and isinstance(fn_args, dict):
                    return fn_name, fn_args
        except Exception:
            continue
    return None, None


# ==========================================
# 5. τ²-bench (tau2) 原生雙向環境與評分橋接器 (與主實驗 100% 相同)
# ==========================================
def _serialize_tool_output(res) -> str:
    if res is None:
        return "Done"
    if hasattr(res, "content") and res.content is not None:
        return str(res.content)
    if hasattr(res, "model_dump"):
        try:
            return json.dumps(res.model_dump(), ensure_ascii=False)
        except Exception:
            pass
    if isinstance(res, (dict, list)):
        try:
            return json.dumps(res, ensure_ascii=False)
        except Exception:
            pass
    return str(res)


class Tau2NativeSession:
    def __init__(self, domain: str, task_obj):
        self.domain = domain
        self.task = task_obj
        self.env = tau2_registry.get_env_constructor(domain)()
        self._apply_initial_state(self.env, task_obj)

        self.user_tools_info = []
        self.valid_user_tool_names = set()
        if hasattr(self.env, "get_user_tools"):
            try:
                u_tools = self.env.get_user_tools() or []
                self.user_tools_info = [
                    t.openai_schema if hasattr(t, "openai_schema") else t for t in u_tools
                ]
                self.valid_user_tool_names = {
                    t["function"]["name"]
                    for t in self.user_tools_info
                    if isinstance(t, dict)
                    and "function" in t
                    and "name" in t["function"]
                }
            except Exception:
                self.user_tools_info = []

        scenario_str = str(
            getattr(task_obj, "user_scenario", "")
            or getattr(task_obj, "instruction", "")
        )
        user_sys_prompt = (
            "You are a customer interacting with a customer service agent.\n"
            f"Here is your scenario and instructions:\n{scenario_str}\n\n"
            "CRITICAL GUIDELINES:\n"
            "1. Respond directly as the customer in 1 to 3 concise sentences. Do not output internal thinking. /no_think\n"
            "2. Only reveal information when asked or naturally needed.\n"
            "3. If you have user tools available and the agent asks you to check or change something on your device, call the appropriate tool.\n"
            "4. When your goal is completely fulfilled, or if you are transferred to a human agent / cannot proceed further, output '###STOP###' at the end of your message."
        )
        self.user_messages = [{"role": "system", "content": user_sys_prompt}]
        self.agent_responses_history = []

    @staticmethod
    def _apply_initial_state(target_env, task_obj):
        init_state = getattr(task_obj, "initial_state", None)
        if init_state is None:
            return
        init_data = getattr(init_state, "initialization_data", None)
        init_actions = getattr(init_state, "initialization_actions", None)
        msg_hist = getattr(init_state, "message_history", None) or []
        if hasattr(target_env, "set_state"):
            try:
                target_env.set_state(
                    initialization_data=init_data,
                    initialization_actions=init_actions,
                    message_history=msg_hist,
                )
                return
            except Exception:
                pass
        if init_actions:
            for act in init_actions:
                fn_name = getattr(act, "name", None) or getattr(act, "func_name", None)
                fn_args = getattr(act, "arguments", None) or getattr(act, "kwargs", {}) or {}
                req = getattr(act, "requestor", "assistant")
                if fn_name:
                    try:
                        Tau2NativeSession._exec_tool_on_env(
                            target_env, fn_name, fn_args, requestor=req
                        )
                    except Exception:
                        pass

    @staticmethod
    def _exec_tool_on_env(
        target_env, tool_name: str, fn_args: dict, requestor: str = "assistant"
    ) -> str:
        try:
            if requestor == "user" and hasattr(target_env, "use_user_tool"):
                return _serialize_tool_output(
                    target_env.use_user_tool(tool_name=tool_name, **fn_args)
                )
            if hasattr(target_env, "use_tool"):
                return _serialize_tool_output(
                    target_env.use_tool(tool_name=tool_name, **fn_args)
                )
            if hasattr(target_env, "get_response"):
                from tau2.data_model.message import ToolCall

                tc = ToolCall(
                    id="call_0", name=tool_name, arguments=fn_args, requestor=requestor
                )
                return _serialize_tool_output(target_env.get_response(tc))
        except Exception as e:
            return f"Error: {e}"
        return f"Error: Tool {tool_name} execution not supported."

    def start_conversation(self) -> str:
        self.user_messages.append(
            {"role": "user", "content": "Hi! How can I help you today?"}
        )
        return self._generate_customer_turn()

    def _generate_customer_turn(self) -> str:
        for _ in range(4):
            t0 = time.perf_counter()
            print("    [顧客模擬] 正在生成顧客回應...", end="\r", flush=True)
            kwargs = {
                "model": OLLAMA_MODEL,
                "messages": self.user_messages,
                "temperature": 0.0,
                "max_tokens": 1024,
            }
            if self.user_tools_info:
                kwargs["tools"] = self.user_tools_info

            resp = openai_client.chat.completions.create(**kwargs)
            dur = time.perf_counter() - t0
            msg = resp.choices[0].message

            u_tname, u_args, u_tc_id = None, {}, "u_call_0"
            if msg.tool_calls:
                tc = msg.tool_calls[0]
                u_tname = tc.function.name
                u_tc_id = tc.id or u_tc_id
                try:
                    u_args = (
                        json.loads(tc.function.arguments)
                        if isinstance(tc.function.arguments, str)
                        else tc.function.arguments
                    ) or {}
                except Exception:
                    u_args = {}
            elif self.valid_user_tool_names:
                fb_n, fb_a = extract_fallback_tool_call(
                    msg.content or "", self.valid_user_tool_names
                )
                if fb_n:
                    u_tname, u_args = fb_n, fb_a or {}

            if u_tname and u_tname in self.valid_user_tool_names:
                arg_p = json.dumps(u_args, ensure_ascii=False)[:32]
                print(
                    f"    [顧客工具] ({dur:4.1f}s) 顧客操作設備: {u_tname}({arg_p})          "
                )
                self.user_messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": u_tc_id,
                                "type": "function",
                                "function": {
                                    "name": u_tname,
                                    "arguments": json.dumps(u_args, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                )
                u_obs = self._exec_tool_on_env(
                    self.env, u_tname, u_args, requestor="user"
                )
                self.user_messages.append(
                    {"role": "tool", "tool_call_id": u_tc_id, "content": u_obs}
                )
                continue

            raw_content = msg.content or ""
            content = (
                strip_thinking_tags(raw_content)
                or "Could you help me check my status?"
            )
            self.user_messages.append({"role": "assistant", "content": content})
            print(
                f"    [顧客模擬] ({dur:4.1f}s) 顧客說: {content.replace(chr(10), ' ')[:52]}...          "
            )
            return content
        return "I have checked my device. How should we proceed?"

    def step_tool(self, tool_name: str, fn_args: dict) -> tuple[str, bool]:
        obs_str = self._exec_tool_on_env(
            self.env, tool_name, fn_args, requestor="assistant"
        )
        return obs_str, (tool_name == "transfer_to_human_agents")

    def step_respond(self, agent_text: str) -> tuple[str, bool]:
        self.agent_responses_history.append(agent_text)
        self.user_messages.append({"role": "user", "content": agent_text})
        cust_reply = self._generate_customer_turn()
        is_done = any(
            tok in cust_reply
            for tok in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
        )
        return cust_reply, is_done

    def evaluate_reward(self, called_tools: list[str]) -> float:
        eval_crit = getattr(self.task, "evaluation_criteria", None)
        if eval_crit is None:
            return 1.0
        try:
            gold_env = tau2_registry.get_env_constructor(self.domain)()
            self._apply_initial_state(gold_env, self.task)
            gt_actions = getattr(eval_crit, "actions", None) or []
            for act in gt_actions:
                a_name = getattr(act, "name", None) or getattr(act, "func_name", None)
                a_args = getattr(act, "arguments", None) or getattr(act, "kwargs", {}) or {}
                a_req = getattr(act, "requestor", "assistant")
                if a_name and a_name not in ("respond", "think"):
                    self._exec_tool_on_env(gold_env, a_name, a_args, requestor=a_req)

            db_match = True
            if hasattr(self.env, "get_db_hash") and hasattr(gold_env, "get_db_hash"):
                if self.env.get_db_hash() != gold_env.get_db_hash():
                    db_match = False
            if (
                db_match
                and hasattr(self.env, "get_user_db_hash")
                and hasattr(gold_env, "get_user_db_hash")
            ):
                if self.env.get_user_db_hash() != gold_env.get_user_db_hash():
                    db_match = False
            if not db_match:
                return 0.0

            env_assertions = getattr(eval_crit, "env_assertions", None) or []
            if env_assertions and hasattr(self.env, "check_assertions"):
                if not self.env.check_assertions(env_assertions):
                    return 0.0

            comm_info = getattr(eval_crit, "communicate_info", None) or []
            if comm_info:
                combined_agent_text = (
                    " ".join(self.agent_responses_history).lower().replace(",", "")
                )
                for info_str in comm_info:
                    norm_info = str(info_str).lower().replace(",", "").strip()
                    if norm_info and norm_info not in combined_agent_text:
                        return 0.0
            return 1.0
        except Exception as e:
            print(f"    [!] 評分器比對例外: {e}")
            return 0.0


# ==========================================
# 6. LLMLingua-2 壓縮與指標計算函式
# ==========================================
def format_pretty_raw_obs(obs) -> str:
    obs_str = str(obs).strip()
    try:
        return json.dumps(json.loads(obs_str), ensure_ascii=False, indent=2)
    except Exception:
        return obs_str


def prepare_compressed_wiki(
    raw_wiki: str, group_cfg: dict, policy_dir: Path, domain: str
) -> tuple[str, float, float]:
    orig_len = len(raw_wiki)
    t0 = time.perf_counter()
    if not raw_wiki.strip():
        return raw_wiki, 0.0, 0.0

    rate = float(group_cfg["rate"])
    device = group_cfg["device"]
    g_id = group_cfg["group_id"]
    print(f"[*] 正在使用 LLMLingua-2 (group={g_id}, rate={rate}, device={device}) 執行領域政策壓縮...")
    res = compress_text_llmlingua2(raw_wiki, rate=rate, device=device)
    comp_text = res["compressed_prompt"]
    (policy_dir / f"policy_{domain}_raw.md").write_text(raw_wiki, encoding="utf-8")
    (policy_dir / f"policy_{domain}_{g_id}.md").write_text(comp_text, encoding="utf-8")
    return comp_text, (1 - len(comp_text) / orig_len) * 100, time.perf_counter() - t0


def compress_dynamic_observation(raw_obs_str: str, group_cfg: dict) -> tuple[str, float]:
    t0 = time.perf_counter()
    if len(raw_obs_str) < MIN_OBS_COMPRESS_LEN or raw_obs_str.startswith("Error"):
        return raw_obs_str, 0.0
    try:
        res = compress_text_llmlingua2(
            raw_obs_str,
            rate=float(group_cfg["rate"]),
            device=group_cfg["device"],
        )
        comp = res.get("compressed_prompt", "") or raw_obs_str
        return comp, time.perf_counter() - t0
    except Exception:
        return raw_obs_str, time.perf_counter() - t0


def extract_gt_tools(task) -> list[str]:
    gt = []
    if hasattr(task, "actions") and task.actions:
        gt = [
            getattr(a, "name", "")
            for a in task.actions
            if getattr(a, "name", "") not in ("respond", "think", "")
            and getattr(a, "requestor", "assistant") != "user"
        ]
    elif hasattr(task, "evaluation_criteria") and task.evaluation_criteria:
        acts = getattr(task.evaluation_criteria, "actions", None) or []
        gt = [
            getattr(a, "name", "") or getattr(a, "func_name", "")
            for a in acts
            if (getattr(a, "name", "") or getattr(a, "func_name", ""))
            not in ("respond", "think", "")
            and getattr(a, "requestor", "assistant") != "user"
        ]
    return gt


def compute_tool_metrics(
    task, called_tools: list[str], valid_calls: int
) -> tuple[float, float, list[str]]:
    gt_set = set(extract_gt_tools(task))
    called_set = {t for t in called_tools if t not in ("respond", "think")}
    tool_recall = (
        (len(gt_set & called_set) / len(gt_set) * 100.0)
        if gt_set
        else (100.0 if not called_set else 50.0)
    )
    valid_rate = (valid_calls / len(called_tools) * 100.0) if called_tools else 0.0
    return round(tool_recall, 1), round(valid_rate, 1), sorted(list(gt_set - called_set))


def diagnose_failure_reason(
    is_success: bool,
    timed_out: bool,
    turns: int,
    called_tools: list[str],
    valid_rate: float,
    missing_gt_tools: list[str],
) -> str:
    if is_success:
        return "0_Success"
    if timed_out:
        return "1_Timeout_Abort (推論逾時熔斷)"
    if not called_tools:
        return "2_No_Tool_Triggered (零工具調用/純對話卡死)"
    if valid_rate < 75.0:
        return "3_Tool_Schema_Or_Param_Error (工具參數報錯/結構損壞)"
    if missing_gt_tools:
        if turns >= MAX_TURNS:
            return f"4_Max_Turns_Exhausted_Missing_Commit (步數耗盡未調用: {','.join(missing_gt_tools[:2])})"
        return f"5_Premature_Stop_Missing_Tool (提前結束漏調用: {','.join(missing_gt_tools[:2])})"
    if turns >= MAX_TURNS:
        return "6_Loop_Or_Repeated_Queries (重複查詢迴圈耗盡步數)"
    return "7_Wrong_Item_ID_Or_Policy_Violation (呼叫了工具但傳錯規格ID或違反政策)"


# ==========================================
# 7. 報表排版與跨倍率彙整
# ==========================================
def _str_display_width(s: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(c) in ("F", "W") else 1 for c in str(s)
    )


def _pad_cell(s: str, target_w: int, align: str = "center") -> str:
    cur_w = _str_display_width(s)
    pad = max(0, target_w - cur_w)
    if align == "left":
        return str(s) + " " * pad
    if align == "right":
        return " " * pad + str(s)
    left = pad // 2
    return " " * left + str(s) + " " * (pad - left)


def format_aligned_table(df_table: pd.DataFrame) -> str:
    headers = list(df_table.columns)
    rows = [[str(val) for val in row] for row in df_table.values]
    col_widths = [
        max([_str_display_width(h)] + [_str_display_width(r[i]) for r in rows]) + 2
        for i, h in enumerate(headers)
    ]
    lines = [
        " ".join(_pad_cell(headers[i], col_widths[i], "center") for i in range(len(headers)))
    ]
    for r in rows:
        lines.append(
            " ".join(_pad_cell(r[i], col_widths[i], "center") for i in range(len(headers)))
        )
    return "\n".join(lines)


def format_domain_summary_card(
    group_cfg: dict, domain: str, df_dom: pd.DataFrame, pure_time: float
) -> str:
    g_disp = group_cfg["display_name"]
    d_name = DOMAIN_DISPLAY_NAMES.get(domain, domain)
    total_t = len(df_dom)
    if total_t == 0:
        return f"【領域小結】組別: {g_disp} | 領域: {d_name} (無有效完成題數)"
    succ_t = int(df_dom["success"].sum())
    pass_r = succ_t / total_t * 100
    return f"""--------------------------------------------------------------------------
【領域小結】組別: {g_disp} | 模型: {OLLAMA_MODEL} | 領域: {d_name}
--------------------------------------------------------------------------
  • 任務成功率       : {pass_r:.1f}% ({succ_t}/{total_t} 題成功 | 逾時: {int(df_dom['timed_out'].sum())} 題)
  • 關鍵工具命中率   : {df_dom['tool_recall_pct'].mean():.1f}% | 工具調用合法率: {df_dom['valid_tool_pct'].mean():.1f}%
  • 單題耗時 (均/中) : {df_dom['duration_sec'].mean():.1f} 秒 / {df_dom['duration_sec'].median():.1f} 秒 (單輪平均: {df_dom['avg_turn_sec'].mean():.2f} 秒)
  • 平均對話輪次     : {df_dom['turns'].mean():.1f} 輪 | 全鏈路壓縮率: -{df_dom['context_compressed_ratio'].mean():.1f}%
  • 壓縮器總開銷     : {df_dom['comp_overhead_sec'].sum():.2f} 秒 | 領域純推論耗時: {pure_time/60:.1f} 分鐘
--------------------------------------------------------------------------"""


def format_group_overall_card(
    group_cfg: dict, df_grp: pd.DataFrame, pure_eval_time: float
) -> str:
    g_disp = group_cfg["display_name"]
    total_t = len(df_grp)
    if total_t == 0:
        return f"【實驗組總結】組別：【{g_disp}】 (無有效完成題數)"
    succ_t = int(df_grp["success"].sum())
    pass_r = succ_t / total_t * 100
    return f"""==========================================================================
【實驗組總結】組別：【{g_disp}】跨領域綜合統整 (共 {total_t} 題 | 模型: {OLLAMA_MODEL})
--------------------------------------------------------------------------
  • 壓縮參數         : LLMLingua-2 rate={group_cfg['rate']:.2f} ({group_cfg['target_multiplier']}), device={group_cfg['device']}
  • 綜合任務成功率   : {pass_r:.1f}% (成功: {succ_t}/{total_t} 題 | 逾時熔斷: {int(df_grp['timed_out'].sum())} 題)
  • 關鍵工具命中率   : {df_grp['tool_recall_pct'].mean():.1f}% | 工具調用合法率: {df_grp['valid_tool_pct'].mean():.1f}%
  • 平均單題耗時     : {df_grp['duration_sec'].mean():.2f} 秒 (中位數: {df_grp['duration_sec'].median():.2f} 秒)
  • 平均對話輪次     : {df_grp['turns'].mean():.1f} 輪 (Agent 單輪平均: {df_grp['avg_turn_sec'].mean():.2f} 秒)
  • 全鏈路上下文壓縮 : -{df_grp['context_compressed_ratio'].mean():.1f}% (含靜態 Policy 與動態工具 JSON)
  • 壓縮器累計開銷   : {df_grp['comp_overhead_sec'].sum():.2f} 秒 | 本組推論耗時: {pure_eval_time/60:.1f} 分鐘
=========================================================================="""


def refresh_sweep_summary_reports(
    output_root: Path,
    sweep_groups: dict[str, dict],
    report_sections: list[str],
    elapsed_min: float,
) -> tuple[str, str]:
    """掃描 output_root 下所有已完成的 LLMLingua-2 倍率 CSV，按 rate 由高到低產出掃描總表"""
    grand_rows = []
    domain_rows = []
    master_frames = []

    # 同時掃描目前設定與目錄中既有已完成的 tau_all_domains_llmlingua2_r*_details.csv
    discovered: dict[str, tuple[float, str, Path]] = {}
    for g_id, cfg in sweep_groups.items():
        p = output_root / cfg["export_csv_name"]
        if p.exists():
            discovered[g_id] = (float(cfg["rate"]), cfg["display_name"], p)
    for p in sorted(output_root.glob("tau_all_domains_llmlingua2_r*_details.csv")):
        m = re.search(r"llmlingua2_r(\d+)", p.name)
        if m:
            g_id = f"llmlingua2_r{m.group(1)}"
            if g_id not in discovered:
                r_val = int(m.group(1)) / 100.0
                discovered[g_id] = (
                    r_val,
                    f"LLMLingua-2 (rate={r_val:.2f} / {1.0/r_val:.2f}x)",
                    p,
                )

    for g_id, (r_val, disp, csv_path) in sorted(
        discovered.items(), key=lambda kv: kv[1][0], reverse=True
    ):
        try:
            df_g = pd.read_csv(csv_path)
            if len(df_g) == 0:
                continue
        except Exception:
            continue

        master_frames.append(df_g)
        grand_rows.append(
            {
                "實驗組別": disp,
                "設定Rate": f"{r_val:.2f}",
                "目標倍率": f"{1.0/r_val:.2f}x",
                "終端任務成功率": f"{df_g['success'].mean()*100:.1f}%",
                "成功題數": f"{int(df_g['success'].sum())}/{len(df_g)}",
                "關鍵工具命中率": f"{df_g['tool_recall_pct'].mean():.1f}%",
                "工具調用合法率": f"{df_g['valid_tool_pct'].mean():.1f}%",
                "平均單題耗時": f"{df_g['duration_sec'].mean():.1f} 秒",
                "全鏈路壓縮率": f"-{df_g['context_compressed_ratio'].mean():.1f}%",
                "壓縮開銷": f"{df_g['comp_overhead_sec'].sum():.1f} 秒",
                "逾時次數": f"{int(df_g['timed_out'].sum())} 次",
            }
        )
        for dom in DOMAINS_TO_RUN:
            sub_d = df_g[df_g["domain"] == dom]
            if len(sub_d) > 0:
                domain_rows.append(
                    {
                        "實驗組別": disp,
                        "設定Rate": f"{r_val:.2f}",
                        "測試領域": DOMAIN_DISPLAY_NAMES.get(dom, dom),
                        "任務成功率": f"{sub_d['success'].mean()*100:.1f}%",
                        "成功題數": f"{int(sub_d['success'].sum())}/{len(sub_d)}",
                        "關鍵工具命中率": f"{sub_d['tool_recall_pct'].mean():.1f}%",
                        "工具調用合法率": f"{sub_d['valid_tool_pct'].mean():.1f}%",
                        "平均單題耗時": f"{sub_d['duration_sec'].mean():.1f} 秒",
                        "全鏈路壓縮率": f"-{sub_d['context_compressed_ratio'].mean():.1f}%",
                        "逾時次數": f"{int(sub_d['timed_out'].sum())} 次",
                    }
                )

    df_grand = pd.DataFrame(grand_rows)
    df_dom = pd.DataFrame(domain_rows)

    summary_csv = output_root / "llmlingua2_sweep_summary.csv"
    domain_csv = output_root / "llmlingua2_sweep_domain_breakdown.csv"
    report_txt = output_root / "llmlingua2_sweep_report.txt"

    if len(df_grand) > 0:
        df_grand.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    if len(df_dom) > 0:
        df_dom.to_csv(domain_csv, index=False, encoding="utf-8-sig")
    if master_frames:
        df_master_all = pd.concat(master_frames, ignore_index=True)
        df_master_all.to_csv(
            output_root / "llmlingua2_sweep_master_details.csv",
            index=False,
            encoding="utf-8-sig",
        )

    dom_block = (
        "########################################################################################################################\n"
        f"【LLMLingua-2 多倍率各領域分項對照表 (Domain-Level Breakdown | 模型: {OLLAMA_MODEL})】\n"
        "########################################################################################################################\n"
        f"{format_aligned_table(df_dom) if len(df_dom) > 0 else '尚無已完成組別'}\n"
        "########################################################################################################################"
    )
    grand_block = (
        "########################################################################################################################\n"
        f"【LLMLingua-2 多倍率跨領域全局對照總表 (Rate Sweep Grand Summary | 模型: {OLLAMA_MODEL})】\n"
        "########################################################################################################################\n"
        f"{format_aligned_table(df_grand) if len(df_grand) > 0 else '尚無已完成組別'}\n"
        "------------------------------------------------------------------------------------------------------------------------\n"
        f"• 執行環境模式           : {ENV_MODE} ({PROJECT_ROOT})\n"
        f"• 評測模型               : {OLLAMA_MODEL}\n"
        f"• 本次腳本累計執行時間   : {elapsed_min:.1f} 分鐘\n"
        f"• 結果總目錄             : {output_root.resolve()}\n"
        f"• 全局對照總表 CSV       : {summary_csv.resolve()}\n"
        f"• 各領域分項總表 CSV     : {domain_csv.resolve()}\n"
        "########################################################################################################################"
    )

    full_txt = (
        ("\n\n".join(report_sections) + "\n\n" if report_sections else "")
        + dom_block
        + "\n\n"
        + grand_block
    )
    report_txt.write_text(full_txt, encoding="utf-8-sig")
    return dom_block, grand_block


# ==========================================
# 8. 單一倍率 × 單一領域 評測執行器 (自動斷點續跑)
# ==========================================
def run_domain_evaluation(
    group_cfg: dict, domain: str, group_out_dir: Path, tasks_per_domain: int
) -> tuple[list[dict], float, str]:
    g_id = group_cfg["group_id"]
    g_disp = group_cfg["display_name"]
    d_name = DOMAIN_DISPLAY_NAMES.get(domain, domain)

    traj_dir = group_out_dir / "trajectories"
    policy_dir = group_out_dir / "policy_snapshots"
    traj_dir.mkdir(parents=True, exist_ok=True)
    policy_dir.mkdir(parents=True, exist_ok=True)

    detail_csv_path = group_out_dir / f"tau_details_{g_id}_{domain}.csv"

    print("\n" + "=" * 86)
    print(f">>> 執行評測: 【{g_disp}】 | 模型【{OLLAMA_MODEL}】 | 領域【{d_name}】")
    print("=" * 86)

    records = []
    completed_task_ids = set()
    pure_domain_eval_time = 0.0
    if ENABLE_RESUME and detail_csv_path.exists():
        try:
            df_existing = pd.read_csv(detail_csv_path)
            if len(df_existing) > 0 and "task_id" in df_existing.columns:
                records = df_existing.to_dict("records")
                completed_task_ids = {int(r["task_id"]) for r in records}
                pure_domain_eval_time = float(df_existing["duration_sec"].sum())
                print(
                    f"[✓] 偵測到既有斷點存檔 ({detail_csv_path.name})：已載入 {len(records)}/{tasks_per_domain} 題完成紀錄！"
                )
                if len(records) >= tasks_per_domain:
                    dom_card = format_domain_summary_card(
                        group_cfg, domain, df_existing, pure_domain_eval_time
                    )
                    print("\n" + dom_card + "\n")
                    return records, pure_domain_eval_time, dom_card
        except Exception as e:
            print(f"[!] 讀取舊存檔略過: {e}")

    template_env = tau2_registry.get_env_constructor(domain)()
    raw_wiki = template_env.get_policy()
    raw_tools = template_env.get_tools()
    tools_info = [
        t.openai_schema if hasattr(t, "openai_schema") else t for t in raw_tools
    ]
    tasks_list = tau2_registry.get_tasks_loader(domain)()

    valid_tool_names = {
        t["function"]["name"]
        for t in tools_info
        if isinstance(t, dict) and "function" in t and "name" in t["function"]
    }

    compressed_wiki, wiki_saved_ratio, wiki_comp_sec = prepare_compressed_wiki(
        raw_wiki, group_cfg, policy_dir, domain
    )
    print(
        f"[*] [{g_id} | {domain}] 靜態政策準備就緒: {len(raw_wiki)} -> {len(compressed_wiki)} 字元 (-{wiki_saved_ratio:.1f}%, 耗時: {wiki_comp_sec:.2f}s)"
    )

    full_system_content = STANDARD_AGENT_INSTRUCTION + compressed_wiki
    max_eval = min(tasks_per_domain, len(tasks_list))

    for task_id in range(max_eval):
        if task_id in completed_task_ids:
            continue

        task_obj = tasks_list[task_id]
        task_desc = str(
            getattr(task_obj, "instruction", "")
            or getattr(task_obj, "user_scenario", "")
            or f"Task {task_id}"
        )
        gpu_t = get_gpu_temp()
        temp_badge = f" [GPU: {gpu_t}°C]" if gpu_t is not None else ""
        print(
            f"\n[*] [{g_id} | {domain}] Task #{task_id+1:02d}/{max_eval}{temp_badge}: {task_desc.replace(chr(10), ' ')[:46]}..."
        )

        t_reset0 = time.perf_counter()
        try:
            tau2_session = Tau2NativeSession(domain, task_obj)
            initial_obs = tau2_session.start_conversation()
        except Exception as e:
            print(f"    [!] 顧客模擬器初始化失敗，跳過本題: {e}")
            warmup_ollama(OLLAMA_MODEL)
            continue
        reset_dur = time.perf_counter() - t_reset0

        messages = [
            {"role": "system", "content": full_system_content},
            {"role": "user", "content": initial_obs},
        ]

        done = False
        turn_count = 0
        timed_out = False
        called_tools = []
        valid_tool_calls = 0
        agent_turn_times = []
        pure_task_dur = reset_dur
        comp_overhead_sec = wiki_comp_sec if task_id == 0 else 0.0

        raw_context_chars = len(raw_wiki)
        comp_context_chars = len(compressed_wiki)
        raw_wiki_tokens, _ = count_tokens(raw_wiki, tokenizer="cl100k_base")
        comp_wiki_tokens, _ = count_tokens(compressed_wiki, tokenizer="cl100k_base")
        raw_context_tokens = raw_wiki_tokens
        comp_context_tokens = comp_wiki_tokens
        wiki_token_saved_ratio = (
            ((1.0 - comp_wiki_tokens / raw_wiki_tokens) * 100.0)
            if raw_wiki_tokens > 0
            else 0.0
        )
        tool_obs_audit_log = []

        while not done and turn_count < MAX_TURNS:
            turn_t0 = time.perf_counter()
            try:
                print(
                    f"    [Step {turn_count+1:02d}/{MAX_TURNS}] Agent 思考決策中...",
                    end="\r",
                    flush=True,
                )
                try:
                    response = openai_client.chat.completions.create(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        tools=tools_info,
                        temperature=0.0,
                        max_tokens=2048,
                    )
                except Exception as first_err:
                    print(
                        f"\n    [!] Step {turn_count+1:02d} 單步逾時 ({type(first_err).__name__})，冷卻 3 秒後重試 1 次..."
                    )
                    time.sleep(3.0)
                    warmup_ollama(OLLAMA_MODEL)
                    turn_t0 = time.perf_counter()
                    response = openai_client.chat.completions.create(
                        model=OLLAMA_MODEL,
                        messages=messages,
                        tools=tools_info,
                        temperature=0.0,
                        max_tokens=2048,
                    )

                turn_dur = time.perf_counter() - turn_t0
                agent_turn_times.append(turn_dur)
                agent_msg = response.choices[0].message

                t_name, fn_args, tc_id = None, {}, f"call_{turn_count}"
                if agent_msg.tool_calls:
                    tc = agent_msg.tool_calls[0]
                    t_name = tc.function.name
                    tc_id = tc.id or tc_id
                    try:
                        fn_args = (
                            json.loads(tc.function.arguments)
                            if isinstance(tc.function.arguments, str)
                            else tc.function.arguments
                        ) or {}
                        if not isinstance(fn_args, dict):
                            fn_args = {}
                    except Exception:
                        fn_args = {}
                else:
                    fb_name, fb_args = extract_fallback_tool_call(
                        agent_msg.content or "", valid_tool_names
                    )
                    if fb_name:
                        t_name, fn_args = fb_name, fb_args or {}

                step_t0 = time.perf_counter()
                if t_name:
                    called_tools.append(t_name)
                    arg_preview = json.dumps(fn_args, ensure_ascii=False)[:38]
                    print(
                        f"    [Step {turn_count+1:02d}] ({turn_dur:4.1f}s) 呼叫工具: {t_name}({arg_preview})          "
                    )

                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": tc_id,
                                    "type": "function",
                                    "function": {
                                        "name": t_name,
                                        "arguments": json.dumps(
                                            fn_args, ensure_ascii=False
                                        ),
                                    },
                                }
                            ],
                        }
                    )

                    obs, done = tau2_session.step_tool(t_name, fn_args)
                    raw_obs_str = format_pretty_raw_obs(obs)
                    if not raw_obs_str.startswith("Error"):
                        valid_tool_calls += 1

                    final_obs, obs_comp_sec = compress_dynamic_observation(
                        raw_obs_str, group_cfg
                    )
                    comp_overhead_sec += obs_comp_sec
                    raw_context_chars += len(raw_obs_str)
                    comp_context_chars += len(final_obs)
                    raw_obs_tok, _ = count_tokens(raw_obs_str, tokenizer="cl100k_base")
                    comp_obs_tok, _ = count_tokens(final_obs, tokenizer="cl100k_base")
                    raw_context_tokens += raw_obs_tok
                    comp_context_tokens += comp_obs_tok

                    tool_obs_audit_log.append(
                        {
                            "step": turn_count + 1,
                            "tool": t_name,
                            "args": fn_args,
                            "raw_obs_len": len(raw_obs_str),
                            "comp_obs_len": len(final_obs),
                            "raw_obs_tokens": raw_obs_tok,
                            "comp_obs_tokens": comp_obs_tok,
                            "raw_obs_preview": raw_obs_str[:300],
                            "comp_obs_preview": final_obs[:300],
                        }
                    )

                    messages.append(
                        {"role": "tool", "tool_call_id": tc_id, "content": final_obs}
                    )
                else:
                    content_str = strip_thinking_tags(agent_msg.content or "")
                    if not content_str:
                        content_str = "I have reviewed the information provided. How would you like me to proceed with your request?"

                    print(
                        f"    [Step {turn_count+1:02d}] ({turn_dur:4.1f}s) 回覆顧客: {content_str.replace(chr(10), ' ')[:44]}...      "
                    )
                    messages.append({"role": "assistant", "content": content_str})
                    obs_text, done = tau2_session.step_respond(content_str)
                    messages.append({"role": "user", "content": obs_text})

                step_dur = time.perf_counter() - step_t0
                pure_task_dur += turn_dur + step_dur
                turn_count += 1

            except Exception as e:
                turn_dur = time.perf_counter() - turn_t0
                pure_task_dur += turn_dur
                print(
                    f"    [!] Step {turn_count+1:02d} 重試後仍觸發保護熔斷 ({turn_dur:.1f}s): {type(e).__name__}"
                )
                timed_out = True
                done = True
                warmup_ollama(OLLAMA_MODEL)
                break

        reward_num = tau2_session.evaluate_reward(called_tools)
        is_success = reward_num >= 1.0
        avg_turn_s = sum(agent_turn_times) / max(len(agent_turn_times), 1)
        pure_domain_eval_time += pure_task_dur

        tool_recall, valid_rate, missing_gt_tools = compute_tool_metrics(
            task_obj, called_tools, valid_tool_calls
        )
        task_comp_ratio = (
            ((1.0 - comp_context_chars / raw_context_chars) * 100.0)
            if raw_context_chars > 0
            else 0.0
        )
        task_token_comp_ratio = (
            ((1.0 - comp_context_tokens / raw_context_tokens) * 100.0)
            if raw_context_tokens > 0
            else 0.0
        )
        diag_reason = diagnose_failure_reason(
            is_success, timed_out, turn_count, called_tools, valid_rate, missing_gt_tools
        )

        rec = {
            "model_name": OLLAMA_MODEL,
            "group_id": g_id,
            "compressor_version": "llmlingua2",
            "profile_name": group_cfg["profile_name"],
            "llmlingua_rate": group_cfg["rate"],
            "target_multiplier": group_cfg["target_multiplier"],
            "pos_weights": "",
            "token_threshold": "",
            "clause_threshold": "",
            "mode": "llmlingua2",
            "domain": domain,
            "task_id": task_id,
            "success": is_success,
            "reward": reward_num,
            "failure_diagnosis": diag_reason,
            "tool_recall_pct": tool_recall,
            "valid_tool_pct": valid_rate,
            "duration_sec": round(pure_task_dur, 2),
            "avg_turn_sec": round(avg_turn_s, 2),
            "comp_overhead_sec": round(comp_overhead_sec, 3),
            "turns": turn_count,
            "timed_out": timed_out,
            "wiki_compressed_ratio": round(wiki_saved_ratio, 2),
            "context_compressed_ratio": round(task_comp_ratio, 2),
            "raw_context_chars": raw_context_chars,
            "comp_context_chars": comp_context_chars,
            "wiki_token_reduction_ratio": round(wiki_token_saved_ratio, 2),
            "context_token_reduction_ratio": round(task_token_comp_ratio, 2),
            "raw_context_tokens": raw_context_tokens,
            "comp_context_tokens": comp_context_tokens,
            "gt_tools": " -> ".join(extract_gt_tools(task_obj)),
            "called_tools": " -> ".join(called_tools),
            "missing_tools": ", ".join(missing_gt_tools),
        }
        records.append(rec)

        df_dom_cur = pd.DataFrame(records).sort_values("task_id").reset_index(drop=True)
        df_dom_cur.to_csv(detail_csv_path, index=False, encoding="utf-8-sig")

        traj_file = traj_dir / f"traj_{g_id}_{domain}_task{task_id:02d}.json"
        traj_file.write_text(
            json.dumps(
                {
                    "model_name": OLLAMA_MODEL,
                    "group_config": group_cfg,
                    "metadata": rec,
                    "task_instruction": task_desc,
                    "tool_observations_audit": tool_obs_audit_log,
                    "messages": messages,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            f"    └─ 結算: [{'✓ 成功' if is_success else '✗ 失敗'}] | 得分: {reward_num:.1f} | 命中: {tool_recall:.0f}% | 全鏈路壓縮: -{task_comp_ratio:.1f}% | 耗時: {pure_task_dur:.1f}s ({turn_count} 步) | 診斷: {diag_reason}"
        )

        if (task_id + 1) < max_eval:
            smart_thermal_guard(
                f"[{g_id} | {domain}] Task #{task_id+1:02d} 題間溫控巡檢",
                base_wait_sec=TASK_COOL_SEC,
            )

    df_dom = (
        pd.DataFrame(records).sort_values("task_id").reset_index(drop=True)
        if records
        else pd.DataFrame()
    )
    dom_card = format_domain_summary_card(group_cfg, domain, df_dom, pure_domain_eval_time)
    print("\n" + dom_card + "\n")
    return df_dom.to_dict("records"), pure_domain_eval_time, dom_card


# ==========================================
# 9. 互動式選單與命令列參數解析
# ==========================================
def resolve_selected_groups(
    raw_tokens: list[str], sweep_groups: dict[str, dict], group_order: list[str]
) -> list[str]:
    idx_to_key = {str(cfg["index"]): k for k, cfg in sweep_groups.items()}
    selected = []
    for raw_t in raw_tokens:
        for tok in re.split(r"[,\s]+", raw_t.strip().lower()):
            if not tok:
                continue
            if tok == "all":
                for g in group_order:
                    if g not in selected:
                        selected.append(g)
            elif tok in idx_to_key:
                g = idx_to_key[tok]
                if g not in selected:
                    selected.append(g)
            elif tok in sweep_groups:
                if tok not in selected:
                    selected.append(tok)
            else:
                raise ValueError(
                    f"無法辨識的組別選項: '{tok}'。可用編號 1~{len(group_order)}、組別名稱 {group_order}，或 all"
                )
    return selected


def prompt_interactive_group_selection(
    sweep_groups: dict[str, dict], group_order: list[str]
) -> list[str]:
    print("\n" + "=" * 84)
    print("【LLMLingua-2 多壓縮率掃描 — 請選擇要執行的倍率組 (可複選，空白或逗號分隔)】")
    print("-" * 84)
    for g_id in group_order:
        cfg = sweep_groups[g_id]
        print(f"    {cfg['index']}. {g_id:<16s} - {cfg['display_name']}")
    print("-" * 84)
    print("  快捷輸入: all (全部執行) | 直接按 Enter 跑預設清單")
    print("=" * 84)
    user_in = input(">>> 請輸入欲執行的組別編號或名稱: ").strip()
    if not user_in:
        return [g for g in DEFAULT_GROUPS_TO_RUN if g in sweep_groups] or list(group_order)
    return resolve_selected_groups([user_in], sweep_groups, group_order)


def parse_args():
    parser = argparse.ArgumentParser(
        description="τ²-bench LLMLingua-2 多壓縮率掃描腳本 (支援 RTX4000 工作站與 PromptPrism 專案雙環境)"
    )
    parser.add_argument(
        "-g",
        "--groups",
        nargs="+",
        default=None,
        help="指定要跑的組別，例如: --groups all / 1 2 3 / llmlingua2_r090 llmlingua2_r075",
    )
    parser.add_argument(
        "--rates",
        nargs="+",
        type=float,
        default=None,
        help="直接指定任意 LLMLingua-2 rate 清單 (覆蓋預設 5 組)，例如: --rates 0.90 0.75 0.50 0.33 0.20",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="啟動互動式選單手動勾選要執行的倍率組",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help=f"LLMLingua-2 執行裝置 (預設自動偵測: {DEFAULT_DEVICE})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=OLLAMA_MODEL,
        help=f"Ollama 模型名稱 (預設: {OLLAMA_MODEL})",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=TASKS_PER_DOMAIN,
        help=f"每個領域評測題數 (預設: {TASKS_PER_DOMAIN})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TURN_TIMEOUT,
        help=f"單步推論逾時秒數 (預設: {TURN_TIMEOUT})",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DOMAINS_TO_RUN,
        choices=["retail", "airline", "telecom"],
        help="指定要跑的領域 (預設: retail airline telecom)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="自訂結果輸出根目錄 (預設自動建立獨立 *_llmlingua2_sweep 資料夾)",
    )
    return parser.parse_args()


# ==========================================
# 10. 主控入口
# ==========================================
def main():
    global DOMAINS_TO_RUN
    args = parse_args()
    DOMAINS_TO_RUN = args.domains
    init_openai_client(args.model, args.timeout)

    if args.rates:
        custom_specs = [(float(r), "自訂倍率") for r in args.rates]
        sweep_groups, group_order = create_sweep_groups(custom_specs, args.device)
        selected_groups = list(group_order)
    else:
        sweep_groups, group_order = create_sweep_groups(DEFAULT_RATE_SPECS, args.device)
        if args.interactive:
            selected_groups = prompt_interactive_group_selection(sweep_groups, group_order)
        elif args.groups:
            selected_groups = resolve_selected_groups(args.groups, sweep_groups, group_order)
        else:
            selected_groups = [g for g in DEFAULT_GROUPS_TO_RUN if g in sweep_groups]

    if not selected_groups:
        print("[!] 未選擇任何實驗組，程式結束。")
        return

    output_root = get_output_root(OLLAMA_MODEL, args.output_dir)

    print("=" * 94)
    print(f">>> 啟動 τ²-bench LLMLingua-2 多壓縮率掃描 | 環境模式: 【{ENV_MODE}】 | 根目錄: {PROJECT_ROOT}")
    print(f">>> 評測模型: 【{OLLAMA_MODEL}】 | 裝置: 【{args.device}】 | 領域: {DOMAINS_TO_RUN} | 每領域題數: {args.tasks}")
    print(f">>> 獨立輸出根目錄: {output_root.resolve()}")
    print(f">>> 本次已選定執行組別 ({len(selected_groups)} 組):")
    for g_id in selected_groups:
        cfg = sweep_groups[g_id]
        print(f"    [{cfg['index']}] {cfg['display_name']}  (-> {cfg['export_csv_name']})")
    print("=" * 94)

    warmup_ollama(OLLAMA_MODEL)

    script_start = time.perf_counter()
    report_sections: list[str] = []
    dom_block, grand_block = "", ""

    for g_idx, g_id in enumerate(selected_groups):
        group_cfg = sweep_groups[g_id]
        group_out_dir = output_root / g_id
        group_out_dir.mkdir(parents=True, exist_ok=True)

        group_records = []
        group_pure_time = 0.0
        group_sections = []

        for d_idx, domain in enumerate(DOMAINS_TO_RUN):
            dom_recs, dom_time, dom_card = run_domain_evaluation(
                group_cfg, domain, group_out_dir, args.tasks
            )
            group_records.extend(dom_recs)
            group_pure_time += dom_time
            group_sections.append(dom_card)
            report_sections.append(dom_card)

            if d_idx < len(DOMAINS_TO_RUN) - 1:
                smart_thermal_guard(
                    f"[{g_id}] 領域切換清理 (準備進入 {DOMAINS_TO_RUN[d_idx+1]})",
                    base_wait_sec=5.0,
                )

        # 每組結束清理顯存（維持與主實驗一致的資源狀態）
        release_llmlingua2_compressor()
        clean_gpu_and_wait(2.0)

        df_grp = pd.DataFrame(group_records)
        if len(df_grp) > 0:
            df_grp.to_csv(
                group_out_dir / f"tau_all_domains_{g_id}_details.csv",
                index=False,
                encoding="utf-8-sig",
            )
            df_grp[~df_grp["success"]].copy().to_csv(
                group_out_dir / f"tau_failed_{g_id}_diagnostics.csv",
                index=False,
                encoding="utf-8-sig",
            )

            export_csv = output_root / group_cfg["export_csv_name"]
            df_grp.to_csv(export_csv, index=False, encoding="utf-8-sig")
            print(f"[✓] 已同步匯出倍率明細檔至: {export_csv.resolve()}")

            grp_card = format_group_overall_card(group_cfg, df_grp, group_pure_time)
            print("\n" + grp_card + "\n")
            group_sections.append(grp_card)
            report_sections.append(grp_card)

            (group_out_dir / f"tau_report_{g_id}.txt").write_text(
                "\n\n".join(group_sections), encoding="utf-8-sig"
            )

        elapsed_min = (time.perf_counter() - script_start) / 60.0
        dom_block, grand_block = refresh_sweep_summary_reports(
            output_root, sweep_groups, report_sections, elapsed_min
        )

        if g_idx < len(selected_groups) - 1:
            next_g = sweep_groups[selected_groups[g_idx + 1]]["display_name"]
            smart_thermal_guard(
                f"實驗組切換清理 (準備進入【{next_g}】)",
                base_wait_sec=GROUP_SWITCH_COOL_SEC,
            )

    print("\n" + dom_block + "\n\n" + grand_block + "\n")
    print(f"[✓] 本次選定之 {len(selected_groups)} 組 LLMLingua-2 倍率掃描已完成！所有結果存檔於: {output_root.resolve()}")


if __name__ == "__main__":
    main()
