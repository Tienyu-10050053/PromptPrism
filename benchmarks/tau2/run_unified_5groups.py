# PromptPrism τ²-bench 統一整合評測腳本 (benchmarks/tau2/run_unified_5groups.py)
# 支援自由挑選執行 6 組實驗 (3 組主實驗 + 3 組消融實驗)
#   1. raw                : 未壓縮基準 (Raw)
#   2. llmlingua2         : 微軟語意剪枝 (LLMLingua-2)
#   3. optimal_80_20      : 自適應壓縮 (Adaptive v3.1: POS=[1.0, 0.8, 0.2, 0.0], th=0.45/0.48)
#   4. calibrated_60_40   : 消融組 A — 0.6/0.4 門檻連動 (POS=[1.0, 0.6, 0.4, 0.0], th=0.35/0.38)
#   5. uncalibrated_60_40 : 消融組 B — 0.6/0.4 固定門檻 (POS=[1.0, 0.6, 0.4, 0.0], th=0.45/0.48)
#   6. rule_only          : 消融組 C — 純規則無 ONNX (use_neural=False, calibrated_60_40)
#
# 使用範例：
#   1) 直接執行 (依腳本內 DEFAULT_GROUPS_TO_RUN 執行)：
#      python benchmarks/tau2/run_unified_5groups.py
#   2) 互動式選單挑選要跑的組別：
#      python benchmarks/tau2/run_unified_5groups.py -i
#   3) 命令列指定組別 (支援編號 1~5、組別名稱，或快捷鍵 all / main3 / ablation2)：
#      python benchmarks/tau2/run_unified_5groups.py --groups main3
#      python benchmarks/tau2/run_unified_5groups.py --groups ablation2
#      python benchmarks/tau2/run_unified_5groups.py --groups 1 3 4
#      python benchmarks/tau2/run_unified_5groups.py --groups raw optimal_80_20 --model qwen27b-iq4:latest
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
# 1. 專案根目錄與核心模組載入
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import prompt_prism.adaptive_compressor as ac_module
from prompt_prism.adaptive_compressor import (
    NeuralBoundaryTagger,
    compress_prompt_adaptive,
    resolve_tagger_model_dir,
)
from prompt_prism.llmlingua_baseline import (
    compress_text_llmlingua2,
    release_llmlingua2_compressor,
)
from prompt_prism.token_counter import count_tokens

COMPRESSOR_VERSION = getattr(ac_module, "COMPRESSOR_VERSION", "v3.0_clean_universal_core")
COMPRESSOR_CHANGELOG = getattr(ac_module, "COMPRESSOR_CHANGELOG", [])

if not hasattr(NeuralBoundaryTagger, "_predict_single_chunk"):
    if hasattr(ac_module, "_predict_single_chunk"):
        NeuralBoundaryTagger._predict_single_chunk = ac_module._predict_single_chunk
    else:
        NeuralBoundaryTagger._predict_single_chunk = lambda self, *args, **kwargs: []

# ==========================================
# 2. 五組實驗定義與預設執行清單 (可直接在這裡註解/取消註解選擇組別)
# ==========================================
ALL_EXPERIMENT_GROUPS: dict[str, dict] = {
    "raw": {
        "index": 1,
        "group_id": "raw",
        "mode": "raw",
        "category": "main",
        "display_name": "未壓縮基準 (Raw)",
        "export_csv_name": "tau_all_domains_raw_details.csv",
    },
    "llmlingua2": {
        "index": 2,
        "group_id": "llmlingua2",
        "mode": "llmlingua2",
        "category": "main",
        "display_name": "微軟語意剪枝 (LLMLingua-2)",
        "rate": float(os.getenv("LLMLINGUA_RATE", "0.85")),
        "device": os.getenv(
            "LLMLINGUA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        ),
        "export_csv_name": "tau_all_domains_llmlingua2_details.csv",
    },
    "optimal_80_20": {
        "index": 3,
        "group_id": "optimal_80_20",
        "mode": "type_aware",
        "category": "main",
        "display_name": "自適應壓縮 (Adaptive 0.8/0.2)",
        "profile_name": "optimal_80_20",
        "pos_weights": (1.00, 0.80, 0.20, 0.00),
        "lam": 0.35,
        "token_threshold": 0.45,
        "clause_threshold": 0.48,
        "export_csv_name": "tau_all_domains_type_aware_details.csv",
    },
    "calibrated_60_40": {
        "index": 4,
        "group_id": "calibrated_60_40",
        "mode": "type_aware",
        "category": "ablation",
        "display_name": "消融: 0.6/0.4 門檻連動 (calibrated_60_40)",
        "profile_name": "calibrated_60_40",
        "pos_weights": (1.00, 0.60, 0.40, 0.00),
        "lam": 0.35,
        "token_threshold": 0.35,
        "clause_threshold": 0.38,
        "export_csv_name": "ablation_60_40_calibrated.csv",
    },
    "uncalibrated_60_40": {
        "index": 5,
        "group_id": "uncalibrated_60_40",
        "mode": "type_aware",
        "category": "ablation",
        "display_name": "消融: 0.6/0.4 固定門檻 (uncalibrated_60_40)",
        "profile_name": "uncalibrated_60_40",
        "pos_weights": (1.00, 0.60, 0.40, 0.00),
        "lam": 0.35,
        "token_threshold": 0.45,
        "clause_threshold": 0.48,
        "use_neural": True,
        "export_csv_name": "ablation_60_40_uncalibrated.csv",
    },
    "rule_only": {
        "index": 6,
        "group_id": "rule_only",
        "mode": "type_aware",
        "category": "ablation",
        "display_name": "消融: 純規則無 ONNX (rule_only)",
        "profile_name": "calibrated_60_40",
        "pos_weights": (1.00, 0.60, 0.40, 0.00),
        "lam": 0.35,
        "token_threshold": 0.35,
        "clause_threshold": 0.38,
        "use_neural": False,
        "export_csv_name": "ablation_rule_only.csv",
    },
    "observation_masking": {
        "index": 7,
        "group_id": "observation_masking",
        "mode": "observation_masking",
        "category": "domain_sota",
        "display_name": "代理領域 SOTA: 舊輪觀察遮蔽 (Observation Masking, M=3)",
        "mask_window": int(os.getenv("OBS_MASK_WINDOW", "3")),
        "export_csv_name": "tau_all_domains_observation_masking_details.csv",
    },
}

GROUP_ORDER = [
    "raw",
    "llmlingua2",
    "optimal_80_20",
    "calibrated_60_40",
    "uncalibrated_60_40",
    "rule_only",
    "observation_masking",
]

# ★ 若不加命令列參數直接按執行，將依此清單依序執行 (不需要跑的組別可直接註解掉)
DEFAULT_GROUPS_TO_RUN = [
    "raw",                 # [1] 主實驗: 原版未壓縮
    "llmlingua2",          # [2] 主實驗: 微軟 LLMLingua-2
    "optimal_80_20",       # [3] 主實驗: 自適應壓縮 (0.8/0.2)
    # "calibrated_60_40",    # [4] 消融組: 0.6/0.4 門檻連動 (0.35/0.38)
    # "uncalibrated_60_40",  # [5] 消融組: 0.6/0.4 固定門檻 (0.45/0.48)
]

# ==========================================
# 3. 全域評測與控制變數設定 (100% 公平對齊官方基準)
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

TAGGER_DIR = resolve_tagger_model_dir()

# 官方標準通用角色宣告 (五組 100% 相同)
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


def get_output_root(model_name: str) -> Path:
    """依模型名稱自動建立獨立輸出資料夾，確保新模型結果與舊紀錄完全隔離"""
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_")
    out_root = PROJECT_ROOT / "results" / f"tau2_{safe_tag}"
    out_root.mkdir(parents=True, exist_ok=True)
    return out_root


# ==========================================
# 4. 動態切換與自我驗證壓縮器參數組
# ==========================================
def apply_compressor_profile(group_cfg: dict) -> None:
    """動態切換 prompt_prism.adaptive_compressor 全域權重與門檻，並以短句自檢確保生效"""
    p_name = group_cfg["profile_name"]
    pw = tuple(group_cfg["pos_weights"])
    lam = float(group_cfg["lam"])
    tok_th = float(group_cfg["token_threshold"])
    cls_th = float(group_cfg["clause_threshold"])

    ac_module.ACTIVE_PROFILE = p_name
    ac_module.GLOBAL_POS_WEIGHTS = pw
    ac_module.GLOBAL_LAM = lam
    ac_module.GLOBAL_TOKEN_THRESHOLD = tok_th
    ac_module.GLOBAL_CLAUSE_THRESHOLD = cls_th

    if hasattr(ac_module, "PRUNING_PROFILES"):
        ac_module.PRUNING_PROFILES[p_name] = {
            "pos_weights": pw,
            "lam": lam,
            "token_threshold": tok_th,
            "clause_threshold": cls_th,
        }
    if hasattr(ac_module, "CURRENT_PROFILE_CFG"):
        ac_module.CURRENT_PROFILE_CFG = ac_module.PRUNING_PROFILES[p_name]

    probe = compress_prompt_adaptive(
        "The user is checking status.",
        protection_mode="clause_anchor",
        use_neural=False,
        pos_weights=pw,
    )
    assert tuple(probe["pos_weights"]) == pw, f"POS 權重切換驗證失敗: {probe['pos_weights']} != {pw}"
    assert abs(probe["thresholds"]["token_threshold"] - tok_th) < 1e-9, "token_threshold 切換驗證失敗"
    assert abs(probe["thresholds"]["clause_threshold"] - cls_th) < 1e-9, "clause_threshold 切換驗證失敗"
    print(
        f"[✓] 壓縮器參數切換驗證成功: profile={p_name} | "
        f"POS={list(pw)} | lam={lam} | token_th={tok_th} | clause_th={cls_th}"
    )


# ==========================================
# 5. 多卡相容智慧溫度感知散熱控制器
# ==========================================
_LAST_TEMP_VAL = None
_LAST_TEMP_TS = 0.0


def get_gpu_temp() -> int | None:
    """相容單卡與多卡工作站：回傳所有偵測到 GPU 中之最高溫度"""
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
# 6. τ²-bench (tau2) 原生雙向環境與評分橋接器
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
# 7. 全鏈路壓縮與指標計算函式 (統一支援 5 組策略)
# ==========================================
def format_pretty_raw_obs(obs) -> str:
    obs_str = str(obs).strip()
    try:
        return json.dumps(json.loads(obs_str), ensure_ascii=False, indent=2)
    except Exception:
        return obs_str


OBS_MASK_PLACEHOLDER = "[Previous tool observation omitted to save context.]"


def apply_observation_masking(messages: list[dict], window: int = 3) -> list[dict]:
    """SWE-agent / JetBrains (NeurIPS 2025) Observation Masking:
    keep the most recent `window` tool observations verbatim and mask older tool outputs.
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= window:
        return messages
    keep_set = set(tool_indices[-window:])
    masked: list[dict] = []
    for i, m in enumerate(messages):
        if m.get("role") == "tool" and i not in keep_set:
            masked.append({**m, "content": OBS_MASK_PLACEHOLDER})
        else:
            masked.append(m)
    return masked


def compact_tool_obs(obs_str: str) -> str:
    try:
        return json.dumps(json.loads(obs_str), ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return obs_str


def prepare_compressed_wiki(
    raw_wiki: str, group_cfg: dict, policy_dir: Path, domain: str
) -> tuple[str, float, float]:
    orig_len = len(raw_wiki)
    t0 = time.perf_counter()
    mode = group_cfg["mode"]
    g_id = group_cfg["group_id"]

    if mode == "raw" or not raw_wiki.strip():
        return raw_wiki, 0.0, 0.0

    if mode == "llmlingua2":
        rate = group_cfg.get("rate", 0.55)
        device = group_cfg.get("device", "cpu")
        print(f"[*] 正在使用 LLMLingua-2 (rate={rate}, device={device}) 執行領域政策壓縮...")
        res = compress_text_llmlingua2(raw_wiki, rate=rate, device=device)
        comp_text = res["compressed_prompt"]
        (policy_dir / f"policy_{domain}_raw.md").write_text(raw_wiki, encoding="utf-8")
        (policy_dir / f"policy_{domain}_{g_id}.md").write_text(comp_text, encoding="utf-8")
        orig_tok, _ = count_tokens(raw_wiki)
        comp_tok, _ = count_tokens(comp_text)
        ratio = (1.0 - comp_tok / max(orig_tok, 1)) * 100.0
        return comp_text, ratio, time.perf_counter() - t0

    if mode == "type_aware":
        pw = group_cfg["pos_weights"]
        use_neural = bool(group_cfg.get("use_neural", True))
        print(
            f"[*] 正在執行自適應壓縮 (group={g_id} | use_neural={use_neural} | POS={list(pw)} | "
            f"th={group_cfg['token_threshold']}/{group_cfg['clause_threshold']})..."
        )
        res = compress_prompt_adaptive(
            raw_wiki,
            protection_mode="clause_anchor",
            use_neural=use_neural,
            model_path=TAGGER_DIR,
            pos_weights=pw,
        )
        comp_text = res["compressed_prompt"]
        (policy_dir / f"policy_{domain}_raw.md").write_text(raw_wiki, encoding="utf-8")
        (policy_dir / f"policy_{domain}_{g_id}.md").write_text(comp_text, encoding="utf-8")
        return comp_text, float(res.get("token_reduction_rate", 0.0)), time.perf_counter() - t0

    return raw_wiki, 0.0, 0.0


def compress_dynamic_observation(raw_obs_str: str, group_cfg: dict) -> tuple[str, float]:
    t0 = time.perf_counter()
    mode = group_cfg["mode"]
    if (
        mode == "raw"
        or len(raw_obs_str) < MIN_OBS_COMPRESS_LEN
        or raw_obs_str.startswith("Error")
    ):
        return raw_obs_str, 0.0

    if mode == "llmlingua2":
        try:
            res = compress_text_llmlingua2(
                raw_obs_str,
                rate=group_cfg.get("rate", 0.55),
                device=group_cfg.get("device", "cpu"),
            )
            return res["compressed_prompt"], time.perf_counter() - t0
        except Exception:
            return raw_obs_str, time.perf_counter() - t0

    if mode == "type_aware":
        try:
            res = compress_prompt_adaptive(
                raw_obs_str,
                protection_mode="clause_anchor",
                use_neural=bool(group_cfg.get("use_neural", True)),
                model_path=TAGGER_DIR,
                pos_weights=group_cfg["pos_weights"],
            )
            return compact_tool_obs(res["compressed_prompt"]), time.perf_counter() - t0
        except Exception:
            return compact_tool_obs(raw_obs_str), time.perf_counter() - t0

    return raw_obs_str, 0.0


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
# 8. 報表排版與跨組匯整輔助函式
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
  • 壓縮器CPU總開銷  : {df_dom['comp_overhead_sec'].sum():.2f} 秒 | 領域純推論耗時: {pure_time/60:.1f} 分鐘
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
    param_line = ""
    if group_cfg["mode"] == "type_aware":
        param_line = (
            f"  • 壓縮參數         : version={COMPRESSOR_VERSION} | POS={list(group_cfg['pos_weights'])} | "
            f"lam={group_cfg['lam']} | 廢字={group_cfg['token_threshold']} / 廢句={group_cfg['clause_threshold']}\n"
        )
    elif group_cfg["mode"] == "llmlingua2":
        param_line = f"  • 壓縮參數         : LLMLingua-2 rate={group_cfg.get('rate', 0.55)}, device={group_cfg.get('device', 'cpu')}\n"
    return f"""==========================================================================
【實驗組總結】組別：【{g_disp}】跨領域綜合統整 (共 {total_t} 題 | 模型: {OLLAMA_MODEL})
--------------------------------------------------------------------------
{param_line}  • 綜合任務成功率   : {pass_r:.1f}% (成功: {succ_t}/{total_t} 題 | 逾時熔斷: {int(df_grp['timed_out'].sum())} 題)
  • 關鍵工具命中率   : {df_grp['tool_recall_pct'].mean():.1f}% | 工具調用合法率: {df_grp['valid_tool_pct'].mean():.1f}%
  • 平均單題耗時     : {df_grp['duration_sec'].mean():.2f} 秒 (中位數: {df_grp['duration_sec'].median():.2f} 秒)
  • 平均對話輪次     : {df_grp['turns'].mean():.1f} 輪 (Agent 單輪平均: {df_grp['avg_turn_sec'].mean():.2f} 秒)
  • 全鏈路上下文壓縮 : -{df_grp['context_compressed_ratio'].mean():.1f}% (含靜態 Policy 與動態工具 JSON)
  • 本組累計推論耗時 : {pure_eval_time:.1f} 秒 (約 {pure_eval_time/60:.1f} 分鐘，不含散熱休眠)
=========================================================================="""


def refresh_master_summary_reports(
    output_root: Path, report_sections: list[str], elapsed_min: float
) -> tuple[str, str]:
    """
    掃描 output_root 下所有已完成之實驗組 CSV，自動彙整成統一的 5 組對照總表
    (即便分多天、分批次跑不同組別，總表仍會自動整合所有已完成的組別！)
    """
    grand_rows = []
    domain_rows = []
    master_frames = []

    for g_id in GROUP_ORDER:
        cfg = ALL_EXPERIMENT_GROUPS[g_id]
        csv_path = output_root / cfg["export_csv_name"]
        if not csv_path.exists():
            continue
        try:
            df_g = pd.read_csv(csv_path)
            if len(df_g) == 0:
                continue
        except Exception:
            continue

        master_frames.append(df_g)
        grand_rows.append(
            {
                "實驗組別": cfg["display_name"],
                "終端任務成功率": f"{df_g['success'].mean()*100:.1f}%",
                "成功題數": f"{int(df_g['success'].sum())}/{len(df_g)}",
                "關鍵工具命中率": f"{df_g['tool_recall_pct'].mean():.1f}%",
                "工具調用合法率": f"{df_g['valid_tool_pct'].mean():.1f}%",
                "平均單題耗時": f"{df_g['duration_sec'].mean():.1f} 秒",
                "中位數耗時": f"{df_g['duration_sec'].median():.1f} 秒",
                "全鏈路壓縮率": f"-{df_g['context_compressed_ratio'].mean():.1f}%",
                "逾時次數": f"{int(df_g['timed_out'].sum())} 次",
            }
        )
        for dom in DOMAINS_TO_RUN:
            sub_d = df_g[df_g["domain"] == dom]
            if len(sub_d) > 0:
                domain_rows.append(
                    {
                        "實驗組別": cfg["display_name"],
                        "測試領域": DOMAIN_DISPLAY_NAMES.get(dom, dom),
                        "任務成功率": f"{sub_d['success'].mean()*100:.1f}%",
                        "成功題數": f"{int(sub_d['success'].sum())}/{len(sub_d)}",
                        "關鍵工具命中率": f"{sub_d['tool_recall_pct'].mean():.1f}%",
                        "工具調用合法率": f"{sub_d['valid_tool_pct'].mean():.1f}%",
                        "平均單題耗時": f"{sub_d['duration_sec'].mean():.1f} 秒",
                        "中位數耗時": f"{sub_d['duration_sec'].median():.1f} 秒",
                        "全鏈路壓縮率": f"-{sub_d['context_compressed_ratio'].mean():.1f}%",
                        "逾時次數": f"{int(sub_d['timed_out'].sum())} 次",
                    }
                )

    df_grand = pd.DataFrame(grand_rows)
    df_dom = pd.DataFrame(domain_rows)

    summary_csv = output_root / "tau_unified_5groups_summary.csv"
    domain_csv = output_root / "tau_unified_5groups_domain_breakdown.csv"
    report_txt = output_root / "tau_unified_5groups_report.txt"

    if len(df_grand) > 0:
        df_grand.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    if len(df_dom) > 0:
        df_dom.to_csv(domain_csv, index=False, encoding="utf-8-sig")
    if master_frames:
        df_master_all = pd.concat(master_frames, ignore_index=True)
        df_master_all.to_csv(
            output_root / "tau_unified_5groups_master_details.csv",
            index=False,
            encoding="utf-8-sig",
        )

    dom_block = (
        "########################################################################################################################\n"
        f"【各領域分項實測對照表 (Domain-Level Breakdown | 模型: {OLLAMA_MODEL})】\n"
        "########################################################################################################################\n"
        f"{format_aligned_table(df_dom) if len(df_dom) > 0 else '尚無已完成組別'}\n"
        "########################################################################################################################"
    )
    grand_block = (
        "########################################################################################################################\n"
        f"【跨領域全局對照總表 (Grand Summary Across Completed Groups | 模型: {OLLAMA_MODEL})】\n"
        "########################################################################################################################\n"
        f"{format_aligned_table(df_grand) if len(df_grand) > 0 else '尚無已完成組別'}\n"
        "------------------------------------------------------------------------------------------------------------------------\n"
        f"• 評測模型               : {OLLAMA_MODEL}\n"
        f"• 壓縮器版本             : {COMPRESSOR_VERSION}\n"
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
# 9. 單一組別 × 單一領域 評測執行器 (自動斷點續跑)
# ==========================================
def run_domain_evaluation(
    group_cfg: dict, domain: str, group_out_dir: Path, tasks_per_domain: int
) -> tuple[list[dict], float, str]:
    g_id = group_cfg["group_id"]
    g_disp = group_cfg["display_name"]
    mode = group_cfg["mode"]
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
            if (mode != "raw" and raw_wiki_tokens > 0)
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
                send_messages = (
                    apply_observation_masking(messages, window=int(group_cfg.get("mask_window", 3)))
                    if mode == "observation_masking"
                    else messages
                )
                try:
                    response = openai_client.chat.completions.create(
                        model=OLLAMA_MODEL,
                        messages=send_messages,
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
                        messages=send_messages,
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

        if mode == "observation_masking":
            final_masked = apply_observation_masking(
                messages, window=int(group_cfg.get("mask_window", 3))
            )
            masked_tool_tokens = sum(
                count_tokens(str(m.get("content", "")), tokenizer="cl100k_base")[0]
                for m in final_masked
                if m.get("role") == "tool"
            )
            masked_tool_chars = sum(
                len(str(m.get("content", "")))
                for m in final_masked
                if m.get("role") == "tool"
            )
            comp_context_tokens = comp_wiki_tokens + masked_tool_tokens
            comp_context_chars = len(compressed_wiki) + masked_tool_chars

        tool_recall, valid_rate, missing_gt_tools = compute_tool_metrics(
            task_obj, called_tools, valid_tool_calls
        )
        task_comp_ratio = (
            ((1.0 - comp_context_tokens / raw_context_tokens) * 100.0)
            if (mode != "raw" and raw_context_tokens > 0)
            else 0.0
        )
        task_token_comp_ratio = task_comp_ratio
        wiki_saved_ratio = wiki_token_saved_ratio
        diag_reason = diagnose_failure_reason(
            is_success, timed_out, turn_count, called_tools, valid_rate, missing_gt_tools
        )

        rec = {
            "model_name": OLLAMA_MODEL,
            "group_id": g_id,
            "compressor_version": COMPRESSOR_VERSION if mode == "type_aware" else mode,
            "profile_name": group_cfg.get("profile_name", mode),
            "pos_weights": str(list(group_cfg["pos_weights"])) if "pos_weights" in group_cfg else "",
            "token_threshold": group_cfg.get("token_threshold", ""),
            "clause_threshold": group_cfg.get("clause_threshold", ""),
            "mode": mode,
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
# 10. 互動式選單與命令列組別解析器
# ==========================================
def resolve_selected_groups(raw_tokens: list[str]) -> list[str]:
    """支援輸入編號 (1~5)、組別名、或快捷別名 (all / main3 / ablation2 / adaptive)"""
    idx_to_key = {str(cfg["index"]): k for k, cfg in ALL_EXPERIMENT_GROUPS.items()}
    alias_map = {
        "all": GROUP_ORDER,
        "main3": ["raw", "llmlingua2", "optimal_80_20"],
        "main": ["raw", "llmlingua2", "optimal_80_20"],
        "ablation2": ["calibrated_60_40", "uncalibrated_60_40"],
        "ablation": ["calibrated_60_40", "uncalibrated_60_40"],
        "60_40": ["calibrated_60_40", "uncalibrated_60_40"],
        "adaptive": ["optimal_80_20"],
        "type_aware": ["optimal_80_20"],
        "80_20": ["optimal_80_20"],
        "obs_mask": ["observation_masking"],
        "om": ["observation_masking"],
    }

    selected = []
    for raw_t in raw_tokens:
        for tok in re.split(r"[,\s]+", raw_t.strip().lower()):
            if not tok:
                continue
            if tok in alias_map:
                for g in alias_map[tok]:
                    if g not in selected:
                        selected.append(g)
            elif tok in idx_to_key:
                g = idx_to_key[tok]
                if g not in selected:
                    selected.append(g)
            elif tok in ALL_EXPERIMENT_GROUPS:
                if tok not in selected:
                    selected.append(tok)
            else:
                raise ValueError(
                    f"無法辨識的組別選項: '{tok}'。可用編號 1~6、組別名稱 {GROUP_ORDER}，或 all / main3 / ablation2"
                )
    return selected


def prompt_interactive_group_selection() -> list[str]:
    print("\n" + "=" * 78)
    print("【請選擇要執行的評測實驗組 (可複選，以空白或逗號分隔)】")
    print("-" * 78)
    print("  [主實驗 3 組]")
    print("    1. raw                - 未壓縮基準 (Raw)")
    print("    2. llmlingua2         - 微軟語意剪枝 (LLMLingua-2)")
    print("    3. optimal_80_20      - 自適應壓縮 (Adaptive: POS 0.8/0.2, th 0.45/0.48)")
    print("  [消融實驗 3 組]")
    print("    4. calibrated_60_40   - 消融 A: POS 0.6/0.4 門檻連動 (th 0.35/0.38)")
    print("    5. uncalibrated_60_40 - 消融 B: POS 0.6/0.4 固定門檻 (th 0.45/0.48)")
    print("    6. rule_only          - 消融 C: 純規則無 ONNX (use_neural=False, calibrated_60_40)")
    print("  [代理領域 SOTA]")
    print("    7. observation_masking - 代理 SOTA: 舊輪觀察遮蔽 (Observation Masking, M=3)")
    print("-" * 78)
    print("  快捷輸入: all (全部7組) | main3 (1~3主實驗) | ablation2 (4~5消融) | 直接按 Enter 跑預設清單")
    print("=" * 78)
    user_in = input(">>> 請輸入欲執行的組別編號或名稱: ").strip()
    if not user_in:
        return list(DEFAULT_GROUPS_TO_RUN)
    return resolve_selected_groups([user_in])


def parse_args():
    parser = argparse.ArgumentParser(
        description="τ²-bench 五組統一評測腳本 (3 組主實驗 + 2 組 60/40 消融，支援多選與斷點續跑)"
    )
    parser.add_argument(
        "-g",
        "--groups",
        nargs="+",
        default=None,
        help="指定要跑的組別，例如: --groups all / main3 / ablation2 / 1 2 3 / raw optimal_80_20",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="啟動互動式選單手動勾選要執行的組別",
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
    return parser.parse_args()


# ==========================================
# 11. 主控入口
# ==========================================
def main():
    global DOMAINS_TO_RUN
    args = parse_args()
    DOMAINS_TO_RUN = args.domains
    init_openai_client(args.model, args.timeout)

    if args.interactive:
        selected_groups = prompt_interactive_group_selection()
    elif args.groups:
        selected_groups = resolve_selected_groups(args.groups)
    else:
        selected_groups = list(DEFAULT_GROUPS_TO_RUN)

    if not selected_groups:
        print("[!] 未選擇任何實驗組，程式結束。")
        return

    output_root = get_output_root(OLLAMA_MODEL)

    print("=" * 94)
    print(f">>> 啟動 τ²-bench 五組統一評測架構 | 專案根目錄: {PROJECT_ROOT}")
    print(f">>> 評測模型: 【{OLLAMA_MODEL}】 | 領域: {DOMAINS_TO_RUN} | 每領域題數: {args.tasks} | TIMEOUT: {TURN_TIMEOUT}s")
    print(f">>> 輸出根目錄: {output_root.resolve()}")
    print(f">>> 本次已選定執行組別 ({len(selected_groups)} 組):")
    for g_id in selected_groups:
        cfg = ALL_EXPERIMENT_GROUPS[g_id]
        print(f"    [{cfg['index']}] {cfg['display_name']}  (-> {cfg['export_csv_name']})")
    print("=" * 94)

    # 僅在選定組別包含自適應壓縮時才預載 ONNX 神經邊界標註器
    needs_tagger = any(ALL_EXPERIMENT_GROUPS[g]["mode"] == "type_aware" for g in selected_groups)
    if needs_tagger:
        NeuralBoundaryTagger.get_instance(TAGGER_DIR)
        print(f"[✓] ONNX Int8 神經邊界標註器預載完成！(版本: {COMPRESSOR_VERSION})")

    warmup_ollama(OLLAMA_MODEL)

    script_start = time.perf_counter()
    report_sections: list[str] = []

    for g_idx, g_id in enumerate(selected_groups):
        group_cfg = ALL_EXPERIMENT_GROUPS[g_id]
        group_out_dir = output_root / g_id
        group_out_dir.mkdir(parents=True, exist_ok=True)

        # 若為自適應組 (主實驗 0.8/0.2 或 60/40 消融)，動態切換並校驗壓縮器參數
        if group_cfg["mode"] == "type_aware":
            apply_compressor_profile(group_cfg)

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

        if group_cfg["mode"] == "llmlingua2":
            release_llmlingua2_compressor()
            clean_gpu_and_wait(2.0)

        df_grp = pd.DataFrame(group_records)
        if len(df_grp) > 0:
            # 1. 存入該組獨立目錄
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

            # 2. 同步匯出至輸出根目錄固定檔名，直接對接 plot_tau2_v3_bar_charts.py 繪圖！
            export_csv = output_root / group_cfg["export_csv_name"]
            df_grp.to_csv(export_csv, index=False, encoding="utf-8-sig")
            print(f"[✓] 已同步匯出繪圖銜接檔至: {export_csv.resolve()}")

            grp_card = format_group_overall_card(group_cfg, df_grp, group_pure_time)
            print("\n" + grp_card + "\n")
            group_sections.append(grp_card)
            report_sections.append(grp_card)

            (group_out_dir / f"tau_report_{g_id}.txt").write_text(
                "\n\n".join(group_sections), encoding="utf-8-sig"
            )

        # 每跑完一組即更新跨組總表
        elapsed_min = (time.perf_counter() - script_start) / 60.0
        dom_block, grand_block = refresh_master_summary_reports(
            output_root, report_sections, elapsed_min
        )

        if g_idx < len(selected_groups) - 1:
            next_g = ALL_EXPERIMENT_GROUPS[selected_groups[g_idx + 1]]["display_name"]
            smart_thermal_guard(
                f"實驗組切換清理 (準備進入【{next_g}】)",
                base_wait_sec=GROUP_SWITCH_COOL_SEC,
            )

    print("\n" + dom_block + "\n\n" + grand_block + "\n")
    print(f"[✓] 本次選定之 {len(selected_groups)} 組實驗已全部完成！所有結果存檔於: {output_root.resolve()}")


if __name__ == "__main__":
    main()