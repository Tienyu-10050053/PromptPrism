import ast
import csv
from enum import Enum
import io
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import jieba
import jieba.posseg as pseg
import numpy as np
import torch
import yaml

try:
    from .token_counter import compute_token_stats, count_tokens
except ImportError:
    from token_counter import compute_token_stats, count_tokens

# 關閉 jieba 載入時的終端機雜訊
jieba.setLogLevel(logging.WARNING)

# =====================================================================
# ★ 壓縮器演算法版本與架構說明
# =====================================================================
COMPRESSOR_VERSION: str = "v3.1_structural_fallback_and_token_metrics"
COMPRESSOR_CHANGELOG: List[str] = [
    "1. [Clean-Core] 移除所有特定領域硬編碼 (如校務規章詞彙、會議沿革正則、檢定級別等)，100% 依循通用語法與結構規則",
    "2. [Universal-Structural] 嚴格區分 1NF 純量同構表 (轉 CSV) 與巢狀結構 (標準緊湊 JSON)，消除雙引號轉義污染",
    "3. [Universal-AST-POS] 守恆文件行首縮排階層、保護內嵌代碼與 snake_case 識別碼，並以四級詞性先驗結合結構邊界顯著度 (S_neural = 1 - P(O)) 進行剪枝",
    "4. [v3.1-Neural-Fallback] 接通 ONNX SCHEMA / DATA 非標準結構 Fallback 修復（支援單引號 Python dict/list、容錯 JSON 與寬鬆表格復原；無法解析者無損原樣保護）",
    "5. [v3.1-Exact-Salience-Alignment] 修正預清理刪空白／空行導致逐字 char_salience 退化為單一平均值之問題，確保全鏈路字元級顯著度 100% 精準對齊",
    "6. [v3.1-Token-Metrics] 全局壓縮率全面改採真實 Tokenizer (tiktoken / HuggingFace) Token 數計算，淘汰不具計費意義的 len() 字元壓縮率",
    "7. [v3.1-No-Harm-Guard] 新增雙層零膨脹保護（區塊級 + 全域真實 Token 守門員），確保任何輸入壓縮後皆滿足 tokens(compressed) <= tokens(raw)，徹底杜絕負壓縮",
]

# =====================================================================
# ★ 全域參數組單鍵切換開關 (改 ACTIVE_PROFILE 即可切換配置)
# =====================================================================
ACTIVE_PROFILE: str = "calibrated_60_40"

PRUNING_PROFILES: Dict[str, Dict[str, Any]] = {
    "calibrated_60_40": {
        "pos_weights": (1.00, 0.60, 0.40, 0.00),
        "lam": 0.35,               # 預設門檻連動配置: I = 0.35 * S_neural + 0.65 * w_POS
        "token_threshold": 0.35,   # 廢字門檻: 0.35 (實詞最低 0.39 必留)
        "clause_threshold": 0.38,  # 廢句門檻: 0.38 (名詞底線 0.39 > 0.38，確保實詞絕對保護)
    },
    "optimal_80_20": {
        "pos_weights": (1.00, 0.80, 0.20, 0.00),
        "lam": 0.35,               # 算分公式: I = 0.35 * S_neural + 0.65 * w_POS
        "token_threshold": 0.45,   # 廢字門檻: 0.45 (實詞最低 0.52 必留，常規虛詞 0.13~0.44 剔除)
        "clause_threshold": 0.48,  # 廢句門檻: 0.48 (對應虛詞極限上界 0.35*1.0 + 0.65*0.20 = 0.48)
    },
    "uncalibrated_60_40": {
        "pos_weights": (1.00, 0.60, 0.40, 0.00),
        "lam": 0.35,
        "token_threshold": 0.45,
        "clause_threshold": 0.48,
    },
}

CURRENT_PROFILE_CFG = PRUNING_PROFILES[ACTIVE_PROFILE]
GLOBAL_POS_WEIGHTS: Tuple[float, float, float, float] = CURRENT_PROFILE_CFG["pos_weights"]
GLOBAL_LAM: float = CURRENT_PROFILE_CFG["lam"]
GLOBAL_TOKEN_THRESHOLD: float = CURRENT_PROFILE_CFG["token_threshold"]
GLOBAL_CLAUSE_THRESHOLD: float = CURRENT_PROFILE_CFG["clause_threshold"]


def resolve_tagger_model_dir(
    custom_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """動態向上尋根定位 ONNX 標註模型目錄"""
    if custom_path and Path(custom_path).exists():
        return Path(custom_path).resolve()

    env_path = os.getenv("PROMPT_TAGGER_MODEL_DIR")
    if env_path and Path(env_path).exists():
        return Path(env_path).resolve()

    rel_targets = [
        Path("models") / "prompt_boundary_tagger",
        Path("training") / "tagger" / "output" / "prompt_boundary_tagger",
        Path("output") / "prompt_boundary_tagger",
        Path("prompt_boundary_tagger"),
    ]
    search_roots = [
        Path.cwd(),
        Path(__file__).resolve().parent,
        *Path(__file__).resolve().parents,
    ]
    for root in search_roots:
        for rel in rel_targets:
            candidate = root / rel
            if candidate.exists() and (candidate / "config.json").exists():
                return candidate.resolve()
    return None


class BlockType(Enum):
    SCHEMA = "SCHEMA"
    DATA_INSTANCE = "DATA_INSTANCE"
    NARRATIVE = "NARRATIVE"
    CODE = "CODE"


class ProcessedBlock:

    def __init__(
        self,
        block_type: BlockType,
        raw_content: str,
        processed_content: str = "",
    ):
        self.block_type = block_type
        self.raw_content = raw_content
        self.processed_content = processed_content or raw_content


# =====================================================================
# 1. 神經網路邊界與顯著度雙任務提取器 (ONNX Int8 滑動窗口推論)
# =====================================================================
class NeuralBoundaryTagger:
    _instance = None
    _tokenizer = None
    _ort_session = None
    _pt_model = None
    _use_onnx = False
    _is_available = False
    _id2label = None
    _o_label_id = 0

    def _predict_single_chunk(self, text: str):
        return self._predict_sliding_window(text)

    @classmethod
    def get_instance(cls, model_path: Optional[Union[str, Path]] = None):
        if cls._instance is None:
            cls._instance = cls()
            jieba.initialize()
            _ = list(pseg.cut("系統預熱詞性標註模型"))

            resolved_dir = resolve_tagger_model_dir(model_path)
            if resolved_dir is not None:
                int8_onnx = resolved_dir / "model_int8.onnx"
                fp32_onnx = resolved_dir / "model.onnx"

                try:
                    from transformers import AutoConfig, AutoTokenizer

                    cls._tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
                    cfg = AutoConfig.from_pretrained(str(resolved_dir))
                    cls._id2label = cfg.id2label

                    for k, v in cls._id2label.items():
                        if v == "O":
                            cls._o_label_id = int(k)
                            break

                    if int8_onnx.exists() or fp32_onnx.exists():
                        import onnxruntime as ort

                        target_onnx = int8_onnx if int8_onnx.exists() else fp32_onnx
                        sess_opts = ort.SessionOptions()
                        sess_opts.intra_op_num_threads = 4
                        sess_opts.graph_optimization_level = (
                            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        )

                        cls._ort_session = ort.InferenceSession(
                            str(target_onnx),
                            sess_options=sess_opts,
                            providers=["CPUExecutionProvider"],
                        )
                        cls._use_onnx = True
                        cls._is_available = True
                        cls._instance._predict_single_chunk("warmup")
                        print(
                            f"[+] 成功掛載共享主幹 ONNX Runtime ({target_onnx.name}) 至 CPU (0 MB VRAM)"
                        )
                    else:
                        from transformers import AutoModelForTokenClassification

                        cls._pt_model = (
                            AutoModelForTokenClassification.from_pretrained(str(resolved_dir))
                        )
                        cls._pt_model.to(torch.device("cpu"))
                        cls._pt_model.eval()
                        cls._use_onnx = False
                        cls._is_available = True
                        cls._instance._predict_single_chunk("warmup")
                        print("[+] 成功掛載 PyTorch 模型至 CPU")

                except Exception as e:
                    print(f"[!] 模型載入失敗，降級為啟發式: {e}")
                    cls._is_available = False
            else:
                cls._is_available = False

        return cls._instance

    @property
    def is_available(self) -> bool:
        return self._is_available

    def _predict_sliding_window(
        self, text: str, window_size: int = 512, stride: int = 256
    ) -> Tuple[List[str], List[float]]:
        """動態滑動窗口推論，支援任意長度提示詞"""
        m = len(text)
        if not text.strip():
            return ["O"] * m, [0.175] * m

        full_enc = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_tensors="np" if self._use_onnx else "pt",
        )

        full_ids = full_enc["input_ids"][0].tolist()
        offset_mapping = (
            full_enc["offset_mapping"][0]
            if self._use_onnx
            else full_enc["offset_mapping"][0].tolist()
        )
        total_tokens = len(full_ids)

        if total_tokens == 0:
            return ["O"] * m, [0.175] * m

        cls_id = self._tokenizer.cls_token_id or 101
        sep_id = self._tokenizer.sep_token_id or 102
        max_content_len = window_size - 2

        windows = []
        for s in range(0, total_tokens, stride):
            e = min(s + max_content_len, total_tokens)
            windows.append((s, e))
            if e == total_tokens:
                break

        num_labels = len(self._id2label)
        global_logits = np.zeros((total_tokens, num_labels), dtype=np.float32)
        global_counts = np.zeros((total_tokens, 1), dtype=np.float32)

        for s, e in windows:
            w_tokens = full_ids[s:e]
            w_len = len(w_tokens)
            input_ids = [cls_id] + w_tokens + [sep_id]
            attn_mask = [1] * len(input_ids)

            if self._use_onnx:
                ort_inputs = {
                    "input_ids": np.array([input_ids], dtype=np.int64),
                    "attention_mask": np.array([attn_mask], dtype=np.int64),
                }
                if "token_type_ids" in [inp.name for inp in self._ort_session.get_inputs()]:
                    ort_inputs["token_type_ids"] = np.zeros(
                        (1, len(input_ids)), dtype=np.int64
                    )

                logits = self._ort_session.run(None, ort_inputs)[0][0]
                content_logits = logits[1 : 1 + w_len, :]
            else:
                with torch.no_grad():
                    t_ids = torch.tensor([input_ids], dtype=torch.long)
                    t_mask = torch.tensor([attn_mask], dtype=torch.long)
                    out = self._pt_model(input_ids=t_ids, attention_mask=t_mask)
                    content_logits = out.logits[0, 1 : 1 + w_len, :].cpu().numpy()

            global_logits[s:e] += content_logits
            global_counts[s:e] += 1.0

        avg_logits = global_logits / np.maximum(global_counts, 1.0)
        preds = np.argmax(avg_logits, axis=-1)

        shifted = avg_logits - np.max(avg_logits, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        # 結構邊界顯著度 (Structural Boundary Salience): S_neural = 1 - P(O)
        # 量化每個 Token 偏向結構化語法 (CODE / SCHEMA / DATA) 之邊界機率，用於保護混入散文中的參數、鍵值與代碼片段
        token_salience = 1.0 - probs[:, self._o_label_id]

        char_tags = ["O"] * m
        char_salience = [0.175] * m

        for (tok_start, tok_end), pred_id, sal in zip(
            offset_mapping, preds, token_salience
        ):
            if tok_start == tok_end:
                continue
            pid = int(pred_id)
            raw_lbl = self._id2label.get(pid, self._id2label.get(str(pid), "O"))
            clean_lbl = (
                "O" if raw_lbl == "O" else raw_lbl.replace("B-", "").replace("I-", "")
            )
            sal_val = float(sal)
            end_clamp = min(tok_end, m)
            for i in range(tok_start, end_clamp):
                char_tags[i] = clean_lbl
                char_salience[i] = sal_val

        return char_tags, char_salience

    def predict_char_tags_and_salience(
        self, text: str, max_chunk_chars: int = 850
    ) -> Tuple[List[str], List[float]]:
        n = len(text)
        if not self._is_available or not text.strip():
            return ["O"] * n, [0.175] * n

        if not re.search(
            r"(?:def\s+|class\s+|import\s+|return\b|[=\{\}\[\]_<>|])", text
        ):
            return ["O"] * n, [0.175] * n

        return self._predict_sliding_window(text)

    def predict_char_tags(self, text: str) -> List[str]:
        tags, _ = self.predict_char_tags_and_salience(text)
        return tags


# =====================================================================
# 2. 多格式前端狀態機 (Markdown 表格 / 裸 CSV 表格 / 裸 YAML 探測器)
# =====================================================================
class MarkdownTableDetector:
    @classmethod
    def is_separator_line(cls, line: str) -> bool:
        s = line.strip()
        if not s or "|" not in s or "-" not in s:
            return False
        leftover = re.sub(r"[\|\-:\s]", "", s)
        return len(leftover) == 0

    @classmethod
    def parse_table_lines(
        cls, lines: List[str]
    ) -> Optional[Tuple[int, List[Dict[str, Any]]]]:
        if len(lines) < 2:
            return None

        header_line = lines[0].strip()
        sep_line = lines[1].strip()

        if "|" in header_line and cls.is_separator_line(sep_line):
            def split_cells(line: str) -> List[str]:
                content = line.strip()
                if content.startswith("|"):
                    content = content[1:]
                if content.endswith("|"):
                    content = content[:-1]
                return [c.strip() for c in content.split("|")]

            headers = split_cells(header_line)
            if not headers or len(headers) < 2:
                return None

            rows_data = []
            consumed = 2
            for line in lines[2:]:
                s_line = line.strip()
                if not s_line or "|" not in s_line:
                    break
                cells = split_cells(s_line)
                row_dict = {
                    h: (cells[idx] if idx < len(cells) else "")
                    for idx, h in enumerate(headers)
                }
                rows_data.append(row_dict)
                consumed += 1

            if rows_data:
                return consumed, rows_data

        comma_count = header_line.count(",")
        if (
            comma_count >= 3
            and "。" not in header_line
            and "；" not in header_line
            and not header_line.startswith(("{", "[", "#", "//", "def ", "print("))
        ):
            headers = [c.strip() for c in header_line.split(",")]
            rows_data = []
            consumed = 1
            for line in lines[1:]:
                s_line = line.strip()
                if not s_line or s_line.count(",") != comma_count or "。" in s_line:
                    break
                cells = [c.strip() for c in s_line.split(",")]
                row_dict = {
                    h: (cells[idx] if idx < len(cells) else "")
                    for idx, h in enumerate(headers)
                }
                rows_data.append(row_dict)
                consumed += 1

            if len(rows_data) >= 2:
                return consumed, rows_data

        return None


class BareYamlDetector:
    YAML_START_KEY = re.compile(
        r"^(?:name|function|openapi|swagger|parameters|input_schema|properties|apiVersion|kind|services)\s*:\s*(?:.+)?$"
    )
    YAML_LINE_PATTERN = re.compile(
        r"^(?:\s*[a-zA-Z_][\w\-]*\s*:\s*.*|\s*-\s+.+)$"
    )

    @classmethod
    def parse_yaml_lines(
        cls, lines: List[str]
    ) -> Optional[Tuple[int, Union[Dict, List]]]:
        if len(lines) < 4:
            return None

        first_line = lines[0].strip()
        if not cls.YAML_START_KEY.match(first_line):
            return None

        consumed = 0
        yaml_lines = []
        for line in lines:
            s = line.strip()
            if not s:
                break
            if s.startswith(("【", "===", "---", "#", "//", "{", "[")):
                break
            if cls.YAML_LINE_PATTERN.match(line):
                yaml_lines.append(line)
                consumed += 1
            else:
                break

        if consumed < 4:
            return None

        raw_yaml = "".join(yaml_lines)
        try:
            parsed = yaml.safe_load(raw_yaml)
            if isinstance(parsed, dict) and len(parsed) >= 2:
                return consumed, parsed
        except Exception:
            pass

        return None


# =====================================================================
# 3. 拓撲分流器與結構化壓縮器 (TypeScript Schema & 1NF CSV / Compact JSON)
# =====================================================================
class TopologicalSchemaDetector:
    STANDARD_PRIMITIVE_TYPES = {
        "string", "number", "integer", "boolean", "array", "object", "null",
    }

    @classmethod
    def is_schema(cls, data: Any) -> bool:
        if isinstance(data, list):
            if len(data) == 0:
                return False
            sample = data[:3]
            return all(isinstance(item, dict) and cls.is_schema(item) for item in sample)

        if not isinstance(data, dict):
            return False

        if any(k in data for k in ("$schema", "$ref", "$defs", "definitions")):
            return True
        if "input_schema" in data or "parameters" in data or "function" in data:
            return True

        schema_score = 0
        if "type" in data:
            val = data["type"]
            if isinstance(val, str) and val in cls.STANDARD_PRIMITIVE_TYPES:
                schema_score += 2
        if "properties" in data and isinstance(data["properties"], dict):
            schema_score += 3
        if "required" in data and isinstance(data["required"], list):
            schema_score += 1
        return schema_score >= 3


class StructuralCompressors:
    EXAMPLE_PAREN_PREFIX = re.compile(
        r"^\s*(?:如|例如|例|比如|譬如|範例|e\.?g\.?|for example)\b",
        re.IGNORECASE,
    )
    NUMERIC_OR_CONSTRAINT_PAREN = re.compile(
        r"(?:\d|%|[><=~±]|至|到)"
    )
    # 僅在緊接中文字元後出現長串外文括號時視為對照翻譯予以精簡，不影響純英文規範
    CELL_FOREIGN_EXPANSION_PAREN = re.compile(
        r"(?<=[\u4e00-\u9fff])\s*[\(（]\s*[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s\-\'’]{8,}[\)）]"
    )

    @classmethod
    def _compact_comment(cls, desc: str) -> str:
        if not desc:
            return ""

        def _filter_paren(match: re.Match) -> str:
            inner = match.group(1).strip()
            if not inner:
                return ""
            if cls.EXAMPLE_PAREN_PREFIX.match(inner):
                return ""
            if cls.NUMERIC_OR_CONSTRAINT_PAREN.search(inner):
                compact_inner = re.sub(r"\s*(?:至|到)\s*", "~", inner)
                compact_inner = re.sub(r"\s+", "", compact_inner)
                return f"({compact_inner})"
            return f"({inner})"

        c = re.sub(r"\s*[\(（]([^\)）]*)[\)）]", _filter_paren, desc)
        c = re.sub(r"允許之|允許|是否|之|的", "", c).strip()
        return re.sub(r"\s+", " ", c)

    @classmethod
    def _extract_schema_constraints(cls, spec: Dict[str, Any]) -> str:
        if not isinstance(spec, dict):
            return ""
        parts = []
        low = spec.get("minimum", spec.get("exclusiveMinimum"))
        high = spec.get("maximum", spec.get("exclusiveMaximum"))
        if low is not None and high is not None:
            parts.append(f"{low}~{high}")
        elif low is not None:
            parts.append(f">={low}")
        elif high is not None:
            parts.append(f"<={high}")

        if "default" in spec:
            parts.append(f"default:{spec['default']}")
        return f"({','.join(parts)})" if parts else ""

    @classmethod
    def _format_properties_inline(
        cls, properties: Dict[str, Any], required_set: set
    ) -> str:
        args = []
        for prop_name, prop_spec in properties.items():
            opt = "" if prop_name in required_set else "?"
            t_str = cls._resolve_type(prop_spec)
            raw_p_desc = (
                prop_spec.get("description", "").strip()
                if isinstance(prop_spec, dict)
                else ""
            )
            p_desc = cls._compact_comment(raw_p_desc)
            extra_constraint = cls._extract_schema_constraints(prop_spec)
            if extra_constraint and extra_constraint not in p_desc:
                p_desc = f"{p_desc}{extra_constraint}"
            comment = f" /*{p_desc}*/" if p_desc else ""
            args.append(f"{prop_name}{opt}:{t_str}{comment}")
        return ", ".join(args)

    @classmethod
    def _resolve_type(cls, spec: Dict[str, Any]) -> str:
        if not isinstance(spec, dict):
            return "any"
        if "enum" in spec and isinstance(spec["enum"], list):
            return "|".join(
                [f'"{v}"' if isinstance(v, str) else str(v) for v in spec["enum"]]
            )
        t = spec.get("type", "any")
        if t == "string":
            return "string"
        if t in ("integer", "number"):
            return "number"
        if t == "boolean":
            return "boolean"
        if t == "array":
            return f"{cls._resolve_type(spec.get('items', {}))}[]"
        if t == "object":
            sub_props = spec.get("properties")
            if isinstance(sub_props, dict) and sub_props:
                sub_req = set(spec.get("required", []))
                return f"{{{cls._format_properties_inline(sub_props, sub_req)}}}"
            return "Record<string,any>"
        return "any"

    @classmethod
    def schema_to_typescript(
        cls, schema_obj: Union[Dict[str, Any], List[Dict[str, Any]]]
    ) -> str:
        if isinstance(schema_obj, list):
            return "\n".join([cls.schema_to_typescript(item) for item in schema_obj])
        if not isinstance(schema_obj, dict):
            return str(schema_obj)

        func_node = schema_obj.get("function", schema_obj)
        func_name = func_node.get("name", "SchemaContract")
        desc = cls._compact_comment(func_node.get("description", "").strip())
        params = func_node.get("parameters", func_node.get("input_schema", func_node))
        properties = params.get("properties", {}) if isinstance(params, dict) else {}
        required = set(params.get("required", [])) if isinstance(params, dict) else set()

        args_str = (
            cls._format_properties_inline(properties, required)
            if isinstance(properties, dict)
            else ""
        )
        sig = f"{func_name}(args:{{{args_str}}})"
        return f"// {desc}\n{sig}" if desc else sig

    @classmethod
    def _clean_cell_value(cls, val: Any) -> Any:
        if not isinstance(val, str):
            return val
        s = cls.CELL_FOREIGN_EXPANSION_PAREN.sub("", val)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @classmethod
    def is_flat_record_list(cls, data_obj: Any) -> bool:
        """通用 1NF 判斷：僅在所有欄位皆為純量 (Primitive) 之同構字典陣列時轉為 CSV"""
        if not (isinstance(data_obj, list) and len(data_obj) > 0 and all(isinstance(r, dict) for r in data_obj)):
            return False
        first_keys = set(data_obj[0].keys())
        if not first_keys:
            return False
        for row in data_obj:
            if set(row.keys()) != first_keys:
                return False
            for v in row.values():
                if isinstance(v, (dict, list)):
                    return False
        return True

    @classmethod
    def data_to_csv_or_compact(cls, data_obj: Union[List, Dict]) -> str:
        if cls.is_flat_record_list(data_obj):
            keys = [cls._clean_cell_value(k) for k in data_obj[0].keys()]
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            for row in data_obj:
                cleaned_row = {
                    cls._clean_cell_value(k): cls._clean_cell_value(v)
                    for k, v in row.items()
                }
                writer.writerow(cleaned_row)
            return output.getvalue().strip()
        return json.dumps(data_obj, ensure_ascii=False, separators=(",", ":"))


# =====================================================================
# 4. 通用事實錨定與雙語詞性先驗混合剪枝器 (零領域硬編碼)
# =====================================================================
class NarrativeDataProtector:
    # 通用原子保護錨點：內嵌代碼 (`...`)、數值/單位/區間、時間、snake_case 與大寫代號、英文否定縮寫、RFC 2119 規範詞
    FACT_ANCHOR_PATTERN = re.compile(
        r"(?:"
        r"`[^`\n]+`"
        r"|[><=~±]?\s*[+-]?\d+(?:\.\d+)?(?:\s*[-~]\s*\d+(?:\.\d+)?)?(?:\s*[a-zA-Z%°℃/µμΩ$€¥]{1,8}|[\u4e00-\u9fa5]{1,2})?"
        r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
        r"|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"
        r"|\b[A-Za-z]+n['’]t\b"
        r"|(?<![A-Za-z0-9_])[A-Z]{1,6}[-_][A-Za-z0-9_-]+(?![A-Za-z0-9_])"
        r"|(?<![A-Za-z0-9_])(?:MUST|MUST\s+NOT|REQUIRED|SHALL|SHALL\s+NOT|SHOULD|SHOULD\s+NOT)(?![A-Za-z0-9_])"
        r")",
        re.IGNORECASE,
    )

    ENUM_PREFIX_PATTERN = re.compile(
        r"^(\s*(?:[\(（][一二三四五六七八九十\d]+[\)）]|[一二三四五六七八九十]+[、．.]|\d+[、．.)]|[-*•]+)\s+)"
    )

    REDUNDANT_FOREIGN_PAREN_PATTERN = re.compile(
        r"(?<=[\u4e00-\u9fff])\s*[\(（]\s*[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s\-\'’]{8,}[\)）]"
    )

    POS_TIER_1_FLAGS = {"m", "CD", "nr", "ns", "nt", "nz", "NNP", "NNPS", "MD"}
    POS_TIER_2_FLAGS = {
        "n", "NN", "NNS", "vn", "an", "v", "vd", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ",
        "a", "ad", "b", "z", "JJ", "JJR", "JJS", "q", "f", "s", "i", "l", "t",
    }
    POS_TIER_3_FLAGS = {"d", "RB", "RBR", "RBS", "p", "IN", "c", "CC", "r", "PRP", "PRP$"}
    POS_TIER_4_FLAGS = {"uj", "ul", "uv", "ud", "uz", "ug", "DT", "RP", "TO", "y", "e", "o", "x", "w"}

    TRUE_ZERO_PARTICLES = {
        "的", "之", "地", "了", "著", "嗎", "呢", "吧", "啊", "呀", "啦", "喔", "哦", "囉", "唄",
        "the", "a", "an",
    }

    # 第三級英文純語法填充詞 (權重 w_t3 = 0.20)：僅剔除純繫動詞、並列連詞與空泛程度副詞，完整保留時序、條件與介詞短語
    ENG_TIER_3_FUNCTION_WORDS = {
        "as", "and", "so",
        "very", "also", "just", "really", "quite",
        "furthermore", "moreover", "here", "there",
        "is", "are", "was", "were", "be", "been", "being",
    }

    # 通用中文虛詞與指代填充詞 (已移除所有特定領域/校務詞彙)
    FILLER_STOP_WORDS = {
        "這", "那", "此", "其", "該", "之", "的", "地", "了", "正", "已", "已經",
        "很", "太", "挺", "剛", "才", "就", "都", "也", "還", "又", "再", "被", "把",
        "將", "向", "往", "從", "自", "對", "於", "為", "以", "和", "跟",
        "相關", "辦理", "進行", "針對", "經由", "部分", "其他", "以及", "並且",
        "其中", "之一", "者",
    }

    NEGATION_ROOT_CHARS = ("不", "未", "無", "非", "勿", "莫", "沒", "免", "禁", "否")
    ENG_NEGATION_WORDS = {
        "not", "no", "never", "n't", "none", "without", "neither", "nor", "cannot",
        "don't", "can't", "isn't", "aren't", "wasn't", "weren't", "doesn't", "didn't",
        "won't", "wouldn't", "shouldn't", "couldn't", "mustn't",
    }

    # 通用中文規範與數值邏輯算子
    NORMATIVE_AND_LOGICAL_TOKENS = {
        "以上", "以下", "以內", "以外", "未達", "超過", "至少", "更高", "最高", "最低",
        "不得", "應", "須", "得", "得以", "可", "由", "同", "亦", "另", "各", "更", "最", "或", "但", "惟",
    }

    @staticmethod
    def _extract_leading_indent(line: str) -> str:
        """通用文件 AST 縮排提取器：將 Tab 標準化為 2 空白，並保留 2 的倍數行首縮排 (上限 8 空白)"""
        raw_ws = line[: len(line) - len(line.lstrip(" \t"))].replace("\t", "  ")
        level = min(len(raw_ws) // 2, 4)
        return "  " * level

    @classmethod
    def _get_pos_weight(
        cls,
        word: str,
        flag: str,
        pos_weights: Optional[Tuple[float, float, float, float]] = None,
    ) -> float:
        w_t1, w_t2, w_t3, w_t4 = pos_weights or GLOBAL_POS_WEIGHTS
        w_low = word.lower()

        # 1. 否定詞強制最高權重 w_t1 (1.00)
        if w_low in cls.ENG_NEGATION_WORDS or any(c in word for c in cls.NEGATION_ROOT_CHARS):
            return w_t1

        # 2. 冠詞與結構助詞強制對應第四級權重 w_t4 (0.00)
        if w_low in cls.TRUE_ZERO_PARTICLES:
            return w_t4

        # 3. 英文與數字代號分級
        if re.match(r"^[a-zA-Z0-9_']+$", word):
            if any(ch.isdigit() or ch.isupper() or ch == "_" for ch in word) or (len(word) <= 2 and word.isupper()):
                return w_t1
            if w_low in cls.ENG_TIER_3_FUNCTION_WORDS:
                return w_t3
            return w_t2

        # 4. 通用中文規範邏輯詞與填充詞
        if w_low in cls.NORMATIVE_AND_LOGICAL_TOKENS:
            return min(w_t1, w_t2 + 0.05)
        if w_low in cls.FILLER_STOP_WORDS:
            return max(w_t4, min(w_t3 * 0.5, 0.15))

        # 5. 依據詞性標籤映射至四級權重
        if flag in cls.POS_TIER_1_FLAGS or flag[:1] in cls.POS_TIER_1_FLAGS:
            raw_weight = w_t1
        elif flag in cls.POS_TIER_2_FLAGS or flag[:1] in cls.POS_TIER_2_FLAGS:
            raw_weight = w_t2
        elif flag in cls.POS_TIER_3_FLAGS or flag[:1] in cls.POS_TIER_3_FLAGS:
            raw_weight = w_t3
        elif flag in cls.POS_TIER_4_FLAGS or flag[:1] in cls.POS_TIER_4_FLAGS:
            raw_weight = w_t4
        else:
            raw_weight = w_t2

        if raw_weight == w_t4:
            if not any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in word):
                return w_t4
            return w_t2

        if raw_weight == w_t3 and len(word) == 1 and "\u4e00" <= word <= "\u9fff":
            if word not in cls.FILLER_STOP_WORDS:
                return w_t2

        return raw_weight

    @staticmethod
    def _sub_with_salience(
        pattern: Union[str, re.Pattern],
        repl: str,
        text: str,
        sal: Optional[List[float]],
    ) -> Tuple[str, Optional[List[float]]]:
        """Regex substitution that preserves exact 1-to-1 per-character salience alignment."""
        compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
        if sal is None:
            return compiled.sub(repl, text), None

        out_parts: List[str] = []
        out_sal: List[float] = []
        last = 0
        for m in compiled.finditer(text):
            s, e = m.start(), m.end()
            if s > last:
                out_parts.append(text[last:s])
                out_sal.extend(sal[last:s])
            if repl:
                span_sal = sal[s:e]
                avg_v = (sum(span_sal) / len(span_sal)) if span_sal else 0.175
                out_parts.append(repl)
                out_sal.extend([avg_v] * len(repl))
            last = e
        if last < len(text):
            out_parts.append(text[last:])
            out_sal.extend(sal[last:])
        return "".join(out_parts), out_sal

    @classmethod
    def _preprocess_document_redundancy_with_salience(
        cls,
        text: str,
        char_salience: Optional[List[float]] = None,
    ) -> Tuple[str, Optional[List[float]]]:
        """通用文本預清理（同步維護字元級結構顯著度對齊，杜絕退化為單一平均值）。"""
        sal: Optional[List[float]] = None
        if char_salience is not None and len(char_salience) == len(text):
            sal = list(char_salience)

        text, sal = cls._sub_with_salience(cls.REDUNDANT_FOREIGN_PAREN_PATTERN, "", text, sal)

        abbr_map: List[Tuple[str, str]] = []
        for m in re.finditer(
            r"「([^」]{6,30})」\s*[\(（]以下簡稱([^\)）]{1,8})[\)）]", text
        ):
            full_name, short_name = m.group(1).strip(), m.group(2).strip()
            if full_name and short_name and full_name != short_name:
                abbr_map.append((full_name, short_name))

        text, sal = cls._sub_with_salience(r"\s*[\(（]以下簡稱[^\)）]+[\)）]\s*", "", text, sal)

        for full_name, short_name in abbr_map:
            first_pos = text.find(full_name)
            if first_pos != -1:
                after_first = first_pos + len(full_name)
                if full_name in text[after_first:]:
                    tail_text, tail_sal = cls._sub_with_salience(
                        re.escape(full_name),
                        short_name,
                        text[after_first:],
                        sal[after_first:] if sal is not None else None,
                    )
                    text = text[:after_first] + tail_text
                    if sal is not None and tail_sal is not None:
                        sal = sal[:after_first] + tail_sal

        raw_lines = text.splitlines(keepends=True)
        filtered_lines: List[str] = []
        filtered_sals: Optional[List[List[float]]] = [] if sal is not None else None

        cur_offset = 0
        for line in raw_lines:
            l_len = len(line)
            l_sal = sal[cur_offset : cur_offset + l_len] if sal is not None else None
            cur_offset += l_len

            indent_prefix = cls._extract_leading_indent(line)
            # 計算去除前後空白後的精準切片區間，完整保留字元對應分數
            l_stripped_start = len(line) - len(line.lstrip())
            l_stripped_end = len(line.rstrip())
            if l_stripped_start >= l_stripped_end:
                continue

            core_text = line[l_stripped_start:l_stripped_end]
            core_sal = l_sal[l_stripped_start:l_stripped_end] if l_sal is not None else None
            s_norm, s_norm_sal = cls._sub_with_salience(r"\s+", " ", core_text, core_sal)

            # 過濾純頁碼單行
            if not s_norm or re.match(r"^\d{1,2}$", s_norm):
                continue

            filtered_lines.append(indent_prefix + s_norm)
            if filtered_sals is not None and s_norm_sal is not None:
                filtered_sals.append([0.175] * len(indent_prefix) + s_norm_sal)

        joined_text = "\n".join(filtered_lines)
        if filtered_sals is None:
            return joined_text, None

        joined_sal: List[float] = []
        for idx, line_s in enumerate(filtered_sals):
            if idx > 0:
                joined_sal.append(0.175)
            joined_sal.extend(line_s)
        return joined_text, joined_sal

    @classmethod
    def _preprocess_document_redundancy(cls, text: str) -> str:
        """通用文本預清理：剔除中英對照冗餘翻譯括號、重複定義之簡稱並保留縮排結構"""
        cleaned, _ = cls._preprocess_document_redundancy_with_salience(text, None)
        return cleaned

    @staticmethod
    def _join_tokens_smart(tokens: List[str]) -> str:
        """通用雙語 Token 組裝：中文字間零空白、英數字詞間單空白、保護底線與縮寫撇號且不誤黏反引號"""
        if not tokens:
            return ""
        out = [tokens[0]]
        for idx in range(1, len(tokens)):
            tok = tokens[idx]
            prev = out[-1]
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            is_contraction_apostrophe = (
                (tok in ("'", "’") and re.search(r"[A-Za-z]$", prev) and re.match(r"^[A-Za-z]", nxt))
                or (prev in ("'", "’") and len(out) >= 2 and re.search(r"[A-Za-z]$", out[-2]) and re.match(r"^[A-Za-z]", tok))
            )
            if (
                prev.endswith(("_", "$"))
                or tok.startswith("_")
                or is_contraction_apostrophe
                or (tok == "." and prev.isdigit() and nxt.isdigit())
                or (prev.endswith(".") and len(prev) >= 2 and prev[:-1].isdigit() and tok.isdigit())
            ):
                out.append(tok)
            elif tok in (",", ";", ".", "!", "?", ":", ")", "]", "%"):
                if prev in (",", ";", ".") and tok in (",", ";", "."):
                    out[-1] = tok
                else:
                    out.append(tok)
            elif prev in (",", ";", ".", "!", "?", ":") and re.match(r"^[A-Za-z0-9\"'`(\[]", tok):
                out.append(" " + tok)
            elif (
                re.search(r"[A-Za-z0-9`'\"]$", prev)
                and re.match(r"^[A-Za-z0-9`'\"]", tok)
                and not (prev.isdigit() and tok.isdigit())
            ):
                out.append(" " + tok)
            else:
                out.append(tok)
        res = "".join(out).strip()
        res = re.sub(r"\.{2,}", ".", res)
        return re.sub(r"^[,;]+\s*|\s*[,;]+$", "", res).strip()

    @classmethod
    def _prune_clause_pos_salience(
        cls,
        clause: str,
        clause_salience: Optional[List[float]] = None,
        lam: Optional[float] = None,
        token_threshold: Optional[float] = None,
        clause_threshold: Optional[float] = None,
        has_fact_anchor: bool = False,
        pos_weights: Optional[Tuple[float, float, float, float]] = None,
    ) -> str:
        pw = pos_weights or GLOBAL_POS_WEIGHTS
        active_lam = GLOBAL_LAM if lam is None else lam
        active_tok_th = GLOBAL_TOKEN_THRESHOLD if token_threshold is None else token_threshold
        active_cls_th = GLOBAL_CLAUSE_THRESHOLD if clause_threshold is None else clause_threshold

        s = clause.strip()
        if not s:
            return ""

        enum_prefix = ""
        body_start_offset = 0
        m_enum = cls.ENUM_PREFIX_PATTERN.match(clause)
        if m_enum:
            raw_prefix = m_enum.group(1).strip()
            enum_prefix = f"{raw_prefix} " if re.match(r"^(?:[-*•]+|\d+[.)])$", raw_prefix) else raw_prefix
            body_start_offset = m_enum.end()
            clause_body = clause[body_start_offset:]
        else:
            clause_body = clause

        if not clause_body.strip():
            return enum_prefix.strip()

        anchor_char_mask = [False] * len(clause_body)
        if has_fact_anchor:
            for m in cls.FACT_ANCHOR_PATTERN.finditer(clause_body):
                for idx in range(m.start(), min(m.end(), len(clause_body))):
                    anchor_char_mask[idx] = True

        words_and_flags = list(pseg.cut(clause_body))
        if not words_and_flags:
            return enum_prefix.strip()

        kept_words = []
        token_scores = []
        has_high_value_entity = has_fact_anchor
        cur_pos = body_start_offset
        body_pos = 0
        total_len = len(clause)

        for word, flag in words_and_flags:
            w_len = len(word)
            w_start = cur_pos
            w_end = min(cur_pos + w_len, total_len)
            b_start = body_pos
            b_end = min(body_pos + w_len, len(clause_body))
            cur_pos += w_len
            body_pos += w_len

            if not word.strip():
                continue

            if word in (
                "(", ")", "[", "]", "（", "）", "「", "」", "、", "/", "-", "~",
                "：", ":", ",", ".", ";", "!", "?", "_", "'", "’", '"', "`",
                "%", "$", "=", "+", "<", ">", "&",
            ):
                kept_words.append(word)
                continue
            if flag in ("w", "x") and not any(
                "\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in word
            ):
                continue

            if any(anchor_char_mask[b_start:b_end]):
                kept_words.append(word)
                token_scores.append(1.00)
                continue

            if clause_salience and len(clause_salience) >= w_end and w_len > 0:
                span_sal = clause_salience[w_start:w_end]
                s_neural = sum(span_sal) / len(span_sal)
            else:
                s_neural = 0.175

            w_pos = cls._get_pos_weight(word, flag, pos_weights=pw)
            if (
                flag in ("nr", "ns", "nt", "nz", "m", "NNP", "NNPS", "CD")
                or any(ch.isdigit() or ch.isupper() for ch in word)
                or any(c in word for c in cls.NEGATION_ROOT_CHARS)
                or word.lower() in cls.ENG_NEGATION_WORDS
            ):
                has_high_value_entity = True

            importance = active_lam * s_neural + (1.0 - active_lam) * w_pos
            token_scores.append(importance)

            if importance >= active_tok_th:
                kept_words.append(word)

        if not kept_words or not token_scores:
            return ""

        avg_clause_score = sum(token_scores) / len(token_scores)
        is_major_article = bool(re.match(r"^[一二三四五六七八九十\d]+[、．.)]", enum_prefix.strip()))

        if not has_high_value_entity and not is_major_article:
            if avg_clause_score < active_cls_th:
                return ""
            if len(s) <= 12 and s.endswith((":", "：")):
                return ""

        body_res = cls._join_tokens_smart(kept_words)
        body_res = re.sub(r"[\(（][\)）]|「」|^、+|、+$", "", body_res)
        body_res = re.sub(r"、{2,}", "、", body_res)
        return f"{enum_prefix}{body_res}" if body_res else ""

    @classmethod
    def _unwrap_hard_line_breaks(
        cls,
        text: str,
        char_salience: Optional[List[float]] = None,
    ) -> Tuple[List[str], Optional[List[List[float]]]]:
        raw_lines = text.splitlines(keepends=True)
        if not raw_lines:
            return [], None

        merged_lines: List[str] = []
        merged_sals: Optional[List[List[float]]] = (
            [] if char_salience is not None else None
        )

        cur_offset = 0
        sentence_end_punct = ("。", "！", "？", "；", "：", ":", "】", "）", ")", ".", "!", "?")
        new_block_start = re.compile(
            r"^(?:[\(（]?[一二三四五六七八九十\d]+[、．.\)）]|【|#|-|\*|•|\||註\s*\d+)"
        )

        for line in raw_lines:
            l_len = len(line)
            l_sal = (
                char_salience[cur_offset : cur_offset + l_len]
                if char_salience is not None
                else None
            )
            cur_offset += l_len
            stripped = line.strip()

            if not merged_lines:
                merged_lines.append(line)
                if merged_sals is not None and l_sal is not None:
                    merged_sals.append(list(l_sal))
                continue

            prev_line = merged_lines[-1]
            prev_stripped = prev_line.strip()
            prev_indent = cls._extract_leading_indent(prev_line)
            curr_indent = cls._extract_leading_indent(line)

            # 不同縮排層級代表不同文件階層，不跨層合併
            if prev_indent != curr_indent:
                merged_lines.append(line)
                if merged_sals is not None and l_sal is not None:
                    merged_sals.append(list(l_sal))
                continue

            # 獨立短標題行 (<= 48 字元且無句末標點) 不與下一行合併
            is_standalone_heading = (
                len(prev_stripped) <= 48
                and not prev_stripped.endswith(sentence_end_punct)
                and not new_block_start.match(prev_stripped)
                and bool(re.match(r"^[A-Z\u4e00-\u9fff]", prev_stripped))
            )
            if is_standalone_heading:
                merged_lines.append(line)
                if merged_sals is not None and l_sal is not None:
                    merged_sals.append(list(l_sal))
                continue

            is_broken_word = (
                1 <= len(prev_stripped) <= 6
                and 1 <= len(stripped) <= 6
                and not new_block_start.match(stripped)
            )
            is_prev_incomplete = (
                bool(prev_stripped)
                and (len(prev_stripped) >= 10 or is_broken_word)
                and not prev_stripped.endswith(sentence_end_punct)
                and not prev_stripped.startswith(("【", "#"))
                and "|" not in prev_stripped
            )
            is_curr_continuation = (
                bool(stripped)
                and not new_block_start.match(stripped)
                and "|" not in stripped
            )

            if is_prev_incomplete and is_curr_continuation:
                prev_no_nl = merged_lines[-1].rstrip("\r\n ")
                trim_len = len(merged_lines[-1]) - len(prev_no_nl)
                next_clean = line.lstrip()
                sep = (
                    ""
                    if (
                        re.search(r"[\u4e00-\u9fff]$", prev_no_nl)
                        and re.match(r"^[\u4e00-\u9fff]", next_clean)
                    )
                    else " "
                )
                merged_lines[-1] = prev_no_nl + sep + next_clean
                if merged_sals is not None and l_sal is not None:
                    if trim_len > 0:
                        merged_sals[-1] = merged_sals[-1][:-trim_len]
                    if sep:
                        merged_sals[-1].append(0.175)
                    lstrip_diff = len(line) - len(next_clean)
                    merged_sals[-1].extend(l_sal[lstrip_diff:])
            else:
                merged_lines.append(line)
                if merged_sals is not None and l_sal is not None:
                    merged_sals.append(list(l_sal))

        return merged_lines, merged_sals

    @classmethod
    def apply_safeguard(
        cls,
        text: str,
        mode: str = "clause_anchor",
        char_salience: Optional[List[float]] = None,
        pos_weights: Optional[Tuple[float, float, float, float]] = None,
    ) -> str:
        pw = pos_weights or GLOBAL_POS_WEIGHTS
        if mode != "clause_anchor" or not text.strip():
            return text

        pre_cleaned, aligned_sal = cls._preprocess_document_redundancy_with_salience(
            text, char_salience
        )
        # 安全保底：僅在外部傳入已失配長度之自訂 salience 時才退回均值
        if aligned_sal is None and char_salience is not None and len(char_salience) > 0:
            mean_sal = sum(char_salience) / len(char_salience)
            aligned_sal = [mean_sal] * len(pre_cleaned)

        lines, line_sals = cls._unwrap_hard_line_breaks(pre_cleaned, aligned_sal)
        cleaned_lines = []

        for l_idx, line in enumerate(lines):
            indent_prefix = cls._extract_leading_indent(line)
            stripped = line.strip()
            l_sal = line_sals[l_idx] if (line_sals is not None and l_idx < len(line_sals)) else None
            orig_ended_with_period = stripped.endswith("。")
            orig_ended_with_eng_dot = stripped.endswith(".")

            if stripped and len(re.sub(r"[=\-\*_~]", "", stripped)) == 0:
                continue

            if stripped.startswith("【") and stripped.endswith("】"):
                inner_title = stripped[1:-1]
                compact_inner = (
                    cls._prune_clause_pos_salience(
                        inner_title,
                        None,
                        lam=GLOBAL_LAM,
                        token_threshold=GLOBAL_TOKEN_THRESHOLD,
                        clause_threshold=GLOBAL_CLAUSE_THRESHOLD,
                        pos_weights=pw,
                    )
                    or inner_title
                )
                cleaned_lines.append(f"{indent_prefix}【{compact_inner}】\n")
                continue

            if not stripped or stripped.startswith("#"):
                cleaned_lines.append(line)
                continue

            parts = re.split(r"([，。；！？\n])", line)
            recon = []
            cur_char_idx = 0

            for i in range(0, len(parts), 2):
                c = parts[i]
                d = parts[i + 1] if i + 1 < len(parts) else ""
                c_sal = l_sal[cur_char_idx : cur_char_idx + len(c)] if l_sal is not None else None
                cur_char_idx += len(c) + len(d)

                if not c.strip():
                    if d == "\n" and recon:
                        recon.append(d)
                    continue

                has_anchor = bool(cls.FACT_ANCHOR_PATTERN.search(c))
                comp_c = cls._prune_clause_pos_salience(
                    c,
                    c_sal,
                    lam=GLOBAL_LAM,
                    token_threshold=GLOBAL_TOKEN_THRESHOLD,
                    clause_threshold=GLOBAL_CLAUSE_THRESHOLD,
                    has_fact_anchor=has_anchor,
                    pos_weights=pw,
                )
                if comp_c:
                    recon.append(comp_c + d)

            reconstructed_line = "".join(recon).strip()
            reconstructed_line = re.sub(r"^[，。；！？]+", "", reconstructed_line)
            reconstructed_line = re.sub(
                r"[，、；]+([：。！？])", r"\1", reconstructed_line
            )
            reconstructed_line = re.sub(r"，+", "，", reconstructed_line).strip()
            if orig_ended_with_period and reconstructed_line.endswith(("，", "；", "、")):
                reconstructed_line = reconstructed_line[:-1] + "。"
            elif orig_ended_with_eng_dot and not reconstructed_line.endswith((".", "!", "?", ":", "。")):
                reconstructed_line = reconstructed_line + "."
            if reconstructed_line:
                cleaned_lines.append(f"{indent_prefix}{reconstructed_line}\n")

        return "".join(cleaned_lines)


# =====================================================================
# 5. 區塊解構器与主壓縮入口
# =====================================================================
CODE_LINE_REGEX = re.compile(
    r"^\s*(?:def\s+|class\s+|import\s+|from\s+|return\b|if\s+|elif\s+|else\s*:|for\s+|while\s+|try\s*:|except\b|print\(|@[a-zA-Z_]|[a-zA-Z_]\w*\s*=)"
)


def _is_decorative_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) >= 3 and len(re.sub(r"[=\-\*_~]", "", s)) == 0


def _scan_balanced_json(text: str, start_idx: int) -> Optional[int]:
    opener = text[start_idx]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escape = False
    i = start_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return None


def _is_standalone_json_start(text: str, idx: int) -> bool:
    line_start = text.rfind("\n", 0, idx) + 1
    prefix = text[line_start:idx].strip()
    if not prefix or prefix.endswith("："):
        return True
    return False


def _find_unclosed_code_block_end(text: str, start_after_fence: int) -> int:
    n = len(text)
    pos = start_after_fence
    while pos < n:
        next_nl = text.find("\n", pos)
        if next_nl == -1:
            line = text[pos:]
            next_pos = n
        else:
            line = text[pos : next_nl + 1]
            next_pos = next_nl + 1

        stripped = line.strip()
        if not stripped:
            pos = next_pos
            continue

        if stripped.startswith("【") or _is_decorative_line(stripped):
            return pos

        if (
            line.startswith((" ", "\t"))
            or stripped.startswith("#")
            or CODE_LINE_REGEX.match(line)
        ):
            pos = next_pos
            continue

        return pos

    return n


def _try_recover_structured_payload(
    raw_chunk: str,
    expected_type: BlockType,
) -> Optional[Union[Dict[str, Any], List[Any]]]:
    """Lightweight recovery for non-standard / semi-structured SCHEMA or DATA spans
    flagged by the ONNX boundary tagger after deterministic parsers skipped them.

    Handles:
      1. Valid JSON embedded with surrounding stray text/prefix
      2. Single-quoted Python dicts/lists via ``ast.literal_eval``
      3. Minor JSON defects (trailing commas, Python True/False/None, 1 missing closing brace)
      4. Loose pipe/tab delimited tables (for ``DATA_INSTANCE``)
    """
    s = raw_chunk.strip()
    if not s:
        return None

    candidates: List[str] = [s]
    # Extract outermost {...} or [...] span if surrounded by stray labels
    for opener, closer in (("{", "}"), ("[", "]")):
        first_i = s.find(opener)
        last_i = s.rfind(closer)
        if first_i != -1 and last_i > first_i:
            sub = s[first_i : last_i + 1].strip()
            if sub not in candidates:
                candidates.append(sub)
        elif first_i != -1 and last_i < first_i:
            # Missing closing brace/bracket at end
            sub = s[first_i:].strip() + closer
            if sub not in candidates:
                candidates.append(sub)

    for cand in candidates:
        # 1. Standard JSON
        try:
            obj = json.loads(cand)
            if isinstance(obj, (dict, list)) and len(obj) > 0:
                return obj
        except Exception:
            pass

        # 2. Python literal (single-quoted dict/list with True/False/None)
        try:
            obj = ast.literal_eval(cand)
            if isinstance(obj, (dict, list)) and len(obj) > 0:
                return obj
        except Exception:
            pass

        # 3. Lenient JSON cleanup (trailing commas + Python booleans/None)
        repaired = re.sub(r",\s*([\}\]])", r"\1", cand)
        repaired = re.sub(r"\bTrue\b", "true", repaired)
        repaired = re.sub(r"\bFalse\b", "false", repaired)
        repaired = re.sub(r"\bNone\b", "null", repaired)
        # Balance 1 missing closing brace/bracket if truncated
        open_curly = repaired.count("{") - repaired.count("}")
        open_sq = repaired.count("[") - repaired.count("]")
        if open_curly == 1 and open_sq == 0:
            repaired += "}"
        elif open_sq == 1 and open_curly == 0:
            repaired += "]"
        try:
            obj = json.loads(repaired)
            if isinstance(obj, (dict, list)) and len(obj) > 0:
                return obj
        except Exception:
            pass

    # 4. Loose tabular recovery for DATA_INSTANCE (pipe or tab separated)
    if expected_type == BlockType.DATA_INSTANCE:
        lines = [ln for ln in s.splitlines() if ln.strip()]
        if len(lines) >= 2:
            md_match = MarkdownTableDetector.parse_table_lines(lines)
            if md_match:
                return md_match[1]
            for delim in ("|", "\t"):
                if delim in lines[0]:
                    def _split_row(line_str: str) -> List[str]:
                        stripped = line_str.strip()
                        if delim == "|":
                            stripped = stripped.strip("|")
                        return [c.strip() for c in stripped.split(delim)]

                    headers = _split_row(lines[0])
                    if len(headers) >= 2 and all(headers):
                        rows_data = []
                        for ln in lines[1:]:
                            if delim == "|" and MarkdownTableDetector.is_separator_line(ln):
                                continue
                            if delim not in ln:
                                continue
                            cells = _split_row(ln)
                            rows_data.append(
                                {
                                    h: (cells[idx] if idx < len(cells) else "")
                                    for idx, h in enumerate(headers)
                                }
                            )
                        if rows_data:
                            return rows_data

    return None


def _extract_blocks_co_guided(
    text: str,
    tagger: NeuralBoundaryTagger,
    use_neural: bool = True,
    fallback_stats: Optional[Dict[str, int]] = None,
) -> List[Tuple[BlockType, str, Optional[Any]]]:
    n = len(text)
    coarse_items: List[Tuple[str, Optional[BlockType], str, Optional[Any]]] = []
    idx = 0
    last_text_start = 0

    def split_tables_and_yaml_from_slice(sub_text: str):
        if not sub_text:
            return
        lines = sub_text.splitlines(keepends=True)
        buf_lines: List[str] = []
        i = 0
        while i < len(lines):
            if _is_decorative_line(lines[i]):
                i += 1
                continue

            table_match = MarkdownTableDetector.parse_table_lines(lines[i:])
            if table_match:
                if buf_lines:
                    coarse_items.append(("TEXT_SLICE", None, "".join(buf_lines), None))
                    buf_lines = []
                consumed, table_data = table_match
                raw_table_chunk = "".join(lines[i : i + consumed])
                coarse_items.append(
                    ("FIXED", BlockType.DATA_INSTANCE, raw_table_chunk, table_data)
                )
                i += consumed
                continue

            yaml_match = BareYamlDetector.parse_yaml_lines(lines[i:])
            if yaml_match:
                if buf_lines:
                    coarse_items.append(("TEXT_SLICE", None, "".join(buf_lines), None))
                    buf_lines = []
                consumed, parsed_yaml = yaml_match
                raw_yaml_chunk = "".join(lines[i : i + consumed])
                b_type = (
                    BlockType.SCHEMA
                    if TopologicalSchemaDetector.is_schema(parsed_yaml)
                    else BlockType.DATA_INSTANCE
                )
                coarse_items.append(("FIXED", b_type, raw_yaml_chunk, parsed_yaml))
                i += consumed
                continue

            buf_lines.append(lines[i])
            i += 1

        if buf_lines:
            coarse_items.append(("TEXT_SLICE", None, "".join(buf_lines), None))

    while idx < n:
        if text[idx : idx + 3] == "```":
            first_nl = text.find("\n", idx + 3)
            if first_nl != -1:
                close_fence = text.find("```", first_nl)
                valid_close = False
                if close_fence != -1:
                    after_close_nl = text.find("\n", close_fence + 3)
                    close_line_rem = (
                        text[close_fence + 3 : after_close_nl].strip()
                        if after_close_nl != -1
                        else text[close_fence + 3 :].strip()
                    )
                    if len(close_line_rem) == 0:
                        valid_close = True

                if idx > last_text_start:
                    split_tables_and_yaml_from_slice(text[last_text_start:idx])

                lang_tag = text[idx + 3 : first_nl].strip().lower()

                if valid_close:
                    end_pos = close_fence + 3
                    if end_pos < n and text[end_pos] == "\n":
                        end_pos += 1
                    fence_content = text[first_nl + 1 : close_fence].strip()
                    raw_fenced_str = text[idx:end_pos]
                else:
                    end_pos = _find_unclosed_code_block_end(text, first_nl + 1)
                    fence_content = text[first_nl + 1 : end_pos].strip()
                    raw_fenced_str = f"```{lang_tag}\n{fence_content}\n```\n"

                if lang_tag in ("yaml", "yml"):
                    try:
                        parsed_yaml = yaml.safe_load(fence_content)
                        if isinstance(parsed_yaml, (dict, list)):
                            b_type = (
                                BlockType.SCHEMA
                                if TopologicalSchemaDetector.is_schema(parsed_yaml)
                                else BlockType.DATA_INSTANCE
                            )
                            coarse_items.append(
                                ("FIXED", b_type, raw_fenced_str, parsed_yaml)
                            )
                            idx = end_pos
                            last_text_start = idx
                            continue
                    except Exception:
                        pass

                if lang_tag in ("json", "") and (
                    fence_content.startswith("{") or fence_content.startswith("[")
                ):
                    try:
                        parsed_json = json.loads(fence_content)
                        b_type = (
                            BlockType.SCHEMA
                            if TopologicalSchemaDetector.is_schema(parsed_json)
                            else BlockType.DATA_INSTANCE
                        )
                        coarse_items.append(
                            ("FIXED", b_type, raw_fenced_str, parsed_json)
                        )
                        idx = end_pos
                        last_text_start = idx
                        continue
                    except Exception:
                        pass

                coarse_items.append(("FIXED", BlockType.CODE, raw_fenced_str, None))
                idx = end_pos
                last_text_start = idx
                continue

        if text[idx] in ("{", "[") and _is_standalone_json_start(text, idx):
            end_idx = _scan_balanced_json(text, idx)
            if end_idx is not None:
                candidate_str = text[idx:end_idx]
                try:
                    parsed = json.loads(candidate_str)
                    if idx > last_text_start:
                        split_tables_and_yaml_from_slice(text[last_text_start:idx])

                    b_type = (
                        BlockType.SCHEMA
                        if TopologicalSchemaDetector.is_schema(parsed)
                        else BlockType.DATA_INSTANCE
                    )
                    coarse_items.append(("FIXED", b_type, candidate_str, parsed))
                    idx = end_idx
                    last_text_start = idx
                    continue
                except Exception:
                    pass
            idx += 1
        else:
            idx += 1

    if last_text_start < n:
        split_tables_and_yaml_from_slice(text[last_text_start:])

    combined_slices = "".join(
        content for kind, _, content, _ in coarse_items if kind == "TEXT_SLICE"
    )
    if use_neural and tagger.is_available and combined_slices.strip():
        all_tags, all_salience = tagger.predict_char_tags_and_salience(combined_slices)
    else:
        all_tags = ["O"] * len(combined_slices)
        all_salience = [0.175] * len(combined_slices)

    blocks: List[Tuple[BlockType, str, Optional[Any]]] = []
    slice_offset = 0

    for kind, b_type, content, payload in coarse_items:
        if kind == "FIXED" and b_type is not None:
            blocks.append((b_type, content, payload))
            continue

        s_len = len(content)
        s_tags = all_tags[slice_offset : slice_offset + s_len]
        s_sal = all_salience[slice_offset : slice_offset + s_len]
        slice_offset += s_len

        lines = content.splitlines(keepends=True)
        cur_pos = 0
        cur_type = None
        cur_lines = []
        cur_salience: List[float] = []
        in_indented_code_block = False

        def _flush_neural_group(
            g_type: Optional[BlockType],
            g_lines: List[str],
            g_salience: List[float],
        ) -> None:
            if not g_lines or g_type is None:
                return
            chunk_text = "".join(g_lines)
            if g_type == BlockType.NARRATIVE:
                blocks.append((BlockType.NARRATIVE, chunk_text, g_salience))
            elif g_type == BlockType.CODE:
                blocks.append((BlockType.CODE, chunk_text, None))
            else:
                # ONNX SCHEMA / DATA neural fallback: try lightweight recovery first,
                # otherwise preserve verbatim (never send to narrative pruning!)
                recovered = _try_recover_structured_payload(chunk_text, g_type)
                if recovered is not None:
                    final_type = (
                        BlockType.SCHEMA
                        if TopologicalSchemaDetector.is_schema(recovered)
                        else BlockType.DATA_INSTANCE
                    )
                    if fallback_stats is not None:
                        key = (
                            "schema_recovered"
                            if final_type == BlockType.SCHEMA
                            else "data_recovered"
                        )
                        fallback_stats[key] = fallback_stats.get(key, 0) + 1
                    blocks.append((final_type, chunk_text, recovered))
                else:
                    # Support multi-line / JSONL-style sequences of Python repr dicts/lists
                    non_empty = [ln for ln in g_lines if ln.strip()]
                    if len(non_empty) >= 2:
                        line_recovered = [
                            (ln, _try_recover_structured_payload(ln, g_type))
                            for ln in non_empty
                        ]
                        if any(obj is not None for _, obj in line_recovered):
                            for ln, obj in line_recovered:
                                if obj is not None:
                                    ft = (
                                        BlockType.SCHEMA
                                        if TopologicalSchemaDetector.is_schema(obj)
                                        else BlockType.DATA_INSTANCE
                                    )
                                    if fallback_stats is not None:
                                        k = (
                                            "schema_recovered"
                                            if ft == BlockType.SCHEMA
                                            else "data_recovered"
                                        )
                                        fallback_stats[k] = fallback_stats.get(k, 0) + 1
                                    blocks.append((ft, ln, obj))
                                else:
                                    if fallback_stats is not None:
                                        k = (
                                            "schema_protected_raw"
                                            if g_type == BlockType.SCHEMA
                                            else "data_protected_raw"
                                        )
                                        fallback_stats[k] = fallback_stats.get(k, 0) + 1
                                    blocks.append((g_type, ln, None))
                            return
                    if fallback_stats is not None:
                        key = (
                            "schema_protected_raw"
                            if g_type == BlockType.SCHEMA
                            else "data_protected_raw"
                        )
                        fallback_stats[key] = fallback_stats.get(key, 0) + 1
                    blocks.append((g_type, chunk_text, None))

        for line in lines:
            line_len = len(line)
            stripped = line.strip()
            line_tags = s_tags[cur_pos : cur_pos + line_len]
            line_sal = s_sal[cur_pos : cur_pos + line_len]
            cur_pos += line_len

            if _is_decorative_line(stripped):
                continue

            non_ws_tags = [t for ch, t in zip(line, line_tags) if not ch.isspace()]
            tag_denom = max(len(non_ws_tags), 1)
            code_votes = sum(1 for t in non_ws_tags if t == "CODE")
            schema_votes = sum(1 for t in non_ws_tags if t == "SCHEMA")
            data_votes = sum(1 for t in non_ws_tags if t == "DATA")
            regex_hit = CODE_LINE_REGEX.match(line) is not None

            if in_indented_code_block and (
                not stripped or line.startswith((" ", "\t")) or stripped.startswith("#")
            ):
                is_code_line = True
            else:
                has_chinese_punct = any(p in stripped for p in ("。", "，", "；", "【", "】"))
                is_code_line = (
                    (not has_chinese_punct and code_votes / tag_denom > 0.40)
                    or regex_hit
                    or stripped.startswith("#")
                )
                if is_code_line and stripped.endswith(":"):
                    in_indented_code_block = True
                elif stripped and not line.startswith((" ", "\t")):
                    in_indented_code_block = False

            if is_code_line:
                target_t = BlockType.CODE
            else:
                has_struct_cue = bool(re.search(r"[\{\}\[\]:|=,\t]", stripped))
                if has_struct_cue and schema_votes / tag_denom > 0.40:
                    target_t = BlockType.SCHEMA
                elif has_struct_cue and data_votes / tag_denom > 0.40:
                    target_t = BlockType.DATA_INSTANCE
                else:
                    target_t = BlockType.NARRATIVE

            if cur_type is None:
                cur_type = target_t
                cur_lines.append(line)
                cur_salience.extend(line_sal)
            elif cur_type == target_t:
                cur_lines.append(line)
                cur_salience.extend(line_sal)
            else:
                _flush_neural_group(cur_type, cur_lines, cur_salience)
                cur_type = target_t
                cur_lines = [line]
                cur_salience = list(line_sal)

        _flush_neural_group(cur_type, cur_lines, cur_salience)

    return blocks


def compress_prompt_adaptive(
    text: str,
    protection_mode: str = "clause_anchor",
    use_neural: bool = True,
    model_path: Optional[Union[str, Path]] = None,
    pos_weights: Optional[Tuple[float, float, float, float]] = None,
    tokenizer: str = "cl100k_base",
    no_harm_guard: bool = True,
) -> Dict[str, Any]:
    active_weights = pos_weights or GLOBAL_POS_WEIGHTS
    tagger = NeuralBoundaryTagger.get_instance(model_path)
    tagger_mode = (
        "Shared-Backbone ONNX Int8 (Chunked Pre-filtered, CPU)"
        if (use_neural and tagger.is_available)
        else "Heuristic Fallback"
    )

    start_time = time.perf_counter()

    fallback_stats: Dict[str, int] = {
        "schema_recovered": 0,
        "data_recovered": 0,
        "schema_protected_raw": 0,
        "data_protected_raw": 0,
    }
    raw_blocks = _extract_blocks_co_guided(
        text, tagger, use_neural=use_neural, fallback_stats=fallback_stats
    )

    reconstructed_parts = []
    schema_count = 0
    data_count = 0
    narrative_count = 0
    code_count = 0
    narrative_saved_chars = 0
    no_harm_reverted_blocks = 0

    def _guard_block(
        raw_chunk: str,
        candidate: str,
        bare_candidate: Optional[str] = None,
    ) -> str:
        nonlocal no_harm_reverted_blocks
        if not no_harm_guard or candidate == raw_chunk:
            return candidate
        orig_tok, _ = count_tokens(raw_chunk, tokenizer=tokenizer)
        cand_tok, _ = count_tokens(candidate, tokenizer=tokenizer)
        if cand_tok < orig_tok:
            return candidate
        if bare_candidate is not None and "```" not in raw_chunk:
            bare_tok, _ = count_tokens(bare_candidate, tokenizer=tokenizer)
            if bare_tok < orig_tok:
                return bare_candidate
        no_harm_reverted_blocks += 1
        return raw_chunk

    for b_type, content, parsed_obj in raw_blocks:
        if b_type == BlockType.CODE:
            code_count += 1
            reconstructed_parts.append(content)
        elif b_type == BlockType.SCHEMA:
            schema_count += 1
            if parsed_obj is not None:
                ts_sig = StructuralCompressors.schema_to_typescript(parsed_obj)
                fenced = f"\n```ts\n{ts_sig}\n```\n"
                reconstructed_parts.append(_guard_block(content, fenced, bare_candidate=ts_sig))
            else:
                # ONNX-flagged unparseable schema: lossless verbatim protection
                reconstructed_parts.append(content)
        elif b_type == BlockType.DATA_INSTANCE:
            data_count += 1
            if parsed_obj is not None:
                compact_str = StructuralCompressors.data_to_csv_or_compact(parsed_obj)
                fmt = "csv" if StructuralCompressors.is_flat_record_list(parsed_obj) else "json"
                fenced = f"\n```{fmt}\n{compact_str}\n```\n"
                reconstructed_parts.append(_guard_block(content, fenced, bare_candidate=compact_str))
            else:
                # ONNX-flagged unparseable structured data: lossless verbatim protection
                reconstructed_parts.append(content)
        else:
            narrative_count += 1
            protected_text = NarrativeDataProtector.apply_safeguard(
                content,
                mode=protection_mode,
                char_salience=parsed_obj if isinstance(parsed_obj, list) else None,
                pos_weights=active_weights,
            )
            guarded_text = _guard_block(content, protected_text)
            narrative_saved_chars += max(0, len(content) - len(guarded_text))
            reconstructed_parts.append(guarded_text)

    compressed_prompt = "".join(reconstructed_parts)
    compressed_prompt = re.sub(r"\n{3,}", "\n\n", compressed_prompt).strip()

    tok_stats = compute_token_stats(text, compressed_prompt, tokenizer=tokenizer)
    no_harm_reverted_full = False
    if no_harm_guard and tok_stats["compressed_tokens"] > tok_stats["origin_tokens"]:
        compressed_prompt = text
        tok_stats = compute_token_stats(text, compressed_prompt, tokenizer=tokenizer)
        no_harm_reverted_full = True

    duration_sec = time.perf_counter() - start_time
    origin_chars = len(text)
    comp_chars = len(compressed_prompt)
    token_reduction_rate = tok_stats["token_reduction_rate"]

    return {
        "compressed_prompt": compressed_prompt,
        "compression_time_sec": duration_sec,
        "origin_tokens": tok_stats["origin_tokens"],
        "compressed_tokens": tok_stats["compressed_tokens"],
        "saved_tokens": tok_stats["saved_tokens"],
        "reduction_rate": token_reduction_rate,
        "token_reduction_rate": token_reduction_rate,
        "tokenizer_name": tok_stats["tokenizer_name"],
        "origin_chars": origin_chars,
        "compressed_chars": comp_chars,
        "narrative_saved_chars": narrative_saved_chars,
        "pos_weights": active_weights,
        "profile_name": ACTIVE_PROFILE,
        "compressor_version": COMPRESSOR_VERSION,
        "thresholds": {
            "lam": GLOBAL_LAM,
            "token_threshold": GLOBAL_TOKEN_THRESHOLD,
            "clause_threshold": GLOBAL_CLAUSE_THRESHOLD,
        },
        "tagger_mode": tagger_mode,
        "blocks_detected": {
            "schemas": schema_count,
            "data_instances": data_count,
            "narratives": narrative_count,
            "codes": code_count,
        },
        "neural_fallback_blocks": fallback_stats,
        "no_harm_reverted_blocks": no_harm_reverted_blocks,
        "no_harm_reverted_full": no_harm_reverted_full,
    }


def print_adaptive_compression_stats(stats: Dict[str, Any]) -> None:
    pw = stats.get("pos_weights", GLOBAL_POS_WEIGHTS)
    prof = stats.get("profile_name", ACTIVE_PROFILE)
    ver = stats.get("compressor_version", COMPRESSOR_VERSION)
    th = stats.get("thresholds", {})
    print(
        "\n"
        + "=" * 10
        + f" [自適應壓縮統計 | 版本={ver} | 模式={prof} | POS={list(pw)} | 廢字={th.get('token_threshold', GLOBAL_TOKEN_THRESHOLD)} / 廢句={th.get('clause_threshold', GLOBAL_CLAUSE_THRESHOLD)}] "
        + "=" * 10
    )
    print(f"前端標註模式     : {stats.get('tagger_mode', 'Unknown')}")
    blocks = stats.get("blocks_detected", {})
    print(
        f"區塊檢測分流結果 : Schema={blocks.get('schemas', 0)}, "
        f"數據實例={blocks.get('data_instances', 0)}, "
        f"可執行代碼={blocks.get('codes', 0)}, "
        f"自然語言={blocks.get('narratives', 0)}"
    )
    fb = stats.get("neural_fallback_blocks", {})
    if any(fb.values()):
        print(
            f"ONNX 容錯補救    : Schema復原={fb.get('schema_recovered', 0)}, "
            f"Data復原={fb.get('data_recovered', 0)}, "
            f"Schema無損保護={fb.get('schema_protected_raw', 0)}, "
            f"Data無損保護={fb.get('data_protected_raw', 0)}"
        )
    reverted_blocks = stats.get("no_harm_reverted_blocks", 0)
    reverted_full = stats.get("no_harm_reverted_full", False)
    if reverted_blocks or reverted_full:
        print(
            f"零膨脹保護觸發   : 區塊回退={reverted_blocks}, 全文回退={reverted_full}"
        )
    print(f"前置演算法耗時   : {stats.get('compression_time_sec', 0.0) * 1000:.2f} ms")
    print(
        f"真實 Token 變化  : {stats.get('origin_tokens', 0)} -> {stats.get('compressed_tokens', 0)} tokens "
        f"({stats.get('tokenizer_name', 'tiktoken:cl100k_base')})"
    )
    print(f"真實 Token 節省率: 節省 {stats.get('reduction_rate', 0.0):.2f}%")
    print("=" * 80)