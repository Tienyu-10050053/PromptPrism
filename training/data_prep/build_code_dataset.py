import ast
import glob
import hashlib
import json
import os
import random
import sys
from typing import List

random.seed(42)

# 用於為部分程式碼注入繁體中文註解，確保模型不會把「含中文註解的程式碼」誤判為 NARRATIVE
ZH_CODE_COMMENTS = [
    "# 初始化設定與參數驗證",
    "# 執行邊界檢查並過濾無效的輸入張量",
    "# 計算字元級顯著度權重與正規化分數",
    "# 處理例外狀況：當快取未命中時回退至預設路徑",
    "# 載入本地端 ONNX Runtime 推論工作階段",
    "# 解析 AST 語法樹節點並提取函數特徵",
    "# 將批次結果寫入暫存佇列以加速非同步 I/O",
    "# 驗證資料庫連線狀態與執行逾時限制"
]

def extract_real_python_snippets(target_count: int = 1350) -> List[str]:
    """從本機 Python 環境與專案中提取真實、語法100%合法的 Python 函數與類別片段"""
    search_dirs = [os.path.dirname(os.__file__)]  # Python 標準庫路徑
    snippets = []
    
    py_files = []
    for d in search_dirs:
        py_files.extend(glob.glob(os.path.join(d, "**", "*.py"), recursive=True))
    random.shuffle(py_files)

    for fpath in py_files:
        if len(snippets) >= target_count * 2:
            break
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                source = f.read()
            tree = ast.parse(source)
            lines = source.splitlines()
            
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = node.lineno - 1
                    end = getattr(node, "end_lineno", start + 15)
                    block_lines = lines[start:min(end, start + 25)]
                    if len(block_lines) < 4:
                        continue
                    
                    # 45% 機率在程式碼內部插入繁體中文註解，強化雙語抗干擾
                    if random.random() < 0.45:
                        insert_pos = random.randint(1, len(block_lines) - 1)
                        indent = len(block_lines[insert_pos]) - len(block_lines[insert_pos].lstrip())
                        zh_comment = (" " * indent) + random.choice(ZH_CODE_COMMENTS)
                        block_lines.insert(insert_pos, zh_comment)
                        
                    code_str = "\n".join(block_lines)
                    if 80 <= len(code_str) <= 950:
                        snippets.append(code_str)
        except Exception:
            continue

    random.shuffle(snippets)
    return snippets[:target_count]

def extract_sql_code_from_wikisql(wikisql_dir: str, target_count: int = 600) -> List[str]:
    """從 WikiSQL 提取查詢並轉換為真實的單行/多行 SQL 程式碼區塊"""
    tables_file = os.path.join(wikisql_dir, "train.tables.jsonl")
    train_file = os.path.join(wikisql_dir, "train.jsonl")
    if not (os.path.exists(tables_file) and os.path.exists(train_file)):
        return []

    agg_ops = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
    cond_ops = ["=", ">", "<", "!=", "LIKE"]
    
    tables = {}
    with open(tables_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                tables[t["id"]] = t["header"]

    sql_snippets = []
    with open(train_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    random.shuffle(lines)

    for line in lines:
        if len(sql_snippets) >= target_count:
            break
        item = json.loads(line)
        headers = tables.get(item["table_id"])
        if not headers or not item["sql"]["conds"]:
            continue

        sql = item["sql"]
        col = f"`{headers[sql['sel']]}`"
        agg = agg_ops[sql["agg"]]
        sel_str = f"{agg}({col}) AS result_val" if agg else col
        t_name = f"tbl_{item['table_id'].replace('-', '_')}"

        cond_strs = []
        for c_idx, op_idx, val in sql["conds"]:
            c_name = f"`{headers[c_idx]}`"
            op = cond_ops[op_idx]
            val_str = f"'{str(val).replace(chr(39), '')}'" if isinstance(val, str) else str(val)
            cond_strs.append(f"{c_name} {op} {val_str}")

        # 隨機轉為多行格式化 SQL 或帶中文註解的 SQL 腳本
        style = random.choice(["multiline", "singleline", "commented_zh"])
        if style == "multiline":
            q = f"SELECT\n    {sel_str}\nFROM\n    {t_name}\nWHERE\n    " + "\n    AND ".join(cond_strs) + "\nLIMIT 50;"
        elif style == "commented_zh":
            q = f"-- 查詢目標：{item['question']}\n{random.choice(ZH_CODE_COMMENTS)}\nSELECT {sel_str}\nFROM {t_name}\nWHERE " + " AND ".join(cond_strs) + ";"
        else:
            q = f"SELECT {sel_str} FROM {t_name} WHERE " + " AND ".join(cond_strs) + " ORDER BY 1 DESC;"

        sql_snippets.append(q)

    return sql_snippets

def generate_shell_and_cli_snippets(target_count: int = 600) -> List[str]:
    """生成 Bash / Linux 工單指令 / PowerShell / Docker 腳本（完美對齊你的 NARRATIVE 工單語境）"""
    dirs = ["/var/log", "/home/student/documents", "~/project_files", "./logs", "/etc/nginx", "./src"]
    exts = [".log", ".txt", ".py", ".json", ".yaml"]
    keywords = ["ERROR", "Linux", "CRITICAL", "TimeoutError", "404", "ConnectionRefused"]

    snippets = []
    for i in range(target_count * 2):
        d = random.choice(dirs)
        ext = random.choice(exts)
        kw = random.choice(keywords)
        days = random.randint(1, 30)
        
        tpl_type = random.randint(1, 5)
        if tpl_type == 1:
            cmd = (
                f"#!/bin/bash\n{random.choice(ZH_CODE_COMMENTS)}\n"
                f"find {d} -type f -name '*{ext}' -mtime -{days} -print0 | \\\n"
                f"  xargs -0 grep -iE '{kw}' | \\\n"
                f"  awk '{{print $1, $4}}' | sort -u | wc -l"
            )
        elif tpl_type == 2:
            cmd = (
                f"# PowerShell 批次環境與模型檢測腳本\n"
                f"$LogFiles = Get-ChildItem -Path \"{d}\" -Filter \"*{ext}\" -Recurse\n"
                f"foreach ($file in $LogFiles) {{\n"
                f"    $matches = Select-String -Path $file.FullName -Pattern \"{kw}\"\n"
                f"    if ($matches.Count -gt {days}) {{\n"
                f"        Write-Output \"[WARN] $($file.Name): $($matches.Count) hits\"\n"
                f"    }}\n}}"
            )
        elif tpl_type == 3:
            cmd = (
                f"docker run --rm -it --gpus all \\\n"
                f"  -v {d}:/workspace/data:ro \\\n"
                f"  -e CUDA_VISIBLE_DEVICES={random.randint(0,3)} \\\n"
                f"  vllm/vllm-openai:latest \\\n"
                f"  --model Qwen/Qwen2.5-{random.choice(['7B', '14B', '32B'])}-Instruct \\\n"
                f"  --max-model-len {random.choice([4096, 8192, 16384])} --port {random.randint(8000, 8099)}"
            )
        elif tpl_type == 4:
            cmd = (
                f"awk '!/^#/ && NF > 0 {{ count[$1]++ }} END {{ for (ip in count) print count[ip], ip }}' "
                f"{d}/access_{days}{ext} | sort -nr | head -n {random.randint(5, 25)}"
            )
        else:
            cmd = (
                f"git fetch origin && git checkout -b fix/issue-{random.randint(100,999)}\n"
                f"pytest tests/test_boundary_tagger.py -k \"not slow\" --cov=src --cov-report=term-missing -v"
            )
        snippets.append(cmd)
    return snippets[:target_count]

def generate_traceback_and_js_snippets(target_count: int = 450) -> List[str]:
    """生成 Python Pytest Traceback 報錯與 TypeScript/JS 程式碼片段"""
    errors = ["ValueError", "KeyError", "RuntimeError", "IndexError", "ONNXRuntimeError", "AssertionError"]
    funcs = ["forward_pass", "extract_salience_spans", " align_tokens", "parse_tool_call", "run_inference"]
    
    snippets = []
    for i in range(target_count * 2):
        if i % 2 == 0:
            err = random.choice(errors)
            fn = random.choice(funcs)
            line1 = random.randint(20, 150)
            line2 = random.randint(151, 320)
            s = (
                f"Traceback (most recent call last):\n"
                f"  File \"/app/src/pipeline_{i%15}.py\", line {line1}, in execute_step\n"
                f"    result = tagger.{fn}(input_ids, attention_mask=mask)\n"
                f"  File \"/app/src/boundary_tagger.py\", line {line2}, in {fn}\n"
                f"    raise {err}(\"張量維度不匹配或超出最大序列長度上限: seq_len={random.randint(513, 2048)}\")\n"
                f"{err}: 張量維度不匹配或超出最大序列長度上限 ( code={random.randint(1001, 9999)} )"
            )
        else:
            s = (
                f"// {random.choice(ZH_CODE_COMMENTS).lstrip('# ')}\n"
                f"export async function fetchAgentState(sessionId: string, retries = {random.randint(2,5)}): Promise<AgentResponse> {{\n"
                f"  const endpoint = `/api/v1/sessions/${{sessionId}}/state`;\n"
                f"  const res = await fetch(endpoint, {{ method: 'GET', headers: {{ 'X-Retry': String(retries) }} }});\n"
                f"  if (!res.ok) throw new Error(`HTTP Status ${{res.status}} on session ${{sessionId}}`);\n"
                f"  return await res.json() as AgentResponse;\n}}"
            )
        snippets.append(s)
    return snippets[:target_count]

def main():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    data_root = Path(os.getenv("RAW_DATA_DIR", str(project_root / "training" / "tagger" / "data" / "raw")))
    pool_dir = Path(os.getenv("RAW_POOL_DIR", str(project_root / "training" / "tagger" / "data")))

    WIKISQL_DIR = os.getenv("WIKISQL_DIR", str(data_root / "WikiSQL-master" / "data"))
    OUTPUT_PATH = os.getenv("OUTPUT_CODE_POOL", str(pool_dir / "CODE.jsonl"))
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print(">>> 開始執行 CODE 3,000 筆多態程式碼特徵池合成作業...")
    py_list = extract_real_python_snippets(1350)
    sql_list = extract_sql_code_from_wikisql(WIKISQL_DIR, 600)
    sh_list = generate_shell_and_cli_snippets(600)
    tb_list = generate_traceback_and_js_snippets(450)

    raw_pool = py_list + sql_list + sh_list + tb_list
    random.shuffle(raw_pool)

    seen = set()
    final_records = []
    for code in raw_pool:
        h = hashlib.md5(code.strip().encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            final_records.append({"content": code.strip()})
            if len(final_records) >= 3000:
                break

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for rec in final_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    zh_has = sum(1 for r in final_records if any('\u4e00' <= ch <= '\u9fff' for ch in r["content"]))
    print("=" * 62)
    print("[🎉] CODE 特徵池合成完畢！")
    print(f"  - 輸出總筆數       : {len(final_records)} 筆 (100% 唯一無重複)")
    print(f"  - Python AST 片段  : {len(py_list)} 筆")
    print(f"  - SQL 查詢語句     : {len(sql_list)} 筆")
    print(f"  - Shell/CLI 腳本   : {len(sh_list)} 筆")
    print(f"  - Traceback/TS/JS  : {len(tb_list)} 筆")
    print(f"  - 含繁中註解/字串  : {zh_has} 筆 ({zh_has/len(final_records)*100:.1f}%)")
    print(f"  - 已輸出至特徵池   : {OUTPUT_PATH}")
    print("=" * 62)

if __name__ == "__main__":
    main()