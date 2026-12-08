"""Quickstart demo for PromptPrism structure-aware adaptive prompt compression.

Run from the repository root:
    python benchmarks/quickstart_demo.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_prism import PromptPrism, compress  # noqa: E402

SAMPLE_PROMPT = """You are an operations assistant responsible for reviewing thermal alerts and dispatching maintenance orders.
Please carefully inspect all tool specifications, telemetry records, and diagnostic code snippets below before making any action.

Tool definition:
```json
{
  "name": "dispatch_maintenance",
  "description": "Create a maintenance work order for a cooling node",
  "parameters": {
    "type": "object",
    "properties": {
      "node_id": {"type": "string", "description": "Unique identifier of the cooling node"},
      "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
      "target_temp_c": {"type": "number", "description": "Safe target temperature in Celsius"}
    },
    "required": ["node_id", "priority"]
  }
}
```

Recent sensor telemetry records:
```json
[
  {"node_id": "NODE-A1", "temp_c": -18.4, "flow_pct": 98.2, "status": "OK"},
  {"node_id": "NODE-B2", "temp_c": -4.2, "flow_pct": 81.5, "status": "ALERT"},
  {"node_id": "NODE-C3", "temp_c": -19.1, "flow_pct": 99.0, "status": "OK"}
]
```

Diagnostic verification helper:
```python
def needs_emergency_dispatch(temp_c: float, threshold: float = -15.0) -> bool:
    return temp_c > threshold
```

Please note that any node with temperature above -15.0 C must be escalated to high priority before 17:30.
"""


def main() -> None:
    # 1. One-line API: returns compressed string directly
    compact = compress(SAMPLE_PROMPT)

    # 2. Callable object API with full stats
    prism = PromptPrism(profile="calibrated_60_40")
    result = prism(SAMPLE_PROMPT, return_stats=True)
    print(result.summary())
    result.print_stats()
    print("\n--- Compressed Prompt ---\n")
    print(compact)


if __name__ == "__main__":
    main()
