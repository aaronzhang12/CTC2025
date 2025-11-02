#!/usr/bin/env python3
"""
Convert JSONL -> CSV

- Reads:  prices.jsonl   (one JSON object per line)
- Writes: prices.csv     (comma-separated)
- Flattens nested dicts using dot notation; lists/dicts are JSON-encoded.
"""

import json, csv, argparse, sys, os
from typing import Any, Dict, List

INPUT_DEFAULT = "prices.jsonl"
OUTPUT_DEFAULT = "prices.csv"

def flatten(obj: Any, parent: str = "", sep: str = ".") -> Dict[str, Any]:
    """Flatten nested dicts: {'a': {'b':1}} -> {'a.b':1}. Lists/dicts as leaf -> JSON string."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            key = f"{parent}{sep}{k}" if parent else str(k)
            if isinstance(v, dict):
                out.update(flatten(v, key, sep))
            elif isinstance(v, list):
                out[key] = json.dumps(v, ensure_ascii=False)
            else:
                out[key] = v
        return out
    elif isinstance(obj, list):
        return {parent: json.dumps(obj, ensure_ascii=False)}
    else:
        return {parent: obj}

def parse_args():
    p = argparse.ArgumentParser(description="Convert JSONL to CSV")
    p.add_argument("--in", dest="inp", default=INPUT_DEFAULT, help="Input JSONL file (default: prices.jsonl)")
    p.add_argument("--out", dest="out", default=OUTPUT_DEFAULT, help="Output CSV file (default: prices.csv)")
    return p.parse_args()

def main():
    args = parse_args()
    inp, outp = args.inp, args.out

    if not os.path.exists(inp):
        print(f"[ERR] Input not found: {inp}", file=sys.stderr)
        return 1

    rows: List[Dict[str, Any]] = []
    columns: List[str] = []
    seen_cols = set()

    # Read & flatten
    with open(inp, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    obj = {"value": obj}
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping line {lineno}: JSON error: {e}", file=sys.stderr)
                continue
            flat = flatten(obj)
            rows.append(flat)
            for k in flat.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    columns.append(k)

    if not rows:
        # Write empty CSV with no header
        open(outp, "w", encoding="utf-8").close()
        print(f"[INFO] No valid rows; wrote empty {outp}")
        return 0

    # Write CSV
    with open(outp, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)  # default delimiter is ","
        writer.writerow(columns)
        for r in rows:
            writer.writerow([
                json.dumps(r[c], ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, "")
                for c in columns
            ])

    print(f"[OK] Wrote {outp} with {len(rows)} rows and {len(columns)} columns.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
