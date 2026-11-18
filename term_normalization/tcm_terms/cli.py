"""Command-line interface for the two-stage terminology workflow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from . import prompts

SCHEMAS = {
    "split": {"split_results": "split", "filtered_out": "filter"},
    "normalize": {"normalized_results": "normalize"},
    "combined": {"split_terms": "combined_split", "normalized_units": "combined_normalize", "filtered_out": "filter"},
}
COLUMNS = {
    "split": ["原始术语", "最小语义单元", "维度判定", "拆分逻辑说明"],
    "filter": ["剔除术语", "剔除理由"],
    "normalize": ["最小语义单元", "维度"] + [x for i in range(1, 6) for x in (f"备选{i}", f"备选{i}评分")],
    "combined_split": ["原始复合术语", "拆分单元", "维度", "原始语境片段"],
    "combined_normalize": ["拆分单元", "维度", "首选规范术语"] + [f"备选{i}" for i in range(1, 6)] + ["规范逻辑说明"],
}


def parser():
    p = argparse.ArgumentParser(description="古籍中药功效术语拆分与候选生成")
    p.add_argument("mode", choices=SCHEMAS, help="split: 拆分；normalize: 候选评分；combined: 旧版一步法")
    p.add_argument("--input", required=True, help="输入 Excel 或 UTF-8 CSV")
    p.add_argument("--output-dir", default="output", help="输出与进度目录（默认 output）")
    p.add_argument("--column", help="术语所在列；默认根据模式确定")
    p.add_argument("--sheet", default="0", help="Excel 工作表名称或从 0 开始的序号")
    p.add_argument("--limit", type=int, help="仅处理前 N 条去重后的非空术语")
    p.add_argument("--batch-size", type=int, help="每批术语数；拆分/一步法默认 10，候选默认 5")
    p.add_argument("--sleep", type=float, default=1, help="批次之间等待秒数")
    p.add_argument("--retries", type=int, default=3, help="每批最多尝试次数")
    p.add_argument("--prompt", choices=["1", "2", "3"], default="3", help="候选生成提示词版本，仅用于 normalize（默认 3）")
    p.add_argument("--model", default=os.environ.get("LLM_MODEL", "deepseek-chat"))
    p.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"))
    return p


def read_terms(path, column, sheet, limit):
    import pandas as pd
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif path.suffix.lower() in (".xlsx",):
        df = pd.read_excel(path, sheet_name=int(sheet) if sheet.isdigit() else sheet, dtype=str, keep_default_na=False)
    else:
        raise ValueError("仅支持 .csv 或 .xlsx 输入")
    if column not in df.columns:
        raise ValueError(f"未找到列 {column!r}；实际列名：{list(df.columns)}")
    values = list(dict.fromkeys(str(v).strip() for v in df[column] if str(v).strip()))
    if limit is not None:
        values = values[:limit]
    if not values:
        raise ValueError("输入列没有非空术语")
    return values


def parse_response(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型返回空内容")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("模型返回了不完整的代码块")
        text = "\n".join(lines[1:-1])
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("模型返回的 JSON 顶层必须是对象")
    return result


def validate(result, mode, batch):
    for key in SCHEMAS[mode]:
        if key not in result or not isinstance(result[key], list) or any(not isinstance(x, dict) for x in result[key]):
            raise ValueError(f"返回数据缺少对象数组 {key}")
    if mode == "normalize":
        items = result["normalized_results"]
        actual = [x.get("original_unit") for x in items]
        expected = [x["original_unit"] for x in batch]
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise ValueError("候选结果与本批输入不完全对应")
        for item in items:
            alts = item.get("alternatives")
            if not isinstance(alts, list) or len(alts) != 5:
                raise ValueError("每个术语须有 5 个带评分的候选")
            for a in alts:
                if not isinstance(a, dict) or not isinstance(a.get("term"), str) or not a["term"].strip() or isinstance(a.get("score"), bool) or not isinstance(a.get("score"), (int, float)) or not 1 <= a["score"] <= 5:
                    raise ValueError("候选项须包含非空术语及 1–5 分数")
    elif mode in ("split", "combined"):
        if not result["filtered_out"] and not result["split_results" if mode == "split" else "split_terms"]:
            raise ValueError("模型未返回拆分或剔除结果")
        if any(not isinstance(x.get("term"), str) or not x["term"].strip() for x in result["filtered_out"]):
            raise ValueError("剔除项缺少术语")
        key = "split_results" if mode == "split" else "split_terms"
        for item in result[key]:
            if item.get("original_term") not in batch or not isinstance(item.get("split_units"), list) or not item["split_units"] or any(not isinstance(x, dict) or not isinstance(x.get("unit"), str) or not x["unit"].strip() for x in item["split_units"]):
                raise ValueError("拆分结果格式不正确")
        if mode == "combined":
            for item in result["normalized_units"]:
                if not isinstance(item.get("alternatives"), list) or any(not isinstance(x, str) for x in item["alternatives"]):
                    raise ValueError("规范化备选结果格式不正确")
    return result


def rows_for(kind, items):
    rows = []
    for item in items:
        if kind == "filter":
            rows.append({"剔除术语": item.get("term", ""), "剔除理由": item.get("reason", "")})
        elif kind in ("split", "combined_split"):
            for unit in item["split_units"]:
                if kind == "split":
                    rows.append({"原始术语": item.get("original_term", ""), "最小语义单元": unit.get("unit", ""), "维度判定": unit.get("dimension", ""), "拆分逻辑说明": unit.get("note", "")})
                else:
                    rows.append({"原始复合术语": item.get("original_term", ""), "拆分单元": unit.get("unit", ""), "维度": unit.get("dimension", ""), "原始语境片段": unit.get("original_context", "")})
        elif kind == "normalize":
            row = {"最小语义单元": item.get("original_unit", ""), "维度": item.get("dimension", "")}
            for i, a in enumerate(item["alternatives"], 1):
                row[f"备选{i}"] = a["term"]
                row[f"备选{i}评分"] = a["score"]
            rows.append(row)
        else:
            row = {"拆分单元": item.get("unit", ""), "维度": item.get("dimension", ""), "首选规范术语": item.get("standard_term", ""), "规范逻辑说明": item.get("note", "")}
            alts = item["alternatives"]
            for i in range(1, 6):
                row[f"备选{i}"] = alts[i-1] if len(alts) >= i else ""
            rows.append(row)
    return rows


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def export(state, mode, out):
    import pandas as pd
    for key, kind in SCHEMAS[mode].items():
        rows = []
        for _, result in sorted(state["completed"].items(), key=lambda x: int(x[0])):
            rows.extend(rows_for(kind, result[key]))
        # Excel can interpret untrusted input as a formula.
        safe = [{k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v) for k, v in row.items()} for row in rows]
        target = out / f"{kind}.xlsx"
        temp = out / f".{kind}.tmp.xlsx"
        pd.DataFrame(safe, columns=COLUMNS[kind]).to_excel(temp, index=False, engine="openpyxl")
        os.replace(temp, target)


def execute(args, client):
    if args.batch_size is None:
        args.batch_size = 5 if args.mode == "normalize" else 10
    if args.batch_size < 1 or args.retries < 1 or args.sleep < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("批次大小、重试次数和限制必须为正数，等待时间不能为负")
    column = args.column or ("最小语义单元" if args.mode == "normalize" else "古籍中药功效术语")
    terms = read_terms(args.input, column, args.sheet, args.limit)
    system = {"split": prompts.SYSTEM_PROMPT_TASK1, "combined": prompts.SYSTEM_PROMPT_COMBINED, "normalize": getattr(prompts, f"PROMPT_{args.prompt}")}[args.mode]
    batches = [terms[i:i + args.batch_size] for i in range(0, len(terms), args.batch_size)]
    signature = hashlib.sha256(json.dumps({"mode": args.mode, "terms": terms, "batch_size": args.batch_size, "model": args.model, "base_url": args.base_url, "system": system}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / f"{args.mode}.state.json"
    for other_mode, schema in SCHEMAS.items():
        if other_mode != args.mode and (out / f"{other_mode}.state.json").exists() and set(schema.values()) & set(SCHEMAS[args.mode].values()):
            raise ValueError("其他处理模式会使用相同的输出文件；请指定新的 --output-dir")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise ValueError("已有进度与本次输入或配置不一致；请指定新的 --output-dir")
    else:
        if any((out / f"{kind}.xlsx").exists() for kind in SCHEMAS[args.mode].values()):
            raise ValueError("输出文件已存在但没有对应进度；请指定新的 --output-dir")
        state = {"signature": signature, "completed": {}}
        atomic_json(state_path, state)
    failures = []
    for idx, terms_batch in enumerate(batches):
        if str(idx) in state["completed"]:
            continue
        batch = [{"original_unit": term} for term in terms_batch] if args.mode == "normalize" else terms_batch
        print(f"处理第 {idx + 1}/{len(batches)} 批", flush=True)
        result = None
        for attempt in range(args.retries):
            try:
                response = client.chat.completions.create(model=args.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}], temperature=0.1, stream=False)
                result = validate(parse_response(response.choices[0].message.content), args.mode, batch)
                break
            except Exception as exc:
                print(f"第 {attempt + 1}/{args.retries} 次调用或解析失败：{type(exc).__name__}", file=sys.stderr)
                if attempt + 1 < args.retries:
                    time.sleep(2)
        if result is None:
            failures.append(idx + 1)
        else:
            state["completed"][str(idx)] = result
            atomic_json(state_path, state)
            export(state, args.mode, out)
        if idx < len(batches) - 1:
            time.sleep(args.sleep)
    export(state, args.mode, out)
    print(f"已完成 {len(state['completed'])}/{len(batches)} 批，结果保存在 {out}")
    if failures:
        print(f"失败批次：{failures}；重新运行相同命令可重试。", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        print("请先设置 DEEPSEEK_API_KEY（或 OPENAI_API_KEY）环境变量。", file=sys.stderr)
        return 2
    try:
        from openai import OpenAI
        return execute(args, OpenAI(api_key=key, base_url=args.base_url, max_retries=0))
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
