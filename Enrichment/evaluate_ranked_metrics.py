#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从已保存的富集统计计算 Top-k 指标，不重算或修改富集结果。

conda run -n ner_env python evaluate_ranked_metrics.py
"""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from run_enrichment_comparison import ALL, BASELINE, FIXED, IDENTITY, joined, split_terms


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "data/output/enrichment_comparison"
HIERARCHICAL = "本体一对一匹配"
P_THRESHOLD = 0.05
BASELINE_MINIMUM = 1
RANK_SCORES = ["Recall@k", "Precision@k", "F1@k", "Jaccard@k"]
GROUP_COLUMNS = ["分析方法", "p值类型", "p值比较符", "p值阈值", "频数阈值", "匹配方式"]
RANK_COLUMNS = IDENTITY + [
    "分析方法", "p值类型", "p值比较符", "p值阈值", "频数阈值", "排序位置", "功效名称", "排序分数",
    "分数越小越优", "原始p值", "BH-FDR", "支持药物数",
]
DETAIL_COLUMNS = IDENTITY + GROUP_COLUMNS + [
    "k", "标准功效数", "候选预测总数", "实际预测数", "Precision分母", "命中数TP",
    "未匹配预测数FP", "未命中标准数FN", "少于k的空位数", "边界同分术语总数",
    "边界同分已选术语数", "边界截断同分", "标准功效", "有序预测功效",
    "匹配功效对", "未匹配预测功效", "未命中标准功效",
] + RANK_SCORES

@dataclass(frozen=True)
class RankedTerm:
    term: str
    score: float
    support: int
    p_value: Optional[float] = None


def matched_pairs(predictions: Sequence[str], standards: Set[str],
                  children: Mapping[str, Set[str]]) -> List[Tuple[str, str]]:
    """返回(预测词,标准词)。本体口径为最大基数二分匹配，两端均最多使用一次。"""
    predictions = list(dict.fromkeys(predictions))
    adjacency = {
        prediction: sorted(
            (standard for standard in standards
             if prediction in children.get(standard, {standard})),
            key=lambda standard: (standard != prediction, standard),
        )
        for prediction in predictions
    }
    owner: Dict[str, str] = {}

    def augment(prediction: str, visited: Set[str]) -> bool:
        for standard in adjacency[prediction]:
            if standard in visited:
                continue
            visited.add(standard)
            if standard not in owner or augment(owner[standard], visited):
                owner[standard] = prediction
                return True
        return False

    for prediction in predictions:
        augment(prediction, set())
    position = {term: index for index, term in enumerate(predictions)}
    return sorted(((prediction, standard) for standard, prediction in owner.items()),
                  key=lambda pair: (position[pair[0]], pair[1]))


def score_counts(tp: int, prediction_count: int, standard_count: int,
                 k: int) -> dict:
    """Top-k 的P分母为固定k；集合Jaccard使用真实集合大小，不把缺失空位当术语。"""
    if min(tp, prediction_count, standard_count) < 0 or tp > min(prediction_count, standard_count):
        raise ValueError("无效的TP/集合大小")
    if k < 1 or prediction_count > k:
        raise ValueError("k须为正整数，且实际预测数不能超过k")
    if standard_count == 0:
        return {name: np.nan for name in RANK_SCORES}
    precision = tp / k
    recall = tp / standard_count
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = prediction_count + standard_count - tp
    return {
        "Precision@k": precision, "Recall@k": recall, "F1@k": f1,
        "Jaccard@k": tp / union,
    }


def tie_boundary(ranking: Sequence[RankedTerm], k: int) -> Tuple[int, int, bool]:
    if not ranking:
        return 0, 0, False
    count = min(k, len(ranking))
    score = ranking[count - 1].score
    total = sum(term.score == score for term in ranking)
    selected = sum(term.score == score for term in ranking[:count])
    return total, selected, total > selected


def rank_candidates(frame: pd.DataFrame, method: str) -> Dict[str, List[RankedTerm]]:
    """确定性排序；不使用标准功效来打破并列。"""
    if frame.duplicated(["方剂ID", "功效名称"]).any():
        raise ValueError(f"{method}的输入存在重复方剂—功效记录")
    if method == BASELINE:
        selected = frame[frame["直接标注频数"] >= BASELINE_MINIMUM].copy()
        selected = selected.sort_values(["方剂ID", "直接标注频数", "功效名称"],
                                        ascending=[True, False, True], kind="stable")
        columns = ["方剂ID", "功效名称", "直接标注频数"]
        groups = defaultdict(list)
        for fid, term, frequency in selected[columns].itertuples(index=False, name=None):
            groups[fid].append(RankedTerm(term, float(frequency), int(frequency)))
    else:
        q = pd.to_numeric(frame["BH-FDR"], errors="coerce")
        selected = frame[(frame["计算状态"] == "已计算") & q.notna()
                         & (q < P_THRESHOLD) & (frame["处方命中数k"] > 0)].copy()
        selected["BH-FDR"] = q.loc[selected.index]
        selected = selected.sort_values(["方剂ID", "BH-FDR", "处方命中数k", "功效名称"],
                                        ascending=[True, True, False, True], kind="stable")
        columns = ["方剂ID", "功效名称", "BH-FDR", "超几何p值", "处方命中数k"]
        groups = defaultdict(list)
        for fid, term, q_value, p_value, support in selected[columns].itertuples(index=False, name=None):
            groups[fid].append(RankedTerm(term, float(q_value), int(support), float(p_value)))
    return dict(groups)


def detail_row(identity: dict, method: str, threshold: Optional[float],
               ranking: Sequence[RankedTerm], standards: Set[str], children,
               k: int) -> dict:
    selected = list(ranking[:k])
    terms = [term.term for term in selected]
    pairs = matched_pairs(terms, standards, children)
    tp = len(pairs)
    matched_predictions = {pair[0] for pair in pairs}
    matched_standards = {pair[1] for pair in pairs}
    row = dict(identity, **{
        "分析方法": method, "p值类型": "BH-FDR" if threshold is not None else None,
        "p值比较符": "<" if threshold is not None else None, "p值阈值": threshold,
        "频数阈值": BASELINE_MINIMUM if method == BASELINE else None, "匹配方式": HIERARCHICAL,
        "标准功效数": len(standards), "实际预测数": len(terms), "命中数TP": tp,
        "未匹配预测数FP": len(terms) - tp, "未命中标准数FN": len(standards) - tp,
        "标准功效": joined(standards), "有序预测功效": "|".join(terms),
        "匹配功效对": "|".join(f"{p}=>{t}" for p, t in pairs),
        "未匹配预测功效": joined(set(terms) - matched_predictions),
        "未命中标准功效": joined(standards - matched_standards),
    })
    total_ties, selected_ties, cut_tie = tie_boundary(ranking, k)
    row.update({"k": k, "候选预测总数": len(ranking), "Precision分母": k,
                "少于k的空位数": max(0, k - len(terms)),
                "边界同分术语总数": total_ties, "边界同分已选术语数": selected_ties,
                "边界截断同分": cut_tie})
    row.update(score_counts(tp, len(terms), len(standards), k))
    return row


def summarize(rows: List[dict]) -> List[dict]:
    keys = GROUP_COLUMNS + ["k"]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, records in groups.items():
        valid = [row for row in records if row["标准功效数"] > 0]
        item = dict(zip(keys, key))
        item.update({"方剂总数": len(records), "有效评价方剂数": len(valid)})
        for metric in RANK_SCORES:
            item[metric] = float(np.mean([row[metric] for row in valid])) if valid else np.nan
        item.update({
            "平均实际预测数": float(np.mean([row["实际预测数"] for row in valid])) if valid else np.nan,
            "无预测结果方剂数": sum(row["实际预测数"] == 0 for row in valid),
        })
        item.update({"预测不足k的方剂数": sum(row["实际预测数"] < item["k"] for row in valid),
                     "边界截断同分方剂数": sum(row["边界截断同分"] for row in valid)})
        result.append(item)
    return result


def compare_with_baseline(summary: List[dict]) -> List[dict]:
    """按 k 和指标并排列出 baseline、两种富集方法及其差值。"""
    values = {(row["分析方法"], row["k"]): row for row in summary}
    result = []
    for k in sorted({row["k"] for row in summary}):
        for metric in RANK_SCORES:
            baseline = values[(BASELINE, k)][metric]
            all_value = values[(ALL, k)][metric]
            fixed_value = values[(FIXED, k)][metric]
            result.append({
                "k": k, "指标": metric, "Baseline": baseline,
                "全功效_BH-FDR<0.05": all_value,
                "全功效减Baseline_百分点": (all_value - baseline) * 100,
                "固定层级_BH-FDR<0.05": fixed_value,
                "固定层级减Baseline_百分点": (fixed_value - baseline) * 100,
            })
    return result


def write_csv(path: Path, rows: List[dict], columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args) -> Path:
    if args.source_dir is None:
        candidates = sorted(p for p in SOURCE_ROOT.glob("run_*")
                            if (p / "12_运行参数与数据指纹.json").is_file())
        if not candidates:
            raise FileNotFoundError("未找到完整富集结果，请先运行 run_enrichment_comparison.py，或指定 --source-dir")
        source = candidates[-1].resolve()
    else:
        source = args.source_dir.resolve()
    files = {
        "inputs": source / "00_方剂输入与匹配.csv",
        "hierarchy": source / "03_功效继承关系.csv",
        "baseline": source / "04_baseline完整频数.csv",
        "all": source / "05_全功效完整富集结果.csv",
        "fixed": source / "06_固定层级完整富集结果.csv",
    }
    input_hashes = {str(path): sha256(path) for path in files.values()}
    frame = pd.read_csv(files["inputs"], keep_default_na=False,
                        dtype={"方剂代码": str, "方剂ID": str}, float_precision="round_trip")
    if frame.empty or frame["方剂ID"].duplicated().any():
        raise ValueError("方剂输入为空或存在重复ID")
    hierarchy = pd.read_csv(files["hierarchy"], keep_default_na=False)
    children = hierarchy.groupby("上位功效")["下位功效"].agg(set).to_dict()
    baseline = pd.read_csv(files["baseline"], keep_default_na=False)
    column_types = {"方剂ID": str, "功效名称": str}
    columns = ["方剂ID", "功效名称", "超几何p值", "BH-FDR", "处方命中数k", "计算状态"]
    all_terms = pd.read_csv(files["all"], dtype=column_types, usecols=columns, float_precision="round_trip")
    fixed_terms = pd.read_csv(files["fixed"], dtype=column_types, usecols=columns, float_precision="round_trip")
    known_ids = set(frame["方剂ID"])
    for name, data in [(BASELINE, baseline), (ALL, all_terms), (FIXED, fixed_terms)]:
        if set(data["方剂ID"]) - known_ids:
            raise ValueError(f"{name}包含无法对应输入的方剂ID")

    output = (args.output_dir.resolve() if args.output_dir else
              ROOT / "data/output/ranked_metrics" /
              datetime.now().strftime("run_%Y%m%d_%H%M%S_%f"))
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"输出目录必须为空：{output}")
    output.mkdir(parents=True, exist_ok=True)
    configs = [(BASELINE, None, baseline), (ALL, P_THRESHOLD, all_terms),
               (FIXED, P_THRESHOLD, fixed_terms)]
    detail, ranking_rows = [], []
    for method, threshold, data in configs:
        groups = rank_candidates(data, method)
        print(f"评价 {method} / BH-FDR阈值={threshold}，方剂数={len(frame)}", flush=True)
        for record in frame.to_dict("records"):
            identity = {key: record[key] for key in IDENTITY}
            standards = set(split_terms(record["标准功效集合"]))
            ranking = groups.get(record["方剂ID"], [])
            for rank, candidate in enumerate(ranking, start=1):
                ranking_rows.append(dict(identity, **{
                    "分析方法": method, "p值类型": "BH-FDR" if threshold is not None else None,
                    "p值比较符": "<" if threshold is not None else None, "p值阈值": threshold,
                    "频数阈值": BASELINE_MINIMUM if method == BASELINE else None,
                    "排序位置": rank, "功效名称": candidate.term,
                    "排序分数": candidate.score, "分数越小越优": method != BASELINE,
                    "原始p值": candidate.p_value,
                    "BH-FDR": candidate.score if method != BASELINE else None,
                    "支持药物数": candidate.support,
                }))
            for k in args.k_values:
                detail.append(detail_row(identity, method, threshold,
                                         ranking, standards, children, k))
    top_summary = summarize(detail)
    write_csv(output / "00_预测功效排序.csv", ranking_rows, RANK_COLUMNS)
    write_csv(output / "01_逐方剂TopK指标.csv", detail, DETAIL_COLUMNS)
    write_csv(output / "02_TopK指标汇总.csv", top_summary)
    write_csv(output / "03_与baseline比较.csv", compare_with_baseline(top_summary))
    write_csv(output / "05_各方剂标准功效.csv", frame[IDENTITY + ["标准功效集合", "标准功效数"]].to_dict("records"))
    for path, digest in input_hashes.items():
        if sha256(Path(path)) != digest:
            raise RuntimeError(f"运行期间源文件发生变化：{path}")
    metadata = {
        "source_directory": str(source), "source_files_sha256": input_hashes,
        "script_sha256": sha256(Path(__file__)), "python": platform.python_version(),
        "parameters": {"k_values": args.k_values, "p_value_type": "BH-FDR", "p_threshold": P_THRESHOLD,
                       "p_comparison": "<", "baseline_min": BASELINE_MINIMUM},
        "definitions": {
            "Precision@k": "TP/k；不足k项时分母仍为k，不补入未达阈值的术语",
            "Recall@k": "TP/标准功效数",
            "F1@k": "Precision@k与Recall@k的调和平均；均为0时记0",
            "Jaccard@k": "TP/(实际前k预测数+标准功效数-TP)，使用真实集合，不计缺失空位",
            "hierarchical": "预测词同名或为标准功效下位词，采用一对一最大基数匹配；与此前多对多覆盖率不同",
            "selection": "富集结果采用完整精度BH-FDR<0.05；baseline使用所有出现过的直接功效",
            "ties": "Baseline按频数降序、术语名升序；富集按BH-FDR升序、命中药物数降序、术语名升序；不使用标准答案破同分",
            "empty_standard": "保留明细，指标留空，不参与均值",
            "empty_prediction": "有标准功效但无预测时，所有指标记0",
            "aggregation": "各指标均为有效方剂的宏平均；F1先逐方剂计算再平均",
        },
        "counts": {"prescriptions": len(frame), "configurations": len(configs),
                   "ranking_rows": len(ranking_rows), "topk_detail_rows": len(detail),
                   "topk_summary_rows": len(top_summary)},
        "references": {
            "Precision@k": "https://developers.google.com/machine-learning/glossary/metrics",
            "F1": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html",
            "Jaccard": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html",
        },
    }
    (output / "06_指标口径与运行参数.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{output}", flush=True)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="富集结果目录；默认使用最新的完整运行结果")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--k-values", nargs="+", type=int, choices=[1, 3, 5, 10, 20], default=[1, 3, 5, 10, 20])
    args = parser.parse_args(argv)
    args.k_values = sorted(set(args.k_values))
    return args


if __name__ == "__main__":
    run(parse_args())
