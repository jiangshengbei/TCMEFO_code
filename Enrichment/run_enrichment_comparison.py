#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量比较两种功效富集方法与直接功效频数 baseline。

运行：conda run -n ner_env python run_enrichment_comparison.py
输入文件只读；输出为 UTF-8 BOM CSV 和 JSON，不设置表格样式。
候选选择、命中统计及 BH 检验范围沿用原脚本，p 值不提前舍入。
"""

import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set

import numpy as np
import pandas as pd
import scipy
from scipy.stats import hypergeom


ROOT = Path(__file__).resolve().parent
ALL = "全功效富集"
FIXED = "固定层级富集"
BASELINE = "Baseline"
P_THRESHOLD = 0.05
IDENTITY = ["方剂ID", "源Excel行号", "方剂代码", "方剂名称"]
ENRICH_COLUMNS = IDENTITY + [
    "分析方法", "规范后组成", "背景药物总数N", "功效名称", "处方中药数m",
    "本体匹配中药数", "背景命中数K", "处方命中数k", "命中药物",
    "超几何p值", "BH-FDR", "参与BH校正", "BH检验项数", "计算状态",
]
BASE_COLUMNS = IDENTITY + ["功效名称", "直接标注频数", "支持药物", "纳入baseline"]
ISSUE_COLUMNS = IDENTITY + ["问题类型", "原始值", "处理方式"]


def split_terms(value, separator: str = "|") -> List[str]:
    """去空白和空项、稳定去重；不做模糊匹配或同义词替换。"""
    if value is None or pd.isna(value):
        return []
    return list(dict.fromkeys(x.strip() for x in str(value).split(separator) if x.strip()))


def joined(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def require_columns(frame: pd.DataFrame, columns: Sequence[str], path: Path):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺少列：{sorted(missing)}")


def union_sets(values: Iterable[Set[str]]) -> Set[str]:
    result: Set[str] = set()
    for value in values:
        result.update(value)
    return result


@dataclass
class Ontology:
    parents: Dict[str, Set[str]]
    children: Dict[str, Set[str]]
    herb_direct: Dict[str, Set[str]]
    effect_direct_herbs: Dict[str, Set[str]]
    effect_hit_herbs: Dict[str, Set[str]]
    effect_background_herbs: Dict[str, Set[str]]
    codes: Dict[str, Set[str]]
    cuis: Dict[str, Set[str]]

    @property
    def total_herbs(self) -> int:
        return len(self.herb_direct)


def load_ontology(path: Path, separator: str = "|") -> Ontology:
    frame = pd.read_excel(path, dtype=str)
    require_columns(frame, ["树结构编码", "术语", "中药实例"], path)
    frame = frame.dropna(subset=["树结构编码", "术语"]).copy()
    for column in ["树结构编码", "术语", "中药实例"]:
        frame[column] = frame[column].fillna("").str.strip()
    frame = frame[(frame["树结构编码"] != "") & (frame["术语"] != "")]
    if frame.empty:
        raise ValueError("功效本体没有有效节点")
    code_to_term: Dict[str, str] = {}
    codes, cuis = defaultdict(set), defaultdict(set)
    herb_direct, direct_herbs = defaultdict(set), defaultdict(set)
    for row in frame.to_dict("records"):
        code, term = row["树结构编码"], row["术语"]
        if code in code_to_term and code_to_term[code] != term:
            raise ValueError(f"同一树编码对应多个术语：{code}")
        code_to_term[code] = term
        codes[term].add(code)
        if text(row.get("TCMEF_CUI概念编码")):
            cuis[term].add(text(row["TCMEF_CUI概念编码"]))
        for herb in split_terms(row["中药实例"], separator):
            herb_direct[herb].add(term)
            direct_herbs[term].add(herb)

    # 对所有编码路径取并集，等价于原脚本的编码前缀关系。
    # 同一术语多次出现时合并，不使用 term -> 单个编码 的映射。
    parents = {term: {term} for term in codes}
    children = {term: {term} for term in codes}
    for code, term in code_to_term.items():
        parts = code.split(".")
        for depth in range(1, len(parts)):
            ancestor = code_to_term.get(".".join(parts[:depth]))
            if ancestor is not None:
                parents[term].add(ancestor)
                children[ancestor].add(term)

    # 保留原脚本对背景和处方命中的两种实现口径。
    extended_herbs = {term: set() for term in codes}
    for term, herbs in direct_herbs.items():
        for ancestor in parents[term]:
            extended_herbs[ancestor].update(herbs)
    hit_herbs = {
        term: union_sets(direct_herbs[child] for child in descendants)
        for term, descendants in children.items()
    }
    background_herbs = {
        term: union_sets(extended_herbs[child] for child in descendants)
        for term, descendants in children.items()
    }
    if not herb_direct:
        raise ValueError("本体中没有中药实例，无法建立背景")
    return Ontology(parents, children, dict(herb_direct), dict(direct_herbs),
                    hit_herbs, background_herbs, dict(codes), dict(cuis))


def bh_adjust(p_values: Sequence[float]) -> np.ndarray:
    """完整精度 BH：排序、从后向前取累计最小值、还原顺序。"""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return p
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("BH 输入必须是 [0, 1] 内的有限 p 值")
    order = np.argsort(p, kind="stable")
    sorted_q = p[order] * len(p) / np.arange(1, len(p) + 1)
    sorted_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(sorted_q, 1.0)
    return q


def enrichment_rows(herbs: Set[str], candidates: Iterable[str], ontology: Ontology,
                    method: str, identity: Mapping, composition: str,
                    thresholds: Sequence[float]) -> List[dict]:
    """固定版保留零命中行，但按原版规定排除在 BH 范围外，q 留空。"""
    n, m = ontology.total_herbs, len(herbs)
    matched = len(herbs & ontology.herb_direct.keys())
    rows = []
    for effect in sorted(set(candidates)):
        hits = herbs & ontology.effect_hit_herbs.get(effect, set())
        k = len(hits)
        big_k = len(ontology.effect_background_herbs.get(effect, set()))
        if effect not in ontology.children:
            state, p = "功效不在本体中", np.nan
        elif big_k == 0:
            state, p = "无背景关联药物", np.nan
        elif m == 0:
            state, p = "处方药物集合为空", np.nan
        elif m > n:
            state, p = "处方药物数超过背景总数", np.nan
        else:
            state, p = "已计算", float(hypergeom.sf(k - 1, n, big_k, m))
            if not np.isfinite(p):
                raise ValueError(f"{identity['方剂ID']} / {effect} 的超几何检验结果无效")
        use_bh = bool(np.isfinite(p) and (method != FIXED or k > 0))
        row = dict(identity, **{
            "分析方法": method, "规范后组成": composition, "背景药物总数N": n,
            "功效名称": effect, "处方中药数m": m, "本体匹配中药数": matched,
            "背景命中数K": big_k, "处方命中数k": k, "命中药物": joined(hits),
            "超几何p值": p, "BH-FDR": np.nan, "参与BH校正": use_bh,
            "BH检验项数": 0, "计算状态": state,
        })
        rows.append(row)
    tested = [row for row in rows if row["参与BH校正"]]
    for row in rows:
        row["BH检验项数"] = len(tested)
    for row, q in zip(tested, bh_adjust([r["超几何p值"] for r in tested])):
        row["BH-FDR"] = float(q)
    for row in rows:
        for threshold in thresholds:
            row[f"BH-FDR<{threshold:g}"] = bool(
                np.isfinite(row["BH-FDR"]) and row["BH-FDR"] < threshold
            )
    return rows


def save_csv(path: Path, rows: Iterable[dict], columns: Sequence[str]):
    # CSV 不含字体、颜色等格式。UTF-8 BOM 便于 Excel 直接识别中文。
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def save_background(output: Path, ontology: Ontology, fixed: Set[str]):
    rows = []
    for effect in sorted(ontology.children):
        rows.append({
            "功效名称": effect, "树结构编码": joined(ontology.codes[effect]),
            "CUI编码": joined(ontology.cuis.get(effect, set())),
            "背景药物总数N": ontology.total_herbs,
            "背景命中数K": len(ontology.effect_background_herbs[effect]),
            "直接关联药物数": len(ontology.effect_direct_herbs.get(effect, set())),
            "含后代关联药物数": len(ontology.effect_hit_herbs[effect]),
            "含自身后代术语数": len(ontology.children[effect]),
            "固定层级候选": effect in fixed,
            "背景与处方功效归属一致": (
                ontology.effect_background_herbs[effect] == ontology.effect_hit_herbs[effect]
            ),
        })
    save_csv(output / "01_本体功效背景.csv", rows, list(rows[0]))
    save_csv(output / "02_中药直接功效关联.csv",
             ({"中药名称": herb, "直接功效": term}
              for herb in sorted(ontology.herb_direct)
              for term in sorted(ontology.herb_direct[herb])), ["中药名称", "直接功效"])
    save_csv(output / "03_功效继承关系.csv",
             ({"上位功效": ancestor, "下位功效": child, "是否自身": ancestor == child}
              for ancestor in sorted(ontology.children)
              for child in sorted(ontology.children[ancestor])),
             ["上位功效", "下位功效", "是否自身"])


def run(args) -> Path:
    source, tree_path, fixed_path = [Path(p).resolve() for p in
                                     [args.prescriptions, args.ontology, args.fixed_effects]]
    frame = pd.read_excel(source, dtype=str)
    require_columns(frame, [args.name_column, args.herb_column, args.standard_column], source)
    if args.limit is not None:
        frame = frame.iloc[:args.limit].copy()
    if frame.empty:
        raise ValueError("没有待分析方剂")
    ontology = load_ontology(tree_path, args.separator)
    fixed_frame = pd.read_excel(fixed_path, dtype=str)
    require_columns(fixed_frame, [args.fixed_column], fixed_path)
    fixed = {text(x) for x in fixed_frame[args.fixed_column] if text(x)}
    if not fixed:
        raise ValueError("固定层级功效集合为空")

    output = (Path(args.output_dir).resolve() if args.output_dir else
              ROOT / "data" / "output" / "enrichment_comparison" /
              datetime.now().strftime("run_%Y%m%d_%H%M%S_%f"))
    if output in {source.parent, tree_path.parent, fixed_path.parent}:
        raise ValueError("请将输出放在独立结果目录中")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"输出目录非空，避免覆盖已有结果：{output}")
    output.mkdir(parents=True, exist_ok=True)
    print(f"输入 {len(frame)} 条方剂，本体 {len(ontology.children)} 个术语，背景 {ontology.total_herbs} 味药", flush=True)

    issues, inputs, baseline_rows = [], [], []
    all_rows, fixed_rows = [], []
    for index, row in enumerate(frame.to_dict("records"), start=1):
        identity = {
            "方剂ID": f"F{index:06d}", "源Excel行号": index + 1,
            "方剂代码": text(row.get(args.code_column)), "方剂名称": text(row[args.name_column]),
        }
        composition = text(row[args.herb_column])
        input_herbs = set(split_terms(composition, args.separator))
        unmatched = input_herbs - ontology.herb_direct.keys()
        for herb in sorted(unmatched):
            action = "保留在处方药物数m中，不贡献命中" if args.unknown_herbs == "keep" else "从分析药物集合中排除"
            issues.append(dict(identity, **{"问题类型": "未匹配中药", "原始值": herb, "处理方式": action}))
        if unmatched and args.unknown_herbs == "error":
            raise ValueError(f"{identity['方剂名称']} 包含未匹配药名：{sorted(unmatched)}")
        herbs = input_herbs if args.unknown_herbs == "keep" else input_herbs - unmatched
        standards = set(split_terms(row[args.standard_column], args.separator))
        unknown_standards = standards - ontology.children.keys()
        for standard in sorted(unknown_standards):
            issues.append(dict(identity, **{"问题类型": "标准功效未匹配本体", "原始值": standard,
                                           "处理方式": "保留评价分母；不做本体下位词扩展"}))
        for missing, label in [(not standards, "标准功效为空"), (not herbs, "分析药物集合为空")]:
            if missing:
                issues.append(dict(identity, **{"问题类型": label, "原始值": "",
                                               "处理方式": "保留记录；空标准的评价指标留空"}))
        inputs.append(dict(row, **identity, **{
            "分析药物集合": joined(herbs), "原处方唯一药名数": len(input_herbs),
            "分析处方药物数m": len(herbs), "本体匹配中药数": len(input_herbs) - len(unmatched),
            "未匹配中药": joined(unmatched), "标准功效集合": joined(standards),
            "标准功效数": len(standards), "本体未匹配标准功效": joined(unknown_standards),
        }))
        supporters = defaultdict(set)
        for herb in sorted(herbs):
            for effect in ontology.herb_direct.get(herb, set()):
                supporters[effect].add(herb)
        baseline = set(supporters)
        for effect in sorted(supporters):
            baseline_rows.append(dict(identity, **{
                "功效名称": effect, "直接标注频数": len(supporters[effect]),
                "支持药物": joined(supporters[effect]), "纳入baseline": effect in baseline,
            }))
        method_results = {
            ALL: enrichment_rows(herbs, supporters.keys(), ontology, ALL, identity, composition, [P_THRESHOLD]),
            FIXED: enrichment_rows(herbs, fixed, ontology, FIXED, identity, composition, [P_THRESHOLD]),
        }
        all_rows.extend(method_results[ALL])
        fixed_rows.extend(method_results[FIXED])
        if index % 100 == 0 or index == len(frame):
            print(f"已分析 {index}/{len(frame)} 条方剂", flush=True)

    print("正在保存完整中间结果……", flush=True)
    save_csv(output / "00_方剂输入与匹配.csv", inputs, list(inputs[0]))
    save_background(output, ontology, fixed)
    save_csv(output / "04_baseline完整频数.csv", baseline_rows, BASE_COLUMNS)
    enrich_columns = ENRICH_COLUMNS + [f"BH-FDR<{P_THRESHOLD:g}"]
    save_csv(output / "05_全功效完整富集结果.csv", all_rows, enrich_columns)
    save_csv(output / "06_固定层级完整富集结果.csv", fixed_rows, enrich_columns)
    for effect in sorted(fixed - ontology.children.keys()):
        issues.append({"问题类型": "固定层级术语未匹配本体", "原始值": effect,
                       "处理方式": "保留候选记录，p与BH值留空"})
    save_csv(output / "11_数据匹配问题.csv", issues, ISSUE_COLUMNS)
    metadata = {
        "input_files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in [source, tree_path, fixed_path]},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_executable": sys.executable,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "definitions": {
            "all_candidates": "处方药物直接功效并集，沿用全功效原脚本",
            "fixed_candidates": "固定层级清单全部术语，保留零命中记录",
            "baseline": "直接标注、按不同药物计频数，所有出现过的功效均为候选",
            "bh": "每方剂每方法分别校正；固定层级版只对k>0项校正，其余q留空",
            "selection": "显著性标记依据未舍入的BH-FDR<0.05；空BH值不纳入",
            "unmatched_standard": "保留分母，不进行同义词或模糊匹配",
        },
        "counts": {"prescriptions": len(frame), "ontology_terms": len(ontology.children),
                   "background_herbs": ontology.total_herbs, "fixed_candidates": len(fixed),
                   "all_enrichment_rows": len(all_rows), "fixed_enrichment_rows": len(fixed_rows),
                   "baseline_rows": len(baseline_rows),
                   "issue_rows": len(issues)},
        "output_files": sorted(path.name for path in output.glob("*.csv")),
    }
    (output / "12_运行参数与数据指纹.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成。结果目录：{output}", flush=True)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prescriptions", type=Path, default=ROOT / "data/raw/方剂数据.xlsx")
    parser.add_argument("--ontology", type=Path, default=ROOT / "data/raw/TCMEFO_本体术语编码.xlsx")
    parser.add_argument("--fixed-effects", type=Path, default=ROOT / "data/raw/固定层级富集术语.xlsx")
    parser.add_argument("--output-dir", type=Path, help="独立的空输出目录；默认自动生成带时间戳的目录")
    parser.add_argument("--name-column", default="方名")
    parser.add_argument("--code-column", default="代码")
    parser.add_argument("--herb-column", default="规范后组成")
    parser.add_argument("--standard-column", default="规范功效")
    parser.add_argument("--fixed-column", default="层级")
    parser.add_argument("--separator", default="|")
    parser.add_argument("--unknown-herbs", choices=["keep", "exclude", "error"], default="keep",
                        help="未匹配药物：keep沿用原脚本计入m；exclude排除；error报错")
    parser.add_argument("--limit", type=int, help="只分析前N条，用于试运行")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("limit必须为正整数")
    if not args.separator:
        parser.error("separator不能为空")
    return args


if __name__ == "__main__":
    run(parse_args())
