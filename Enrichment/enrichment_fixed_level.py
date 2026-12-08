# -*- coding: utf-8 -*-
"""
中药处方功效富集分析工具（基于Excel树结构）
功能说明：
1. 从Excel读取功效树结构，构建功效继承关系
2. 读取方剂数据，提取中药组成
3. 从功效树中构建中药-功效映射关系（支持继承扩展）
4. 执行富集分析（超几何检验）- 仅针对固定层级功效
5. BH-FDR校正
"""

import time
from typing import Dict, Set, List, Tuple, Any
from collections import defaultdict

import pandas as pd
import scipy.stats as stats
import numpy as np

# ====================== 配置项（集中管理） ======================
CONFIG = {
    "tree_excel_path": "data/raw/TCMEFO_V7_260609_本体术语编码.xlsx",  # 功效树结构Excel路径
    "prescription_excel": "data/raw/方剂数据.xlsx",  # 方剂Excel路径（使用自定义Excel时修改此路径）
    "fixed_effect_excel": "data/raw/固定层级富集术语.xlsx",  # 固定层级功效Excel路径
    "fixed_effect_col": "层级",  # 固定层级功效列名
    "output_excel": "data/output/result_fixed_level.xlsx",  # 输出结果路径
    "herb_separator": "|",  # 中药分隔符
    "p_value_precision": 6,  # P值保留小数位数
    "fdr_precision": 6,  # FDR校正值保留小数位数
    "use_sample_data": True  # 是否使用示例数据（True=使用示例，False=读取方剂Excel文件）
}

# ====================== 核心数据结构类型定义 ======================
EffectParentsMap = Dict[str, Set[str]]  # 功效→所有父功效(含自身)
EffectChildrenMap = Dict[str, Set[str]]  # 功效→所有子功效(含自身)
HerbEffectMap = Dict[str, Set[str]]  # 中药→功效集合


# ====================== 1. 功效树结构处理 ======================
def load_effect_tree(tree_excel_path: str) -> Tuple[
    EffectParentsMap, EffectChildrenMap, Dict[str, str], Dict[str, str]
]:
    """
    加载功效树结构并构建继承映射
    
    Args:
        tree_excel_path: 功效树Excel文件路径
    
    Returns:
        effect_parents_map: 功效→所有父功效(含自身)
        effect_children_map: 功效→所有子功效(含自身)
        code2term: 编码→术语映射
        term2code: 术语→编码映射
    """
    print("正在加载Excel功效树结构...")
    start_time = time.time()
    
    # 读取并校验数据
    df_tree = pd.read_excel(tree_excel_path)
    required_cols = ["树结构编码", "术语", "中药实例"]
    if not all(col in df_tree.columns for col in required_cols):
        raise ValueError(f"功效树Excel必须包含列：{required_cols}")
    
    # 数据清洗
    df_tree = df_tree.dropna(subset=["树结构编码", "术语"])
    df_tree["树结构编码"] = df_tree["树结构编码"].astype(str).str.strip()
    df_tree["术语"] = df_tree["术语"].astype(str).str.strip()
    df_tree["中药实例"] = df_tree["中药实例"].fillna("").astype(str).str.strip()
    
    # 构建基础映射
    code2term = dict(zip(df_tree["树结构编码"], df_tree["术语"]))
    term2code = dict(zip(df_tree["术语"], df_tree["树结构编码"]))
    
    # 构建继承映射
    effect_parents_map: EffectParentsMap = defaultdict(set)
    effect_children_map: EffectChildrenMap = defaultdict(set)
    
    # 遍历每个功效节点构建继承关系
    for _, row in df_tree.iterrows():
        current_term = row["术语"]
        current_code = row["树结构编码"]
        
        # 初始化：包含自身
        effect_parents_map[current_term].add(current_term)
        effect_children_map[current_term].add(current_term)
        
        # 构建父节点映射（向上继承）
        code_parts = current_code.split(".")
        parent_codes = [
            ".".join(code_parts[:i]) 
            for i in range(len(code_parts)-1, 0, -1)
        ]
        for p_code in parent_codes:
            if p_code in code2term:
                effect_parents_map[current_term].add(code2term[p_code])
        
        # 构建子节点映射（向下继承）
        for other_code, other_term in code2term.items():
            if other_code == current_code:
                continue
            if other_code.startswith(f"{current_code}."):
                effect_children_map[current_term].add(other_term)
    
    # 输出加载信息
    elapsed = time.time() - start_time
    print(f"✅ 功效树结构加载完成，耗时：{elapsed:.2f}s")
    print(f"📊 功效节点总数：{len(effect_parents_map)}")
    
    return effect_parents_map, effect_children_map, code2term, term2code


# ====================== 新增：加载固定层级功效列表 ======================
def load_fixed_effect_list() -> Set[str]:
    """
    加载指定Excel中的固定层级功效列表
    
    Returns:
        fixed_effects: 固定层级功效集合
    """
    print("\n========== 加载固定层级功效列表 ==========")
    print(f"📂 读取固定层级功效Excel文件：{CONFIG['fixed_effect_excel']}")
    
    # 读取Excel
    df_fixed = pd.read_excel(CONFIG["fixed_effect_excel"])
    
    # 校验列名
    if CONFIG["fixed_effect_col"] not in df_fixed.columns:
        raise ValueError(
            f"固定层级功效Excel缺少指定列：{CONFIG['fixed_effect_col']}\n"
            f"当前Excel包含列：{df_fixed.columns.tolist()}"
        )
    
    # 数据清洗
    df_fixed = df_fixed.dropna(subset=[CONFIG["fixed_effect_col"]])
    df_fixed[CONFIG["fixed_effect_col"]] = df_fixed[CONFIG["fixed_effect_col"]].astype(str).str.strip()
    
    # 提取功效集合
    fixed_effects = set(df_fixed[CONFIG["fixed_effect_col"]].tolist())
    
    # 空值检查
    if not fixed_effects:
        raise ValueError("固定层级功效列表为空！请检查Excel数据")
    
    print(f"✅ 固定层级功效列表加载完成")
    print(f"📊 固定层级功效数量：{len(fixed_effects)}")
    print(f"🔍 前5个固定功效示例：{list(fixed_effects)[:5]}")
    
    return fixed_effects


# ====================== 2. 方剂数据处理 ======================
def get_sample_prescription_data() -> pd.DataFrame:
    """
    获取示例方剂数据（方便快速测试）
    可直接在此处修改/添加示例数据，格式：[方剂名称, 中药组成]
    """
    sample_data = [
        ["四物汤", "熟地黄|当归|白芍|川芎"],
        # 可在此处继续添加更多示例方剂...
    ]
    df_sample = pd.DataFrame(sample_data, columns=["方剂名称", "中药组成"])
    print(f"📝 使用示例方剂数据，共{len(df_sample)}个示例方剂")
    return df_sample


def load_custom_prescription_data(prescription_excel_path: str) -> pd.DataFrame:
    """
    加载自定义Excel方剂数据
    Excel文件要求：
    1. 必须包含"方剂名称"和"中药组成"两列
    2. 中药组成列使用 | 分隔（可在CONFIG中修改分隔符）
    3. 示例Excel格式：
       方剂名称 | 中药组成
       四物汤   | 熟地黄|当归|白芍|川芎
    """
    print(f"\n📂 读取自定义方剂Excel文件：{prescription_excel_path}")
    df_prescription = pd.read_excel(prescription_excel_path)
    
    # 校验必要列
    required_cols = ["方剂名称", "中药组成"]
    if not all(col in df_prescription.columns for col in required_cols):
        raise ValueError(
            f"自定义方剂Excel格式错误！必须包含以下列：{required_cols}\n"
            "请检查Excel文件列名是否正确，或使用示例数据测试"
        )
    
    # 基础清洗
    df_prescription = df_prescription.dropna(subset=["方剂名称", "中药组成"])
    df_prescription["方剂名称"] = df_prescription["方剂名称"].astype(str).str.strip()
    df_prescription["中药组成"] = df_prescription["中药组成"].astype(str).str.strip()
    
    print(f"✅ 自定义方剂数据加载完成，共{len(df_prescription)}个方剂")
    return df_prescription


def load_prescription_data() -> pd.DataFrame:
    """
    统一加载方剂数据入口（自动选择示例/自定义数据）
    """
    print("\n========== 方剂数据加载 ==========")
    if CONFIG["use_sample_data"]:
        # 使用示例数据
        return get_sample_prescription_data()
    else:
        # 使用自定义Excel数据
        return load_custom_prescription_data(CONFIG["prescription_excel"])


def process_prescription_herbs(
    herb_str: str, 
    herb_separator: str = "|"
) -> Tuple[List[str], Set[str]]:
    """
    处理处方中药组成，提取中药列表
    
    Args:
        herb_str: 中药组成字符串（如"熟地黄|当归|白芍|川芎"）
        herb_separator: 中药分隔符
    
    Returns:
        herbs_list: 去重后的中药列表
        herbs_set: 中药集合
    """
    if pd.isna(herb_str):
        return [], set()
    
    # 拆分并清洗中药列表
    herbs_list = [
        herb.strip() 
        for herb in herb_str.split(herb_separator) 
        if herb.strip()
    ]
    herbs_set = set(herbs_list)
    
    return herbs_list, herbs_set


# ====================== 3. 中药-功效映射构建 ======================
def build_herb_effect_mapping(
    df_tree: pd.DataFrame,
    effect_parents_map: EffectParentsMap,
    herb_separator: str = "|"
) -> Tuple[HerbEffectMap, HerbEffectMap, int]:
    """
    从功效树构建中药-功效映射
    
    Args:
        df_tree: 功效树DataFrame
        effect_parents_map: 功效父节点映射
        herb_separator: 中药分隔符
    
    Returns:
        herb_effect_base: 基础中药-功效映射（原始）
        herb_effect_extended: 扩展中药-功效映射（含继承）
        total_unique_herbs: 总唯一中药数
    """
    print("\n正在构建中药-功效映射关系（含继承扩展）...")
    start_time = time.time()
    
    # 构建基础映射（从中药实例列提取）
    herb_effect_base: HerbEffectMap = defaultdict(set)
    for _, row in df_tree.iterrows():
        current_effect = row["术语"]
        herb_str = row["中药实例"]
        
        if not herb_str or herb_str == "nan":
            continue
        
        # 拆分中药实例
        herbs = [
            h.strip() 
            for h in herb_str.split(herb_separator) 
            if h.strip()
        ]
        # 关联功效到中药
        for herb in herbs:
            herb_effect_base[herb].add(current_effect)
    
    # 构建扩展映射（向上继承所有父功效）
    herb_effect_extended: HerbEffectMap = defaultdict(set)
    for herb, base_effects in herb_effect_base.items():
        extended_effects = set()
        for effect in base_effects:
            extended_effects.update(effect_parents_map.get(effect, {effect}))
        herb_effect_extended[herb] = extended_effects
    
    # 统计背景信息
    all_unique_herbs = set(herb_effect_extended.keys())
    total_unique_herbs = len(all_unique_herbs)
    
    # 输出构建信息
    elapsed = time.time() - start_time
    print(f"✅ 中药-功效映射构建完成，耗时：{elapsed:.2f}s")
    print(f"📊 总唯一中药数：{total_unique_herbs}")
    
    return herb_effect_base, herb_effect_extended, total_unique_herbs


def calculate_effect_background(
    effect_children_map: EffectChildrenMap,
    herb_effect_extended: HerbEffectMap,
    fixed_effects: Set[str]  # 新增：仅计算固定功效的背景
) -> Dict[str, int]:
    """
    计算每个固定功效的背景中药数
    
    Args:
        effect_children_map: 功效子节点映射
        herb_effect_extended: 扩展中药-功效映射
        fixed_effects: 固定层级功效集合
    
    Returns:
        effect_total: 每个固定功效关联的背景中药数
    """
    print("\n正在计算固定层级功效背景统计数据...")
    effect_total = defaultdict(int)
    all_herbs = set(herb_effect_extended.keys())
    
    # 仅遍历固定功效列表
    for effect in fixed_effects:
        # 跳过不在功效树中的功效
        if effect not in effect_children_map:
            print(f"⚠️  警告：固定功效「{effect}」不在功效树中，将跳过")
            continue
        
        # 获取当前功效的所有子功效
        all_children = effect_children_map.get(effect, {effect})
        # 统计关联的中药数（每个中药仅计数1次）
        herb_count = 0
        for herb in all_herbs:
            herb_effects = herb_effect_extended[herb]
            if herb_effects & all_children:
                herb_count += 1
        effect_total[effect] = herb_count
    
    print("✅ 固定层级功效背景统计完成")
    return effect_total


# ====================== 4. 富集分析核心逻辑（修改） ======================
def enrichment_analysis(
    herbs: List[str],
    herb_effect_base: HerbEffectMap,
    effect_children_map: EffectChildrenMap,
    effect_total: Dict[str, int],
    total_herbs: int,
    fixed_effects: Set[str],  # 新增：仅分析固定功效
    p_precision: int = 6
) -> List[Dict[str, Any]]:
    """
    对单个处方执行富集分析（仅针对固定层级功效）
    
    Args:
        herbs: 处方中药列表
        herb_effect_base: 基础中药-功效映射
        effect_children_map: 功效子节点映射
        effect_total: 固定功效背景统计
        total_herbs: 背景总中药数
        fixed_effects: 固定层级功效集合
        p_precision: P值保留小数位数
    
    Returns:
        富集分析结果列表
    """
    herb_set = set(herbs)
    m = len(herb_set)  # 处方中唯一中药数
    result_list = []
    
    # 仅遍历固定功效列表
    for effect in fixed_effects:
        # 跳过无背景数据的功效
        K = effect_total.get(effect, 0)
        if K == 0 or m == 0:
            continue
        
        # 获取当前功效的所有子功效
        all_children = effect_children_map.get(effect, {effect})
        
        # 统计处方命中数
        k = 0  # 继承扩展后的命中数
        for herb in herb_set:
            herb_effects = herb_effect_base.get(herb, set())
            # 匹配任意子功效则计数
            if herb_effects & all_children:
                k += 1
        
        # 超几何检验
        p_hyper = stats.hypergeom.sf(k-1, total_herbs, K, m)
        
        # 构建结果项
        result_list.append({
            "功效名称": effect,
            "处方命中数": k,
            "背景总数": K,
            "超几何p值": round(p_hyper, p_precision)
        })
    
    return result_list


def benjamini_hochberg_correction(
    p_values: List[float],
    precision: int = 6
) -> np.ndarray:
    """
    BH-FDR校正
    
    Args:
        p_values: P值列表
        precision: 校正值保留小数位数
    
    Returns:
        校正后的FDR值数组
    """
    p_array = np.array(p_values)
    n = len(p_array)
    
    if n <= 1:
        return np.round(p_array, precision)
    
    # 排序并计算校正值
    sorted_idx = np.argsort(p_array)
    sorted_p = p_array[sorted_idx]
    q_values = sorted_p * n / (np.arange(n) + 1)
    
    # 从后往前修正，保证q值非递增
    for i in range(n-2, -1, -1):
        q_values[i] = min(q_values[i], q_values[i+1])
    
    # 恢复原始顺序
    q_final = np.empty_like(p_array)
    q_final[sorted_idx] = q_values
    
    return np.round(np.minimum(q_final, 1.0), precision)


# ====================== 5. 主流程 ======================
def main():
    """主执行函数"""
    # 打印使用指引（醒目提示）
    print("="*60)
    print("📢 中药处方功效富集分析工具 - 固定层级版")
    print("="*60)
    print("🔧 配置说明：")
    print("   1. 使用示例数据：CONFIG['use_sample_data'] = True（默认）")
    print("   2. 使用自定义Excel：CONFIG['use_sample_data'] = False")
    print("      - 需配置CONFIG['prescription_excel']为你的Excel文件路径")
    print("      - Excel必须包含'方剂名称'和'中药组成'列")
    print("      - 中药组成使用 | 分隔（可修改CONFIG['herb_separator']）")
    print("   3. 固定层级功效配置：")
    print("      - CONFIG['fixed_effect_excel']：固定功效列表Excel路径")
    print("      - CONFIG['fixed_effect_col']：固定功效列名（默认'功效名称'）")
    print("="*60)
    
    try:
        # 1. 加载功效树结构
        effect_parents_map, effect_children_map, code2term, term2code = load_effect_tree(
            CONFIG["tree_excel_path"]
        )
        
        # 2. 加载固定层级功效列表（新增核心步骤）
        fixed_effects = load_fixed_effect_list()
        
        # 重新读取功效树数据用于构建中药-功效映射
        df_tree = pd.read_excel(CONFIG["tree_excel_path"])
        df_tree = df_tree.dropna(subset=["树结构编码", "术语"])
        df_tree["树结构编码"] = df_tree["树结构编码"].astype(str).str.strip()
        df_tree["术语"] = df_tree["术语"].astype(str).str.strip()
        df_tree["中药实例"] = df_tree["中药实例"].fillna("").astype(str).str.strip()
        
        # 3. 构建中药-功效映射
        herb_effect_base, herb_effect_extended, total_herbs = build_herb_effect_mapping(
            df_tree,
            effect_parents_map,
            CONFIG["herb_separator"]
        )
        
        # 4. 计算固定功效背景统计
        effect_total = calculate_effect_background(
            effect_children_map,
            herb_effect_extended,
            fixed_effects  # 仅计算固定功效的背景
        )
        
        # 5. 加载方剂数据
        df_prescription = load_prescription_data()
        
        # 6. 处理每个处方的中药组成
        print("\n正在处理处方中药组成...")
        herb_process_results = [
            process_prescription_herbs(herb_str, CONFIG["herb_separator"])
            for herb_str in df_prescription["中药组成"]
        ]
        df_prescription[["处方中药列表", "处方中药集合"]] = pd.DataFrame(
            herb_process_results,
            index=df_prescription.index
        )
        
        # 7. 批量执行富集分析（仅针对固定功效）
        print("\n正在执行固定层级功效富集分析...")
        final_results = []
        start_time = time.time()
        
        for _, row in df_prescription.iterrows():
            prescription_base = {
                "方剂名称": row["方剂名称"],
                "中药组成": row["中药组成"],
                "处方中药数": len(row["处方中药集合"])
            }
            
            # 执行富集分析（修改：传入固定功效列表，移除处方功效集合参数）
            enrich_results = enrichment_analysis(
                row["处方中药列表"],
                herb_effect_base,
                effect_children_map,
                effect_total,
                total_herbs,
                fixed_effects,  # 仅分析固定功效
                CONFIG["p_value_precision"]
            )
            
            if not enrich_results:
                final_results.append(prescription_base)
                continue
            
            # ========== 新增：过滤命中数为0的富集结果 ==========
            enrich_results_filtered = [item for item in enrich_results if item["处方命中数"] > 0]
            if not enrich_results_filtered:
                final_results.append(prescription_base)
                continue
            # ==================================================
            
            # BH-FDR校正（使用过滤后的结果）
            p_values = [item["超几何p值"] for item in enrich_results_filtered]
            fdr_values = benjamini_hochberg_correction(
                p_values,
                CONFIG["fdr_precision"]
            )
            
            # 添加校正结果并排序
            for enrich_item, fdr in zip(enrich_results_filtered, fdr_values):
                enrich_item["BH-FDR"] = fdr
            
            # 按 BH 校正值排序，再按原始 p 值和功效名称处理并列
            enrich_results_sorted = sorted(
                enrich_results_filtered,  # 使用过滤后的结果排序
                key=lambda x: (x["BH-FDR"], x["超几何p值"], x["功效名称"])
            )
            
            # 合并基础信息和富集结果
            for item in enrich_results_sorted:
                final_results.append({**prescription_base, **item})
        
        # 8. 生成最终DataFrame并保存
        df_final = pd.DataFrame(final_results)
        
        # 调整列顺序
        main_columns = [
            "方剂名称", "中药组成", "处方中药数", "功效名称",
            "处方命中数", "背景总数", "超几何p值", "BH-FDR"
        ]
        # 保留所有列，确保不丢失数据
        all_columns = main_columns + [
            col for col in df_final.columns if col not in main_columns
        ]
        df_final = df_final.reindex(columns=all_columns)
        
        # 保存结果
        df_final.to_excel(CONFIG["output_excel"], index=False)
        
        # 输出完成信息
        total_elapsed = time.time() - start_time
        print(f"\n✅ 固定层级功效富集分析完成！总耗时：{total_elapsed:.1f}秒")
        print(f"📁 结果已保存至：{CONFIG['output_excel']}")
        print(f"📊 生成结果行数：{len(df_final)}")
        
    except Exception as e:
        print(f"\n❌ 执行出错：{str(e)}")
        raise

# ====================== 执行入口 ======================
if __name__ == "__main__":
    # 运行主程序
    main()
