# 中药方剂功效富集与 Top-k 评价

基于中药功效本体计算方剂功效富集，并与药物直接功效频数 baseline 比较。评价指标为 Precision@k、Recall@k、F1@k 和 Jaccard@k，默认 k = 1、3、5、10、20。

## 文件结构

```text
├── run_enrichment_comparison.py  # 两种富集分析、baseline 和中间统计
├── evaluate_ranked_metrics.py    # Top-k 评价
├── enrichment_all_efficacy.py   # 原始全功效富集脚本
├── enrichment_fixed_level.py    # 原始固定层级富集脚本
├── requirements.txt
├── tests/
└── data/
    ├── raw/                     # 输入 Excel
    └── output/                  # 运行生成，不纳入 Git
```

## 环境

使用 Python 3.9 或更高版本：

```bash
python -m pip install -r requirements.txt
```

也可以先使用 `conda activate ner_env`，再安装依赖。

## 准备数据

默认从 `data/raw/` 读取以下文件，首个工作表包含指定列：

| 文件 | 必需列 | 用途 |
| --- | --- | --- |
| `TCMEFO_本体术语编码.xlsx` | `树结构编码`、`术语`、`中药实例` | 功效层级和药物实例 |
| `固定层级富集术语.xlsx` | `层级` | 固定层级候选功效 |
| `方剂数据.xlsx` | `方名`、`规范后组成`、`规范功效` | 方剂、药物和评价标准；`代码`列可选 |

组成、功效和中药实例中的多个词用 `|` 分隔。功效本体的原始数据地址见 [Figshare 数据集](https://doi.org/10.6084/m9.figshare.32677743)。

## 运行

在项目根目录依次执行：

```bash
python run_enrichment_comparison.py --output-dir data/output/enrichment_run
python evaluate_ranked_metrics.py --source-dir data/output/enrichment_run
```

第一条命令保存全部富集统计和 baseline 频数，第二条命令读取中间结果生成 Top-k 指标。输出目录须不存在或为空。省略第一条命令的 `--output-dir` 时会自动创建带时间戳的目录；评价时可通过 `--source-dir` 指定它。若省略 `--source-dir`，程序自动选择 `data/output/enrichment_comparison/` 下按目录名称排序最新的完整运行结果。试运行也会产生完整结果，请显式指定目录以避免误选。

```bash
# 只处理前 10 条方剂
python run_enrichment_comparison.py --limit 10 --output-dir data/output/example_10
python evaluate_ranked_metrics.py --source-dir data/output/example_10

# 只评价指定 k 值；可选 1、3、5、10、20
python evaluate_ranked_metrics.py --source-dir data/output/enrichment_run --k-values 5 10

python run_enrichment_comparison.py --help
python evaluate_ranked_metrics.py --help
```

输出为 UTF-8 BOM CSV，Excel 可直接打开，包括完整排序、逐方剂指标及匹配证据、汇总指标和运行参数。

如已有旧版富集结果，只要完整结果 CSV 包含 `BH-FDR` 列，就可以用新版 `evaluate_ranked_metrics.py` 重新评价；应指定新的空输出目录。旧版评价结果不会自动更新，不能与新口径直接混用。

## 统计口径

- 全功效方法以方中药物直接标注的功效并集为候选；固定层级方法以预设清单为候选。两者均按功效后代统计命中，使用超几何检验，并分别对每个方剂、每种方法进行 BH 校正。
- 沿用原有校正范围：全功效对可计算的候选项校正；固定层级只对处方命中药物数大于 0 的可计算项校正，其他项的 BH 值留空。由于候选项或校正范围依赖观察到的处方命中情况，不能直接将这一结果视为对全部预设假设提供标准 BH 假发现率控制。
- 两种富集结果均按完整精度的 **BH-FDR < 0.05** 筛选，等于 0.05 或 BH 值为空时不纳入。完整富集表同时保留原始 p 值、BH-FDR 和 `BH-FDR<0.05` 标记；排序结果也同时保留两种 p 值。
- Baseline 按方中不同药物的直接功效计频，所有出现过的功效均参与排序，包括频数为 1 的功效。Baseline 按频数降序；富集结果按 BH-FDR 升序，再按处方命中数降序和功效名称升序排列，不使用标准答案。输出记录边界同分情况。
- 仅输出本体一对一匹配：预测词可以同名或为标准功效的下位词，使用一对一最大匹配。两种预测词只指向同一个标准功效时最多计一次 TP。
- 四种指标先逐方剂计算，再对标准功效非空的方剂取宏平均。Precision@k 分母固定为 k，Jaccard@k 使用实际预测集合大小。
- 未匹配药名默认计入处方药物数但不贡献命中；未匹配标准功效保留在评价分母。详见数据匹配问题表。

原始脚本 `enrichment_all_efficacy.py` 和 `enrichment_fixed_level.py` 的输出按 BH-FDR 排序，但仍保留所有可输出的结果，不按 0.05 过滤；它们沿用原先的舍入口径。推荐使用上述两个主流程脚本进行完整精度的筛选和评价。

## 测试

```bash
python -m unittest discover -s tests -v
```
