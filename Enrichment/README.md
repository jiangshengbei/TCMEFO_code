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

统计口径详见[富集分析说明](富集分析对比说明.md)和[排序指标说明](排序指标评价说明.md)。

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

## 统计口径

- 全功效方法以方中药物直接标注的功效并集为候选；固定层级方法以预设清单为候选。两者均按功效后代统计命中，使用超几何检验，并保留 BH 校正值。
- Baseline 按方中不同药物的直接功效计频，所有出现过的功效均参与排序，包括频数为 1 的功效。两种富集结果均使用原始 p 值 **<0.05**，不使用 BH 值筛选；p 等于 0.05 时不纳入。
- Baseline 按频数降序，富集结果按完整精度的 p 值升序排列；并列按固定规则处理，不使用标准答案。输出记录边界同分情况。
- 仅输出本体一对一匹配：预测词可以同名或为标准功效的下位词，使用一对一最大匹配。两种预测词只指向同一个标准功效时最多计一次 TP。
- 四种指标先逐方剂计算，再对标准功效非空的方剂取宏平均。Precision@k 分母固定为 k，Jaccard@k 使用实际预测集合大小，详见[指标说明](排序指标评价说明.md)。
- 未匹配药名默认计入处方药物数但不贡献命中；未匹配标准功效保留在评价分母。详见数据匹配问题表。

## 测试

```bash
python -m unittest discover -s tests -v
```
