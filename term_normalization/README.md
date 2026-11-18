# 古籍中药功效术语拆分与候选生成

基于原研究脚本整理的命令行项目，使用兼容 OpenAI 接口的大语言模型（默认 DeepSeek）处理古籍中药功效术语。项目包含两个阶段，以及原始的一步法：

- `split`：过滤无效表述，将复合术语拆分为最小语义单元，并标记维度与拆分说明。
- `normalize`：对拆分单元生成 5 个带 1–5 分评分的规范化候选。
- `combined`：原 `request.py` 的一步法，同时输出拆分、首选规范术语、5 个备选和过滤结果。

这些结果用于研究和人工审核。模型输出与评分并非经过权威标准验证，不能直接作为医疗建议或最终标准术语。模型调用会将输入术语发送给所配置的 API 服务商，使用前请确认数据适合发送。

## 安装

需要 Python 3.10 或更新版本、API 密钥及网络连接。在项目目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

设置密钥：

```bash
export DEEPSEEK_API_KEY="你的密钥"  # Windows PowerShell: $env:DEEPSEEK_API_KEY="你的密钥"
```

程序也支持使用 `OPENAI_API_KEY`。`.env.example` 仅作变量名示例，程序不会自动读取 `.env` 文件。默认模型和接口为 `deepseek-chat` 和 `https://api.deepseek.com`；可通过 `--model`、`--base-url` 或环境变量 `LLM_MODEL`、`LLM_BASE_URL` 修改。其他兼容接口的模型需要自行确认能遵循这些提示词并返回相应 JSON。

## 快速开始

仓库提供少量示例数据，运行时会产生 API 调用和费用：

```bash
# 第一步：拆分和过滤
python -m tcm_terms split --input examples/terms.csv --output-dir output/split

# 第二步：以第一步的拆分表作为输入
python -m tcm_terms normalize --input output/split/split.xlsx --output-dir output/normalize
```

第一步输出 `split.xlsx`（原始术语、最小语义单元、维度判定、拆分逻辑说明）和 `filter.xlsx`（剔除术语、理由）；第二步输出 `normalize.xlsx`（最小语义单元、维度、5 个备选及评分）。空结果也会写出带列名的表。`normalize` 会按最小语义单元去重，不会把第一步的维度传入模型，与原始 `main_2.py` 一致；输出维度来自模型生成。

使用一步法：

```bash
python -m tcm_terms combined --input examples/terms.csv --output-dir output/combined
```

输出 `combined_split.xlsx`、`combined_normalize.xlsx` 和 `filter.xlsx`。一步法中的“首选 + 5 个备选”与第二阶段的“5 个带评分候选”结构不同。为避免覆盖 `filter.xlsx`，一步法和拆分阶段应使用不同的输出目录。

## 使用自己的数据

支持 UTF-8 CSV 和 `.xlsx`。默认读取第一个工作表；第一阶段和一步法默认读取 `古籍中药功效术语` 列，第二阶段读取 `最小语义单元` 列。也可以指定列和工作表：

```bash
python -m tcm_terms split --input data/terms.xlsx --column 术语列名 --sheet Sheet1 --limit 10 --output-dir output/my-split
python -m tcm_terms normalize --input examples/units.csv --batch-size 5 --prompt 2 --output-dir output/my-normalize
```

`--limit` 在去空和去重后取前 N 条；默认处理所有数据。`--batch-size` 默认拆分/一步法为 10、候选为 5；`--sleep` 控制批次间隔，`--retries` 控制每批总尝试次数。执行 `python -m tcm_terms --help` 查看全部参数。

原 `prompt.py` 中三个候选提示词均被保留，默认采用原 `main_2.py` 使用的第 3 版，可用 `--prompt 1|2|3` 切换。**第 1、3 版原提示词明确要求包含一个低分错误候选**，这些候选是研究审核材料，不应视为推荐术语。不同版本规则可能冲突，请根据研究方案选择并人工复核。

## 进度和失败重试

每完成一批，程序先把结果保存到输出目录的 `<模式>.state.json`，再更新 Excel。中断后使用完全相同的输入、批次大小、模型、接口和提示词重新运行，已完成批次会跳过，失败批次会重新尝试。改变这些设置时请使用新的 `--output-dir`；进度文件包含模型输出，需按输入数据同等管理。失败时程序返回非零退出状态；错误信息只显示异常类型，不回显服务端异常详情。

程序检查 JSON 结构；候选阶段还检查每批输入的覆盖情况、5 个候选及分数范围。拆分和一步法的剔除项可能是原术语中的片段，程序无法自动确认其语义完整性：请检查遗漏、错拆及模型生成内容。注意模型可能返回格式不正确的结果，程序会按 `--retries` 重试。

## 文件说明

```text
tcm_terms/cli.py       命令行、模型调用、断点续跑和导出
tcm_terms/prompts.py   原脚本中提取的提示词
examples/              可公开的少量示例 CSV
tests/                 不调用 API 的自动化测试
requirements.txt       Python 依赖
```

原始 Excel 数据、模型输出、进度文件和密钥均未包含在项目中。`.gitignore` 默认排除 Excel、`.env`、输出目录及进度文件；上传前仍请自行检查 `git status` 和将要提交的文件。原脚本中使用的 API 密钥没有带入本仓库；如果该密钥曾被泄露或提交公开仓库，请在服务商处撤销并更换。

运行离线测试：

```bash
python -m unittest discover -s tests -v
```
