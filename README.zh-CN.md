[English](README.md) | 简体中文

# Amazon 游戏商品数据的探索与挖掘

[![CI](https://github.com/blossom-rt/amazon-games-mining/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/blossom-rt/amazon-games-mining/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

基于 Amazon Review Data (2018) 的 Video_Games 品类，融合两类异构数据：

- **用户评论**：非结构化文本 + 评分、时间、verified 等字段。
- **商品元数据**：半结构化 JSON，含类目、品牌、价格、`also_buy`、`also_view` 等。

项目覆盖数据治理、关联规则、评论分类、商品聚类、可解释性与一键复现。

## 5 分钟读懂

**一句话**：把 Amazon 游戏评论和商品元数据接成一张宽表，先划定“哪些商品算游戏本体”，再在同一口径上做共购规则、好评分类和商品分层，最后用看板和脚本复现全部结果。

**先看边界，否则后面所有数字都对不上**：

```text
84,819 条商品记录
  → 按 asin 去重，剩 71,911 件
  → 剔除配件、主机、DLC、同捆、误录商品
  → 40,259 件游戏本体商品 / 1,456,092 条评论
```

评论覆盖 2,565,349 条中的 56.76%。例如“Xbox 手柄”“主机套装”“季票”这类标题或类目会被排除；“游戏本体”才保留。判断规则和 226 件边界复核见 [scope_definition](docs/scope_definition.md) 与 [scope_audit](docs/scope_audit.md)。

**数据流**：

```text
JSONL 评论 + 商品 JSON
  → 解析 / 去重
  → 游戏本体边界
  → 47 列宽表 / 36 个建模特征
  → 关联规则、分类、聚类
  → 图表、看板、报告
```

**最值得先记住的三个结果**：

- 分类：线性 SVM 的 5 折宏 F1 为 **0.8635**，10 折复验 **0.8642**（p=0.00195）；仅文本反而高于文本+元数据，说明评分主要由评论文本驱动。
- 规则：19,032 个购物篮，得到 **932 条**去重规则；`also_buy` 是推荐位，不是真实购买篮。
- 聚类：k=4，轮廓系数 **0.209**，bootstrap ARI **0.9849**；四个簇主要按热度和共购结构分层，不是按评分高低分层。

**术语速查**：

| 术语 | 在这里的意思 |
|---|---|
| `in_scope` | 该商品是否算“游戏本体”，是规则/分类/聚类的统一样本口径 |
| OOF | 折外预测，每条样本只由没见过它的模型预测 |
| 宏 F1 | 正、负两类 F1 的算术平均，避免多数类掩盖少数类 |
| PR-AUC | 正类精确率-召回率曲线下面积，适合正类占多数但错判代价高的场景 |
| ARI | 调整兰德指数，衡量两次聚类结果的一致性 |
| 轮廓系数 | 簇内紧、簇间远的程度，0.209 说明分离偏弱 |
| `also_buy` | 商品页的推荐位共现关系，不是收银小票 |
| BGE | 句向量模型，作为 TF-IDF 的对照，不替换主模型 |

**从 clone 到第一张结果图**：

```bash
python src/download.py
python src/parse.py
python src/scope.py
python src/build_features.py
python src/governance.py
```

前四步生成 `data/processed/` 下的 parquet 和折文件，第五步生成治理报告与 EDA 图。完整分类约 8 分钟，七步全量约 14 分钟；已有产物时用 `python src/run_all.py --check` 只校验、不重跑。

**按目的读**：

- 只想了解项目：本段 → [数据概览](#数据概览) → [关键结果](#关键结果) → [核心发现](#核心发现)。
- 想复现：本段最短路径 → [环境](#环境) → [运行命令](#运行命令) → [一键复现](#一键复现)。
- 想改模型或规则：先看 [feature_dictionary](docs/feature_dictionary.md)、[classification_report](docs/classification_report.md)、[rules_review](docs/rules_review.md)，再看对应脚本。

## 快速导航

| 文档主题 | 入口 |
|---|---|
| 数据来源、字段与边界 | [data_source](docs/data_source.md)、[data_dictionary](docs/data_dictionary.md)、[scope_definition](docs/scope_definition.md) |
| 特征与折划分 | [feature_dictionary](docs/feature_dictionary.md) |
| 治理与缺失/异常 | [governance_report](docs/governance_report.md)、[scope_audit](docs/scope_audit.md) |
| 分类模型与错误分析 | [classification_report](docs/classification_report.md) |
| 规则复核 | [rules_review](docs/rules_review.md) |
| 环境与看板 | [setup](docs/setup.md)、[dashboard_guide](docs/dashboard_guide.md)、[streamlit_deploy](docs/streamlit_deploy.md) |
| 图表复现 | [figure_reproduction](docs/figure_reproduction.md) |
| 文档索引 | [docs](docs/README.md) |
| 项目结构 | [目录结构](#目录结构) |

## 分析阶段

下表按数据链路列出各阶段及其产物：

| 阶段 | 内容 |
|---|---|
| P0 | gzip JSON Lines 解析为 parquet，字段字典回填 |
| P1 | 缺失机制、填补策略、异常值、一致性检查与 EDA |
| P2 | 评论 × 商品宽表，时间窗与交互特征，分层分组折 |
| P2.5 | 游戏本体边界判定，固定 P3/P4/P5 样本口径 |
| P3 | `also_buy` 关联规则，Apriori / FP-Growth 对比 |
| P4 | 评论情感分类，5 折与 10 折评估，错误分析与 SHAP |
| P5 | 商品聚类，肘部法、轮廓系数、bootstrap ARI |
| P6 | `run_all.py`、`04_repro.ipynb`、运行日志与结果归档 |
| 补充分析 | 校准、句向量、消融、词级、时间、网络、链接预测、决策曲线 |
| 交互看板 | Streamlit 4 视图、2 个联动筛选 |

模块分工：P3 关联规则、P5 聚类及对应的规则/聚类文档由 [@coldcodefish](https://github.com/coldcodefish) 负责；P0–P2.5 数据链路、P4 分类、P6 一键复现、Streamlit/静态看板，以及 README、环境、字段字典、治理与分类文档由 [@blossom-rt](https://github.com/blossom-rt) 负责。`main` 为稳定发布分支，`dev` 为集成分支。

## 数据概览

| 项目 | 数值 |
|---|---|
| 评论 | 2,565,349 条 |
| 商品原始记录 | 84,819 条（官方标称 84,893） |
| 商品去重后 | 71,911 件 |
| 游戏本体样本 | 40,259 件商品 / 1,456,092 条评论 |
| 正向评论（4–5 星） | 74.75% |
| 宽表 | 2,565,349 × 47；36 个建模特征、31 个衍生特征 |
| 时间范围 | 1997-11 — 2018-10 |

两个源文件放在 `data/raw/`，不纳入版本控制：

```text
Video_Games.json.gz        493.7 MB   评论
meta_Video_Games.json.gz    50.8 MB   商品元数据
```

校验值、官方字段与引用格式见 [data_source](docs/data_source.md)。

## 关键结果

### 关联规则

19,032 个购物篮，`also_buy` 只保留游戏本体商品对。

| support / confidence | 原始规则 | 去重后 | Apriori | FP-Growth |
|---|---:|---:|---:|---:|
| 0.020 / 0.15 | 0 | 0 | 0.00 s | 0.04 s |
| 0.010 / 0.20 | 42 | 21 | 0.34 s | 0.09 s |
| 0.005 / 0.10 | 1,864 | 932 | 72.76 s | 9.09 s |
| 默认（0.005 / 0.20） | 1,855 | 932 | 66.5 s | 8.4 s |

- FP-Growth 在低支持度组约快 **8 倍**，规则集与 Apriori 完全一致。
- 932 条规则中 34 条为同系列，conviction 中位数 3.21。
- 头部规则集中在同系列 / hidden-object 下载版互推，跨系列没有稳定组合。

### 评论分类

5 折 OOF，按 `asin` 分组，同一商品不跨折。

| 模型 | 宏 F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|
| Dummy | 0.4277 | 0.7475 | 0.5000 |
| 逻辑回归（SGD） | 0.8583 | 0.9838 | 0.9551 |
| 线性 SVM（SGD） | **0.8635** | **0.9837** | **0.9569** |
| HistGradientBoosting | 0.7849 | 0.9701 | 0.9160 |
| 随机森林 | 0.7747 | 0.9673 | 0.9086 |

- 5 折 Wilcoxon `p=0.0625`；10 折复验 `p=0.001953`，说明 5 折的 p 值主要是样本量下限。
- 仅文本宏 F1 **0.8727**，合并元数据反而降到 **0.8635**；仅元数据只有 0.5788。
- BGE-small 全量 1,456,092 条、10 折、300 字符、RTX 4060 GPU：宏 F1 **0.8658**，哈希 TF-IDF 0.8197；配对差 0.0461，95% CI [0.0419, 0.0506]，`p=0.001953`；嵌入 1,052 秒、全流程 2,580 秒。60k 抽样为 0.8243 对 0.7540，方向一致。
- 口径说明：主分类使用 3,000 字符哈希 TF-IDF，宏 F1 为 0.8635；全量 BGE 仅高 0.0023，且嵌入成本较高，因此 BGE 更适合作为短文本/句义场景的补充，不替换主模型。
- 否定范围特征把宏 F1 从 0.8689 提到 0.8785；否定子集错误率 15.95%→14.39%，转折 17.64%→16.35%。

| BGE-small 与哈希 TF-IDF 对比（145.6 万条，≤300 字符） | 典型样本 SHAP 误差归因 |
| :---: | :---: |
| ![BGE-small 与哈希 TF-IDF 对比](results/figures/fig38_embedding_compare.png) | ![典型样本 SHAP 误差归因](results/figures/fig34_classify_shap.png) |

### 商品聚类

40,259 件游戏本体商品、13 个聚类特征，`k=4`：

- 轮廓系数 **0.209**
- bootstrap ARI **0.9849**（95% 区间 0.9296–0.9976）

| 簇 | 商品数 | 平均评分 | 平均评论量 | verified | 价格观测率 |
|---|---:|---:|---:|---:|---:|
| 0 中等热度·评分偏低 | 7,797 | 3.641 | 25.4 | 0.700 | 0.0001 |
| 1 高热度·共购密集 | 11,877 | 4.011 | 94.5 | 0.638 | 0.1511 |
| 2 长尾·共购稀疏 | 18,430 | 3.747 | 5.9 | 0.662 | 0.1814 |
| 3 中等热度·Software | 2,155 | 3.671 | 12.5 | 0.709 | 0.3926 |

四簇主要按热度与共购结构分开，评分差异很弱；簇名宜按热度/共购结构解释，不宜表述为评分分层。

### 工程复现

七步全量 847.3 秒，状态 `ok`：

| 步骤 | 耗时 |
|---|---:|
| parse | 93.4 s |
| scope | 4.7 s |
| build_features | 109.9 s |
| governance | 15.3 s |
| rules | 101.5 s |
| classify | 492.5 s |
| cluster | 29.6 s |

运行日志写入 `results/tables/run_log.json`，含 git 提交、耗时、硬件与每步产物。

## 补充实验

补充实验不改变七步主链的样本口径，用于检验稳健性与业务解释。

### 评估稳健性

| 实验 | 结果 | 结论 |
|---|---|---|
| 10 折复验 | SVM 宏 F1 0.8642±0.0088；配对差 0.4365（95% CI 0.4314–0.4417） | 5 折 p=0.0625 不是“无差异” |
| 概率校准 | ECE 0.088→0.00036；Brier 0.0849→0.0695 | isotonic 明显改善概率质量 |
| 句向量 | 全量 300 字符：BGE 0.8658 vs TF-IDF 0.8197；p=0.001953 | 短文本有增益，但主模型 0.8635 仅差 0.0023，成本高 |
| 时间外推 | 2015+ 宏 F1 0.9028–0.9133；回测 2003–2006 降到 0.756–0.776 | 2015 后稳定，早期样本不宜视为同分布 |
| 模态消融 | 文本 0.8727 / 元数据 0.5788 / 合并 0.8635 | 文本是主信号，元数据没有稳定增量 |

### 业务解释与网络结构

| 实验 | 结果 | 结论 |
|---|---|---|
| 聚类外部验证 | 留出 12,078 件；评论量 ε²=0.437、also_buy ε²=0.479、评分仅 0.006 | 簇仍按热度/共购分层 |
| 聚类方法对比 | GMM 0.1441；HDBSCAN 2 簇 0.3119；有价子集 0.2102 | 均未优于 KMeans k=4 |
| 三张网络 | also_buy / also_view / 共同评论人；跨主品类 1.15% / 1.77% / 2.59% | 推荐网络比浏览/评论网络更窄 |
| 链接预测 | 共同邻居 Recall@10 0.436、Recall@50 0.725；热度 0.010 | 推荐位可由共现结构补全，但不是购买预测 |
| 边界复核 | 226 件强硬件词候选；前 30 条中 21 纯硬件、8 同捆、1 纯游戏 | 边界判定不按标题一刀切；Retro 另有 1,154 件被排除 |

### 业务阈值

20 万抽样、按 `asin` 5 折，isotonic 校准：

| 用途 | 阈值 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 人工审核起点（FN=5×FP） | 0.17 | 0.871 | 0.987 | 0.925 |
| 高置信自动通过 | 0.46 | 0.928 | 0.955 | 0.941 |
| 默认阈值 | 0.50 | 0.934 | 0.948 | 0.941 |

- 0.17 的净收益 0.714，全部判正为 0.694。
- 0.46 的净收益 0.666，全部判正为 0.530。
- 0.01 的净收益最高，但已接近“全部判正”，不适合当运营阈值。

## 核心发现

1. **评分的驱动力几乎全在文本。** 仅文本宏 F1 0.8727，高于合并元数据的 0.8635；元数据更适合解释分群，不是评分主特征。
2. **否定和转折是主要错误来源。** 含否定词样本错误率 12.48%，转折 13.95%；否定范围特征只有小增益，转折问题仍需改进。
3. **四个商品簇是运营分层，不是评分分层。** 簇 1 高热度、共购密集；簇 2 是 45.8% 的长尾；评分差异 ε² 仅 0.006。
4. **`also_buy` 是推荐位网络，不是购买网络。** 头部规则是同系列 / 同平台；跨系列 support 中位数 0.0059，没有稳定跨品类组合。
5. **推荐位补全可预测，但不等同于购买预测。** 共同邻居 Recall@10 0.436，热度只有 0.010，`also_view` 余弦 0.266。
6. **分类概率适合“阈值 + 人工审核”。** 0.46 可作高置信自动通过，0.17 可作审核起点；低阈值净收益被 74.6% 的正类率主导。

## 验收补充实验

按项目验收指标与可选项，补充了以下对照：

| 项 | 结果 | 结论 |
|---|---|---|
| 嵌套调参 | 外层 5 折 × 内层 3 折 RandomizedSearch；默认/调参宏 F1 0.8631/0.8631 | 固定参数已接近平台，调参流程有效但无提升 |
| 分群误差 | 总体 8.87%；3 星 37.24%、4 星 13.66%、5 星 2.67% | 3 星中性和早期语料最难，需优先人工复核 |
| 不平衡处理 | 原始 / class_weight / 欠采样：LR 0.8778/0.8683/0.8600，SVM 0.8821/0.8702/0.8644 | 重加权与欠采样都降低宏 F1，保留原始分布 + 阈值 |
| 特征选择 | 34 → 32 → top15；数值特征 F1 0.6205 vs 0.6203 | 无提升；PCA 前 10 主成分 58.15%，t-SNE 正负类重叠 |
| 规则冗余与内存 | Apriori 72.76 s / 15.5 GB；FP-Growth 9.09 s / 27.5 MB；平凡/冗余规则 0 | FP-Growth 更适合复现，Apriori 接近内存上限 |

数据字典已补字段级单位、来源与时点；表 1 的“或”项（Notebook 与看板、PCA/t-SNE 与特征选择）都保留了两套实现。

## 交互看板

`src/dashboard_app.py` 使用 Streamlit + Plotly，包含 4 个视图：

- **总览**：样本量、评分、评论量、时间外推 F1。
- **分群**：四个运营簇的规模与业务指标。
- **时间**：逐年宏 F1 与 PR-AUC。
- **网络**：三张网络的跨品类比例与边重叠。

侧边栏的两个筛选器：

- **运营簇**：联动总览 KPI 和分群视图。
- **评论年份**：联动总览时间 F1 和时间曲线。

![交互看板总览](docs/assets/dashboard_overview.png)

启动：

```bash
pip install -r requirements-dashboard.txt
streamlit run src/dashboard_app.py --server.port 8501
```

访问 [http://127.0.0.1:8501](http://127.0.0.1:8501)；健康检查 `/_stcore/health`。

公网访问地址：

- **静态交互版（无需服务，推荐作为稳定入口）**：[打开静态看板](https://raw.githack.com/blossom-rt/amazon-games-mining/main/results/dashboard.html)。页面底部提供总览、分群、时间、网络四个标签页；也可用查询参数直接打开，例如 `?tab=overview`、`?tab=clusters`、`?tab=time`、`?tab=network`。侧边栏的“运营簇”多选和“评论年份”滑块是两个联动筛选器。
- **Streamlit 公网演示（免费公开 app）**：[打开 Streamlit 应用](https://amazon-games-mining-dashboard.streamlit.app/)。部署在 Streamlit Community Cloud，分支 `main`，入口 `src/dashboard_app.py`。

Streamlit Community Cloud 的免费公开 app 在约 12 小时无访问后会休眠。页面出现 “This app has gone to sleep due to inactivity” 时，点击 “Yes, get this app back up!” 即可唤醒，数据和代码不会丢失。截图与部署说明见 [dashboard_guide](docs/dashboard_guide.md)；如需无需唤醒的入口，优先使用上面的静态版。

不启动服务时也可直接打开 `results/dashboard.html`。

## 目录结构

```text
amazon-games-mining/
├── data/
│   ├── raw/                     两个 .json.gz 原始文件，不入库
│   └── processed/               parquet、scope、folds 等中间产物，不入库
├── src/
│   ├── config.py                路径、随机种子、阈值、图表字体
│   ├── io_utils.py              流式 JSONL 读取
│   ├── download.py              下载与 SHA256 校验
│   ├── parse.py                 gzip JSON → parquet
│   ├── scope.py                 游戏本体边界与 in_scope
│   ├── build_features.py        宽表、时间窗、交互特征、分层分组折
│   ├── governance.py            缺失/异常/一致性检查
│   ├── scope_audit.py           边界候选与 Retro 复核清单
│   ├── rules.py                 关联规则、阈值敏感性、冗余检查
│   ├── rules_linkage.py         规则与品类/同系列联动
│   ├── classify.py              主分类模型与评估
│   ├── classify_robustness.py   10 折复验、校准、效应量
│   ├── classify_embedding.py    BGE 句向量对照
│   ├── classify_ablation.py     文本/元数据/合并消融
│   ├── classify_terms.py        词级系数与否定/转折错误率
│   ├── classify_time.py         按年份的时间外推
│   ├── classify_negation.py     否定范围特征
│   ├── classify_decision.py     概率校准与决策曲线
│   ├── classify_tuning.py       嵌套超参数搜索
│   ├── classify_subgroups.py    分群误差
│   ├── classify_imbalance.py    不平衡处理对照
│   ├── figure_pipeline.py       44 张图的统一重绘与校验入口
│   ├── feature_selection.py     特征选择、PCA、t-SNE
│   ├── cluster.py               主聚类与 bootstrap ARI
│   ├── cluster_compare.py       GMM / HDBSCAN / 有价子集
│   ├── cluster_insights.py      簇与评分/互动指标联动
│   ├── cluster_validate.py      留出集外部验证
│   ├── network_compare.py       also_buy / also_view / 共同评论人
│   ├── link_prediction.py       推荐位链接预测
│   ├── dashboard_app.py         Streamlit 交互看板
│   ├── build_static_dashboard.py 静态 HTML 看板
│   └── run_all.py               一键复现入口
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_rules.ipynb
│   ├── 03_cluster.ipynb
│   └── 04_repro.ipynb
├── results/
│   ├── figures/                 fig01–fig50，共 44 张
│   └── tables/                  summary、metrics、errors、run_log 等
├── docs/
│   ├── data_source.md / data_dictionary.md / feature_dictionary.md
│   ├── governance_report.md / classification_report.md
│   ├── scope_definition.md / scope_audit.md / rules_review.md
│   ├── dashboard_guide.md / streamlit_deploy.md / setup.md
│   └── figure_reproduction.md
├── .github/workflows/ci.yml
├── requirements-core.txt        核心分析依赖
├── requirements.txt             核心 + Streamlit/Plotly
├── requirements-dashboard.txt   仅看板依赖
├── requirements-optional.txt    句向量可选依赖
├── README.md
└── README.zh-CN.md
```

## 环境

```bash
conda create -n amazon-games python=3.11 -y
conda activate amazon-games
pip install -r requirements.txt
python -m ipykernel install --user --name amazon-games --display-name "Python (amazon-games)"
```

若默认 pip 镜像不可用，加 `-i https://pypi.org/simple`。

图表中文需要系统中文字体；Windows 一般已有 `SimHei`，其他系统见 [setup](docs/setup.md)。

## 分支与协作

| 分支 | 用途 | 规则 |
|---|---|---|
| `main` | 稳定版本 | 只通过 PR 合入 |
| `dev` | 集成分支 | 日常开发基线 |
| `feat/*` | 短期功能分支 | 从 `dev` 开，PR 回 `dev` |

开发工作在 `dev` 完成，功能分支按阶段命名，不直接向 `main` 提交。发布时从 `dev` 向 `main` 发起 PR，合并后在 `main` 打版本标签。

开始新工作：

```bash
git switch dev
git pull --ff-only
git switch -c feat/<阶段名>
```

提交：

```bash
git add <本阶段文件>
git commit -m "feat(<阶段>): ..."
git push -u origin feat/<阶段名>
```

功能分支通过 PR 合入 `dev`；`data/`、`__pycache__`、`.ipynb_checkpoints` 不纳入版本控制。

发布前在 `dev` 完成 `python src/run_all.py --check --extras` 与 CI，再通过 PR 合入 `main`，合并后打 `vX.Y.Z` 标签。

## 运行命令

### 数据准备

```bash
# 1. 下载两个 gzip 文件，并校验 SHA256
python src/download.py
python src/download.py --verify

# 2. 解析、边界判定、构建宽表与折
python src/parse.py
python src/scope.py
python src/build_features.py
```

已有输出文件时，脚本默认拒绝覆盖；重新生成时加 `--force`，例如 `python src/parse.py --force`。产物依次写入 `data/processed/`：

```text
reviews.parquet  meta.parquet  scope.parquet
features.parquet  folds.parquet
```

### 主流水线

按“治理 → 规则 → 分类 → 聚类”的顺序运行：

```bash
python src/governance.py
python src/rules.py
python src/classify.py
python src/cluster.py
```

每个脚本都会在 `results/tables/` 写 summary/CSV，在 `results/figures/` 写图。只想跑其中几步时，用 `run_all.py` 的 `--only` / `--skip`：

```bash
python src/run_all.py --only parse,scope,build_features
python src/run_all.py --skip classify
```

### 补充实验

```bash
python src/classify_robustness.py
python src/classify_ablation.py
python src/classify_terms.py
python src/classify_time.py --limit 300000
python src/classify_negation.py --limit 150000
python src/classify_decision.py
python src/classify_tuning.py
python src/classify_subgroups.py
python src/classify_imbalance.py
python src/feature_selection.py
python src/network_compare.py
python src/link_prediction.py --sources 2000
python src/cluster_compare.py
python src/cluster_insights.py
python src/cluster_validate.py
python src/scope_audit.py
```

句向量对照可选，需安装额外依赖并首次下载模型：

```bash
pip install -r requirements-optional.txt
export HF_ENDPOINT=https://hf-mirror.com
python src/classify_embedding.py --full --text-chars 300 --folds 10 --backend sentence-transformers --device cuda
```

PowerShell 使用 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。CPU 环境改用 `--backend fastembed --device cpu`；全量 `sentence-transformers` 对照在 CPU 上耗时过长，不建议在无 GPU 环境运行。

### 看板与复现 Notebook

```bash
# Streamlit 交互看板
pip install -r requirements-dashboard.txt
streamlit run src/dashboard_app.py --server.port 8501

# 重新生成静态 HTML 看板
python src/build_static_dashboard.py

# 复现 Notebook
jupyter lab notebooks/04_repro.ipynb
```

Streamlit 打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)；静态版打开 `results/dashboard.html`。`04_repro.ipynb` 默认只读取已有产物，设置环境变量 `RUN_FULL_PIPELINE=1` 才会触发全量重跑。

### 一键复现

| 命令 | 行为 |
|---|---|
| `python src/run_all.py --check` | 只检查必需产物，不重新训练 |
| `python src/run_all.py --check --extras` | 连同补充实验产物一起检查 |
| `python src/run_all.py --check --require-all` | 把可选步骤缺失视为失败，用于最终验收 |
| `python src/run_all.py --extras` | 全量重跑主流水线、补充实验，并重绘/校验 44 张图 |
| `python src/run_all.py --only parse,scope,build_features` | 只跑指定步骤 |
| `python src/run_all.py --skip classify` | 跳过指定步骤 |

主流水线全量约 14 分钟；`--extras` 会额外执行链接预测、决策曲线、调参、分群误差、不平衡、特征选择与时间外推，最后执行 `figures` 步骤，总时长取决于机器。`results/tables/run_log.json` 记录每步命令、耗时、硬件、输出文件与 git 状态。

### 图表复现

44 张结果图由 `src/figure_pipeline.py` 统一重绘和校验。完整路径：

```bash
python src/run_all.py --extras
```

已有 `data/processed/` 与 `results/tables/` 时，只重绘从表生成的 33 张并检查全部 44 张：

```bash
python src/figure_pipeline.py --all
python src/figure_pipeline.py --check
```

另外 11 张（fig20/21/23/25、30–33、43、49、50）由 `cluster.py`、`classify.py`、`classify_time.py`、`classify_subgroups.py`、`feature_selection.py` 直接写成最终样式；`--all` 发现缺失时会提示对应命令。输入依赖、字体安装与缺表处理见 [docs/figure_reproduction.md](docs/figure_reproduction.md)。

### CI

`.github/workflows/ci.yml` 在 push/PR 到 `dev`、`main` 或手动触发时：

1. 安装 `requirements-core.txt`（不安装看板的 Streamlit/Plotly，缩短 CI 时间）；
2. 执行 `python src/figure_pipeline.py --check`，校验已提交的 44 张图存在、可读且尺寸达标；
3. 缓存并校验 `data/raw`；
4. 运行 `parse → scope → build_features`；
5. 执行 `python src/run_all.py --check --require-all --only parse,scope,build_features`，只校验 CI 实际生成的三步。

CI 不训练规则、分类、聚类与补充实验模型；这些步骤的完整验收在本地执行 `python src/run_all.py --check --extras`。CI 只检查已提交图片的完整性与可读性，不重绘图片；完整重绘仍由 `--extras` 最后一步完成。`data/processed/` 不入库，CI 通过缓存和现场重建保证检查针对真实产物。

## 复现约定

- 随机步骤统一使用 `SEED = 42`（`src/config.py`）。
- 在项目根目录运行；或使用 `python -m src.脚本名`。
- `data/processed/` 与 `*.parquet` 中间产物不入库，需由数据准备步骤生成；`results/tables/` 与 `results/figures/` 中的结果表和图随仓库提交，作为图表复现的轻量输入。

## 已知限制

- 价格缺失 83.44%，四种填补的 R² 都为负；价格只做事后画像，不作为强特征。
- `also_buy` 是推荐位，不是真实购买篮；规则与链接预测只能解释推荐结构。
- 226 件强硬件词候选中，前 30 条里 8 件是同捆；主口径不按标题一刀切。
- BGE 对照已跑到全量，但文本截断 300 字符；主模型用 3,000 字符 TF-IDF，BGE 只高 0.0023，不能据此宣称句向量全面替代 TF-IDF。
- 聚类轮廓系数 0.209，簇间分离偏弱，更适合运营分层而非“自然类别”。

## 贡献

欢迎通过 Issue 或 PR 参与：

1. 从 `dev` 开分支，命名 `feat/<主题>` 或 `fix/<主题>`；
2. 不提交 `data/`、`*.parquet`、报告 docx 与本机路径；
3. 提交前运行 `python src/run_all.py --check --extras`、`python src/figure_pipeline.py --check` 与 `python -m py_compile src/*.py`；
4. 在 PR 中说明改动目的、影响范围与验证命令，目标分支选 `dev`。

## 许可证

代码以 MIT License 发布，见 [LICENSE](LICENSE)。Amazon Review Data 的引用与使用条款见 [data_source](docs/data_source.md)。
