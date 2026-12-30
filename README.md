# Tesla Model 3 Owner's Manual RAG Demo

一个面向 Tesla Model 3（2024+ 示例元数据）车主手册的本地 RAG 原型，结合了 **PDF 文本切分 + 结构化内饰标注**、**LanceDB 混合检索（Vector + FTS / RRF）**、**带引用约束的 Gemini 问答**，以及 **Streamlit 原页对照界面**。

![架构与界面概览](assets/figure.png)

## 项目结构

```text
kb/
├── assets/
│   └── figure.png             # 架构图或界面截图
├── requirements.txt           # Python 依赖
└── src/
    ├── step1_build_jsonl.py   # 提取 PDF 文本、切分并合入结构化内饰标注
    ├── step2_index_lancedb.py # 生成 BGE-M3 向量并构建 LanceDB 向量 + FTS 索引
    ├── step3_query_demo.py    # 命令行混合检索验证脚本
    ├── step4_qa_demo.py       # 早期问答脚本（归档/实验用途）
    └── app.py                 # Streamlit 问答与 PDF 原页回溯界面
```

## 核心设计

* **混合检索（Vector + FTS / RRF）**：使用 `BAAI/bge-m3` 做语义向量检索，配合 LanceDB 全文检索（FTS）和 RRF 融合，兼顾中英术语、页码与关键词召回。
* **多源知识融合**：除了整页提取并滑窗切分的 PDF 文本块，还预置了 `INTERIOR_CALLOUTS` 结构化条目（如开门按钮、无线充电/钥匙卡读卡器、后排屏），保留 `manual_page`、`conditional` 等元数据。
* **可溯源输出**：Prompt 要求关键结论附带 `[C1]` 引用并标出配置/地区差异；`app.py` 右侧提供引用展开与对应 PDF 页的 PNG 渲染预览。
* **分层验证链路**：保留 `step3_query_demo.py` 用于脱离 UI 排查召回，降低定位“检索漏召”还是“生成幻觉”的成本。

## 数据来源与合规说明

* 本仓库**不内置**原厂 PDF、`data/*.jsonl` 与 `lancedb_store/`（建议在 `.gitignore` 中排除）。
* 官方手册参考地址：https://www.tesla.com/ownersmanual/model3/en_us/Owners_Manual.pdf （请按版权与地区适用条款自行获取并本地测试）。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
pip install streamlit
```

### 2. 准备输入文件与路径对齐

脚本默认在当前工作目录查找 `Owners_Manual.pdf`、读写 `data/` 与 `lancedb_store/`。从 `kb/` 根目录运行前，建议先确认路径一致（将手册放在对应目录，或在脚本中使用 `Path(__file__).resolve().parent` 统一锚定）。

### 3. 建库与验证

```bash
# 1) 生成 data/pdf_pages.jsonl 与 data/chunks.jsonl
python src/step1_build_jsonl.py

# 2) 构建本地 LanceDB 索引（首次运行会下载 BAAI/bge-m3）
python src/step2_index_lancedb.py

# 3) 命令行测试混合检索
python src/step3_query_demo.py
```

### 4. 启动 Web 问答界面

```bash
export GEMINI_API_KEY="your_api_key_here"
streamlit run src/app.py
```

## 已知局限与后续方向

* **页码识别与扫描页**：当前页码提取依赖首尾行数字正则，纯图/扫描页缺少 OCR 兜底。
* **代码复用**：`step3_query_demo.py` 与 `app.py` 存在重复的检索与 RRF 逻辑，后续可抽成共享模块。
* **评测与重排**：尚未加入固定问答评测集、Cross-Encoder 重排器以及多轮指代改写。