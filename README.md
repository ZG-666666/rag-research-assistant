# RAG Research Assistant

一个面向简历与面试展示的智能研究助手项目，基于 Open Deep Research 做二次开发，重点增强本地知识检索（RAG）与工程可验证性。

## 项目亮点

- 本地 RAG 闭环: 新增本地知识入库与检索链路，支持 txt/md/pdf/docx。
- Embedding 双链路: 同时兼容 OpenAI 与 NVIDIA（OpenAI-compatible API）。
- 自动 provider 推断: 当模型为 nvidia/* 时自动切换到 NVIDIA embedding 分支。
- 可回归验收: 提供 PR1-PR3 自动化验收脚本，覆盖配置、入库、工具装配、输出结构。
- 生产化细节: 依赖缺失报错可操作、入库空跑非零退出、重复入库幂等。

## 架构图

```mermaid
flowchart TD
    U[User Query] --> G[LangGraph Deep Researcher]
    G --> T{Tool Router}

    T -->|Web Research| W[Search APIs / MCP Tools]
    T -->|Local RAG| R[rag_search]
    T -->|Memory Entry| M[Memory Layer]

    R --> V[(Chroma Vector Store)]
    V --> EF[Embeddings Factory]
    EF --> OE[OpenAI Embeddings]
    EF --> NE[NVIDIA Embeddings Wrapper]

    K[Local Knowledge Files] --> I[ingestion CLI]
    I --> EF
    I --> V

    W --> A[Aggregated Notes]
    R --> A
    M --> A
    A --> F[Final Answer / Report]
```

## 快速演示（5 分钟）

### 1) 安装依赖

```bash
uv sync
cp .env.example .env
```

### 2) 配置 .env（NVIDIA 示例）

```bash
OPENAI_API_KEY=nvapi-xxx
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1

RAG_ENABLED=true
LOCAL_KNOWLEDGE_BASE_PATH=./tests/pr1_pr3_acceptance/fixtures/text_kb
VECTOR_STORE_PROVIDER=chroma
CHROMA_PERSIST_DIRECTORY=.chroma

EMBEDDING_MODEL=openai:nvidia/nv-embed-v1
EMBEDDING_PROVIDER=nvidia
EMBEDDING_ENCODING_FORMAT=float
EMBEDDING_INPUT_TYPE_QUERY=query
EMBEDDING_INPUT_TYPE_DOCUMENT=passage
EMBEDDING_TRUNCATE=NONE
```

### 3) 一键验收（推荐面试现场展示）

```powershell
./tests/pr1_pr3_acceptance/run_acceptance.ps1
```

预期通过项：

- PR1 配置校验通过
- PR2 入库成功且重复运行幂等
- PR3 rag_search 工具接入通过
- PR3 输出包含 Source、UpdatedAt 与命中内容

### 4) 启动服务并提问

```bash
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

示例问题：

- DeepShark_001 是什么？
- 请优先使用本地知识库回答，并给出来源。

## 目录说明（关键新增）

- src/open_deep_research/ingestion.py: 本地文档入库 CLI
- src/open_deep_research/rag.py: 本地向量检索与 rag_search 工具
- src/open_deep_research/configuration.py: RAG 与 embedding provider 配置扩展
- tests/pr1_pr3_acceptance/validate_pr1_pr3.py: 自动验收脚本
- tests/pr1_pr3_acceptance/run_acceptance.ps1: Windows 一键验收入口

## 面试讲解建议

- 先讲痛点: 通用 deep research 缺少个人知识问答闭环。
- 再讲方案: ingestion + rag_search + provider 兼容层 + 验收体系。
- 最后讲价值: 可配置、可验证、可扩展，并保持与原主流程兼容。

## 致谢

本项目基于开源项目 Open Deep Research 进行二次开发与工程化增强，用于学习、作品集展示与技术面试说明。
