# 本地知识库问答系统

基于 **RAG（检索增强生成）** 架构的智能问答系统，使用 LangChain + ChromaDB + HuggingFace Embeddings 构建本地向量知识库，结合 OpenAI 兼容接口的大模型实现精准回答。

---

## 项目流程图

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  knowledge_base │ ──▶ │  document_loader  │ ──▶ │  vector_store    │
│  (Markdown/PDF) │     │  加载 + 文本分割    │     │  向量化 + 存入DB  │
└──────────────┘     └──────────────────┘     └────────┬────────┘
                                                       │
                                               ┌───────▼────────┐
  ┌──────────┐  ┌──────────┐                   │   ChromaDB      │
  │  main.py │  │  app.py  │                   │   (向量数据库)    │
  │  CLI界面 │  │ Web UI   │                   └───────┬────────┘
  └────┬─────┘  └────┬─────┘                           │
       │              │                        ┌───────▼────────┐
       └──────┬───────┘                        │  qa_chain       │
              │                                │  检索 + LLM生成  │
       ┌──────▼──────┐                         └───────┬────────┘
       │   用户提问    │                                 │
       │              │ ◀───────────────────────────────┘
       └──────┬──────┘
              │
       ┌──────▼──────┐
       │  LLM 生成回答 │
       │  + 参考来源   │
       └─────────────┘
```

---

## 第三方库说明

> **一键安装所有依赖：**
> ```bash
> pip install -r requirements.txt
> ```

### 核心框架

| 库名 | 版本 | 下载命令 | 用途 |
|------|------|----------|------|
| **langchain** | >=1.0 | `pip install langchain` | LangChain 核心库，提供 Chain（链式调用）、Prompt（提示词模板）等 RAG 编排能力 |
| **langchain-community** | >=0.4 | `pip install langchain-community` | LangChain 社区扩展，本项目用于加载文档（TextLoader, PyPDFLoader）和操作 ChromaDB 向量库 |
| **langchain-openai** | >=0.3 | `pip install langchain-openai` | OpenAI 兼容接口封装，用于调用 LLM（DeepSeek、OpenAI、智谱等任何兼容 OpenAI API 的大模型） |
| **langchain-text-splitters** | >=0.3 | `pip install langchain-text-splitters` | 文本分割工具，提供 RecursiveCharacterTextSplitter 将长文档切分为适合检索的小文本块 |
| **langchain-huggingface** | >=1.0 | `pip install langchain-huggingface` | HuggingFace 集成，本项目用于加载本地 Embedding 模型将文本转换为向量 |

### 向量化相关

| 库名 | 版本 | 下载命令 | 用途 |
|------|------|----------|------|
| **chromadb** | >=0.5 | `pip install chromadb` | **向量数据库**。将文档块以向量形式存储，支持基于余弦相似度的语义检索，数据持久化到本地磁盘 |
| **sentence-transformers** | >=5.0 | `pip install sentence-transformers` | 句子向量化框架，是 HuggingFaceEmbeddings 的底层依赖，提供预训练的文本嵌入模型 |

### 其他工具

| 库名 | 版本 | 下载命令 | 用途 |
|------|------|----------|------|
| **pypdf** | >=4.0 | `pip install pypdf` | PDF 解析库，支持加载 PDF 格式的知识库文档 |
| **streamlit** | >=1.40 | `pip install streamlit` | Web UI 框架，提供聊天式交互界面 |
| **python-dotenv** | >=1.0 | `pip install python-dotenv` | 环境变量管理，从 `.env` 文件加载 API Key 等敏感配置 |

> **Embedding 模型下载：** Embedding 模型 `text2vec-base-chinese` 会在首次运行时自动通过 HuggingFace 下载到本地缓存目录（约 400MB），无需手动下载。项目已配置镜像站 `hf-mirror.com` 加速。

---

## 项目结构说明

```
知识库问答/
├── app.py                  # Streamlit Web 界面（浏览器端使用）
├── main.py                 # 命令行入口（终端交互式 / 单次问答）
├── config.py               # 全局配置文件（路径、模型、参数）
├── document_loader.py      # 文档加载与分割模块
├── vector_store.py         # 向量化与向量数据库操作模块
├── qa_chain.py             # RAG 问答链模块（检索 + LLM 生成）
├── requirements.txt        # Python 依赖清单
├── .env.example            # 环境变量模板（需复制为 .env 并填入真实 Key）
├── .env                    # 实际环境变量（不提交到 Git）
├── knowledge_base/         # 【知识库文档目录】存放原始文档
│   ├── deep_learning.md    #   深度学习基础知识
│   ├── langchain_intro.md  #   LangChain 框架介绍
│   ├── machine_learning.md #   机器学习核心概念
│   └── python_advanced.md  #   Python 高级特性
├── chroma_db/              # 【向量数据库持久化目录】（自动生成）
│   ├── chroma.sqlite3      #   元数据数据库（集合信息、文档映射）
│   └── ea25c1b8-.../       #   向量数据文件（header/length/data/link_lists）
└── .venv/                  # Python 虚拟环境（自动生成）
```

### 各文件详细说明

#### `config.py` — 配置中心
- 加载 `.env` 环境变量
- 设置 HuggingFace 镜像站（解决国内下载慢的问题）
- 定义项目路径：`KNOWLEDGE_DIR`（文档目录）、`VECTOR_DB_DIR`（向量库目录）
- 配置 Embedding 模型路径（本地 `text2vec-base-chinese` 中文模型）
- 文本分块参数：`CHUNK_SIZE=500`（每块最大 500 字符）、`CHUNK_OVERLAP=50`（块间重叠 50 字符）
- 检索参数：`RETRIEVAL_K=4`（每次返回最相关的 4 个文档块）
- LLM 配置：API Key、Base URL、Model（通过环境变量读取，支持任意 OpenAI 兼容接口）

#### `document_loader.py` — 文档加载与分割
- **`load_documents()`**：扫描 `knowledge_base/` 目录，根据文件后缀选择加载器：
  - `.txt` / `.md` 用 `TextLoader`
  - `.pdf` 用 `PyPDFLoader`
- **`split_documents()`**：使用 `RecursiveCharacterTextSplitter` 将文档切分为小文本块，分割符优先级：双换行 → 单换行 → 中文句号 → 中文逗号 → 空格 → 无分隔符

#### `vector_store.py` — 向量化与存储
- **`get_embeddings()`**：加载本地 `text2vec-base-chinese` Embedding 模型（CPU 运行，输出归一化向量）
- **`create_vector_store()`**：将文本块向量化并存入 ChromaDB，持久化到 `chroma_db/` 目录
- **`load_vector_store()`**：从 `chroma_db/` 加载已有的向量库（首次运行自动创建）
- **`get_retriever()`**：创建检索器，使用 similarity 搜索返回 top-K 最相关文档

#### `qa_chain.py` — RAG 问答链
- **`get_llm()`**：初始化 `ChatOpenAI`（兼容 DeepSeek / OpenAI / 智谱等，temperature=0.3 确保回答稳定）
- **`create_qa_chain()`**：构建 RAG 链路：
  1. 先通过 `create_stuff_documents_chain` 将检索到的上下文填充到提示词中
  2. 再通过 `create_retrieval_chain` 串联"检索 → 填充提示词 → LLM 生成"全流程

#### `main.py` — 命令行入口
- `python main.py` — 交互式问答模式
- `python main.py "什么是RAG?"` — 单次问答
- `python main.py --rebuild` — 重建向量库后进入交互模式

#### `app.py` — Web 界面入口
- 启动方式：`streamlit run app.py`
- 提供聊天式 UI，侧边栏可一键重建知识库
- 显示聊天历史和每条回答的参考来源

---

## 实现流程详解

### 第 1 步：环境准备
1. 创建虚拟环境并安装依赖：`pip install -r requirements.txt`
2. 复制 `.env.example` 为 `.env`，填入 API Key
3. 下载 Embedding 模型到本地（`text2vec-base-chinese`，约 400MB）

### 第 2 步：文档加载（document_loader.py）
系统扫描 `knowledge_base/` 目录，逐文件加载：
- Markdown / TXT 用 `TextLoader` 读取纯文本
- PDF 用 `PyPDFLoader` 提取文本
- 所有文档合并为一个文档列表

### 第 3 步：文本分割（document_loader.py）
使用 `RecursiveCharacterTextSplitter` 将长文档切分为 500 字符左右的小块：
- 按段落（`\n\n`）、换行（`\n`）、中文标点（。，）的优先级递归分割
- 块与块之间保留 50 字符重叠，防止关键信息被切断
- 每个文本块携带原始文档的元数据（来源文件名等）

### 第 4 步：向量化存储（vector_store.py）
1. 加载本地 `text2vec-base-chinese` 模型（中文语义理解好）
2. 将每个文本块编码为固定维度的浮点数向量
3. 向量 + 原文 + 元数据一并存入 ChromaDB
4. ChromaDB 将数据持久化到 `chroma_db/` 目录（sqlite3 存元数据，bin 文件存向量）

### 第 5 步：构建 RAG 问答链（qa_chain.py）
1. 从 ChromaDB 加载向量库，创建相似度检索器（k=4，返回最相关的 4 个文本块）
2. 初始化 LLM（DeepSeek / OpenAI / 其他兼容接口）
3. 编写 System Prompt：要求 LLM 基于检索到的上下文回答，没有相关信息时如实告知
4. 串联为完整 RAG 链：`retriever → prompt → llm → answer`

### 第 6 步：用户交互
**命令行模式（main.py）**：
- 用户输入问题 → RAG 链执行检索+生成 → 打印答案和参考来源

**Web 模式（app.py）**：
- Streamlit 渲染聊天界面 → 用户点"重建知识库"可重新构建向量库 → 聊天框输入问题 → 显示答案 + 可展开的参考来源

---

## 技术架构总结

```
Embedding 模型:  text2vec-base-chinese (HuggingFace 本地加载)
向量数据库:      ChromaDB (本地持久化)
LLM 接口:       OpenAI 兼容 API (支持 DeepSeek / OpenAI / 智谱 等)
RAG 框架:       LangChain (RetrievalChain)
UI 框架:        Streamlit (Web) + CLI (终端)
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env 填入你的 API Key

# 3. 准备知识库文档（已有示例，可自行添加 .md 或 .pdf 文件到 knowledge_base/）

# 4. 启动 Web 界面
streamlit run app.py

# 5. 或使用命令行
python main.py              # 交互模式
python main.py "什么是机器学习？"  # 单次问答
```
#   K n o w l e d g e - B a s e - Q u e s t i o n - A n s w e r i n g  
 