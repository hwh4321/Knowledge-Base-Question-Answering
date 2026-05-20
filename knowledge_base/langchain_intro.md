# LangChain 框架介绍

LangChain 是一个用于构建 LLM (大语言模型) 应用的开发框架, 提供了模块化的组件来简化 LLM 应用的开发。

## 核心组件

### 1. Model I/O (模型输入输出)
- **LLMs**: 大语言模型的统一接口, 支持 OpenAI、Anthropic、HuggingFace 等
- **Chat Models**: 支持多轮对话的聊天模型
- **Prompts**: 提示词模板, 支持变量替换和格式化 (PromptTemplate)
- **Output Parsers**: 将模型的原始输出解析为结构化数据

### 2. Retrieval (检索)
- **Document Loaders**: 从各种来源加载文档 (PDF、TXT、网页等)
- **Text Splitters**: 将长文本分块 (RecursiveCharacterTextSplitter)
- **Embeddings**: 文本向量化 (OpenAI、HuggingFace、本地模型)
- **Vector Stores**: 向量存储和检索 (Chroma、FAISS、Pinecone)
- **Retrievers**: 检索器, 封装了向量搜索逻辑

### 3. Chains (链)
Chain 是 LangChain 的核心概念, 将多个组件串联成一个工作流。

**LLMChain**: 最简单的链, 包含一个 Prompt + 一个 LLM。
**RetrievalQA**: 检索式问答链, 先从向量库检索相关信息, 再让 LLM 基于检索结果回答。
**ConversationalRetrievalChain**: 带对话历史的检索式问答链。

### 4. Agents (智能体)
Agent 可以根据任务自动决定使用哪些工具, 并规划执行步骤。它让 LLM 成为"大脑", 调用各种外部工具来完成复杂任务。

### 5. Memory (记忆)
为对话提供状态管理, 让模型"记住"之前的交互内容。
- ConversationBufferMemory: 存储全部对话历史
- ConversationSummaryMemory: 用摘要存储对话历史 (节省 token)

## 文档分块策略

文本分块是 RAG 系统的关键步骤:

- **块大小 (Chunk Size)**: 太大会降低检索精度, 太小会丢失上下文。通常 500-1000 token
- **重叠 (Overlap)**: 块与块之间的重叠部分, 防止关键信息被切断
- **分隔符**: RecursiveCharacterTextSplitter 按优先级使用多种分隔符 (\\n\\n, \\n, 空格, 字符)

## Embedding 模型选择

对于中文场景, 推荐使用:
- `shibing624/text2vec-base-chinese`: 专门为中文优化的模型
- `BAAI/bge-large-zh-v1.5`: BGE 系列中文模型, 效果优秀
- `moka-ai/m3e-base`: M3E 系列, 中文表现好
