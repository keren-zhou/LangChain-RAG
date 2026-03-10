# LangChain RAG (Retrieval-Augmented Generation) 示例

本项目是一个基于 [LangChain](https://python.langchain.com/)、[FAISS](https://github.com/facebookresearch/faiss) 和 [vLLM](https://github.com/vllm-project/vllm) 构建的本地知识库问答示例。它展示了如何解析本地 PDF 文档、构建向量数据库，并利用部署在本地的大型语言模型（LLM）实现增强检索对话。

## ✨ 核心特性

- **PDF 解析与 OCR**：使用 `PyPDFLoader` 与 `rapidocr-onnxruntime` 提取包含图片的 PDF 纯文本内容。
- **本地向量存储**：采用阿里云 ModelScope 的中文文本嵌入模型，结合 `FAISS` 构建离线向量召回引擎。
- **高性能推理后端**：利用 `vLLM` 部署 OpenAI 兼容 API，支持量化模型的高速推理。
- **流式对话与记忆追踪**：基于 LangChain 推荐的现代 LCEL 标准（`RunnableWithMessageHistory`）自动化管理多轮会话记录。

---

## 🏗️ 项目架构与工作流

本项目通过两个独立的脚本文件实现了完整的 RAG 检索生成链路：

### 阶段一：知识库构建 (`indexer.py`)
该阶段负责将生硬的文档转化为计算机可执行检索的高维向量，主要包含：
1. **文档读取**：`PyPDFLoader` 读取指定的 PDF 文件（含 OCR 处理包含文字的图片）。
2. **文本切片 (Chunking)**：通过 `RecursiveCharacterTextSplitter` 将大段文本按 100 字符切分为小块（Chunk），保留部分字符重叠以防上下文断裂。
3. **文本向量化 (Embedding)**：利用专门针对中文句子的 Embedding 嵌入模型，将切片后的文本转化为数字向量。
4. **持久化存储**：将文本片段与向量关联，插入 `FAISS` 数据库并保存到本地硬盘。

### 阶段二：检索与对话响应 (`rag.py`)
在用户输入实际问题时触发，依托大语言模型与知识向量库：
1. **环境加载**：读取本地已构建的 FAISS 向量库，并初始化接入 vLLM 后端服务的语言模型客户端。
2. **LCEL 流水线检索生成**：
   - **召回**：输入用户 `query`，模型通过向量相似度计算，从 FAISS 拿取 Top-5 的相关文档片段。
   - **拼接**：将拿到的 5 段文档抽取纯文本组装为上下文背景 `context`。
   - **生成**：组装成完整含有系统预设、背景知识（context）、多轮聊天历史记录与当前提问的 Prompt，交给 Qwen 发散生成专业结果。

---



所有依赖的安装：

```bash
pip install -r requirements.txt 
```

---

## 🚀 快速开始

本项目工作流分为三个核心步骤：启动模型服务、构建知识库索引、开始对话。

### 第一步：启动 vLLM 大模型推理服务

我们使用 vLLM 以 OpenAI API 的规范启动一个后台服务端，这里以 `Qwen2.5-7B-Instruct-GPTQ-Int4` 为例：

```bash
export HF_ENDPOINT="https://hf-mirror.com"

python -m vllm.entrypoints.openai.api_server \
  --model 'qwen/Qwen2.5-7B-Instruct-GPTQ-Int4' \
  --trust-remote-code \
  --gpu-memory-utilization 0.6
```
*(默认将在本地的 `http://localhost:8000` 建立服务。如果您在服务器运行，请确保端口未被占用。)*

### 第二步：解析文件并生成向量库

将您的知识库文档（默认为项目目录下的 `LLM.pdf`）解析切块，并嵌入到 FAISS 数据库中：

```bash
python indexer.py
```
执行完毕后，当前目录下会生成一个持久化的 `LLM.faiss` 向量库文件。

### 第三步：启动 RAG 检索问答问答

保证 vLLM 服务端处于运行状态，在新的终端窗口或标签页中运行对话客户端：

```bash
python rag.py
```
程序启动后，您可以在终端中输入内容（例如：`query: `），系统会自动从 FAISS 中召回最相关的 Document 块，拼接进 Prompt 发送给 Qwen 模型生成回答。