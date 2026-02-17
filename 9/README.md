# RAG系统作业 - 使用说明

## 📁 文件说明

### 核心文件
1. **config.json** - 配置文件（需要填入百度API Key）
2. **rag_system.py** - 完整的RAG系统类
3. **rag_10_lines.py** - 10行核心代码演示版
4. **compare_experiment.py** - 对比实验脚本
5. **requirements.txt** - Python依赖包列表

### 知识库
- `知识库/` 文件夹包含5个markdown文档，关于视频补帧与超分软件的需求文档

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置API密钥
打开 `config.json`，填入你的百度AI Studio API Key：
```json
{
  "baidu_api_key": "YOUR_BAIDU_API_KEY_HERE",
  ...
}
```

#### 获取百度API Key步骤：
1. 访问 https://aistudio.baidu.com/
2. 注册/登录账号
3. 进入"访问令牌"页面
4. 创建新的API Key
5. 复制粘贴到config.json中

### 3. 运行RAG系统

#### 方式1：运行10行核心代码演示
```bash
python rag_10_lines.py
```

#### 方式2：运行完整对比实验
```bash
python compare_experiment.py
```

## 📊 实验设计

### 5个测试问题

**知识库内问题（3个）- 测试召回和准确性：**
1. 视频补帧软件支持哪些帧率类型？CFR和VFR有什么区别？
2. 这个视频处理软件提供了哪些核心功能？
3. 在领域建模中，ProcessingTask类有哪些主要属性和方法？

**知识库外问题（2个）- 测试是否会幻觉：**
4. Python中如何实现多线程编程？
5. 深度学习中的Transformer模型是如何工作的？

## 🔧 技术栈

- **文档处理**: LangChain
- **文本分块**: RecursiveCharacterTextSplitter
- **向量嵌入**: BGE (BAAI/bge-small-zh-v1.5) - HuggingFace免费模型
- **向量存储**: FAISS
- **大语言模型**: 百度AI Studio (ERNIE) - 通过OpenAI协议调用

## 📈 核心代码解析（10行）

```python
# 1. 加载文档
documents = DirectoryLoader(config['knowledge_base_path'], glob="**/*.md").load()

# 2. 文档分块
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)

# 3. 创建Embedding
embeddings = HuggingFaceBgeEmbeddings(model_name=config['embedding_model'])

# 4. 创建向量数据库
vector_store = FAISS.from_documents(chunks, embeddings)

# 5. 创建LLM
llm = ChatOpenAI(model=config['model'], openai_api_base=config['base_url'], openai_api_key=config['baidu_api_key'])

# 6. 创建RAG链
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vector_store.as_retriever(search_kwargs={"k": 3}), return_source_documents=True)

# 7-10. 提问、输出、完成
result = qa_chain({"query": "你的问题"})
print(result['result'])
```

## 📝 提交内容清单

- [x] 代码文件（rag_system.py, rag_10_lines.py, compare_experiment.py）
- [x] 配置文件（config.json）
- [x] 知识库文件（5个markdown文档）
- [ ] 运行结果截图
- [ ] 5个问题的对比截图
- [ ] 100-200字总结

## 💡 使用建议

1. 首次运行会下载BGE模型（约100MB），需要等待几分钟
2. 如果没有GPU，会使用CPU运行（速度较慢但可用）
3. 建议先用`rag_10_lines.py`测试系统是否正常运行
4. 确认无误后再运行完整对比实验

## ⚠️ 常见问题

**Q: 报错"No module named 'XXX'"？**
A: 运行 `pip install -r requirements.txt` 安装所有依赖

**Q: 报错"Resource punkt_tab not found"（NLTK错误）？**
A: ✅ 已修复！现在使用TextLoader，不再需要NLTK依赖

**Q: API调用失败？**
A: 检查config.json中的API Key是否正确填写

**Q: 下载模型太慢？**
A: BGE模型会自动从HuggingFace下载，首次需要等待

**Q: 内存不足？**
A: 可以调小chunk_size或减少文档数量

## 🧪 测试步骤

**快速测试（推荐）：**
```bash
# 1. 测试文档加载
python test_loader.py

# 2. 运行完整测试
python run_test.py

# 3. 运行RAG系统
python rag_10_lines.py
```
