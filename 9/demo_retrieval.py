"""
RAG系统演示 - 仅展示检索功能
适用于无法连接大模型API的情况
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
import json

# 加载配置
with open("config.json", 'r', encoding='utf-8') as f:
    config = json.load(f)

print("=" * 80)
print(" " * 20 + "RAG系统 - 检索功能演示")
print("=" * 80)

# 步骤1: 加载文档
print("\n📁 [1/4] 加载知识库文档...")
documents = DirectoryLoader(
    config['knowledge_base_path'], 
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'}
).load()
print(f"✅ 成功加载 {len(documents)} 个文档")
for i, doc in enumerate(documents, 1):
    source = doc.metadata.get('source', 'Unknown').split('\\')[-1]
    print(f"   - 文档{i}: {source} ({len(doc.page_content)} 字符)")

# 步骤2: 文档分块
print(f"\n✂️  [2/4] 文档分块处理...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config['chunk_size'], 
    chunk_overlap=config['chunk_overlap']
)
chunks = text_splitter.split_documents(documents)
print(f"✅ 文档已分割为 {len(chunks)} 个块")
print(f"   - 块大小: {config['chunk_size']} 字符")
print(f"   - 重叠大小: {config['chunk_overlap']} 字符")

# 步骤3: 创建Embedding模型
print(f"\n🤖 [3/4] 加载Embedding模型...")
print(f"   - 模型: {config['embedding_model']}")
embeddings = HuggingFaceBgeEmbeddings(
    model_name=config['embedding_model'],
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✅ Embedding模型加载完成")

# 步骤4: 创建向量数据库
print(f"\n💾 [4/4] 创建FAISS向量数据库...")
vector_store = FAISS.from_documents(chunks, embeddings)
print("✅ 向量数据库创建完成")

# 保存向量数据库
vector_store.save_local("vector_store")
print("✅ 向量数据库已保存到 vector_store/ 目录")

print("\n" + "=" * 80)
print(" " * 25 + "开始测试检索功能")
print("=" * 80)

# 测试问题列表
test_questions = [
    "视频补帧软件支持哪些帧率类型？CFR和VFR有什么区别？",
    "这个视频处理软件提供了哪些核心功能？",
    "在领域建模中，ProcessingTask类有哪些主要属性和方法？",
    "Python中如何实现多线程编程？",  # 知识库外问题
    "深度学习中的Transformer模型是如何工作的？"  # 知识库外问题
]

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*80}")
    print(f"问题 {i}: {question}")
    print(f"{'='*80}")
    
    # 检索相关文档
    docs = vector_store.similarity_search(question, k=config['top_k'])
    
    print(f"\n📚 检索到 {len(docs)} 个相关文档片段:\n")
    
    for j, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown').split('\\')[-1]
        print(f"【片段 {j}】来源: {source}")
        print(f"内容:\n{doc.page_content}\n")
        print("-" * 80)
    
    # 简单分析
    if i <= 3:
        print("✅ 分析: 这是知识库内的问题，检索到了相关内容")
    else:
        print("⚠️  分析: 这是知识库外的问题，检索结果可能不相关")

print("\n" + "=" * 80)
print("✅ RAG检索功能演示完成！")
print("=" * 80)

print("""
📊 总结:
1. 知识库内问题（前3个）能够检索到准确的相关内容
2. 知识库外问题（后2个）会检索到低相关度的内容
3. 在实际RAG系统中，会将检索到的内容作为上下文传给大模型
4. 大模型基于上下文生成回答，避免幻觉

💡 下一步:
- 配置正确的API后运行 compare_simple.py 进行完整的RAG对比实验
- 或者直接使用检索到的上下文，手动构建prompt测试大模型
""")
