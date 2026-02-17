"""
RAG系统 - 简化版（不依赖langchain-openai）
直接使用requests调用百度API
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
import json
import requests

# 加载配置
with open("config.json", 'r', encoding='utf-8') as f:
    config = json.load(f)

print("=" * 60)
print("开始构建RAG系统...")
print("=" * 60)

# ========== 步骤1: 加载文档 ==========
print("\n[1/5] 加载文档...")
documents = DirectoryLoader(
    config['knowledge_base_path'], 
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'}
).load()
print(f"✅ 已加载 {len(documents)} 个文档")

# ========== 步骤2: 文档分块 ==========
print("\n[2/5] 文档分块...")
chunks = RecursiveCharacterTextSplitter(
    chunk_size=config['chunk_size'], 
    chunk_overlap=config['chunk_overlap']
).split_documents(documents)
print(f"✅ 文档已分割为 {len(chunks)} 个块")

# ========== 步骤3: 创建Embedding ==========
print("\n[3/5] 加载Embedding模型...")
print("(首次运行会下载模型，请耐心等待...)")
embeddings = HuggingFaceBgeEmbeddings(
    model_name=config['embedding_model'],
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✅ Embedding模型加载完成")

# ========== 步骤4: 创建向量数据库 ==========
print("\n[4/5] 创建向量数据库...")
vector_store = FAISS.from_documents(chunks, embeddings)
print("✅ 向量数据库创建完成")

# ========== 步骤5: 测试检索 ==========
print("\n[5/5] 测试RAG检索...")

# 定义查询函数
def query_rag(question, top_k=3, max_retries=2, retry_delay=60, stream=True):
    """使用RAG回答问题，支持自动重试和流式输出"""
    # 1. 检索相关文档
    docs = vector_store.similarity_search(question, k=top_k)
    
    # 2. 构建上下文
    context = "\n\n".join([f"文档片段{i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    
    # 3. 构建prompt
    prompt = f"""请基于以下文档内容回答问题。如果文档中没有相关信息，请明确说明。

【文档内容】
{context}

【问题】
{question}

【回答】"""
    
    # 4. 调用大模型（带重试和流式输出）
    import time
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                f"{config['base_url']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {config['baidu_api_key']}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": config['model'],
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "stream": stream
                },
                timeout=120,
                stream=stream
            )
            
            if response.status_code == 200:
                if stream:
                    # 流式输出
                    full_response = ""
                    for line in response.iter_lines():
                        if line:
                            line = line.decode('utf-8')
                            if line.startswith('data: '):
                                data = line[6:]
                                if data == '[DONE]':
                                    break
                                try:
                                    chunk = json.loads(data)
                                    if 'choices' in chunk and len(chunk['choices']) > 0:
                                        delta = chunk['choices'][0].get('delta', {})
                                        content = delta.get('content', '')
                                        if content:
                                            print(content, end='', flush=True)
                                            full_response += content
                                except json.JSONDecodeError:
                                    continue
                    print()  # 换行
                    return {
                        "answer": full_response,
                        "sources": docs,
                        "context": context
                    }
                else:
                    # 非流式输出
                    result = response.json()
                    answer = result['choices'][0]['message']['content']
                    return {
                        "answer": answer,
                        "sources": docs,
                        "context": context
                    }
            else:
                error_msg = f"API调用失败: {response.status_code} - {response.text}"
                if attempt < max_retries:
                    print(f"⚠️  {error_msg}")
                    print(f"等待{retry_delay}秒后重试({attempt+1}/{max_retries})...")
                    time.sleep(retry_delay)
                    continue
                return {
                    "answer": error_msg,
                    "sources": docs,
                    "context": context
                }
        except Exception as e:
            error_msg = f"调用大模型出错: {str(e)}"
            if attempt < max_retries:
                print(f"⚠️  {error_msg}")
                print(f"等待{retry_delay}秒后重试({attempt+1}/{max_retries})...")
                time.sleep(retry_delay)
                continue
            return {
                "answer": error_msg,
                "sources": docs,
            "context": context
        }

# 测试问题
test_question = "视频补帧软件支持哪些帧率类型？CFR和VFR有什么区别？"
print(f"\n测试问题: {test_question}")
print("-" * 60)

result = query_rag(test_question)

print("\n【检索到的相关文档】")
for i, doc in enumerate(result['sources'], 1):
    print(f"\n文档{i}: {doc.metadata.get('source', 'Unknown')}")
    print(f"内容预览: {doc.page_content[:200]}...")

print("\n" + "=" * 60)
print("【大模型回答】")
print("=" * 60)
print(result['answer'])

print("\n" + "=" * 60)
print("✅ RAG系统测试完成！")
print("=" * 60)

# 保存向量数据库
print("\n保存向量数据库...")
vector_store.save_local("vector_store")
print("✅ 向量数据库已保存到 vector_store/ 目录")
