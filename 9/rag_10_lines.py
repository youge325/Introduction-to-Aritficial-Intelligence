"""
10行代码搭建RAG系统 - 核心代码展示
使用: LangChain + BGE Embedding + FAISS + 百度API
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

print("开始构建RAG系统...\n")

# ========== 10行核心代码 ==========
# 1. 加载文档
documents = DirectoryLoader(config['knowledge_base_path'], glob="**/*.md", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'}).load()
print(f"✅ [1/5] 加载了 {len(documents)} 个文档")

# 2. 文档分块
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
print(f"✅ [2/5] 分割为 {len(chunks)} 个块")

# 3. 创建Embedding
embeddings = HuggingFaceBgeEmbeddings(model_name=config['embedding_model'], model_kwargs={'device': 'cpu'})
print(f"✅ [3/5] Embedding模型加载完成")

# 4. 创建向量数据库
vector_store = FAISS.from_documents(chunks, embeddings)
print(f"✅ [4/5] 向量数据库创建完成")

# 5. 定义检索函数（带重试机制和流式输出）
def query_rag(question, max_retries=2, retry_delay=60, stream=True): 
    docs = vector_store.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in docs])
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(f"{config['base_url']}/chat/completions", headers={"Authorization": f"Bearer {config['baidu_api_key']}", "Content-Type": "application/json"}, json={"model": config['model'], "messages": [{"role": "user", "content": f"基于以下内容回答:\n{context}\n\n问题:{question}"}], "stream": stream}, timeout=120, stream=stream)
            if response.status_code == 200:
                if stream:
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
                                        content = chunk['choices'][0].get('delta', {}).get('content', '')
                                        if content:
                                            print(content, end='', flush=True)
                                            full_response += content
                                except:
                                    pass
                    print()
                    return full_response
                else:
                    return response.json()['choices'][0]['message']['content']
            elif attempt < max_retries:
                print(f"⚠️  请求失败，等待{retry_delay}秒后重试...")
                time.sleep(retry_delay)
        except Exception as e:
            if attempt < max_retries:
                print(f"⚠️  出错: {e}，等待{retry_delay}秒后重试...")
                time.sleep(retry_delay)
            else:
                return f"调用失败: {e}"
    return "多次重试后仍然失败"

# 6. 测试查询
question = "视频补帧软件支持哪些帧率类型？"
print(f"\n✅ [5/5] RAG系统构建完成！")

# 7. 执行查询
print(f"\n{'='*60}\n问题: {question}\n{'='*60}")
answer = query_rag(question)

# 8. 输出答案
print(f"\n回答:\n{answer}")

# 9. 保存向量库
vector_store.save_local("vector_store")
print(f"\n{'='*60}")

# 10. 完成
print("✅ RAG系统运行成功！向量库已保存。")
print("="*60)
