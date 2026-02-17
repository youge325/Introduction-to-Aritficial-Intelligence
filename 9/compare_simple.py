"""
RAG对比实验 - 简化版
不依赖langchain-openai，直接使用requests
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
import json
import requests
import time

# 加载配置
with open("config.json", 'r', encoding='utf-8') as f:
    config = json.load(f)

def call_llm(prompt, use_context=False, context="", max_retries=2, retry_delay=60, stream=True):
    """调用大模型，支持自动重试和流式输出"""
    if use_context:
        full_prompt = f"""请基于以下文档内容回答问题。如果文档中没有相关信息，请明确说明"文档中未找到相关信息"。

【文档内容】
{context}

【问题】
{prompt}

【回答】"""
    else:
        full_prompt = prompt
    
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
                    "messages": [{"role": "user", "content": full_prompt}],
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
                                data = line[6:]  # 去掉 'data: ' 前缀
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
                    return full_response
                else:
                    # 非流式输出
                    result = response.json()
                    return result['choices'][0]['message']['content']
            else:
                error_msg = f"❌ API调用失败: {response.status_code}"
                if attempt < max_retries:
                    print(f"{error_msg} - 等待{retry_delay}秒后重试({attempt+1}/{max_retries})...")
                    time.sleep(retry_delay)
                    continue
                return error_msg
                
        except Exception as e:
            error_msg = f"❌ 错误: {str(e)}"
            if attempt < max_retries:
                print(f"{error_msg} - 等待{retry_delay}秒后重试({attempt+1}/{max_retries})...")
                time.sleep(retry_delay)
                continue
            return error_msg
    
    return "❌ 多次重试后仍然失败"

def print_separator(char="="):
    print("\n" + char * 80 + "\n")

# 构建RAG系统
print("🚀 初始化RAG系统...")
print_separator()

print("[1/4] 加载文档...")
documents = DirectoryLoader(
    config['knowledge_base_path'], 
    glob="**/*.md",
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'}
).load()
print(f"✅ 已加载 {len(documents)} 个文档")

print("\n[2/4] 文档分块...")
chunks = RecursiveCharacterTextSplitter(
    chunk_size=config['chunk_size'], 
    chunk_overlap=config['chunk_overlap']
).split_documents(documents)
print(f"✅ 已分割为 {len(chunks)} 个块")

print("\n[3/4] 加载Embedding模型...")
embeddings = HuggingFaceBgeEmbeddings(
    model_name=config['embedding_model'],
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✅ Embedding模型就绪")

print("\n[4/4] 创建向量数据库...")
vector_store = FAISS.from_documents(chunks, embeddings)
print("✅ 向量数据库创建完成")

print_separator()
print("📊 开始对比实验")
print_separator()

# 测试问题
questions = {
    "知识库内问题": [
        "视频补帧软件支持哪些帧率类型？CFR和VFR有什么区别？",
        "这个视频处理软件提供了哪些核心功能？",
        "在领域建模中，ProcessingTask类有哪些主要属性和方法？"
    ],
    "知识库外问题": [
        "Python中如何实现多线程编程？",
        "深度学习中的Transformer模型是如何工作的？"
    ]
}

# 实验结果
results = []

# 第一组：知识库内问题
print("【第一组：知识库内问题 - 测试召回和准确性】\n")

for i, question in enumerate(questions["知识库内问题"], 1):
    print(f"问题 {i}: {question}")
    print("-" * 80)
    
    # 不使用RAG
    print("\n❌ 不使用RAG的回答:")
    start = time.time()
    answer_no_rag = call_llm(question, use_context=False)
    time_no_rag = time.time() - start
    print(f"⏱️  耗时: {time_no_rag:.2f}秒")
    
    # 使用RAG
    print("\n✅ 使用RAG的回答:")
    start = time.time()
    # 检索相关文档
    docs = vector_store.similarity_search(question, k=config['top_k'])
    context = "\n\n".join([f"文档片段{j+1}:\n{doc.page_content}" for j, doc in enumerate(docs)])
    answer_with_rag = call_llm(question, use_context=True, context=context)
    time_with_rag = time.time() - start
    print(f"📚 引用来源: {len(docs)} 个文档片段")
    print(f"⏱️  耗时: {time_with_rag:.2f}秒")
    
    results.append({
        "question": question,
        "type": "知识库内",
        "no_rag": answer_no_rag,
        "with_rag": answer_with_rag,
        "sources": len(docs)
    })
    
    print_separator()

# 第二组：知识库外问题
print("\n【第二组：知识库外问题 - 测试是否会幻觉】\n")

for i, question in enumerate(questions["知识库外问题"], 4):
    print(f"问题 {i}: {question}")
    print("-" * 80)
    
    # 不使用RAG
    print("\n❌ 不使用RAG的回答:")
    start = time.time()
    answer_no_rag = call_llm(question, use_context=False)
    time_no_rag = time.time() - start
    print(f"⏱️  耗时: {time_no_rag:.2f}秒")
    
    # 使用RAG
    print("\n✅ 使用RAG的回答:")
    start = time.time()
    docs = vector_store.similarity_search(question, k=config['top_k'])
    context = "\n\n".join([f"文档片段{j+1}:\n{doc.page_content}" for j, doc in enumerate(docs)])
    answer_with_rag = call_llm(question, use_context=True, context=context)
    time_with_rag = time.time() - start
    print(f"📚 引用来源: {len(docs)} 个文档片段")
    print(f"⏱️  耗时: {time_with_rag:.2f}秒")
    
    results.append({
        "question": question,
        "type": "知识库外",
        "no_rag": answer_no_rag,
        "with_rag": answer_with_rag,
        "sources": len(docs)
    })
    
    print_separator()

# 保存结果
with open("experiment_results.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("✅ 实验完成！结果已保存到 experiment_results.json")

# 保存向量数据库
vector_store.save_local("vector_store")
print("✅ 向量数据库已保存到 vector_store/")
