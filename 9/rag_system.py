"""
10行代码搭建RAG系统 - 核心实现
使用LangChain + BGE Embedding + 百度AI Studio
"""

import os
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

class RAGSystem:
    def __init__(self, config_path="config.json"):
        """初始化RAG系统"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        # 初始化Embedding模型 (BGE中文模型)
        print("正在加载Embedding模型...")
        self.embeddings = HuggingFaceBgeEmbeddings(
            model_name=self.config['embedding_model'],
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # 初始化LLM (百度AI Studio - OpenAI协议)
        self.llm = ChatOpenAI(
            model=self.config['model'],
            openai_api_base=self.config['base_url'],
            openai_api_key=self.config['baidu_api_key'],
            temperature=0.7
        )
        
        self.vector_store = None
        self.qa_chain = None
    
    def build_knowledge_base(self):
        """构建知识库 - 10行核心代码"""
        # 1. 加载文档（使用TextLoader避免nltk依赖）
        loader = DirectoryLoader(
            self.config['knowledge_base_path'], 
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8'}
        )
        documents = loader.load()
        print(f"已加载 {len(documents)} 个文档")
        
        # 2. 文档分块
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config['chunk_size'],
            chunk_overlap=self.config['chunk_overlap']
        )
        chunks = text_splitter.split_documents(documents)
        print(f"文档已分割为 {len(chunks)} 个块")
        
        # 3. 创建向量数据库
        print("正在创建向量数据库...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # 4. 创建检索QA链
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": self.config['top_k']}),
            return_source_documents=True
        )
        
        print("✅ RAG系统构建完成！")
        return self
    
    def query_with_rag(self, question):
        """使用RAG回答问题"""
        if not self.qa_chain:
            raise ValueError("请先调用 build_knowledge_base() 构建知识库")
        
        result = self.qa_chain({"query": question})
        return {
            "answer": result['result'],
            "source_docs": result['source_documents']
        }
    
    def query_without_rag(self, question):
        """不使用RAG，直接用LLM回答"""
        response = self.llm.invoke(question)
        return {"answer": response.content}
    
    def save_vector_store(self, path="vector_store"):
        """保存向量数据库"""
        if self.vector_store:
            self.vector_store.save_local(path)
            print(f"向量数据库已保存到 {path}")
    
    def load_vector_store(self, path="vector_store"):
        """加载已保存的向量数据库"""
        self.vector_store = FAISS.load_local(path, self.embeddings)
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": self.config['top_k']}),
            return_source_documents=True
        )
        print("✅ 向量数据库加载完成！")


if __name__ == "__main__":
    # 快速测试
    rag = RAGSystem()
    rag.build_knowledge_base()
    
    # 测试问题
    test_question = "视频补帧软件支持哪些帧率类型？"
    print(f"\n问题: {test_question}")
    
    # 使用RAG
    result = rag.query_with_rag(test_question)
    print(f"\n【RAG回答】:\n{result['answer']}")
    print(f"\n引用来源: {len(result['source_docs'])} 个文档片段")
