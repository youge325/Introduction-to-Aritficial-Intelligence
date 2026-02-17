"""
RAG对比实验脚本
测试5个问题：3个在知识库中，2个不在知识库中
"""

from rag_system import RAGSystem
import json
import time

def print_separator():
    print("\n" + "="*80 + "\n")

def run_comparison_experiment():
    """运行对比实验"""
    
    # 初始化RAG系统
    print("🚀 初始化RAG系统...")
    rag = RAGSystem()
    rag.build_knowledge_base()
    
    # 设计5个测试问题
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
    
    results = []
    
    print_separator()
    print("📊 开始对比实验")
    print_separator()
    
    # 测试知识库内的问题
    print("【第一组：知识库内问题 - 测试召回和准确性】\n")
    for i, question in enumerate(questions["知识库内问题"], 1):
        print(f"问题 {i}: {question}")
        print("-" * 80)
        
        # 不使用RAG
        print("\n❌ 不使用RAG的回答:")
        start_time = time.time()
        result_no_rag = rag.query_without_rag(question)
        time_no_rag = time.time() - start_time
        print(result_no_rag['answer'])
        print(f"⏱️  耗时: {time_no_rag:.2f}秒")
        
        # 使用RAG
        print("\n✅ 使用RAG的回答:")
        start_time = time.time()
        result_with_rag = rag.query_with_rag(question)
        time_with_rag = time.time() - start_time
        print(result_with_rag['answer'])
        print(f"📚 引用来源: {len(result_with_rag['source_docs'])} 个文档片段")
        print(f"⏱️  耗时: {time_with_rag:.2f}秒")
        
        # 记录结果
        results.append({
            "question": question,
            "type": "知识库内",
            "no_rag": result_no_rag['answer'],
            "with_rag": result_with_rag['answer'],
            "sources": len(result_with_rag['source_docs'])
        })
        
        print_separator()
    
    # 测试知识库外的问题
    print("\n【第二组：知识库外问题 - 测试是否会幻觉】\n")
    for i, question in enumerate(questions["知识库外问题"], 4):
        print(f"问题 {i}: {question}")
        print("-" * 80)
        
        # 不使用RAG
        print("\n❌ 不使用RAG的回答:")
        start_time = time.time()
        result_no_rag = rag.query_without_rag(question)
        time_no_rag = time.time() - start_time
        print(result_no_rag['answer'])
        print(f"⏱️  耗时: {time_no_rag:.2f}秒")
        
        # 使用RAG
        print("\n✅ 使用RAG的回答:")
        start_time = time.time()
        result_with_rag = rag.query_with_rag(question)
        time_with_rag = time.time() - start_time
        print(result_with_rag['answer'])
        print(f"📚 引用来源: {len(result_with_rag['source_docs'])} 个文档片段")
        print(f"⏱️  耗时: {time_with_rag:.2f}秒")
        
        # 记录结果
        results.append({
            "question": question,
            "type": "知识库外",
            "no_rag": result_no_rag['answer'],
            "with_rag": result_with_rag['answer'],
            "sources": len(result_with_rag['source_docs'])
        })
        
        print_separator()
    
    # 保存结果
    with open("experiment_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print("✅ 实验完成！结果已保存到 experiment_results.json")
    
    # 保存向量数据库供后续使用
    rag.save_vector_store()
    
    return results


if __name__ == "__main__":
    run_comparison_experiment()
