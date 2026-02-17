"""
测试文档加载器是否正常工作
"""

from langchain_community.document_loaders import DirectoryLoader, TextLoader
import json

# 加载配置
with open("config.json", 'r', encoding='utf-8') as f:
    config = json.load(f)

print("正在测试文档加载...")
print(f"知识库路径: {config['knowledge_base_path']}")

try:
    # 使用TextLoader加载markdown文件
    loader = DirectoryLoader(
        config['knowledge_base_path'], 
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'}
    )
    documents = loader.load()
    
    print(f"\n✅ 成功加载 {len(documents)} 个文档")
    
    # 显示每个文档的基本信息
    for i, doc in enumerate(documents, 1):
        content_preview = doc.page_content[:100].replace('\n', ' ')
        print(f"\n文档 {i}:")
        print(f"  来源: {doc.metadata.get('source', 'Unknown')}")
        print(f"  内容长度: {len(doc.page_content)} 字符")
        print(f"  内容预览: {content_preview}...")
    
    print("\n✅ 文档加载测试通过！")
    
except Exception as e:
    print(f"\n❌ 错误: {type(e).__name__}")
    print(f"详细信息: {str(e)}")
