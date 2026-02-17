"""
下载预训练词向量
支持：Word2Vec, GloVe
"""

import os
import urllib.request
import zipfile
import gzip
import shutil
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """下载进度条"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """下载文件并显示进度"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def download_glove(output_dir='embeddings'):
    """下载 GloVe 词向量"""
    os.makedirs(output_dir, exist_ok=True)
    
    # GloVe 6B (维基百科 + Gigaword 5, 400K 词汇)
    glove_url = 'https://nlp.stanford.edu/data/glove.6B.zip'
    zip_path = os.path.join(output_dir, 'glove.6B.zip')
    
    print("正在下载 GloVe 词向量...")
    print(f"URL: {glove_url}")
    print("注意：如果下载失败，请手动从以下网址下载：")
    print("https://nlp.stanford.edu/projects/glove/")
    print(f"并将文件解压到 {output_dir} 目录\n")
    
    try:
        if not os.path.exists(zip_path):
            download_url(glove_url, zip_path)
        
        print("正在解压 GloVe 文件...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        
        print("GloVe 下载完成！")
        return True
    except Exception as e:
        print(f"GloVe 下载失败: {e}")
        print("请手动下载并解压到 embeddings 目录")
        return False


def download_word2vec(output_dir='embeddings'):
    """下载 Word2Vec 词向量"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Google News Word2Vec (300维, 300万词汇)
    print("\n正在准备下载 Word2Vec 词向量...")
    print("注意：由于 Google Code 已关闭，请使用以下替代方法：")
    print("1. 使用 gensim 下载（推荐）：")
    print("   >>> import gensim.downloader as api")
    print("   >>> model = api.load('word2vec-google-news-300')")
    print("\n2. 或从以下镜像站下载：")
    print("   https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit?usp=sharing")
    print(f"   下载后放到 {output_dir} 目录\n")
    
    # 使用 gensim 自动下载
    try:
        import gensim.downloader as api
        print("尝试通过 gensim 下载 Word2Vec...")
        model = api.load('word2vec-google-news-300')
        
        # 保存模型
        output_path = os.path.join(output_dir, 'word2vec-google-news-300.model')
        model.save(output_path)
        print(f"Word2Vec 下载完成，已保存到: {output_path}")
        return True
    except Exception as e:
        print(f"gensim 下载失败: {e}")
        print("请手动下载 Word2Vec 模型")
        return False


def check_embeddings(embeddings_dir='embeddings'):
    """检查词向量文件是否存在"""
    print("\n检查词向量文件...")
    
    files_to_check = {
        'GloVe 50d': 'glove.6B.50d.txt',
        'GloVe 100d': 'glove.6B.100d.txt',
        'GloVe 200d': 'glove.6B.200d.txt',
        'GloVe 300d': 'glove.6B.300d.txt',
    }
    
    for name, filename in files_to_check.items():
        filepath = os.path.join(embeddings_dir, filename)
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"✓ {name}: {filepath} ({size_mb:.2f} MB)")
        else:
            print(f"✗ {name}: 未找到")
    
    print("\n注意：Word2Vec 将在首次使用时通过 gensim 自动下载")


def main():
    """主函数"""
    print("=" * 60)
    print("预训练词向量下载工具")
    print("=" * 60)
    
    # 创建目录
    os.makedirs('embeddings', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 下载 GloVe
    download_glove()
    
    # 下载 Word2Vec
    download_word2vec()
    
    # 检查文件
    check_embeddings()
    
    print("\n" + "=" * 60)
    print("下载完成！")
    print("=" * 60)
    print("\n提示：")
    print("1. 如果 GloVe 下载失败，请访问: https://nlp.stanford.edu/projects/glove/")
    print("2. Word2Vec 会在运行实验时自动通过 gensim 下载")
    print("3. 对于 GPT/LLaMA 嵌入，将使用 HuggingFace transformers 库在线加载")


if __name__ == '__main__':
    main()
