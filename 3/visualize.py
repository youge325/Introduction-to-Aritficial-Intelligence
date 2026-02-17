"""
计算图可视化模块
使用Graphviz绘制计算图
"""
from autograd import Variable


def visualize_graph(root: Variable, filename='computation_graph', format='png'):
    """
    可视化计算图
    
    Args:
        root: 计算图的根节点（通常是损失函数的输出）
        filename: 输出文件名（不含扩展名）
        format: 输出格式 ('png', 'pdf', 'svg', etc.)
    """
    try:
        from graphviz import Digraph
    except ImportError:
        print("警告：未安装graphviz库，无法生成可视化图。")
        print("请运行: pip install graphviz")
        return
    
    dot = Digraph(comment='Computation Graph', format=format)
    dot.attr(rankdir='LR')  # 从左到右布局
    
    # 设置样式
    dot.attr('node', shape='box', style='filled', fillcolor='lightblue')
    
    nodes, edges = set(), set()
    
    def build_graph(v):
        if v not in nodes:
            nodes.add(v)
            
            # 为节点创建标签
            node_id = str(id(v))
            
            # 创建节点标签
            if v._op:
                label = f"{v._op}\nshape: {v.shape}"
                if v.requires_grad:
                    label += "\nrequires_grad: True"
                dot.node(node_id, label, fillcolor='lightgreen')
            else:
                label = f"Variable\nshape: {v.shape}"
                if v.requires_grad:
                    label += "\nrequires_grad: True"
                dot.node(node_id, label, fillcolor='lightyellow')
            
            # 递归处理父节点
            for child in v._prev:
                child_id = str(id(child))
                edges.add((child_id, node_id))
                build_graph(child)
    
    build_graph(root)
    
    # 添加边
    for src, dst in edges:
        dot.edge(src, dst)
    
    # 保存文件
    try:
        dot.render(filename, cleanup=True, view=False)
        print(f"计算图已保存到: {filename}.{format}")
    except Exception as e:
        print(f"保存计算图时出错: {e}")
        print("可能需要安装Graphviz系统工具: https://graphviz.org/download/")


def print_graph_structure(root: Variable, max_depth=10):
    """
    打印计算图结构（文本形式）
    
    Args:
        root: 计算图的根节点
        max_depth: 最大递归深度
    """
    visited = set()
    
    def print_node(v, depth=0, prefix=""):
        if depth > max_depth or v in visited:
            return
        
        visited.add(v)
        
        # 打印当前节点
        op_info = f"[{v._op}]" if v._op else "[Leaf]"
        grad_info = "✓" if v.requires_grad else "✗"
        print(f"{prefix}{op_info} shape={v.shape} grad={grad_info}")
        
        # 递归打印子节点
        if v._prev:
            for i, child in enumerate(v._prev):
                is_last = (i == len(v._prev) - 1)
                child_prefix = prefix + ("└── " if is_last else "├── ")
                next_prefix = prefix + ("    " if is_last else "│   ")
                print_node(child, depth + 1, child_prefix)
    
    print("\n=== 计算图结构 ===")
    print_node(root)
    print("==================\n")
