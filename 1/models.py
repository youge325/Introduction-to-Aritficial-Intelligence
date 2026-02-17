import torch
import torch.nn as nn

class ThreeLayerMLP(nn.Module):
    """
    3层 MLP (输入 + 1隐藏 + 输出)
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ThreeLayerMLP, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        out = self.sigmoid(out)
        return out
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class MultiLayerMLP(nn.Module):
    """
    多层 MLP (>=3 隐藏层)
    """
    def __init__(self, input_size, hidden_size, output_size, num_hidden_layers=3):
        super(MultiLayerMLP, self).__init__()
        layers = []
        # 输入层
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.ReLU())
        
        # 隐藏层
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            
        # 输出层
        layers.append(nn.Linear(hidden_size, output_size))
        layers.append(nn.Sigmoid())
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
