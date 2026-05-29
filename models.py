
import torch
import torch.nn as nn
import torch.nn.functional as F

class MMI_Attention_Net(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, num_classes=3):
        super(MMI_Attention_Net, self).__init__()
        
        # 1. 特征编码层 (MLP)
        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 2. 注意力权重生成模块 (Attention Mechanism)
        # 输入 hidden_dim，输出标量权重得分
        self.attention_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 3. 分类器
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x shape: [batch_size, 10, 7]
        batch_size = x.size(0)
        
        # 特征提取: [batch_size, 10, hidden_dim]
        features = self.feature_encoder(x)
        
        # 计算注意力权重: [batch_size, 10, 1]
        attn_logits = self.attention_gate(features)
        attn_weights = F.softmax(attn_logits, dim=1) 
        
        # 加权求和 (Aggregation): [batch_size, hidden_dim]
        # 公式: Z = sum(attn_i * features_i)
        z = torch.sum(attn_weights * features, dim=1)
        
        # 分类
        logits = self.classifier(z)
        
        return logits, attn_weights

    def get_attention_weights(self, x):
        """
        接口：用于提取注意力权重以生成热力图
        """
        with torch.no_grad():
            features = self.feature_encoder(x)
            attn_logits = self.attention_gate(features)
            attn_weights = F.softmax(attn_logits, dim=1)
        return attn_weights.cpu().numpy()