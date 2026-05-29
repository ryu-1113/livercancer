import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 导入你的模块
from dataset import get_dataloaders
from models import MMI_Attention_Net

# --- 配置 ---
os.makedirs('mmi_results', exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def run_pipeline():
    # 1. 加载与数据预处理
    df = pd.read_csv('data/processed_cells.csv')
    le = LabelEncoder()
    df['target'] = le.fit_transform(df['label'])
    df['global_cell_id'] = df['label'].astype(str) + "_" + df['cell_id'].astype(str)

    # 2. 严格分层切分 (细胞级)
    unique_cells_info = df[['global_cell_id', 'label']].drop_duplicates()
    train_cells, test_cells = train_test_split(
        unique_cells_info['global_cell_id'],
        test_size=0.2,
        stratify=unique_cells_info['label'],
        random_state=42
    )

    train_mask = df['global_cell_id'].isin(train_cells)
    test_mask = df['global_cell_id'].isin(test_cells)

    X = df[['height', 'roughness', 'length', 'width', 'aspect_ratio', 'adhesion', 'modulus']]
    y = df['target']
    groups = df['global_cell_id']

    train_loader, test_loader = get_dataloaders(
        X[train_mask], y[train_mask], groups[train_mask],
        X[test_mask], y[test_mask], groups[test_mask],
        batch_size=8
    )

    # 3. 模型初始化
    model = MMI_Attention_Net(input_dim=7, hidden_dim=64, num_classes=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 4. 训练过程
    print("--- Starting Training ---")
    model.train()
    for epoch in range(100):
        for cells, labels in train_loader:
            cells, labels = cells.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(cells)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/100 complete.")

    # 5. 评估与可视化
    evaluate_and_visualize(model, test_loader, device, le.classes_)

def evaluate_and_visualize(model, test_loader, device, target_names):
    print("--- Evaluating and Saving Visualizations ---")
    model.eval()
    all_preds, all_labels, all_attn = [], [], []
    
    with torch.no_grad():
        for cells, labels in test_loader:
            cells = cells.to(device)
            logits, attn = model(cells)
            _, predicted = torch.max(logits, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_attn.append(attn.cpu().numpy())
            
    # 保存详细分类报告
    report = classification_report(all_labels, all_preds, target_names=target_names)
    with open('mmi_results/classification_report.txt', 'w') as f:
        f.write(report)
    
    # 混淆矩阵热力图
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('MMI-Attention Confusion Matrix')
    plt.savefig('mmi_results/confusion_matrix.png', dpi=300)
    plt.close()
    
    # 注意力权重分布图
    attn_matrix = np.concatenate(all_attn, axis=0).squeeze()
    plt.figure(figsize=(10, 5))
    for i, name in enumerate(target_names):
        avg_attn = attn_matrix[np.array(all_labels) == i].mean(axis=0)
        plt.plot(range(1, 11), avg_attn, marker='o', label=name)
    plt.title('Average Attention Weights per Cell Type')
    plt.xlabel('Measurement Point')
    plt.ylabel('Weight')
    plt.legend()
    plt.grid(True)
    plt.savefig('mmi_results/attention_distribution.png', dpi=300)
    plt.close()
    print("Results saved in 'mmi_results/' folder.")

if __name__ == "__main__":
    run_pipeline()