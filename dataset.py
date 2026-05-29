import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class CellDataset(Dataset):
    def __init__(self, X, y, groups):
        """
        X: DataFrame 格式的 7 维特征
        y: Series 格式的标签
        groups: Series 格式的 global_cell_id
        """
        # 将数据按 cell_id 分组
        self.cells = []
        self.labels = []
        
        # 将数据归一化（推荐步骤：AFM力学数据量级差异大，必须归一化）
        self.X_norm = (X - X.mean()) / X.std()
        
        unique_groups = groups.unique()
        for g in unique_groups:
            mask = (groups == g)
            cell_features = self.X_norm[mask].values
            cell_label = y[mask].iloc[0]
            
            # 确保每个 cell 恰好有 10 个点
            if len(cell_features) == 10:
                self.cells.append(torch.tensor(cell_features, dtype=torch.float32))
                self.labels.append(torch.tensor(cell_label, dtype=torch.long))
            else:
                # 如果有缺失点，这里可以做填充处理，目前忽略
                continue

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, idx):
        return self.cells[idx], self.labels[idx]

# --- 工具函数：构建 DataLoader ---
def get_dataloaders(X_train, y_train, groups_train, X_test, y_test, groups_test, batch_size=8):
    train_ds = CellDataset(X_train, y_train, groups_train)
    test_ds = CellDataset(X_test, y_test, groups_test)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader