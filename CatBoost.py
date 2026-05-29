import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
df = pd.read_csv('data/processed_cells.csv')
le = LabelEncoder()
df['target'] = le.fit_transform(df['label'])

# 1. 创建全局唯一 ID
df['global_cell_id'] = df['label'].astype(str) + "_" + df['cell_id'].astype(str)

# 2. 提取唯一的细胞清单及其对应的标签
# 每个细胞对应一个唯一的标签，所以我们取 drop_duplicates
unique_cells_info = df[['global_cell_id', 'label']].drop_duplicates()

# 3. 执行分层抽样 (Stratified Split)
# 使用 unique_cells_info['label'] 作为分层依据，确保比例为 1:1:1
train_cells_list, test_cells_list = train_test_split(
    unique_cells_info['global_cell_id'],
    test_size=0.2,               # 18/90 = 0.2
    stratify=unique_cells_info['label'], 
    random_state=42
)

# 4. 根据抽样结果过滤原始数据
train_mask = df['global_cell_id'].isin(train_cells_list)
test_mask = df['global_cell_id'].isin(test_cells_list)

X_dev = df.loc[train_mask, ['height', 'roughness', 'length', 'width', 'aspect_ratio', 'adhesion', 'modulus']]
y_dev = df.loc[train_mask, 'target']
groups_dev = df.loc[train_mask, 'global_cell_id']

X_test = df.loc[test_mask, ['height', 'roughness', 'length', 'width', 'aspect_ratio', 'adhesion', 'modulus']]
y_test = df.loc[test_mask, 'target']

# 验证结果
print(f"Total Unique Cells: {len(unique_cells_info)}")
print(f"Training cells: {len(train_cells_list)} (24 per type)")
print(f"Testing cells: {len(test_cells_list)} (6 per type)")

# 检查测试集中的类别分布
test_counts = df.loc[test_mask, 'label'].value_counts() / 10
print("\nTest set cell counts per type:")
print(test_counts)

