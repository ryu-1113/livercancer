import pandas as pd
import os

# --- 1. Configuration ---
input_path = os.path.join('data', 'liver-cancer-new.xlsx')
output_path = os.path.join('data', 'processed_cells.csv')

# Feature mapping (Chinese to English, units removed)
column_mapping = {
    '高度 um': 'height',
    '粗糙度 nm': 'roughness',
    '长度 um': 'length',
    '宽度 um': 'width',
    '长宽比': 'aspect_ratio',
    '粘附力 pN': 'adhesion',
    '弹性模量 kpa': 'modulus'
}

def run_conversion():
    print("--- Data Conversion Started ---")

    if not os.path.exists(input_path):
        print(f"Error: File not found at {os.path.abspath(input_path)}")
        return

    xlsx = pd.ExcelFile(input_path)
    all_data = []

    for sheet_name in xlsx.sheet_names:
        print(f"Processing group: {sheet_name}")
        
        # Read the individual sheet
        df = pd.read_excel(xlsx, sheet_name=sheet_name)

        # 1. Rename the ID column (the first column)
        df.rename(columns={df.columns[0]: 'cell_id'}, inplace=True)

        # 2. Remove the average (AVE.) rows before filling IDs
        # This ensures 'AVE.' is not filled into subsequent rows
        df = df[df['cell_id'] != 'AVE.']

        # 3. Fill missing cell IDs (forward fill)
        df['cell_id'] = df['cell_id'].ffill()

        # 4. Rename the mechanical and physical attributes
        df.rename(columns=column_mapping, inplace=True)

        # 5. Add the label (classification target) from the sheet name
        df['label'] = sheet_name

        all_data.append(df)

    # Merge all sheets into one DataFrame
    final_df = pd.concat(all_data, ignore_index=True)
    
    # Save as CSV (utf-8-sig ensures Excel compatibility)
    final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print("--- Data Conversion Completed ---")
    print(f"Final dataset size: {len(final_df)} rows")
    print(f"File saved to: {output_path}")

if __name__ == "__main__":
    run_conversion()