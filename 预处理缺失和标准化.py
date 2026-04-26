import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 读取“两个核心指标”工作表
file_path = '数据集.xlsx'
df = pd.read_excel(file_path, sheet_name='两个核心指标')

# 查看原始数据和缺失情况
print("原始数据形状:", df.shape)
print("\n缺失值统计:\n", df.isnull().sum())

# 需要处理的数值列（排除省份、年份）
numeric_cols = ['每十万人口高等教育平均在校生数(人)', '人均GDP(元)', '第三产业就业占比(%)',
                '互联网宽带接入用户(万户)', '专利申请受理量(项)', '软件业务收入(万元)',
                'AI企业存量(个)', '政府科技支出占比', '政府科技支出(亿元)']

# 1. 缺失值处理
# 1.1 AI企业存量：2020-2021缺失 -> 用0填充
df['AI企业存量(个)'] = df['AI企业存量(个)'].fillna(0)

# 1.2 软件业务收入：西藏等缺失 -> 用0填充
df['软件业务收入(万元)'] = df['软件业务收入(万元)'].fillna(0)

# 1.3 政府科技支出(亿元) 和 政府科技支出占比：2024年部分省份缺失 -> 用前一年填充（按省份分组）
df['政府科技支出占比'] = df.groupby('省份')['政府科技支出占比'].transform(lambda x: x.ffill())
df['政府科技支出(亿元)'] = df.groupby('省份')['政府科技支出(亿元)'].transform(lambda x: x.ffill())

# 1.4 其他指标：如果有零星缺失，用省份均值填充
for col in numeric_cols:
    if col in ['AI企业存量(个)', '软件业务收入(万元)', '政府科技支出占比', '政府科技支出(亿元)']:
        continue  # 已处理
    df[col] = df.groupby('省份')[col].transform(lambda x: x.fillna(x.mean()))

# 再次检查缺失值
print("\n处理后缺失值统计:\n", df[numeric_cols].isnull().sum())

# 2. 标准化（Min-Max）
scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# 3. 保存结果
df_normalized.to_excel('预处理后_核心指标.xlsx', index=False)
print("\n预处理完成！已保存为 '预处理后_核心指标.xlsx'")

# 显示前几行
print(df_normalized.head())