import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 读取数据
file_path = '数据集.xlsx'
df = pd.read_excel(file_path, sheet_name='两个核心指标')

# 保留省份、年份及后续需要的列
keep_cols = ['省份', '年份',
             '每十万人口高等教育平均在校生数(人)',
             '人均GDP(元)',
             '第三产业就业占比(%)',
             '互联网宽带接入用户(万户)',
             '专利申请受理量(项)',
             '软件业务收入(万元)',
             'AI企业存量(个)',
             '政府科技支出占比']
df = df[keep_cols].copy()

# -------------------- 缺失值处理 --------------------
# AI企业存量：2020-2021 缺失 → 0
df['AI企业存量(个)'] = df['AI企业存量(个)'].fillna(0)

# 软件业务收入：西藏等缺失 → 0
df['软件业务收入(万元)'] = df['软件业务收入(万元)'].fillna(0)

# 政府科技支出占比：按省份向前填充（2024年缺失用2023年）
df['政府科技支出占比'] = df.groupby('省份')['政府科技支出占比'].transform(lambda x: x.ffill())

# 其他核心指标若有缺失，用省份均值填充
for col in ['每十万人口高等教育平均在校生数(人)', '人均GDP(元)', '第三产业就业占比(%)',
            '互联网宽带接入用户(万户)', '专利申请受理量(项)']:
    df[col] = df.groupby('省份')[col].transform(lambda x: x.fillna(x.mean()))

# -------------------- 标准化 --------------------
scaler = MinMaxScaler()
# 定义两组指标
nqpf_cols = ['每十万人口高等教育平均在校生数(人)', '人均GDP(元)',
             '第三产业就业占比(%)', '互联网宽带接入用户(万户)', '专利申请受理量(项)']
ai_cols = ['软件业务收入(万元)', 'AI企业存量(个)', '政府科技支出占比']

# 在标准化前保存原始值
df_original = df.copy()

# 标准化（全样本）
df_std = df.copy()
df_std[nqpf_cols + ai_cols] = scaler.fit_transform(df[nqpf_cols + ai_cols])

# -------------------- 熵权法函数 --------------------
def entropy_weight(df, cols):
    X = df[cols].values
    # 避免 log(0)
    X = np.where(X == 0, 1e-10, X)
    P = X / X.sum(axis=0)
    E = -np.sum(P * np.log(P), axis=0) / np.log(len(X))
    D = 1 - E
    W = D / D.sum()
    return dict(zip(cols, W))

# 计算权重
weights_nqpf = entropy_weight(df_std, nqpf_cols)
weights_ai = entropy_weight(df_std, ai_cols)

# 计算综合指数
df_std['新质生产力指数'] = sum(df_std[col] * weights_nqpf[col] for col in nqpf_cols)
df_std['AI发展指数'] = sum(df_std[col] * weights_ai[col] for col in ai_cols)

# -------------------- 合并原始值和标准化值 --------------------
result = df_original.copy()
for col in nqpf_cols + ai_cols:
    result[f'{col}_标准化'] = df_std[col]
result['新质生产力指数'] = df_std['新质生产力指数']
result['AI发展指数'] = df_std['AI发展指数']

# 按省份、年份排序
result = result.sort_values(['省份', '年份']).reset_index(drop=True)

# -------------------- 输出 --------------------
output_file = '汇总_最终指数.xlsx'
result.to_excel(output_file, index=False)
print(f"汇总表已保存为 {output_file}")
print(f"\n新质生产力指标权重：")
for k, v in weights_nqpf.items():
    print(f"{k}: {v:.4f}")
print(f"\nAI发展指标权重：")
for k, v in weights_ai.items():
    print(f"{k}: {v:.4f}")