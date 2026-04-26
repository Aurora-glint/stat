import pandas as pd
import numpy as np

# 读取预处理后的数据
df = pd.read_excel('预处理后_核心指标.xlsx')

# 定义指标列
nqpf_cols = ['每十万人口高等教育平均在校生数(人)', '人均GDP(元)',
             '第三产业就业占比(%)', '互联网宽带接入用户(万户)',
             '专利申请受理量(项)']
ai_cols = ['软件业务收入(万元)', 'AI企业存量(个)', '政府科技支出占比']

# 熵权法函数
def entropy_weight(df, cols):
    X = df[cols].values
    # 避免log(0)
    X = np.where(X == 0, 1e-10, X)
    # 计算比重
    P = X / X.sum(axis=0)
    # 计算熵值
    E = -np.sum(P * np.log(P), axis=0) / np.log(len(X))
    # 计算权重
    D = 1 - E
    W = D / D.sum()
    return dict(zip(cols, W))

# 计算新质生产力指数
weights_nqpf = entropy_weight(df, nqpf_cols)
df['新质生产力指数'] = sum(df[col] * weights_nqpf[col] for col in nqpf_cols)

# 计算AI发展指数
weights_ai = entropy_weight(df, ai_cols)
df['AI发展指数'] = sum(df[col] * weights_ai[col] for col in ai_cols)

# 保存结果
df.to_excel('带指数_核心指标.xlsx', index=False)
print("指数计算完成，已保存为 '带指数_核心指标.xlsx'")
print("\n新质生产力指数权重：")
for k, v in weights_nqpf.items():
    print(f"{k}: {v:.4f}")
print("\nAI发展指数权重：")
for k, v in weights_ai.items():
    print(f"{k}: {v:.4f}")