import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects, compare
# from linearmodels.panel import hausman as hausman_test
from linearmodels.panel import compare
import warnings
warnings.filterwarnings('ignore')

# 读取数据
df = pd.read_excel('汇总_最终指数.xlsx')
df = df[['省份', '年份', '新质生产力指数', 'AI发展指数']].copy()

# 描述性统计与相关性
print("=== 描述性统计 ===")
print(df[['新质生产力指数', 'AI发展指数']].describe())
print("\n=== 相关系数 ===")
print(df[['新质生产力指数', 'AI发展指数']].corr())

# 设置面板索引
df = df.set_index(['省份', '年份']).sort_index()
y = df['新质生产力指数']
X = df['AI发展指数']

# 基准模型：双向固定效应
print("\n=== 基准模型：双向固定效应 ===")
model_fe = PanelOLS(y, sm.add_constant(X), entity_effects=True, time_effects=True, drop_absorbed=True)
result_fe = model_fe.fit(cov_type='clustered', cluster_entity=True)
print(result_fe)

# 随机效应模型
print("\n=== 随机效应模型 ===")
model_re = RandomEffects(y, sm.add_constant(X))
result_re = model_re.fit()
print(result_re)

# Hausman 检验（使用 linearmodels 内置函数）
# hausman_stat = hausman_test(result_fe, result_re)
# print(f"\nHausman 检验：统计量 = {hausman_stat.statistic:.4f}, p值 = {hausman_stat.pval:.4f}")
# if hausman_stat.pval < 0.05:
#     print("→ 拒绝随机效应，应使用固定效应模型")
# else:
#     print("→ 随机效应与固定效应无显著差异")

# --- 替换原有的 Hausman 检验代码 ---
print("\n=== 使用 compare 函数进行 Hausman 检验 ===")
hausman_test = compare([result_fe, result_re])
print(hausman_test)


# 稳健性：滞后一期 AI 指数
df['AI_lag1'] = df.groupby('省份')['AI发展指数'].shift(1)
df_lag = df.dropna(subset=['AI_lag1'])
model_lag = PanelOLS(df_lag['新质生产力指数'], sm.add_constant(df_lag['AI_lag1']),
                     entity_effects=True, time_effects=True, drop_absorbed=True)
result_lag = model_lag.fit(cov_type='clustered', cluster_entity=True)
print("\n=== 稳健性：滞后一期 AI 指数 ===")
print(result_lag)

# 稳健性：剔除直辖市
exclude = ['北京', '天津', '上海', '重庆']
mask = ~df.index.get_level_values('省份').isin(exclude)
df_no_munic = df[mask]
model_no_munic = PanelOLS(df_no_munic['新质生产力指数'], sm.add_constant(df_no_munic['AI发展指数']),
                          entity_effects=True, time_effects=True, drop_absorbed=True)
result_no_munic = model_no_munic.fit(cov_type='clustered', cluster_entity=True)
print("\n=== 稳健性：剔除直辖市 ===")
print(result_no_munic)

# 异质性分析：分区域
east = ['北京', '天津', '河北', '辽宁', '上海', '江苏', '浙江', '福建', '山东', '广东', '海南']
central = ['山西', '吉林', '黑龙江', '安徽', '江西', '河南', '湖北', '湖南']
west = ['内蒙古', '广西', '重庆', '四川', '贵州', '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆']

df['region'] = None
for prov in east:
    df.loc[df.index.get_level_values('省份') == prov, 'region'] = '东部'
for prov in central:
    df.loc[df.index.get_level_values('省份') == prov, 'region'] = '中部'
for prov in west:
    df.loc[df.index.get_level_values('省份') == prov, 'region'] = '西部'

print("\n=== 异质性分析：分区域固定效应（仅控制省份效应） ===")
for region in ['东部', '中部', '西部']:
    df_reg = df[df['region'] == region].copy()
    if df_reg.empty:
        continue
    try:
        model_reg = PanelOLS(df_reg['新质生产力指数'], sm.add_constant(df_reg['AI发展指数']),
                             entity_effects=True, time_effects=False, drop_absorbed=True)
        res_reg = model_reg.fit(cov_type='clustered', cluster_entity=True)
        print(f"\n【{region}地区】系数: {res_reg.params['AI发展指数']:.4f}, p值: {res_reg.pvalues['AI发展指数']:.4f}, R²: {res_reg.rsquared:.4f}")
        print(res_reg)
    except Exception as e:
        print(f"{region}地区回归失败：{e}")

# 保存结果
with open('回归结果汇总.txt', 'w', encoding='utf-8') as f:
    f.write("===== 基准模型（双向固定效应）=====\n")
    f.write(str(result_fe))
    f.write("\n\n===== 滞后一期模型 =====\n")
    f.write(str(result_lag))
    f.write("\n\n===== 剔除直辖市模型 =====\n")
    f.write(str(result_no_munic))

print("\n所有回归结果已保存至 '回归结果汇总.txt'")