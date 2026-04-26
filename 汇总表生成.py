import pandas as pd

# 读取Excel文件
file_path = '数据集.xlsx'

# ==================== 表1：核心指标 ====================
# 1. 每十万人口高等教育平均在校生数（维度一）
df_dim1 = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', header=None)
start_high = None
for i, row in df_dim1.iterrows():
    if '每十万人口高等教育平均在校生数' in str(row.values):
        start_high = i + 2
        break
high_edu = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', skiprows=start_high, header=0, nrows=31)
high_edu = high_edu.iloc[:, :11]
high_edu.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
high_edu = high_edu.melt(id_vars=['省份'], var_name='年份', value_name='每十万人口高等教育平均在校生数(人)')
high_edu['年份'] = high_edu['年份'].astype(int)

# 2. 人均GDP（维度一底部）
start_gdp = None
for i, row in df_dim1.iterrows():
    if '各省份人均GDP' in str(row.values):
        start_gdp = i + 2
        break
gdp = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', skiprows=start_gdp, header=0, nrows=31)
gdp = gdp.iloc[:, :11]
gdp.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
gdp = gdp.melt(id_vars=['省份'], var_name='年份', value_name='人均GDP(元)')
gdp['年份'] = gdp['年份'].astype(int)

# 3. 第三产业就业占比（维度一底部更下方）
start_ter = None
for i, row in df_dim1.iterrows():
    if '各省份第三产业就业人员占总就业比重' in str(row.values):
        start_ter = i + 2
        break
tertiary = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', skiprows=start_ter, header=0, nrows=31)
tertiary = tertiary.iloc[:, :6]
tertiary.columns = ['省份', '2020', '2021', '2022', '2023', '2024']
tertiary = tertiary.melt(id_vars=['省份'], var_name='年份', value_name='第三产业就业占比(%)')
tertiary['年份'] = tertiary['年份'].astype(int)

# 4. 互联网宽带接入用户（维度二）
df_dim2 = pd.read_excel(file_path, sheet_name='维度二_新劳动资料', header=None)
start_internet = None
for i, row in df_dim2.iterrows():
    if '指标：互联网宽带接入用户' in str(row.values):
        start_internet = i + 2
        break
internet = pd.read_excel(file_path, sheet_name='维度二_新劳动资料', skiprows=start_internet, header=0, nrows=31)
internet = internet.iloc[:, :11]
internet.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
internet = internet.melt(id_vars=['省份'], var_name='年份', value_name='互联网宽带接入用户(万户)')
internet['年份'] = internet['年份'].astype(int)

# 5. 专利申请受理量（维度二）
start_patent = None
for i, row in df_dim2.iterrows():
    if '指标：国内专利申请受理量' in str(row.values):
        start_patent = i + 2
        break
patent = pd.read_excel(file_path, sheet_name='维度二_新劳动资料', skiprows=start_patent, header=0, nrows=31)
patent = patent.iloc[:, :11]
patent.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
patent = patent.melt(id_vars=['省份'], var_name='年份', value_name='专利申请受理量(项)')
patent['年份'] = patent['年份'].astype(int)

# 合并表1 (2020-2024年)
years = [2020, 2021, 2022, 2023, 2024]
table1 = high_edu[high_edu['年份'].isin(years)] \
    .merge(gdp[gdp['年份'].isin(years)], on=['省份', '年份'], how='outer') \
    .merge(tertiary[tertiary['年份'].isin(years)], on=['省份', '年份'], how='outer') \
    .merge(internet[internet['年份'].isin(years)], on=['省份', '年份'], how='outer') \
    .merge(patent[patent['年份'].isin(years)], on=['省份', '年份'], how='outer')
# 排序
table1 = table1.sort_values(['省份', '年份']).reset_index(drop=True)

# ==================== 表2：AI相关指标 ====================
# 6. 软件业务收入
software = pd.read_excel(file_path, sheet_name='软件业务收入')
software = software.melt(id_vars=['省份/年份'], var_name='年份', value_name='软件业务收入(万元)')
software.rename(columns={'省份/年份': '省份'}, inplace=True)
software['年份'] = software['年份'].str.replace('年', '').astype(int)

# 7. AI企业存量
ai_firm = pd.read_excel(file_path, sheet_name='AI企业存量')
ai_firm = ai_firm.melt(id_vars=['省份'], var_name='年份', value_name='AI企业存量(个)')
ai_firm['年份'] = ai_firm['年份'].astype(int)

# 8. 政府科技支出（亿元）
gov_tech = pd.read_excel(file_path, sheet_name='政府科技支出占比', skiprows=5, header=0, nrows=31)
gov_tech = gov_tech.iloc[:, :11]
gov_tech.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
gov_tech = gov_tech.melt(id_vars=['省份'], var_name='年份', value_name='政府科技支出(亿元)')
gov_tech['年份'] = gov_tech['年份'].astype(int)

# 合并表2 (2020-2024年)
table2 = software[software['年份'].isin(years)] \
    .merge(ai_firm[ai_firm['年份'].isin(years)], on=['省份', '年份'], how='outer') \
    .merge(gov_tech[gov_tech['年份'].isin(years)], on=['省份', '年份'], how='outer')
table2 = table2.sort_values(['省份', '年份']).reset_index(drop=True)

# 保存为两个Excel文件
table1.to_excel('表1_核心指标.xlsx', index=False)
table2.to_excel('表2_AI发展指标.xlsx', index=False)

print("表1已保存为 '表1_核心指标.xlsx'")
print("表2已保存为 '表2_AI发展指标.xlsx'")
print("\n表1预览：")
print(table1.head())
print("\n表2预览：")
print(table2.head())