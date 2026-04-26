import pandas as pd
import numpy as np

# 读取Excel文件
file_path = '数据集.xlsx'
xls = pd.ExcelFile(file_path)

# ========== 1. 从“维度一_新型劳动者”提取数据 ==========
df_dim1 = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', header=None)

# 1.1 每十万人口高等教育平均在校生数（位于指标行后）
start_high = None
for i, row in df_dim1.iterrows():
    if '每十万人口高等教育平均在校生数' in str(row.values):
        start_high = i + 2  # 跳过一行时间行，直接到表头
        break
high_edu = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', skiprows=start_high, header=0, nrows=31)
high_edu = high_edu.iloc[:, :11]  # 地区 + 2016-2025
high_edu.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
high_edu = high_edu.melt(id_vars=['省份'], var_name='年份', value_name='每十万人口高等教育平均在校生数(人)')
high_edu['年份'] = high_edu['年份'].astype(int)

# 1.2 人均GDP（位于底部“各省份人均GDP”）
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

# 1.3 第三产业就业占比（位于底部“各省份第三产业就业人员占总就业比重”）
start_ter = None
for i, row in df_dim1.iterrows():
    if '各省份第三产业就业人员占总就业比重' in str(row.values):
        start_ter = i + 2
        break
tertiary = pd.read_excel(file_path, sheet_name='维度一_新型劳动者', skiprows=start_ter, header=0, nrows=31)
tertiary = tertiary.iloc[:, :6]  # 地区, 2020,2021,2022,2023,2024
tertiary.columns = ['省份', '2020', '2021', '2022', '2023', '2024']
tertiary = tertiary.melt(id_vars=['省份'], var_name='年份', value_name='第三产业就业占比(%)')
tertiary['年份'] = tertiary['年份'].astype(int)

# ========== 2. 从“维度二_新劳动资料”提取 ==========
df_dim2 = pd.read_excel(file_path, sheet_name='维度二_新劳动资料', header=None)

# 2.1 互联网宽带接入用户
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

# 2.2 专利申请受理量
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

# 2.3 创新投入强度（表格位于底部“指标：创新投入强度（%）”）
start_innov = None
for i, row in df_dim2.iterrows():
    if '指标：创新投入强度（%）' in str(row.values):
        start_innov = i + 1
        break
innovation = pd.read_excel(file_path, sheet_name='维度二_新劳动资料', skiprows=start_innov, header=0, nrows=31)
innovation = innovation.iloc[:, :6]  # 省份,2024,2023,2022,2021,2020
innovation.columns = ['省份', '2024', '2023', '2022', '2021', '2020']
innovation = innovation.melt(id_vars=['省份'], var_name='年份', value_name='创新投入强度(%)')
innovation['年份'] = innovation['年份'].astype(int)

# ========== 3. 从“维度三_新劳动对象”提取高技术制造业增加值占比 ==========
df_dim3 = pd.read_excel(file_path, sheet_name='维度三_新劳动对象', header=None)
start_high_tech = None
for i, row in df_dim3.iterrows():
    if '指标：高技术制造业增加值占规模以上工业增加值比重（%' in str(row.values):
        start_high_tech = i + 2
        break
high_tech = pd.read_excel(file_path, sheet_name='维度三_新劳动对象', skiprows=start_high_tech, header=0, nrows=8)  # 只有8行
high_tech = high_tech.iloc[:, :6]  # 地区,2020,2021,2022,2023,2024
high_tech.columns = ['省份', '2020', '2021', '2022', '2023', '2024']
high_tech = high_tech.melt(id_vars=['省份'], var_name='年份', value_name='高技术制造业增加值占比(%)')
high_tech['年份'] = high_tech['年份'].astype(int)

# ========== 4. 从“软件业务收入”sheet提取 ==========
software = pd.read_excel(file_path, sheet_name='软件业务收入')
software = software.melt(id_vars=['省份/年份'], var_name='年份', value_name='软件业务收入(万元)')
software.rename(columns={'省份/年份': '省份'}, inplace=True)
software['年份'] = software['年份'].str.replace('年', '').astype(int)

# ========== 5. 从“AI企业存量”sheet提取 ==========
ai_firm = pd.read_excel(file_path, sheet_name='AI企业存量')
ai_firm = ai_firm.melt(id_vars=['省份'], var_name='年份', value_name='AI企业存量(个)')
ai_firm['年份'] = ai_firm['年份'].astype(int)

# ========== 6. 从“政府科技支出占比”sheet提取地方财政科学技术支出（亿元） ==========
gov_tech = pd.read_excel(file_path, sheet_name='政府科技支出占比', skiprows=5, header=0, nrows=31)
gov_tech = gov_tech.iloc[:, :11]  # 地区 + 2016-2025
gov_tech.columns = ['省份', '2025', '2024', '2023', '2022', '2021', '2020', '2019', '2018', '2017', '2016']
gov_tech = gov_tech.melt(id_vars=['省份'], var_name='年份', value_name='政府科技支出(亿元)')
gov_tech['年份'] = gov_tech['年份'].astype(int)

# ========== 7. 合并所有表 ==========
years = [2020, 2021, 2022, 2023, 2024]

# 合并主表
merged = high_edu[high_edu['年份'].isin(years)]
merged = merged.merge(gdp[gdp['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(tertiary[tertiary['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(internet[internet['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(patent[patent['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(innovation[innovation['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(high_tech[high_tech['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(software[software['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(ai_firm[ai_firm['年份'].isin(years)], on=['省份', '年份'], how='outer')
merged = merged.merge(gov_tech[gov_tech['年份'].isin(years)], on=['省份', '年份'], how='outer')

# 排序
merged = merged.sort_values(['省份', '年份']).reset_index(drop=True)

# 定义输出列顺序
cols = ['省份', '年份', '每十万人口高等教育平均在校生数(人)', '人均GDP(元)',
        '第三产业就业占比(%)', '互联网宽带接入用户(万户)', '专利申请受理量(项)',
        '创新投入强度(%)', '高技术制造业增加值占比(%)', '软件业务收入(万元)',
        'AI企业存量(个)', '政府科技支出(亿元)']
merged = merged[cols]

# 导出
output_file = '汇总面板数据_2020_2024.xlsx'
merged.to_excel(output_file, index=False)
print(f"汇总完成！已保存为 '{output_file}'")
print(merged.head(10))