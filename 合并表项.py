import pandas as pd
import re

# 定义省份名称映射（长名称 → 标准短名称）
province_mapping = {
    '北京市': '北京', '北京': '北京',
    '天津市': '天津', '天津': '天津',
    '上海市': '上海', '上海': '上海',
    '重庆市': '重庆', '重庆': '重庆',
    '河北省': '河北', '河北': '河北',
    '山西省': '山西', '山西': '山西',
    '辽宁省': '辽宁', '辽宁': '辽宁',
    '吉林省': '吉林', '吉林': '吉林',
    '黑龙江省': '黑龙江', '黑龙江': '黑龙江',
    '江苏省': '江苏', '江苏': '江苏',
    '浙江省': '浙江', '浙江': '浙江',
    '安徽省': '安徽', '安徽': '安徽',
    '福建省': '福建', '福建': '福建',
    '江西省': '江西', '江西': '江西',
    '山东省': '山东', '山东': '山东',
    '河南省': '河南', '河南': '河南',
    '湖北省': '湖北', '湖北': '湖北',
    '湖南省': '湖南', '湖南': '湖南',
    '广东省': '广东', '广东': '广东',
    '广西壮族自治区': '广西', '广西': '广西',
    '海南省': '海南', '海南': '海南',
    '四川省': '四川', '四川': '四川',
    '贵州省': '贵州', '贵州': '贵州',
    '云南省': '云南', '云南': '云南',
    '西藏自治区': '西藏', '西藏': '西藏',
    '陕西省': '陕西', '陕西': '陕西',
    '甘肃省': '甘肃', '甘肃': '甘肃',
    '青海省': '青海', '青海': '青海',
    '宁夏回族自治区': '宁夏', '宁夏': '宁夏',
    '新疆维吾尔自治区': '新疆', '新疆': '新疆',
    '内蒙古自治区': '内蒙古', '内蒙古': '内蒙古'
}

def clean_province(name):
    """标准化省份名称"""
    if pd.isna(name):
        return name
    name = str(name).strip()
    # 直接映射
    if name in province_mapping:
        return province_mapping[name]
    # 去除“省”、“市”、“自治区”等后缀（兜底）
    name = re.sub(r'省|市|自治区|壮族|回族|维吾尔|自治区', '', name)
    return name

# 读取表1
df1 = pd.read_excel('表1_核心指标.xlsx')
# 读取表2
df2 = pd.read_excel('表2_AI发展指标.xlsx')

# 过滤掉无意义的行（例如“数据来源：国家统计局”）
df1 = df1[~df1['省份'].astype(str).str.contains('数据来源', na=False)]
df2 = df2[~df2['省份'].astype(str).str.contains('数据来源', na=False)]

# 标准化省份名称
df1['省份'] = df1['省份'].apply(clean_province)
df2['省份'] = df2['省份'].apply(clean_province)

# 合并同一省份同一年份的多行数据（每个指标取非空值，因为每个指标只出现在其中一行）
def combine_rows(df):
    # 按省份和年份分组，对于每列取第一个非空值（或者用max/min，但这里用first有效）
    # 注意：可能存在同一指标在两个行中都有值（冗余），但这里不会，取非空即可
    grouped = df.groupby(['省份', '年份'], as_index=False).first()
    # 但更保险：用fillna向前填充？不，这里每个指标在分组内只有一个非空，直接取max即可
    # 由于每列只有一个非空值，使用 sum 或 max 都可以
    # 我们使用 max 忽略 NaN
    def combine_col(series):
        # 返回第一个非空值
        non_null = series.dropna()
        if len(non_null) > 0:
            return non_null.iloc[0]
        else:
            return None
    combined = df.groupby(['省份', '年份']).agg(combine_col).reset_index()
    return combined

df1_clean = combine_rows(df1)
df2_clean = combine_rows(df2)

# 合并两个表
merged = pd.merge(df1_clean, df2_clean, on=['省份', '年份'], how='outer')

# 排序
merged = merged.sort_values(['省份', '年份']).reset_index(drop=True)

# 输出
merged.to_excel('完整面板数据.xlsx', index=False)
print("合并完成！结果已保存为 '完整面板数据.xlsx'")
print(merged.head(10))