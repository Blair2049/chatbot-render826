import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # 导入 seaborn 用于生成渐变颜色

# 读取 Excel 文件
file_path = "UK_test_data.xlsx"  # 替换为你的文件路径
df = pd.read_excel(file_path, header=None)  # 不设置 header，完整读取文件

# 提取 criteria（第一行，从第6列开始，每隔3列取一个）
criteria = df.iloc[0, 5::3].values  # 第一行，从第6列开始，每隔3列取一个

# 提取 metric 数据（从第3行开始，从第6列开始，每隔3列取一个）
metric_data = df.iloc[2:, 5::3]  # 从第3行开始提取数据
metric_data.columns = criteria  # 将列名设置为对应的 criteria 名称

# 计算每个 criteria 的总和
metric_sums = metric_data.sum(axis=0)  # 按列计算总和

# 创建一个 DataFrame 存储 criteria 和对应的总和
metric_sums_df = pd.DataFrame({
    'Criteria': metric_sums.index,
    'Sum': metric_sums.values
})

# 清理 Criteria 列中的多余空格或不可见字符
metric_sums_df['Criteria'] = metric_sums_df['Criteria'].str.strip()

# 按照总和从高到低排序
metric_sums_df = metric_sums_df.sort_values(by='Sum', ascending=False)

# 生成渐变颜色（从蓝色到黄色）
colors = sns.color_palette("YlGnBu", len(metric_sums_df))[::-1]  # 反转颜色顺序

# 可视化
plt.figure(figsize=(10, 8))
plt.barh(metric_sums_df['Criteria'], metric_sums_df['Sum'], color=colors, edgecolor='none')  # 移除边框
plt.xlabel('Total Score')
plt.ylabel('Criteria')
plt.title('Importance of Criteria')
plt.gca().invert_yaxis()  # 反转 y 轴，使最高分在上方
plt.tight_layout()

# 添加数值标签（只显示整数）
for i, (value, name) in enumerate(zip(metric_sums_df['Sum'], metric_sums_df['Criteria'])):
    plt.text(value, i, f"{int(value)}", va='center', ha='left', fontsize=10)

plt.show()

# 打印总和和排序结果
print("Metric Sums and Importance Ranking:")
print(metric_sums_df)