import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LinearRegression

# 读取Excel文件（仅AU项目）
df_llm = pd.read_excel('Comparison.xlsx', sheet_name='AU_LLM')
df_manual = pd.read_excel('Comparison.xlsx', sheet_name='AU_Manual')

llm_scores = df_llm['LLM_score'].tolist()
manual_scores = df_manual['Manual_score'].tolist()
criteria = df_llm['Criteria'].tolist()  # 假设criteria在两个表中一致

# 标准化函数
def normalize(scores):
    min_score = min(scores)
    max_score = max(scores)
    return [(x - min_score) / (max_score - min_score) if (max_score - min_score) != 0 else 0 for x in scores]

manual_normalized = normalize(manual_scores)
llm_normalized = normalize(llm_scores)

# 分组
env_criteria = ["Energy", "Water", "Ail and Soil quality"]
gov_criteria = [
    "Innovation drive", "Political & monitoring influence", "Time influence",
    "Conflict resolution capability", "Trust level", "Risk & potential impact",
    "Economic influence", "Resource sharing capability"
]
soc_criteria = [
    "Impact of project on stakeholder", "Long term commitment", "Cultural heritage protection",
    "Project job creation", "Stakeholder dynamic", "Public opinion influence", "Engagement level", "Educational partnerships development"
]

def get_group(c):
    if c in env_criteria:
        return 'Environmental'
    elif c in gov_criteria:
        return 'Governance'
    elif c in soc_criteria:
        return 'Social'
    else:
        return 'Other'

group = [get_group(c) for c in criteria]

# 构建DataFrame，加入 Related Stakeholder Group
df_plot = pd.DataFrame({
    'Manual Normalized Score': manual_normalized,
    'LLM Normalized Score': llm_normalized,
    'Criteria': criteria,
    'Group': group,
    'Related Stakeholder Group': df_llm['Related Stakeholder Group'].tolist()
})

# Related Stakeholder Group 自动换行（用<br>，以便Plotly悬停批注换行）
def insert_linebreaks(text, width=30):
    if not isinstance(text, str):
        return text
    return '<br>'.join([text[i:i+width] for i in range(0, len(text), width)])

df_plot['Related Stakeholder Group'] = df_plot['Related Stakeholder Group'].apply(lambda x: insert_linebreaks(x, width=30))

# 1. 回归拟合
X = df_plot['Manual Normalized Score'].values.reshape(-1, 1)
y = df_plot['LLM Normalized Score'].values
reg = LinearRegression().fit(X, y)
y_pred = reg.predict(X)
df_plot['Regression Residual'] = y - y_pred

# 2. 计算每个点到y=x和y=-x+1的距离
df_plot['Dist_to_y_eq_x'] = np.abs(df_plot['Manual Normalized Score'] - df_plot['LLM Normalized Score']) / np.sqrt(2)
df_plot['Dist_to_y_eq_negx_plus1'] = np.abs(df_plot['Manual Normalized Score'] + df_plot['LLM Normalized Score'] - 1) / np.sqrt(2)

# 3. 计算回归置信区间（简单近似，95%区间）
X_fit = np.linspace(0, 1, 100)
y_fit = reg.predict(X_fit.reshape(-1, 1))
residuals = y - y_pred
std_err = np.std(residuals)
ci = 1.96 * std_err  # 95%置信区间

# 4. 绘图
color_map = {'Environmental': 'green', 'Governance': 'red', 'Social': 'blue', 'Other': 'gray'}

fig = px.scatter(
    df_plot,
    x='Manual Normalized Score',
    y='LLM Normalized Score',
    color='Group',
    color_discrete_map=color_map,
    hover_data={
        'Criteria': True,
        'Related Stakeholder Group': True,
        'Dist_to_y_eq_x': ':.3f',
        'Dist_to_y_eq_negx_plus1': ':.3f',
        'Regression Residual': ':.3f'
    },
    title='Comparison of Normalized Manual vs LLM Scores (AU Project)'
)

# y=x线
fig.add_shape(
    type='line',
    x0=0, y0=0, x1=1, y1=1,
    line=dict(color='red', dash='dash'),
    xref='x', yref='y'
)
# y=-x+1线
fig.add_shape(
    type='line',
    x0=0, y0=1, x1=1, y1=0,
    line=dict(color='blue', dash='dash'),
    xref='x', yref='y'
)
# 回归线
fig.add_trace(go.Scatter(
    x=X_fit, y=y_fit, mode='lines', name='Regression Line', line=dict(color='black')
))
# 回归置信区间
fig.add_trace(go.Scatter(
    x=np.concatenate([X_fit, X_fit[::-1]]),
    y=np.concatenate([y_fit + ci, (y_fit - ci)[::-1]]),
    fill='toself',
    fillcolor='rgba(0,100,80,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='95% Regression CI'
))
# 可容忍偏差区间（如±0.1带状区间）
tolerance = 0.1
fig.add_trace(go.Scatter(
    x=X_fit, y=X_fit + tolerance, mode='lines', name='+0.1 Tolerance', line=dict(color='orange', dash='dot')
))
fig.add_trace(go.Scatter(
    x=X_fit, y=X_fit - tolerance, mode='lines', name='-0.1 Tolerance', line=dict(color='orange', dash='dot')
))
# y = -x + 1 容忍区间
fig.add_trace(go.Scatter(
    x=X_fit,
    y=1 - X_fit + tolerance,
    mode='lines',
    name='y=-x+1+0.1 Tolerance',
    line=dict(color='blue', dash='dot')
))
fig.add_trace(go.Scatter(
    x=X_fit,
    y=1 - X_fit - tolerance,
    mode='lines',
    name='y=-x+1-0.1 Tolerance',
    line=dict(color='blue', dash='dot')
))

fig.update_xaxes(range=[-0.1, 1.1], dtick=0.1)
fig.update_yaxes(range=[-0.1, 1.1], dtick=0.1)
fig.update_layout(
    width=900,
    height=900,
    title_x=0.5,
    margin=dict(l=40, r=40, t=80, b=40),
)

# 保存为HTML文件，并让内容居中
html_str = fig.to_html(full_html=True, include_plotlyjs='cdn')
html_str = html_str.replace(
    '<body>',
    '<body><div style="display:flex;flex-direction:column;align-items:center;justify-content:center;">'
).replace(
    '</body>',
    '</div></body>'
)
with open("AU_interactive_scatter.html", "w", encoding="utf-8") as f:
    f.write(html_str)
print("已生成 AU_interactive_scatter.html，可用浏览器打开并交互查看。")
df_plot.to_excel('AU_full_data.xlsx', index=False)
print("已导出 AU_full_data.xlsx")