import pandas as pd
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Define regions and input files
regions = ['AU', 'US', 'UK']
excel_files = {
    'AU': 'AU_full_data.xlsx',
    'US': 'US_full_data.xlsx',
    'UK': 'UK_full_data.xlsx'
}

# 2. Criteria grouping (consistent with original code)
env_criteria = ["Energy", "Water", "Air and Soil quality"]
gov_criteria = [
    "Innovation drive", "Political & monitoring influence", "Time influence",
    "Conflict resolution capability", "Trust level", "Risk & potential impact",
    "Economic influence", "Resource sharing capability"
]
soc_criteria = [
    "Impact of project on stakeholder", "Long term commitment", "Cultural heritage protection",
    "Project job creation", "Stakeholder dynamic", "Public opinion influence", "Engagement level",
    "Educational partnerships development"
]

def get_group(c):
    if pd.isna(c):
        return 'Other'
    if c in env_criteria:
        return 'Environmental'
    elif c in gov_criteria:
        return 'Governance'
    elif c in soc_criteria:
        return 'Social'
    else:
        return 'Other'

# 3. Read and combine data from Excel files
all_data = []
for region, file in excel_files.items():
    df = pd.read_excel(file)
    # Verify expected columns
    expected_columns = ['Manual Normalized Score', 'LLM Normalized Score', 'Criteria', 
                       'Group', 'Related Stakeholder Group', 'Dist_to_y_eq_x', 'Dist_to_y_eq_negx_plus1']
    if not all(col in df.columns for col in expected_columns):
        raise ValueError(f"Excel file {file} missing required columns")
    
    # Add Region column
    df['Region'] = region
    # Ensure data types
    df['Manual Normalized Score'] = pd.to_numeric(df['Manual Normalized Score'], errors='coerce').fillna(0)
    df['LLM Normalized Score'] = pd.to_numeric(df['LLM Normalized Score'], errors='coerce').fillna(0)
    df['Criteria'] = df['Criteria'].astype(str).fillna('Unknown')
    df['Group'] = df['Criteria'].apply(get_group)  # Recompute Group based on Criteria for consistency
    df['Related Stakeholder Group'] = df['Related Stakeholder Group'].astype(str).fillna('Unknown')
    df['Dist_to_y_eq_x'] = pd.to_numeric(df['Dist_to_y_eq_x'], errors='coerce').fillna(0)
    df['Dist_to_y_eq_negx_plus1'] = pd.to_numeric(df['Dist_to_y_eq_negx_plus1'], errors='coerce').fillna(0)
    
    all_data.append(df)

# Concatenate all DataFrames
df_plot = pd.concat(all_data, ignore_index=True)

# 4. Line breaks for Related Stakeholder Group
def insert_linebreaks(text, width=30):
    if not isinstance(text, str) or pd.isna(text):
        return 'Unknown'
    return '<br>'.join([text[i:i+width] for i in range(0, len(text), width)])

df_plot['Related Stakeholder Group'] = df_plot['Related Stakeholder Group'].apply(lambda x: insert_linebreaks(x, width=30))

# 5. Regression analysis
X = df_plot['Manual Normalized Score'].values.reshape(-1, 1)
y = df_plot['LLM Normalized Score'].values
reg = LinearRegression().fit(X, y)
y_pred = reg.predict(X)
df_plot['Regression Residual'] = y - y_pred

# Recalculate distances to ensure consistency
df_plot['Dist_to_y_eq_x'] = np.abs(df_plot['Manual Normalized Score'] - df_plot['LLM Normalized Score']) / np.sqrt(2)
df_plot['Dist_to_y_eq_negx_plus1'] = np.abs(df_plot['Manual Normalized Score'] + df_plot['LLM Normalized Score'] - 1) / np.sqrt(2)

# Replace NaN with 0
df_plot['Dist_to_y_eq_x'] = df_plot['Dist_to_y_eq_x'].fillna(0)
df_plot['Dist_to_y_eq_negx_plus1'] = df_plot['Dist_to_y_eq_negx_plus1'].fillna(0)
df_plot['Regression Residual'] = df_plot['Regression Residual'].fillna(0)

# 6. Regression confidence interval
X_fit = np.linspace(0, 1, 100)
y_fit = reg.predict(X_fit.reshape(-1, 1))
residuals = y - y_pred
std_err = np.std(residuals)
ci = 1.96 * std_err  # 95% confidence interval

# 7. Create combined scatter plot with explicit color mapping
color_map = {
    'Environmental': 'green',
    'Governance': 'red',
    'Social': 'blue',
    'Other': 'gray'
}
symbol_map = {'AU': 'circle', 'US': 'diamond', 'UK': 'square'}

fig = go.Figure()

# Add scatter traces for each group and region
for group in df_plot['Group'].unique():
    group_df = df_plot[df_plot['Group'] == group]
    for region in regions:
        region_df = group_df[group_df['Region'] == region]
        if not region_df.empty:
            fig.add_trace(go.Scatter(
                x=region_df['Manual Normalized Score'],
                y=region_df['LLM Normalized Score'],
                mode='markers',
                name=f"{group} ({region})",
                marker=dict(
                    color=color_map.get(group, 'gray'),  # Explicit color based on Group
                    symbol=symbol_map.get(region, 'circle'),
                    size=8
                ),
                customdata=region_df[['Criteria', 'Related Stakeholder Group', 'Region', 
                                    'Dist_to_y_eq_x', 'Dist_to_y_eq_negx_plus1', 'Regression Residual']],
                hovertemplate=(
                    'Criteria: %{customdata[0]}<br>' +
                    'Related Stakeholder Group:<br>%{customdata[1]}<br>' +
                    'Region: %{customdata[2]}<br>' +
                    'Dist_to_y_eq_x: %{customdata[3]:.3f}<br>' +
                    'Dist_to_y_eq_negx_plus1: %{customdata[4]:.3f}<br>' +
                    'Regression Residual: %{customdata[5]:.3f}<br>' +
                    '<extra></extra>'
                )
            ))

# 8. Add reference lines and tolerance bands
# y=x line
fig.add_shape(
    type='line',
    x0=0, y0=0, x1=1, y1=1,
    line=dict(color='red', dash='dash'),
    xref='x', yref='y',
    name='y=x'
)
# y=-x+1 line
fig.add_shape(
    type='line',
    x0=0, y0=1, x1=1, y1=0,
    line=dict(color='blue', dash='dash'),
    xref='x', yref='y',
    name='y=-x+1'
)
# Regression line
fig.add_trace(go.Scatter(
    x=X_fit, y=y_fit, mode='lines', name='Regression Line', line=dict(color='black')
))
# Regression confidence interval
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
# Tolerance bands (±0.1)
tolerance = 0.1
fig.add_trace(go.Scatter(
    x=X_fit, y=X_fit + tolerance, mode='lines', name='+0.1 Tolerance', line=dict(color='orange', dash='dot')
))
fig.add_trace(go.Scatter(
    x=X_fit, y=X_fit - tolerance, mode='lines', name='-0.1 Tolerance', line=dict(color='orange', dash='dot')
))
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

# 9. Update layout
fig.update_xaxes(range=[-0.1, 1.1], dtick=0.1, title='Manual Normalized Score')
fig.update_yaxes(range=[-0.1, 1.1], dtick=0.1, title='LLM Normalized Score')
fig.update_layout(
    width=900,
    height=900,
    title='Combined Scatter Plot of Normalized Manual vs LLM Scores (AU, US, UK)',
    title_x=0.5,
    margin=dict(l=40, r=40, t=80, b=40),
    showlegend=True
)

# 10. Save as HTML with centered content
html_str = fig.to_html(full_html=True, include_plotlyjs='cdn')
html_str = html_str.replace(
    '<body>',
    '<body><div style="display:flex;flex-direction:column;align-items:center;justify-content:center;">'
).replace(
    '</body>',
    '</div></body>'
)
with open("Combined_excel_interactive_scatter.html", "w", encoding="utf-8") as f:
    f.write(html_str)
print("Generated Combined_excel_interactive_scatter.html. Open in a browser to view interactively.")