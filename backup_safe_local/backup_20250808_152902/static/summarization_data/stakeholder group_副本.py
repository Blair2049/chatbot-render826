import pandas as pd
import csv
from collections import defaultdict

# Read the Excel file (adjust the sheet name if needed, e.g., 'AU' or specific sheet name)
# Assuming the AU project is in the first sheet
df = pd.read_excel('分组数据.xlsx', sheet_name= 'US' )  # Use sheet_name='AU' if you know the sheet name

# Extract stakeholder groups and dimensions
stakeholder_groups = df['Stakeholder Group'].unique()
dimensions = df.columns[2:]  # Dimensions start from the third column

# Initialize a dictionary to store results
results = []

# Process each dimension
for dim in dimensions:
    # Count total non-empty numeric values in the dimension
    total_appearances = df[dim].notna() & df[dim].apply(lambda x: isinstance(x, (int, float)))
    total_count = total_appearances.sum()
    
    if total_count == 0:
        # If no appearances in this dimension, add empty result
        results.append([dim, "No stakeholder groups with numeric values"])
        continue
    
    # Count appearances per stakeholder group
    group_counts = defaultdict(int)
    for group in stakeholder_groups:
        group_mask = (df['Stakeholder Group'] == group) & total_appearances
        group_counts[group] = group_mask.sum()
    
    # Calculate percentages and format the result
    group_percentages = [
        f"{group}: {round((count / total_count) * 100, 2)}%"
        for group, count in group_counts.items() if count > 0
    ]
    results.append([dim, "; ".join(group_percentages)])

# Write results to a CSV file
output_file = 'stakeholder_group_percentages.csv'
with open(output_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Dimension', 'Stakeholder Group Percentages'])
    writer.writerows(results)

print(f"Results have been written to {output_file}")