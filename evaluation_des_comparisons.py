import pandas as pd

# Load the CSV files
rule_based_vs_rl = pd.read_csv('rule_based_vs_rl_aglo_generated_data.csv')
test_instances = pd.read_csv('All_test_Inst_pd_generated.csv')


# Ensure both dataframes have the same number of rows and are in the same order
assert len(rule_based_vs_rl) == len(test_instances), "Mismatch in rows between the two CSV files."

# Merge the dataframes based on the order of test instances
merged_df = pd.concat([test_instances, rule_based_vs_rl], axis=1)

# Add a comparison column to determine which approach performed better
merged_df['Better Approach'] = merged_df.apply(
    lambda row: 'RL Algorithm' if row['rl algo tardiness cost'] <= row['rule based tardiness cost'] else 'Rule-Based',
    axis=1
)

# Add a column for the performance difference
merged_df['Performance Difference'] = (
    merged_df['rule based tardiness cost'] - merged_df['rl algo tardiness cost']
)

# Group the data by the better approach and sort instances by Performance Difference
summary = merged_df.groupby('Better Approach').apply(
    lambda group: group[['instance_id', 'n', 'm', 'X', 'Performance Difference']]
    .sort_values(by='Performance Difference', ascending=False)  # Sort by Performance Difference (Descending)
    .to_dict(orient='records')
).reset_index(name='Instances')

# Save the detailed report and updated summary to CSV files
merged_df.to_csv('detailed_comparison_report_for_generated_test_instance.csv', index=False)
summary.to_csv('summary_report_with_sorted_for_generated_test_instance.csv', index=False)

# Display output messages
print("Detailed Comparison Report saved as 'detailed_comparison_report.csv'.")
print("Summary Report with Sorted Instances saved as 'summary_report_with_sorted_instances.csv'.")
print(summary)
