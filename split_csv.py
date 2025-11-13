import pandas as pd
from sklearn.model_selection import train_test_split

# Load CSV safely
df = pd.read_csv('full.csv', encoding='latin1', low_memory=False)

print("✅ Columns found:", df.columns.tolist())

# Drop unnamed columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Drop rows where 'label' is missing
df = df.dropna(subset=['label'])

# Ensure required columns exist
if not all(col in df.columns for col in ['title', 'text', 'label']):
    raise ValueError("❌ The CSV must contain 'title', 'text', and 'label' columns.")

# Reset index after cleaning
df = df.reset_index(drop=True)

print(f"✅ Cleaned data: {len(df)} rows remaining (after removing empty labels)")

# Split into 70% training, 30% testing
train_df, test_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42,
    stratify=df['label']
)

# Save both files
train_df.to_csv('train_70.csv', index=False, encoding='utf-8')
test_df.to_csv('test_30.csv', index=False, encoding='utf-8')

print("✅ Split complete!")
print(f"Training set: {len(train_df)} rows")
print(f"Testing set: {len(test_df)} rows")
