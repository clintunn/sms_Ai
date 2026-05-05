import pandas as pd
from pathlib import Path

# LOAD DATASETS

ceas_df = pd.read_csv("data/CEAS_08.csv")
phish_df = pd.read_csv("data/Phishing_Email.csv")

# PROCESS CEAS

ceas_df["text"] = ceas_df["subject"].fillna('') + " " + ceas_df["body"].fillna('')
ceas_df = ceas_df[["text", "label"]]

# PROCESS PHISHING DATASET

phish_df["text"] = phish_df["Email Text"]

phish_df["label"] = phish_df["Email Type"].apply(
    lambda x: 1 if "phishing" in x.lower() else 0
)

phish_df = phish_df[["text", "label"]]

# MERGE

df = pd.concat([ceas_df, phish_df], ignore_index=True)

# CLEANING

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df = df[df["text"].str.len() > 10]

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# SAVE

Path("data").mkdir(parents=True, exist_ok=True)
df.to_csv("data/cleaned_dataset.csv", index=False)

# Save data cleaning report
report_lines = [
    "Data Cleaning Report",
    "=" * 40,
    str(df["label"].value_counts()),
    f"\nTotal: {len(df)}",
]
Path("data/cleaning_report.txt").write_text("\n".join(report_lines))

print("✅ Final dataset ready!")
print(df["label"].value_counts())
print("Total:", len(df))