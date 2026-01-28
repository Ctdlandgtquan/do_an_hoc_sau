import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import os

# ======================
# CONFIG
# ======================
INPUT_FILE = "data/raw.csv"
OUTPUT_DIR = "data"
TRAIN_RATIO = 0.7          # FIX: để val đủ >= số class
RANDOM_STATE = 42

# ======================
# LOAD DATA
# ======================
df = pd.read_csv(INPUT_FILE)

assert "text" in df.columns and "label" in df.columns, \
    "CSV must contain columns: text, label"

print("Original dataset size:", len(df))
print("Original label distribution:")
print(df["label"].value_counts())

# ======================
# BALANCE CLASSES (UPSAMPLE)
# ======================
max_size = df["label"].value_counts().max()

balanced_dfs = []
for label, group in df.groupby("label"):
    balanced_group = resample(
        group,
        replace=True,          # upsample
        n_samples=max_size,    # match largest class
        random_state=RANDOM_STATE
    )
    balanced_dfs.append(balanced_group)

df_balanced = (
    pd.concat(balanced_dfs)
    .sample(frac=1, random_state=RANDOM_STATE)
    .reset_index(drop=True)
)

print("\nAfter balancing:")
print(df_balanced["label"].value_counts())

# ======================
# CHECK MIN VALIDATION SIZE
# ======================
num_classes = df_balanced["label"].nunique()
val_size = int(len(df_balanced) * (1 - TRAIN_RATIO))

if val_size < num_classes:
    raise ValueError(
        f"Validation size ({val_size}) must be >= number of classes ({num_classes}). "
        "Increase validation ratio or dataset size."
    )

# ======================
# SPLIT TRAIN / VAL (STRATIFIED)
# ======================
train_df, val_df = train_test_split(
    df_balanced,
    train_size=TRAIN_RATIO,
    stratify=df_balanced["label"],
    random_state=RANDOM_STATE
)

print("\nTrain size:", len(train_df))
print("Train label distribution:")
print(train_df["label"].value_counts())

print("\nVal size:", len(val_df))
print("Val label distribution:")
print(val_df["label"].value_counts())

# ======================
# SAVE FILES
# ======================
os.makedirs(OUTPUT_DIR, exist_ok=True)

train_path = os.path.join(OUTPUT_DIR, "train.csv")
val_path = os.path.join(OUTPUT_DIR, "val.csv")

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)

print("\nSaved files:")
print(train_path)
print(val_path)
