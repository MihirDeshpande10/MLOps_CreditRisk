
from pathlib import Path
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input datasets
FILE_1 = PROJECT_ROOT / "case_study1.xlsx"
FILE_2 = PROJECT_ROOT / "case_study2.xlsx"

# Output directory and file
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = DATA_DIR / "merged.csv"


def prepare_data():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets
    print("Loading datasets...")

    df1 = pd.read_excel(FILE_1)
    df2 = pd.read_excel(FILE_2)

    print("Dataset 1 shape:", df1.shape)
    print("Dataset 2 shape:", df2.shape)

    # 2. Clean Dataset 1
    df1 = df1.copy()
    df2 = df2.copy()

    df1 = df1.loc[
        df1["Age_Oldest_TL"] != -99999
    ].copy()

    # 3. Remove columns with more than 10,000 sentinel values
    columns_to_be_removed = [
        col for col in df2.columns
        if (df2[col] == -99999).sum() > 10000
    ]

    df2 = df2.drop(
        columns=columns_to_be_removed
    ).copy()

    # 4. Remove rows containing remaining sentinel values
    for col in df2.columns:
        df2 = df2.loc[
            df2[col] != -99999
        ].copy()

    print("Dataset 1 after cleaning:", df1.shape)
    print("Dataset 2 after cleaning:", df2.shape)
    print("Removed columns:", columns_to_be_removed)

    # 5. Merge datasets
    df = pd.merge(
        df1,
        df2,
        how="inner",
        on="PROSPECTID",
        validate="one_to_one"
    )

    print("Merged dataset shape:", df.shape)
    print("Total missing values:", int(df.isna().sum().sum()))

    # 6. Save processed dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nData preparation completed successfully!")
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_data()
