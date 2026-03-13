import pandas as pd

# the actual directory in this repository is named `dataset` (singular)
# the original tests referenced a non-existent `datasets/` folder, which
# caused a FileNotFoundError.  update these paths so the tests can run
# regardless of the working directory.

datasets = [
    "dataset/score_updatedslr.csv",
    "dataset/kc_house_dataMLR.csv",
    "dataset/manufacturingPR.csv",
    "dataset/Social_Network_Adslogisticrlogistic.csv",
    "dataset/diabetesknn.csv"
]

for file in datasets:
    print("\nDATASET:", file)
    data = pd.read_csv(file)
    print(data.head())
    print("Columns:", data.columns)