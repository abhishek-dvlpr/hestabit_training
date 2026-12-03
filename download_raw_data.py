import seaborn as sns

sns.load_dataset("titanic").to_csv("src/data/raw/titanic.csv", index=False)