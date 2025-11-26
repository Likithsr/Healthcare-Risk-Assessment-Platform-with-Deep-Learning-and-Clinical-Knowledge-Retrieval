import pandas as pd

df = pd.read_csv("synthetic_medical_50k.csv")

print(df.head())
print("Rows, Columns:", df.shape)
print(df.columns)
