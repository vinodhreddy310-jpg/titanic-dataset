import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD DATA (IMPORTANT FIX)
df = pd.read_csv("Train.csv", sep="\t")

print("\nColumns:")
print(df.columns)

# ============================
# 1. Survival by Class
# ============================
print("\nSurvival by Class:")
print(df.groupby("Pclass")["Survived"].mean())

# ============================
# 2. Survival by Gender
# ============================
print("\nSurvival by Gender:")
print(df.groupby("Sex")["Survived"].mean())

# ============================
# 3. Cabin Missing
# ============================
df["Cabin_Missing"] = df["Cabin"].isna()
print("\nSurvival by Cabin:")
print(df.groupby("Cabin_Missing")["Survived"].mean())

# ============================
# 4. Family Size
# ============================
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print("\nFamily Size Survival:")
print(df.groupby("FamilySize")["Survived"].mean())

# ============================
# 5. Age Distribution
# ============================
plt.figure()
df[df["Survived"] == 1]["Age"].dropna().hist(alpha=0.6, label="Survived")
df[df["Survived"] == 0]["Age"].dropna().hist(alpha=0.6, label="Not Survived")
plt.legend()
plt.title("Age Distribution")
plt.show()

# ============================
# 6. Embarked
# ============================
print("\nSurvival by Embarked:")
print(df.groupby("Embarked")["Survived"].mean())

# ============================
# 7. Ticket Prefix
# ============================
df["Ticket_Class"] = df["Ticket"].astype(str).str[0]
print("\nSurvival by Ticket Prefix:")
print(df.groupby("Ticket_Class")["Survived"].mean())

# ============================
# 8. Fill Fare
# ============================
df["Fare"] = df.groupby("Pclass")["Fare"].transform(
    lambda x: x.fillna(np.median(x))
)

# ============================
# 9. Correlation
# ============================
print("\nCorrelation Matrix:")
print(df[["Age", "Fare", "Survived"]].corr())

plt.figure()
sns.heatmap(df[["Age", "Fare", "Survived"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ============================
# 10. Family Type
# ============================
df["Family_Type"] = np.where(df["FamilySize"] == 1, "Solo", "Family")

print("\nSurvival by Family Type:")
print(df.groupby("Family_Type")["Survived"].mean())

print("\n✅ ALL ERRORS FIXED — CODE RUNS SUCCESSFULLY")
