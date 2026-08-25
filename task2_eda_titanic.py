import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option("display.width", 120)

# 1. LOAD DATA
df = sns.load_dataset("titanic")
print("=" * 60)
print("RAW DATA OVERVIEW")
print("=" * 60)
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())

# 2. DATA CLEANING
print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

df_clean = df.copy()

# 'who'/'adult_male' overlap with sex/age -> keep 'who' for reference, drop 'adult_male'
df_clean = df_clean.drop(columns=["deck", "alive", "class", "adult_male"])
print("Dropped columns: deck, alive, class, adult_male (redundant or too sparse)")

# Handle missing Age: impute with median age per (pclass, sex) group
df_clean["age"] = df_clean.groupby(["pclass", "sex"])["age"].transform(
    lambda x: x.fillna(x.median())
)
print("Filled missing 'age' using median age grouped by (pclass, sex)")

# Handle missing Embarked: fill with mode (most common port)
mode_embarked = df_clean["embarked"].mode()[0]
df_clean["embarked"] = df_clean["embarked"].fillna(mode_embarked)
df_clean["embark_town"] = df_clean["embark_town"].fillna(df_clean["embark_town"].mode()[0])
print(f"Filled missing 'embarked' with mode: '{mode_embarked}'")

# Check for duplicate rows
dupes = df_clean.duplicated().sum()
print(f"Found {dupes} rows that are identical across all remaining columns.")
print("Not dropping them: this dataset lacks a unique passenger ID, so")
print("these are most likely distinct passengers with matching attributes,")
print("not true duplicate records.")

# Create a readable survival label for plotting
df_clean["survival_status"] = df_clean["survived"].map({0: "Did Not Survive", 1: "Survived"})

print("\nMissing values after cleaning:\n", df_clean.isna().sum())
print("\nFinal shape:", df_clean.shape)

# 3. EXPLORATORY DATA ANALYSIS
print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nOverall survival rate: {:.1f}%".format(df_clean["survived"].mean() * 100))
print("\nSurvival rate by sex:\n", df_clean.groupby("sex")["survived"].mean())
print("\nSurvival rate by class:\n", df_clean.groupby("pclass")["survived"].mean())
print("\nCorrelation of numeric features with survival:\n",
      df_clean[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()["survived"].sort_values(ascending=False))

sns.set_style("whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Plot 1: Survival rate by sex
sns.barplot(data=df_clean, x="sex", y="survived", hue="sex", palette=["#3B82F6", "#EC4899"], legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Survival Rate by Gender", fontweight="bold")
axes[0, 0].set_ylabel("Survival Rate")
axes[0, 0].set_ylim(0, 1)

# Plot 2: Survival rate by passenger class
sns.barplot(data=df_clean, x="pclass", y="survived", hue="pclass", palette="Blues_d", legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Survival Rate by Passenger Class", fontweight="bold")
axes[0, 1].set_ylabel("Survival Rate")
axes[0, 1].set_ylim(0, 1)

# Plot 3: Age distribution split by survival 
sns.histplot(data=df_clean, x="age", hue="survival_status", multiple="stack",
             bins=25, palette=["#EF4444", "#22C55E"], ax=axes[0, 2])
axes[0, 2].set_title("Age Distribution by Survival Outcome", fontweight="bold")

# Plot 4: Fare distribution by class 
sns.boxplot(data=df_clean, x="pclass", y="fare", hue="pclass", palette="Blues_d", legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Fare Distribution by Passenger Class", fontweight="bold")
axes[1, 0].set_ylim(0, 300)  # clip extreme outliers for readability

# Plot 5: Survival rate by class and sex (interaction) 
sns.barplot(data=df_clean, x="pclass", y="survived", hue="sex", palette=["#3B82F6", "#EC4899"], ax=axes[1, 1])
axes[1, 1].set_title("Survival Rate by Class & Gender", fontweight="bold")
axes[1, 1].set_ylim(0, 1)

#  Plot 6: Correlation heatmap of numeric variables
corr = df_clean[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 2])
axes[1, 2].set_title("Correlation Heatmap", fontweight="bold")

fig.suptitle("Task 02: EDA on the Titanic Dataset — Patterns in Survival",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("task02_titanic_eda.png", dpi=200, bbox_inches="tight")
print("\nSaved chart grid to task02_titanic_eda.png")

# 4. KEY FINDINGS (printed summary)
print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)
findings = """
1. Gender was the strongest predictor of survival: women survived at
   roughly 74% vs. men at roughly 19%.
2. Passenger class mattered a lot: 1st class passengers survived at
   ~63%, compared to ~47% in 2nd class and ~24% in 3rd class.
3. The class + gender interaction is stark: 1st/2nd class women had
   very high survival rates, while 3rd class men had the lowest.
4. Fare correlates with class (as expected) and has a mild positive
   correlation with survival, largely because higher fares -> higher class.
5. Age has only a weak overall correlation with survival, but very
   young children had noticeably higher survival rates than adults.
"""
print(findings)