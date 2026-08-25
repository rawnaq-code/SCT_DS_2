# SCT_DS_2 — Data Cleaning & Exploratory Data Analysis (EDA)

**Internship:** SkillCraft Technology — Data Science Track
**Task 02:** Perform data cleaning and EDA on a dataset of your choice (Titanic dataset). Explore relationships between variables and identify patterns and trends.

## Overview
This task cleans the Titanic passenger dataset and explores what drove survival outcomes.

### Data Cleaning Steps
- Dropped redundant/sparse columns: `deck` (77% missing), `alive` (duplicate of `survived`), `class` (duplicate of `pclass`), `adult_male` (redundant with `sex`/`age`)
- Imputed missing `age` using the median age within each (passenger class, sex) group — more accurate than a single global median
- Imputed missing `embarked` with the mode (most common port)
- Checked for duplicate rows — found some, but **did not remove them**, since this dataset has no unique passenger ID/name; identical rows are most likely different passengers who happen to share the same attributes, not genuine duplicate records

### EDA — Key Findings
1. **Gender was the strongest predictor of survival** — women survived at ~74% vs. men at ~19%.
2. **Passenger class mattered a lot** — 1st class survival ~63%, 2nd class ~47%, 3rd class ~24%.
3. **Class + gender interact strongly** — 1st/2nd class women had very high survival rates (>90%), while 3rd class men had the lowest of any group.
4. **Fare correlates with class** (higher fare → higher class → higher survival), giving fare a mild positive correlation (+0.26) with survival.
5. **Age had only a weak overall correlation** with survival, but very young children fared noticeably better than adults.

## Files
- `task02_eda_titanic.py` — full cleaning + EDA script
- `task02_titanic_eda.png` — 6-panel chart grid (survival by gender, class, age, fare, class×gender interaction, correlation heatmap)

## How to Run
```bash
pip install pandas seaborn matplotlib
python task02_eda_titanic.py
```

## Tools Used
Python, pandas, seaborn, matplotlib

---
*Submitted as part of the SkillCraft Technology Data Science internship (Track Code: DS).*
