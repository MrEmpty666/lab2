"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import pandas as pd
from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt.

    Разделите наблюдения по полу и для каждой группы вычислите корреляции
    признаков FSIQ, VIQ, PIQ, Weight, Height с MRI_Count методом Пирсона.
    В strongest_mri_feature верните название признака с наибольшим модулем
    корреляции с MRI_Count среди объединённых результатов двух групп.
    """
    df = pd.read_csv(data.csv_path, sep='\t', na_values="NA", keep_default_na=True)
    gender_dict = df['Gender'].value_counts().to_dict()
    men_count = gender_dict.get('Male', 0)
    woman_count = gender_dict.get('Female', 0)
    features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]
    women_mri_correlation = {}
    men_mri_correlation = {}
    female_df = df[df['Gender'] == 'Female']
    male_df = df[df['Gender'] == 'Male']
    for col in features:
        women_mri_correlation[col] = female_df[col].corr(female_df['MRI_Count'], method='pearson')
        men_mri_correlation[col] = male_df[col].corr(male_df['MRI_Count'], method='pearson')
    max_women_key = max(women_mri_correlation, key=lambda k: abs(women_mri_correlation[k]))
    max_men_key = max(men_mri_correlation, key=lambda k: abs(men_mri_correlation[k]))
    if abs(women_mri_correlation[max_women_key]) > abs(men_mri_correlation[max_men_key]):
        strongest_mri_feature = max_women_key
    else:
        strongest_mri_feature = max_men_key
    return BrainCorrelationSummary(
        men_count = men_count,
        women_count = woman_count,
        women_mri_correlation = women_mri_correlation,
        men_mri_correlation = men_mri_correlation,
        strongest_mri_feature = strongest_mri_feature,
    )
print(analyze_brain_correlations(BrainDataInput(csv_path="brainsize.txt")))
data = BrainDataInput(csv_path="brainsize.txt")

df = pd.read_csv("brainsize.txt", sep='\t', na_values="NA")
df['Gender'] = df['Gender'].str.strip()
features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
#Scatter-графики
for ax, f in zip(axes.flat, features):
    for gender in ["Male", "Female"]:
        sns.regplot(data=df[df["Gender"] == gender], x=f, y="MRI_Count",
                    ax=ax, label=gender,
                    scatter_kws={"s": 20, "alpha": 0.6})
    ax.legend()
#Heatmap
sns.heatmap(df[features + ["MRI_Count"]].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", cbar=False, ax=axes.flat[-1])

fig.suptitle("Признаки vs MRI_Count")
plt.tight_layout()
plt.show()