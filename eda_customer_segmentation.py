# ----------------------------------------------
# Customer Segmentation - EDA
# ----------------------------------------------

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Settings
pd.set_option('display.max_columns', None)
sns.set(style='whitegrid')

# 2. Load Dataset
df = pd.read_excel("marketing_campaign.xlsx")

# 3. Initial Inspection
print("\n--- Dataset Info ---")
print(df.info())
print("\n--- First 5 Rows ---")
print(df.head())
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Duplicate Rows ---", df.duplicated().sum())

# 4. Data Cleaning
# Drop duplicates
df.drop_duplicates(inplace=True)

# Handle missing values in Income (using median imputation)
df['Income'] = df['Income'].fillna(df['Income'].median())

# Convert Dt_Customer to datetime
df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], errors='coerce')

# 5. Feature Engineering
# Age
df['Age'] = 2025 - df['Year_Birth']

# Family size
df['Family_Size'] = df['Kidhome'] + df['Teenhome'] + 1  # +1 for customer

# Total spending
spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
df['Total_Spending'] = df[spending_cols].sum(axis=1)

# Total accepted campaigns
campaign_cols = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5', 'Response']
df['Total_Accepted_Campaigns'] = df[campaign_cols].sum(axis=1)

# 6. Univariate Analysis
plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title('Age Distribution')
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['Income'], bins=30, kde=True)
plt.title('Income Distribution')
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['Total_Spending'], bins=30, kde=True)
plt.title('Total Spending Distribution')
plt.show()

# Categorical counts
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Education', order=df['Education'].value_counts().index)
plt.title('Education Distribution')
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Marital_Status', order=df['Marital_Status'].value_counts().index)
plt.title('Marital Status Distribution')
plt.xticks(rotation=45)
plt.show()

# 7. Bivariate Analysis
plt.figure(figsize=(6,4))
sns.boxplot(data=df, x='Marital_Status', y='Income')
plt.title('Income by Marital Status')
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x='Income', y='Total_Spending', hue='Education')
plt.title('Income vs Total Spending')
plt.show()

# 8. Correlation Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# 9. Outlier Detection (example: Income)
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Income'])
plt.title('Outlier Detection - Income')
plt.show()

# 10. Save cleaned data for clustering phase
df.to_csv("marketing_campaign_cleaned.csv", index=False)
print("\nCleaned data saved to marketing_campaign_cleaned.csv")
