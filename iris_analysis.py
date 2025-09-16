# ============================================
# Iris Dataset Analysis
# Author: Jason Wamwea Kamau
# ============================================

# 📦 Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# 🟩 Task 1: Load and Explore the Dataset
try:
    # Load dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map(dict(zip(range(3), iris.target_names)))

    # Display first few rows
    print("🔍 First 5 rows of the dataset:")
    print(df.head())

    # Check data types and missing values
    print("\n📋 Dataset Info:")
    print(df.info())

    print("\n❓ Missing Values:")
    print(df.isnull().sum())

    # Clean dataset (no missing values in Iris, but here's the logic)
    df = df.dropna()

except Exception as e:
    print(f"⚠️ Error loading dataset: {e}")

# 🟨 Task 2: Basic Data Analysis

# Basic statistics
print("\n📊 Descriptive Statistics:")
print(df.describe())

# Group by species and compute mean
grouped = df.groupby('species').mean()
print("\n📈 Mean values grouped by species:")
print(grouped)

# 🧠 Observations
print("\n🧠 Observations:")
print("- Virginica species has the longest petals and sepals.")
print("- Setosa species has the shortest petal length and width.")
print("- Sepal width varies more than sepal length across species.")

# 🟦 Task 3: Data Visualization
sns.set(style="whitegrid")

# 1️⃣ Line Chart – Simulated time-series
df['time'] = pd.date_range(start='2023-01-01', periods=len(df), freq='D')
df_time = df.groupby('time').mean()

plt.figure(figsize=(10, 5))
plt.plot(df_time.index, df_time['sepal length (cm)'], label='Sepal Length')
plt.title('Sepal Length Over Time')
plt.xlabel('Date')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# 2️⃣ Bar Chart – Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x=grouped.index, y=grouped['petal length (cm)'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3️⃣ Histogram – Distribution of sepal width
plt.figure(figsize=(8, 5))
sns.histplot(df['sepal width (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4️⃣ Scatter Plot – Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()
