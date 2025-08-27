# Assignment: Data Analysis with Pandas & Matplotlib

# ========================
# Task 0: Import Libraries
# ========================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Make plots look nicer
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)
import seaborn as sns

# Load iris dataset
iris = sns.load_dataset("iris")

# Save to CSV
iris.to_csv("iris.csv", index=False)
print("iris.csv saved successfully!")
# ========================
# Task 1: Load and Explore the Dataset
# ========================
# //try:
#     # You can replace this with your own dataset, e.g. "sales.csv"
#     df = pd.read_csv("iris.csv")  
#     print("✅ Dataset loaded successfully!")
# except FileNotFoundError:
#     print("❌ File not found. Please check the filename and path.")
#     exit()
# Load dataset without headers
# df = pd.read_csv("iris.csv", header=None)
df = pd.read_csv(
    "iris.csv", 
    header=None,  # no header in raw CSV
    names=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
)

# Add column names manually
# df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

print(df.head())
# Display first 5 rows
print("\n🔹 First 5 rows of dataset:")
print(df.head())

# Info about dataset
print("\n🔹 Dataset Info:")
print(df.info())

# Check for missing values
print("\n🔹 Missing values per column:")
print(df.isnull().sum())

# Handle missing values (example: drop or fill)
df = df.dropna()   # or df.fillna(df.mean(), inplace=True)

# ========================
# Task 2: Basic Data Analysis
# ========================
print("\n🔹 Basic Statistics:")
print(df.describe())

# Example: Group by "species" and calculate mean of numerical columns
if "species" in df.columns:
    print("\n🔹 Mean values by species:")
    print(df.groupby("species").mean(numeric_only=True))

# ========================
# Task 3: Data Visualization
# ========================

# 1. Line chart (if dataset has time column)
# Example: Fake time-series from index
df["Index"] = range(len(df))
plt.plot(df["Index"], df[df.columns[0]], label=df.columns[0])
plt.title("Line Chart Example")
plt.xlabel("Index (acts as time)")
plt.ylabel(df.columns[0])
plt.legend()
plt.show()

# 2. Bar chart (example: average petal length per species)
if "species" in df.columns and "petal_length" in df.columns:
    df.groupby("species")["petal_length"].mean().plot(kind="bar", color="skyblue")
    plt.title("Average Petal Length by Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length")
    plt.show()

# 3. Histogram (distribution of sepal length)
if "sepal_length" in df.columns:
    plt.hist(df["sepal_length"], bins=20, color="lightgreen", edgecolor="black")
    plt.title("Distribution of Sepal Length")
    plt.xlabel("Sepal Length")
    plt.ylabel("Frequency")
    plt.show()

# 4. Scatter plot (sepal length vs. petal length)
if "sepal_length" in df.columns and "petal_length" in df.columns:
    plt.scatter(df["sepal_length"], df["petal_length"], c="red", alpha=0.6, label="Data points")
    plt.title("Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length")
    plt.ylabel("Petal Length")
    plt.legend()
    plt.show()

# ========================
# Findings / Observations
# ========================
print("\n📊 Observations:")
print("- Dataset contains", df.shape[0], "rows and", df.shape[1], "columns.")
print("- Numerical columns show variation in mean and spread.")
print("- Group analysis shows differences between categories (e.g., species).")
print("- Visualizations reveal distributions and relationships between features.")
