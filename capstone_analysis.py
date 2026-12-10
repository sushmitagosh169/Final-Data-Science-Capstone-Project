"""Final Data Science Capstone: retail analytics and baseline classification."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "capstone_sales_data.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["order_date"])
    print("Dataset shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())

    df = df.drop_duplicates().copy()
    for col in ["quantity", "unit_price", "discount_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["order_date", "region", "sales_channel", "product",
                           "category", "quantity", "unit_price", "discount_pct"])
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)]
    df["gross_sales"] = df["quantity"] * df["unit_price"]
    df["net_sales"] = df["gross_sales"] * (1 - df["discount_pct"])
    df["order_month"] = df["order_date"].dt.month_name()

    print("\n--- Business KPIs ---")
    print("Orders:", df["order_id"].nunique())
    print("Units sold:", int(df["quantity"].sum()))
    print("Net sales:", round(df["net_sales"].sum(), 2))
    print("\nNet sales by category:\n", df.groupby("category")["net_sales"].sum().sort_values(ascending=False))
    print("\nNet sales by region:\n", df.groupby("region")["net_sales"].sum().sort_values(ascending=False))

    sns.set_theme(style="whitegrid")
    for col, filename, title in [
        ("category", "sales_by_category.png", "Net Sales by Category"),
        ("region", "sales_by_region.png", "Net Sales by Region"),
        ("sales_channel", "sales_by_channel.png", "Net Sales by Channel")
    ]:
        summary = df.groupby(col)["net_sales"].sum().sort_values(ascending=False)
        plt.figure(figsize=(8, 5))
        summary.plot(kind="bar")
        plt.title(title); plt.ylabel("Net sales"); plt.xlabel(col.replace("_", " ").title())
        plt.xticks(rotation=25, ha="right"); plt.tight_layout()
        plt.savefig(OUT / filename, dpi=150); plt.close()

    monthly = df.groupby(df["order_date"].dt.to_period("M"))["net_sales"].sum()
    plt.figure(figsize=(10, 5))
    monthly.plot(marker="o")
    plt.title("Monthly Net Sales Trend"); plt.ylabel("Net sales"); plt.xlabel("Month")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(OUT / "monthly_sales_trend.png", dpi=150); plt.close()

    # Baseline classification: predict whether an order's net sales exceed the dataset median.
    threshold = df["net_sales"].median()
    df["high_value_order"] = (df["net_sales"] > threshold).astype(int)
    features = ["region", "sales_channel", "category", "quantity", "unit_price", "discount_pct",
                "order_month"]
    X = df[features]
    y = df["high_value_order"]
    categorical = ["region", "sales_channel", "category", "order_month"]
    numeric = ["quantity", "unit_price", "discount_pct"]
    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ("num", SimpleImputer(strategy="median"), numeric)
    ])
    model = Pipeline([
        ("prep", prep),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42,
                                               class_weight="balanced"))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("\n--- Baseline model evaluation ---")
    print("Median net-sales threshold:", round(threshold, 2))
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print(classification_report(y_test, pred, target_names=["Lower value", "Higher value"]))
    ConfusionMatrixDisplay.from_predictions(y_test, pred,
        display_labels=["Lower value", "Higher value"], cmap=None)
    plt.title("High-Value Order Classification")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()
    print(f"\nCharts saved to {OUT}")

if __name__ == "__main__":
    main()
