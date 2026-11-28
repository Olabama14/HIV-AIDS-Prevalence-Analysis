"""
HIV/AIDS Prevalence Estimates: Cleaning, Regression and Clustering
====================================================================
Analysis of a country-level HIV/AIDS prevalence estimates table
(193 countries/regions, 5 columns).

What this script does
---------------------
1. Loads and inspects the raw table.
2. Cleans it:
   - hyphens used as "no data" markers are removed;
   - percentage signs, thousands commas and stray spaces are stripped
     from EVERY measure column before numeric conversion (in the
     original submission only the prevalence column was stripped, so
     most death and population counts failed to convert and were
     silently replaced by the column mean — see the README);
   - country names are normalised to plain ASCII (the raw file carries
     encoding artefacts in some names);
   - the year of estimate is reduced to its 4-digit year;
   - all measure columns are converted to numeric;
   - missing values are filled: mean imputation for the measures,
     mode imputation for the year.
   The cleaned table is saved to data/HIV_AIDS_PREVALENCE_TABLE_cleaned.csv.
3. Regression: a Decision Tree Regressor predicts annual deaths from
   HIV/AIDS from adult prevalence and the number of people living with
   HIV/AIDS, evaluated with MAE, MSE, RMSE and R-squared.
4. Clustering: K-Means (k = 3) groups countries on the scaled numeric
   features, evaluated with the silhouette score.
5. Two figures are saved to images/ for presentation.

Author: Olawonuola Badmus - Data Analytics assignment, Willis College.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "HIV_AIDS_prevalence_estimates_table.csv"
CLEANED_PATH = BASE_DIR / "data" / "HIV_AIDS_PREVALENCE_TABLE_cleaned.csv"
IMAGES_DIR = BASE_DIR / "images"

PREVALENCE = "Adult prevalence of HIV/AIDS"
PLHIV = "Number of people with HIV/AIDS"
DEATHS = "Annual deaths from HIV/AIDS"
YEAR = "Year of estimate"
COUNTRY = "Country/Region"
MEASURE_COLUMNS = [PREVALENCE, PLHIV, DEATHS]


# --------------------------------------------------------------------------
# 1. Loading and inspection
# --------------------------------------------------------------------------
def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw prevalence table and print an inspection summary."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"Shape: {df.shape}")
    print(df.head().to_string())
    print(df.dtypes)
    print("Missing values:\n", df.isnull().sum())
    return df


# --------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw table and fill missing values.

    The raw table is a published estimates table, not analysis-ready data:
    hyphens stand in for missing values, prevalence carries a % sign,
    counts carry thousands commas, and some country names carry encoding
    artefacts. Each step below addresses one of those.
    """
    data = df.copy()

    # Hyphens are the table's "no data" marker: remove them everywhere.
    data = data.replace("-", "", regex=True)

    # Strip %, thousands commas and extra spaces from EVERY measure
    # column. The counts carry thousands commas just as prevalence
    # carries its % sign; any column left unstripped fails numeric
    # conversion below and is silently mean-filled instead.
    for column in MEASURE_COLUMNS:
        data[column] = (
            data[column].astype(str).str.replace("%", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )

    # Normalise country names to plain ASCII (drops encoding artefacts).
    data[COUNTRY] = (
        data[COUNTRY].astype(str)
        .str.encode("ascii", "ignore")
        .str.decode("utf-8")
        .str.strip()
    )

    # Keep only the 4-digit year from the estimate-year text.
    data[YEAR] = data[YEAR].astype(str).str.extract(r"(\d{4})")

    # Convert the measures and the year to numeric; unparseable -> NaN.
    for column in MEASURE_COLUMNS + [YEAR]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    print("Missing before filling:\n", data.isnull().sum())

    # Mean imputation for the measures; mode imputation for the year.
    for column in MEASURE_COLUMNS:
        data[column] = data[column].fillna(data[column].mean())
    data[YEAR] = data[YEAR].fillna(data[YEAR].mode()[0])

    print("Missing after filling:\n", data.isnull().sum())
    return data


# --------------------------------------------------------------------------
# 3. Regression: predicting annual deaths (Decision Tree)
# --------------------------------------------------------------------------
def run_regression(data: pd.DataFrame) -> None:
    """Predict annual deaths from prevalence and people living with HIV/AIDS."""
    x = data[[PREVALENCE, PLHIV]]
    y = data[DEATHS]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeRegressor()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    mse = mean_squared_error(y_test, predictions)
    print("Decision Tree Regression - predicting annual deaths")
    print(f"  MAE:  {mean_absolute_error(y_test, predictions):,.2f}")
    print(f"  MSE:  {mse:,.2f}")
    print(f"  RMSE: {np.sqrt(mse):,.2f}")
    print(f"  R2:   {r2_score(y_test, predictions):.4f}")


# --------------------------------------------------------------------------
# 4. Clustering: grouping countries (K-Means)
# --------------------------------------------------------------------------
def run_clustering(data: pd.DataFrame) -> pd.DataFrame:
    """Cluster countries on the scaled numeric features (k = 3)."""
    features = data.drop(columns=[COUNTRY])
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features_scaled)

    score = silhouette_score(features_scaled, labels)
    print(f"K-Means (k = 3) silhouette score: {score:.4f}")

    clustered = data.copy()
    clustered["Cluster"] = labels
    return clustered


# --------------------------------------------------------------------------
# 5. Figures (for presentation)
# --------------------------------------------------------------------------
def save_figure(filename: str) -> None:
    IMAGES_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / filename, dpi=150)
    plt.close()


def plot_figures(data: pd.DataFrame, clustered: pd.DataFrame) -> None:
    """Top-10 prevalence bar chart and a cluster scatter plot."""
    top10 = data.nlargest(10, PREVALENCE).sort_values(PREVALENCE)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top10, x=PREVALENCE, y=COUNTRY, color="steelblue")
    plt.title("Top 10 Countries by Adult HIV/AIDS Prevalence (%)")
    plt.xlabel("Adult prevalence (%)")
    save_figure("top10_prevalence.png")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=clustered, x=PLHIV, y=PREVALENCE, hue="Cluster", palette="viridis",
        s=60,
    )
    plt.title("Country Clusters: People Living with HIV/AIDS vs Prevalence")
    plt.xlabel("Number of people with HIV/AIDS")
    plt.ylabel("Adult prevalence (%)")
    save_figure("clusters_scatter.png")


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main() -> None:
    raw = load_raw()
    data = clean_data(raw)

    data.to_csv(CLEANED_PATH, index=False)
    print(f"Cleaned table saved to {CLEANED_PATH}")
    print(data.head().to_string())
    print(data.dtypes)

    run_regression(data)
    clustered = run_clustering(data)
    plot_figures(data, clustered)
    print(f"Figures saved to {IMAGES_DIR}")


if __name__ == "__main__":
    main()
