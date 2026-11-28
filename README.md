# HIV/AIDS Prevalence Estimates: Cleaning, Regression and Clustering

## Executive Summary

This project analyzes a published country-level table of HIV/AIDS prevalence estimates covering 193 countries and regions. Using Python (pandas, seaborn, matplotlib, scikit-learn), I cleaned a table that was never formatted for analysis, trained a Decision Tree regressor to predict annual deaths from HIV/AIDS, and grouped countries with K-Means clustering. The project's most important finding is about the data itself: **a small cleaning gap silently decided the first set of results**. In the original submission, thousands commas were stripped from only one column, so most death counts failed to convert to numbers and were replaced by the column mean. The model appeared to find no relationship at all (R² 0.00). With the commas stripped from every column, the same model on the same data explains over half the variance (R² 0.58). Data cleaning is not a preliminary step; here, it was the analysis.

## Analysis Questions

- Can annual deaths from HIV/AIDS be predicted from adult prevalence and the number of people living with HIV/AIDS?
- Do countries fall into natural groups when clustered on their HIV/AIDS measures?

## Data Overview

- **Source:** HIV/AIDS prevalence estimates table (`HIV_AIDS_prevalence_estimates_table.csv`)
- **Rows:** 193 countries/regions
- **Columns:** 5

| Variable | Meaning |
| --- | --- |
| `Country/Region` | Country or region name |
| `Adult prevalence of HIV/AIDS` | Adult prevalence, percent |
| `Number of people with HIV/AIDS` | People living with HIV/AIDS |
| `Annual deaths from HIV/AIDS` | Annual deaths attributed to HIV/AIDS |
| `Year of estimate` | Year the estimate refers to |

## Data Cleaning

The raw table is a published estimates table, not analysis-ready data:

- **Hyphens** are used as "no data" markers and are removed.
- **Percentage signs** sit on the prevalence values; **thousands commas** sit on both count columns. All are stripped from every measure column before conversion.
- **Country names** carry encoding artefacts in the raw file and are normalised to plain ASCII.
- **Year of estimate** is reduced to its 4-digit year.
- Remaining missing values are filled: **mean imputation** for the measures, **mode imputation** for the year.

The cleaned table is saved as `data/HIV_AIDS_PREVALENCE_TABLE_cleaned.csv`.

### The cleaning fault, and what it taught

In the version originally submitted, the comma-stripping step was applied to the prevalence column only. The two count columns kept their commas ("80,000" instead of 80000), failed numeric conversion, and were quietly replaced by each column's mean: 191 of the 193 annual-death values in the modelling data were the same imputed number. No error was raised; the pipeline ran and produced clean-looking output. The Decision Tree scored **R² 0.0000**, which read as "these variables do not predict deaths" when the truth was "the model was trained on a column of averages."

The fix is one loop: strip the commas from **every** measure column before conversion. Everything else in the pipeline is unchanged. The corrected results are below, and the original report is kept in `docs/` as submitted.

## Machine Learning: Predicting Annual Deaths

A Decision Tree Regressor predicts `Annual deaths from HIV/AIDS` from adult prevalence and the number of people living with HIV/AIDS (80/20 train-test split):

| Version | MAE | RMSE | R² |
| --- | --- | --- | --- |
| As originally submitted (cleaning fault) | — | — | 0.0000 |
| Corrected cleaning | 3,819.00 | 6,940.00 | **0.5754** |

The corrected model explains about 58% of the variance in annual deaths. The gap between the two rows is the whole lesson: identical model, identical data, different cleaning.

## Clustering: Grouping Countries

K-Means (k = 3) on the scaled numeric features groups the countries into three bands by burden:

| Version | Silhouette score |
| --- | --- |
| As originally submitted | 0.5254 |
| Corrected cleaning | **0.5701** |

![Top 10 countries by adult HIV/AIDS prevalence](images/top10_prevalence.png)

![Country clusters: people living with HIV/AIDS vs prevalence](images/clusters_scatter.png)

## Conclusions

- Adult prevalence and the number of people living with HIV/AIDS together carry real predictive signal for annual deaths (R² 0.58) once the data is genuinely numeric.
- Countries separate into recognisable burden bands (silhouette 0.57), with a small group of high-prevalence southern African countries standing apart.
- The strongest conclusion is methodological: a conversion failure hidden by imputation can masquerade as a null result. Checking how many values a cleaning step actually changed is as important as the model that follows.

## Possible Next Steps

- Compare the Decision Tree with Random Forest and gradient boosting on the corrected data.
- Add region and income-level features, which likely explain part of the remaining variance.
- Track how many values each cleaning step alters, as a standing data-quality check.

## How to Run

```bash
pip install -r requirements.txt
python hiv_aids_prevalence_analysis.py
```

The script prints its inspection, cleaning and model results, saves the cleaned table to `data/`, and saves both figures to `images/`.

## Repository Contents

- `hiv_aids_prevalence_analysis.py` — the full analysis pipeline (cleaning, regression, clustering)
- `data/HIV_AIDS_prevalence_estimates_table.csv` — the raw estimates table
- `data/HIV_AIDS_PREVALENCE_TABLE_cleaned.csv` — the cleaned table the script produces
- `images/` — generated figures
- `docs/HIV_AIDS_prevalence_estimates_report.pdf` — the original submitted report and reflection

*Data Analytics coursework, Willis College — Olawonuola Badmus. Posted in its corrected form, with the cleaning fault and its effect on the original results documented openly above.*
