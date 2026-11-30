# Rossmann Store Sales — Forecasting

> 🚧 **Work in progress**

## Problem

Forecasting daily sales for 1,115 Rossmann drugstores across Germany, based on the [Kaggle Rossmann Store Sales competition](https://www.kaggle.com/c/rossmann-store-sales). Sales are influenced by promotions, competition, school and state holidays, seasonality and locality.

## Evaluation metric

Submissions are evaluated with the **Root Mean Square Percentage Error (RMSPE)**:

$$
\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i - \hat{y}_i}{y_i}\right)^2}
$$

where $y_i$ is the actual sales of a store on a given day and $\hat{y}_i$ the prediction. Days with zero sales are ignored in scoring.

## How to run

```bash
uv sync
kaggle competitions download -c rossmann-store-sales -p datasets
```

## Results

_To be added._

## Author

**Alessio Trotta** — [GitHub](https://github.com/AlexorusTJ)
