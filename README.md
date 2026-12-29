# Used car price estimate

**For anyone selling or buying a used car in India: give six details and it estimates the selling price in rupees.**

**[Try the live app](https://kunalm01-car-price-prediction-app-pp9gev.streamlit.app/)**

![The app: 50 thousand km, 6 years old, petrol, individual seller, manual, first owner. Estimate: 3.16 lakhs](docs/app.png)

## How it works

```mermaid
flowchart LR
    D["<b>Data</b><br/>4,340 used-car<br/>listings"] --> P["<b>Prepare</b><br/>year to age<br/>car name dropped<br/>words to 0 / 1"]
    P --> M["<b>Model</b><br/>7 compared<br/>80% to learn<br/>20% to test"]
    M --> R["<b>Result</b><br/>Extra Trees<br/>R² 0.72"]
    R --> A["<b>App</b><br/>your 6 details<br/>give a price"]
```

An R² of 0.72 means the model accounts for about 72% of the price differences between the test cars.

## What it shows

**The same car with an automatic gearbox.** The estimate rises from 3.16 to 4.50 lakhs.

<img src="docs/automatic.png" width="620" alt="The same form with automatic selected. Estimate: 4.50 lakhs">

**The same manual car at 11 years old.** It drops from 3.16 to 2.10 lakhs.

<img src="docs/older.png" width="620" alt="The same form with 11 years. Estimate: 2.10 lakhs">

**How far off it is.** Most errors are small; some expensive cars are missed by a wide margin.

![Histogram of errors centred on zero, and a scatter plot of estimated against actual price](docs/errors.png)

**What moves the price.** Gearbox and age are the strongest single factors.

<img src="docs/correlation.png" width="830" alt="Correlation table: selling price against manual gearbox -0.53 and age -0.41, weaker for everything else">

## The design decision

The car's make and model are left out, so the app asks only six simple things: distance, age, fuel, seller, gearbox and owner. The price of that simplicity: a small hatchback and a luxury saloon with the same six answers get the same estimate.

## Limits

- **The score is likely optimistic.** 763 of the 4,340 listings are exact repeats and were not removed, so the same car can be in both the learning and the test sets.
- **The model was picked using the test cars.** In cross-validation on the learning data, Gradient Boosting came first and Extra Trees did not (table below).
- The split is random and not fixed, so scores change on every run.
- Ages are counted from 2023 and the newest car in the data is from 2020, so answers for cars under 3 years old are guesses. Prices are those of the listings, not today's.

| Model | R² on test cars | R² in cross-validation |
|---|---|---|
| Extra Trees (in the app) | **0.72** | 0.56 |
| Random Forest | 0.68 | 0.60 |
| Gradient Boosting | 0.67 | **0.63** |
| Decision Tree | 0.56 | 0.40 |
| Linear Regression | 0.48 | 0.45 |
| K-Nearest Neighbors | 0.46 | 0.39 |
| Support Vector Regression | -0.07 | -0.07 |

## Run it

Python 3.9, the version the notebook was run with.

```bash
pip install streamlit==1.20.0 altair==4.2.2 numpy==1.24.2 pandas==1.5.3 scikit-learn==1.2.2
streamlit run app.py
```

<details>
<summary>Notebook and data</summary>

[`Car Price Prediction.ipynb`](Car%20Price%20Prediction.ipynb) compares the seven models and saves `model.pkl`, the file the app loads. It also needs `matplotlib` and `seaborn`.

The data is in `car details.csv`, from the [CarDekho vehicle dataset on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho).

</details>
