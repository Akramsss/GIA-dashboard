# Made by :
- **Member:** Meki Gelashvili  **Group :** 03
- **Member:** Akram Siad  ,    **Group :** 03



# Gaia DR3 variable stars · exploration dashboard

Deliverable 2 of the project: an interactive dashboard to explore the dataset of
Gaia DR3 variable stars (12 classes, 16 features per star) used to train our classifier.

It is fast and easy to share because it does not use the full dataset (about 10 million stars,
4 GB). It uses:

* a **sample of 10,000 random stars per class** (≈ 120,000 stars, a few MB), for every plot of
  individual stars;
* **small summary tables computed on the full dataset** (stars per class, confidence scores,
  missing values), so that the counts and percentages are the real ones.

## Easy use 
We hosted it in the `streamlit.io` here is the link for it 
- [Our Dashboard](https://gia-dashboard-meki-akram.streamlit.app)

## Run it (teacher)

Python 3.10 or newer. Open a terminal **in this folder** and run:

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard opens in the browser (http://localhost:8501). Nothing is downloaded at run time:
all the data is in `data/`.

## The pages

| Page | What it shows | Why it is tailored to this dataset |
|---|---|---|
| **Overview** | Key numbers, the 4 steps from the Gaia archive to the training set, stars per class (log scale), one card per class | Shows the strong imbalance (largest class ≈ 140 × the smallest) and explains each class in plain words |
| **The 16 features** | The 3 rules used to choose the columns, one card per feature (meaning + why it helps + importance rank), permutation importance of the final model, 16 vs 22 vs 36 columns, per-class F1 without parallax and RUWE, the removed columns and why, why empty cells are not filled with the mean (and why only models that accept empty values are used) | Justifies the feature selection with the project's own results (step 7 and the training runs) |
| **Sky map** | Every star at its place on the sky (Mollweide projection, galactic or equatorial), one map per class, density map; distance from the Milky Way plane per class | Stars are "geographical" data: the classes live in different places (YSO in the plane, AGN away from it, Magellanic Clouds full of pulsating stars) |
| **Colour–magnitude** | The Hertzsprung–Russell diagram: colour vs absolute brightness (from the parallax), with a parallax-precision filter and highlighted classes | The classic plot of astronomy: each class occupies its own region (main sequence, red giants, horizontal branch) |
| **Variability** | Amplitude vs brightness, amplitude vs colour, light-curve shape (skewness vs Abbe), blue vs red amplitude, on log scales | The light-curve features are the core of the classification; log scales make amplitudes from 0.001 to 5 mag readable |
| **Class profiles** | Heatmap "fingerprint" of the 12 classes × 16 features; distributions of one feature for chosen classes with their overlap; ranking of the features that separate them best | Explains why some classes are confused by the model (RS, DSCT\|GDOR\|SXPHE, ECL) |
| **Explorer** | Free scatter plot: any two columns, colour by class or by any column, log axes, side histograms / boxes | For any question the other pages do not answer |
| **Data quality** | Slider on Gaia's confidence score (how many stars each class keeps), score distribution per class, missing values per class × feature, correlation between the 16 features (grouped, lower triangle only) | Explains the choices made for training: score ≥ 0.5, no filling, redundant amplitude features |

The **filters in the sidebar** (classes, confidence score, G magnitude) apply to every page.
In the plots: click a class in the legend to hide it, double-click to keep only that class, drag to zoom,
double-click on the plot to zoom out.

## Files

```
GIA-dashboard/
├── app.py                        the dashboard (all the pages)
├── style.py                      colours, fonts and plot style
├── .streamlit/config.toml        colours of the Streamlit widgets
├── requirements.txt
└── data/
    ├── stars_sample.parquet      10,000 stars per class, 16 features + class + confidence
    ├── star_positions.parquet    ra, dec, l, parallax_over_error of the same stars
    ├── summary_classes.csv       stars per class (full dataset)
    ├── summary_scores.csv        stars per class and confidence bin of 0.01 (full dataset)
    ├── summary_missing.csv       % of empty cells per class and feature (full dataset)
    ├── feature_sets.csv          macro F1 with 16 / 22 / 36 columns (data preparation, step 7)
    ├── feature_importance.csv    permutation importance of the final model
    ├── no_parallax_test.csv      F1 per class with and without parallax / ruwe
    └── no_parallax_summary.csv   macro F1 of these two runs
```

## Data source

ESA Gaia DR3: `gaiadr3.vari_classifier_result` (class and confidence), `gaiadr3.vari_summary`
(light-curve statistics), `gaiadr3.gaia_source` (colour, brightness, parallax, position), joined on
`source_id`, downloaded from the ARI Heidelberg TAP mirror. The classes are the ones given by Gaia's own
classifier (`best_class_name`); the 11 biggest are kept and the others are merged into `UNKNOWN`.
