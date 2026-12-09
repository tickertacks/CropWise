# CropWise: Machine Learning Crop Recommendation with Geographic Validation

A project for UTArlington DATA 3461. CropWise ranks the three most likely crops (out of 10) for a location's soil, climate, and terrain conditions. Models are trained and evaluated on **geographically separated** regions, so the reported scores estimate performance in places the model has never seen.

**Final model:** tuned XGBoost, evaluated once on 10,372 held-out rows from 100 unseen 5°x5° regions.

| Metric | Held-out test |
|---|---|
| Top-3 accuracy | 0.8758 |
| Top-1 accuracy | 0.6579 |
| Macro-F1 | 0.6101 |

---

## Repository structure

```
CropWise/
├── README.md
├── requirements.txt
├── CropWise_Report.pdf
├── GCR_Dataset.zip                  # dataset + documentation (unzip into the repo root)
├── 01_ML_EDA.ipynb
├── 02_ML_Model_Comparison.ipynb
├── 03_ML_RF_Optimization.ipynb
├── 04_ML_XGBoost_Optimization.ipynb
├── 05_ML_Final_Evaluation.ipynb
├── CropWise_Marimo_Demo/            # interactive app 
├── results/                         # created by the notebooks
└── models/                          # created by notebook 05
```

## 1. Set up the environment

The project was developed with **Python 3.13.2**.

```bash
git clone https://github.com/<tickertacks>/CropWise.git
cd CropWise
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt`:

```
marimo==<0.26.1>
plotly==<6.90>
ipython==<9.17.1>
joblib==<1.6.0>
matplotlib==<3.11.2>
numpy==<2.5.5>
pandas==<3.1.2>
scikit_learn==<1.9.1>
xgboost==<3.4.1>
jupyter
```

## 2. Get the data

Unzip `GCR_Dataset.zip` **into the repository root** so that these two files sit next to the notebooks:

```
crop_recommendation_geo.csv   # 50,000 rows: id, 16 features, label
crop_locations.csv            # coordinates and 5° spatial_block (used only for splitting)
```

The zip also contains the dataset's `GCR_README.md`, `GCR_METHODOLOGY.md`, `GCR_VALIDATION.md`, `data_dictionary.csv`, and the scripts that rebuild it from public sources.

**Source:** Global Crop Recommendation (Geo-Grounded) dataset on Kaggle, built from CROPGRIDS, WorldClim 2.1, SoilGrids 2.0, HWSD v2.0, and a global Olsen P map. Licensed **CC BY-NC-SA 4.0** (non-commercial, share-alike); see `GCR_LICENSE_AND_ATTRIBUTION.md` in the zip.

## 3. Run the notebooks in order

Open Jupyter from the repository root (`jupyter notebook`) and run each notebook top to bottom (**Kernel -> Restart & Run All**).

| # | Notebook | What it does | Writes |
|---|---|---|---|
| 1 | `01_ML_EDA.ipynb` | Distributions, correlations, per-crop comparisons, data-quality checks | `results/eda_feature_summary.csv`, `results/eda_crop_counts.csv` |
| 2 | `02_ML_Model_Comparison.ipynb` | Creates the geographic train/validation/test split; compares Dummy, Logistic Regression, Random Forest, XGBoost; feature experiments | **`results/split_assignments.csv`**, `results/initial_model_comparison.csv` |
| 3 | `03_ML_RF_Optimization.ipynb` | Random Forest spatial hyperparameter search (20 candidates x 3 folds) | `results/random_forest_cv_search.csv`, `results/rf_validation_*.csv` |
| 4 | `04_ML_XGBoost_Optimization.ipynb` | XGBoost spatial hyperparameter search; selects the final model on validation top-3 | `results/xgb_cv_search.csv`, `results/xgb_validation_per_crop.csv`, `results/rf_vs_xgb_validation_comparison.csv`, `results/xgb_model_selection.json` |
| 5 | `05_ML_Final_Evaluation.ipynb` | Retrains the frozen configuration on train + validation; evaluates **once** on the test regions; exports the model | `models/cropwise_xgboost_bundle.joblib`, `models/cropwise_model_metadata.json`, `models/cropwise_feature_schema.json`, `results/final_xgb_*.csv/.png`, `results/cropwise_demo_examples.csv` |

Notebooks 3–5 read the saved `results/split_assignments.csv` and stop with an error if it is missing, so **notebook 2 must run first**. Notebook 5 uses the hyperparameters frozen from notebook 4, so it can run right after notebook 2.

Notebooks 3 and 4 take the longest (several minutes each, depending on hardware). `N_ITER` controls the size of each search.

## 4. Run the interactive demo (optional)

```bash
cd CropWise_Marimo_Demo
pip install -r requirements.txt
python sync_your_exports.py ..     # copy the model and results produced by notebook 5
marimo run app.py
```

The app loads the frozen model from notebook 5 and never refits it. It shows top-3 recommendations for held-out examples or user-entered measurements, plus a read-only data explorer. Run `python -m unittest discover -s tests -v` inside the folder to test the prediction code.

## Reproducibility notes

- **Fixed seeds.** All splitters and models use `SEED = 42` (inner splitter `SEED + 1`, CV splitter `SEED + 2`).
- **One saved split.** The geographic split is created once in notebook 2 and saved by row `id`. Every later notebook reloads it and asserts that no spatial block appears in more than one partition.
- **Test set used once.** Test rows are not evaluated until notebook 5, after the final configuration has been frozen.
- **Version sensitivity.** The split, Dummy, and Random Forest results reproduce exactly across environments. XGBoost scores can differ in the third decimal between XGBoost versions (for example, test top-3 0.8758 vs 0.8803), although the same hyperparameters are selected. Pin the versions above to match the reported numbers exactly.

## Expected results (to check your run)

| Stage | Model | Top-3 | Top-1 |
|---|---|---|---|
| Validation | Random Forest (default) | 0.9083 | 0.6555 |
| Validation | XGBoost (default) | 0.8928 | 0.6293 |
| Validation | XGBoost (tuned) | 0.9132 | 0.6470 |
| Test | XGBoost (tuned, final) | 0.8758 | 0.6579 |

Selected XGBoost hyperparameters: `n_estimators=350, learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.9, colsample_bytree=0.9, reg_lambda=10` (`objective="multi:softprob"`, `tree_method="hist"`, `random_state=42`).

## Citation and license

Please cite the dataset and its source products (references in `GCR_METHODOLOGY.md`). Data: CC BY-NC-SA 4.0. Code: <MIT>.

Authors: <Thach, T., Abrar, E.>, <DATA 3461 - 001>, <Fall 2026>.

## References

- Tang, F.H.M., Nguyen, T.H., Conchedda, G. et al. (2024). CROPGRIDS: a global geo-referenced dataset of 173 crops. *Scientific Data* 11, 413. https://doi.org/10.1038/s41597-024-03247-7
- Fick, S.E. & Hijmans, R.J. (2017). WorldClim 2: new 1-km spatial resolution climate surfaces for global land areas. *International Journal of Climatology* 37, 4302–4315. https://doi.org/10.1002/joc.5086
- Poggio, L., de Sousa, L.M., Batjes, N.H. et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL* 7, 217–240. https://doi.org/10.5194/soil-7-217-2021
- McDowell, R.W., Pletnyakov, P., Noble, A. & Haygarth, P.M. (2023). A global database of soil plant available phosphorus. *Scientific Data* 10, 125. https://doi.org/10.1038/s41597-023-02022-4
- FAO & IIASA (2023). Harmonized World Soil Database version 2.0. Rome and Laxenburg. https://doi.org/10.4060/cc3823en
- Sacks, W.J., Deryng, D., Foley, J.A. & Ramankutty, N. (2010). Crop planting dates: an analysis of global patterns. *Global Ecology and Biogeography* 19, 607–620. https://doi.org/10.1111/j.1466-8238.2010.00551.x
- FAO. ECOCROP: Crop Environmental Requirements Database. https://gaez.fao.org/pages/ecocrop
