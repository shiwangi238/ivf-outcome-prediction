# IVF live-birth prediction: calibrated, clinically evaluated models

A tabular ML pipeline that predicts the probability of live birth per embryo-transfer cycle. It's evaluated the way clinical prediction models should be: on **discrimination, calibration and subgroup calibration**, not accuracy alone.

> **Data note.** Real per-cycle IVF data is access-controlled, so the pipeline runs end to end on a **synthetic cohort**. The direction of each effect follows the literature: age dominates, the decline steepens after about 37, and more eggs and blastocyst transfer help. The coefficients are illustrative. The same pipeline runs on the public **HFEA anonymised register** through `--hfea`. **The metrics below describe the synthetic data, not real-world performance.** This is an open reference implementation of the modelling approach I used for a production live-birth prediction module. It contains no proprietary data or code.

![evaluation](reports/evaluation.png)

## Results (synthetic cohort, 19,898 transfer cycles, 5-fold CV)

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Prevalence baseline | 0.500 | 0.335 | 0.223 | 0.000 |
| Logistic, age spline only | 0.655 | 0.453 | 0.208 | 0.007 |
| **Logistic, age spline + all features** | **0.696** | **0.512** | **0.200** | **0.006** |
| Gradient boosting + isotonic calibration | 0.693 | 0.507 | 0.200 | 0.010 |

Out-of-fold calibration by age band (gradient boosting):

| Age band | n | Observed | Predicted |
|---|---|---|---|
| <35 | 8,180 | 0.445 | 0.441 |
| 35–37 | 5,225 | 0.352 | 0.352 |
| 38–39 | 2,757 | 0.240 | 0.247 |
| 40–42 | 2,497 | 0.178 | 0.179 |
| 43+ | 1,239 | 0.061 | 0.061 |

**Takeaways**

- **An AUC near 0.70 is realistic for this problem.** Published IVF live-birth models report a similar range, because much of the outcome depends on factors not recorded at prediction time, such as embryo ploidy. Much higher scores on similar features should prompt a check for leakage. For example, this pipeline models only cycles with a transfer, since including no-transfer cycles would make the task trivially easy.
- **The interpretable model matches the boosted trees.** With a spline on age, logistic regression equals gradient boosting, so it's the better choice for a clinical tool where clinicians need to understand the prediction.
- **Calibration matters more than ranking for counselling.** Patients hear a probability, so the model is checked for calibration within each age band, not just overall.
- **Age carries most of the signal** in permutation importance, followed by blastocyst transfer, previous failed cycles and egg yield. This matches the clinical consensus the cohort was designed to reflect.

## Quick start

```bash
pip install -r requirements.txt
python -m ivf_predict                     # synthetic cohort -> reports/evaluation.png, reports/metrics.json
python -m ivf_predict --hfea ar-2017-2018.csv   # HFEA anonymised register (download from hfea.gov.uk)
pytest -q
```

HFEA column names change between releases. If the loader reports missing columns, edit `HFEA_COLUMNS` in [ivf_predict/data.py](ivf_predict/data.py). Age is released in bands and is mapped to band midpoints.

## Method

- **Unit of analysis:** one embryo-transfer cycle. Outcome: live birth.
- **Models:** an age-only spline logistic baseline, a full spline logistic regression, and `HistGradientBoostingClassifier` wrapped in isotonic `CalibratedClassifierCV`.
- **Validation:** stratified 5-fold CV for model comparison, plus an untouched 20% hold-out for the selected model.
- **Metrics:** ROC-AUC (discrimination), PR-AUC, Brier score (overall accuracy of the probabilities), expected calibration error, and observed vs predicted rates per age band.
- **Explainability:** permutation importance measured as the drop in ROC-AUC on the hold-out set.

## Tests

`pytest -q` runs 7 tests. They check that the generator is reproducible and clinically plausible (rates fall with age), that the models beat the prevalence baseline and stay calibrated per age band, that the ECE implementation is correct, and that the HFEA adapter handles both valid and malformed files.

## Next steps

- External validation on a different clinic or year (temporal validation)
- Decision-curve analysis to estimate the clinical net benefit
- Cumulative live birth across a complete cycle (fresh + frozen transfers), the outcome patients care about most
