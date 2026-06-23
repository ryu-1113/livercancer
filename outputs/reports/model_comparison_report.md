# Model Performance and Explainability Comparison

## Discrimination Performance

| model          |   observation_accuracy |   observation_macro_f1 |   cell_accuracy |   cell_macro_f1 |
|:---------------|-----------------------:|-----------------------:|----------------:|----------------:|
| random_forest  |               1        |               1        |        1        |        1        |
| svm_rbf        |               0.994444 |               0.994444 |        1        |        1        |
| xgboost        |               0.944444 |               0.944056 |        0.944444 |        0.944056 |
| mlp            |               1        |               1        |        1        |        1        |
| supcon_svm     |               0.955556 |               0.955357 |        0.944444 |        0.944056 |
| supcon_xgboost |               0.927778 |               0.92692  |        0.944444 |        0.944056 |

- Highest observation-level macro-F1: `random_forest` (1.0000).
- Highest cell-level macro-F1: `random_forest` (1.0000).

## Explainability Comparison

Permutation importance is used as the common model-agnostic comparison scale. Values are normalized within each model.

| feature      |   random_forest |    svm_rbf |   xgboost |        mlp |   supcon_svm |   supcon_xgboost |
|:-------------|----------------:|-----------:|----------:|-----------:|-------------:|-----------------:|
| modulus      |     0.510493    | 0.431968   |   0.54826 | 0.384492   |    0.256912  |        0.269358  |
| length       |     0.383602    | 0.268692   |   0.45174 | 0.196605   |    0.309332  |        0.18888   |
| height       |     0.0656418   | 0.2214     |   0       | 0.211058   |    0.258353  |        0.222391  |
| roughness    |     0.034163    | 0.00475561 |   0       | 0.0543703  |    0.0869816 |        0.0962173 |
| aspect_ratio |     0.00292826  | 0.0153236  |   0       | 0.0708878  |    0         |        0.0568672 |
| adhesion     |     0.00244021  | 0          |   0       | 0.00298234 |    0         |        0         |
| width        |     0.000732064 | 0.05786    |   0       | 0.0796054  |    0.0884217 |        0.166286  |

- random_forest: `modulus` (0.510), `length` (0.384), `height` (0.066)
- svm_rbf: `modulus` (0.432), `length` (0.269), `height` (0.221)
- xgboost: `modulus` (0.548), `length` (0.452), `height` (0.000)
- mlp: `modulus` (0.384), `height` (0.211), `length` (0.197)
- supcon_svm: `length` (0.309), `height` (0.258), `modulus` (0.257)
- supcon_xgboost: `modulus` (0.269), `height` (0.222), `length` (0.189)

## Interpretation Notes

- Permutation importance measures the test accuracy decrease after shuffling one feature. It is used only for post-hoc explanation, not model selection.
- SHAP importance is saved for every evaluated model. Tree baselines additionally retain native feature importance.
- SupCon explanations are end-to-end: original AFM features are propagated through the training-only scaler, frozen encoder, and downstream classifier.
- Correlated AFM features can share or mask importance, so rankings should be interpreted together with domain knowledge and repeated splits.