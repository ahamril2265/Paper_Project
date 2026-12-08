% Peak-Aware Gradient Boosting and Deep Learning for Household Load Forecasting
% [TODO: author name], [TODO: affiliation, city, country], [TODO: e-mail], ORCID [TODO]

## Abstract

Accurate hour-ahead forecasts of household electricity demand support demand response and home energy management, yet published comparisons of gradient boosting and deep learning often differ in tuning effort, leak information across data splits, or ignore demand peaks. This study compares ten forecasters on four years of hourly load from one French household, with every learned model given fifty Bayesian tuning trials, a chronological split before imputation and Diebold-Mariano significance tests. One hour ahead, LightGBM achieved the lowest test mean absolute error, 0.298 kW, and outperformed all deep networks with p below 0.001. From three hours ahead, gradient boosting and recurrent networks were statistically indistinguishable. LightGBM ranked first in eight of twelve quarterly forecast origins. On five United Kingdom households, a tree ensemble was again most accurate one hour ahead, although some deep networks were statistically tied. All models under-predicted peak hours. A median-quantile objective lowered overall error to 0.284 kW, and asymmetric losses cut peak error by 7% to 17% while raising overall error by 4% to 26%. LightGBM trained 19 to 27 times faster than recurrent networks on a central processing unit. Explanations showed that current intensity, hour of day and water-heater sub-metering dominate the forecasts.

**Keywords:** Diebold-Mariano test; Electricity load forecasting; LightGBM; Peak demand; Quantile loss; Shapley additive explanations; Smart meters

## 1. INTRODUCTION

Smart meters now record household consumption at minute resolution, and the resulting data underpin demand response, tariff design and home energy management [@wang2019review]. Short-term forecasts for a single household are much harder than forecasts for an aggregated feeder, because one appliance switching on can double the load within minutes [@hong2016; @kong2019]. Errors are also not equally costly: a forecast that misses the evening peak is more harmful to a demand-response scheduler than an equal error at night.

Deep recurrent networks became the default tool for this task after long short-term memory (LSTM) networks were shown to beat shallow learners on residential data [@kong2019; @ageng2021]. Convolutional and recurrent hybrids [@kim2019] and, more recently, transformer variants [@nathan2026; @abbas2026] have been reported to improve accuracy further on the widely used individual household electric power consumption dataset [@hebrail2006]. In parallel, several studies have found that gradient-boosted decision trees remain hard to beat on tabular and forecasting problems. Tree ensembles dominated the M5 forecasting competition [@makridakis2022], outperformed deep models on most tabular benchmarks [@shwartz2022], and beat recurrent and transformer models on a national load series [@shiblee2025]. Simple linear models can even beat transformers for long-horizon forecasting [@zeng2023]. These results suggest that the reported gains of deep models may depend on how fairly the baselines were treated.

Three methodological issues recur in the household forecasting literature. First, deep models are often tuned while tree baselines run with default settings, which biases the comparison [@hewamalage2021]. Second, missing values are frequently imputed, or features scaled, on the full series before splitting, which leaks future information into training [@tashman2000]. Third, accuracy is usually reported as a single average error with no significance test, so small differences between models cannot be separated from noise [@diebold1995; @harvey1997].

Peak hours raise a further issue. Models trained with squared error predict the conditional mean, which regresses towards average load and therefore systematically under-predicts peaks. Asymmetric and peak-sensitive losses have been proposed to counter this, including asymmetric support vector regression [@wu2021], soft dynamic time warping losses for residential peaks [@chen2024], high-demand-sensitive asymmetric losses within a mixture of experts [@huang2026] and upper-quantile objectives [@alenany2026; @wang2019pinball]. Nathan and Pathmanaban recently applied an asymmetric loss to deep and transformer models on the same household dataset [@nathan2026]. To the author's knowledge, no study has evaluated such objectives for gradient boosting and recurrent networks side by side under an equal tuning budget and a leakage-free protocol.

This study addresses these gaps. Its contributions are:

- A leakage-free, equal-budget comparison of ten forecasters, from naive baselines to four gradient-boosting and tree ensembles and four deep architectures, at 1, 3, 6 and 24 hours ahead, with per-seed Diebold-Mariano tests.
- Robustness checks that the original comparison lacked: twelve quarterly rolling origins, training-data scaling from 25% to 100%, three temporal resolutions, and a repeat of the comparison on five further households from a second dataset.
- A side-by-side evaluation of quantile, asymmetric, peak-weighted and hybrid objectives for LightGBM and a gated recurrent unit (GRU) network, measuring the trade-off between overall and peak accuracy.
- A controlled timing protocol on central and graphics processing units, and model explanations by Shapley additive explanations (SHAP), permutation importance and feature ablation.

Section 2 describes the data, models and evaluation protocol. Section 3 reports and discusses the results, compares them with published work and lists the limitations, and Section 4 concludes.

## 2. METHOD

### 2.1. Data

The individual household electric power consumption dataset [@hebrail2006] records one house in Sceaux, France, every minute from 16 December 2006 to 26 November 2010. The full file of 2,075,259 rows was used. Each row gives global active power (the forecast target, in kW), global reactive power, voltage, current intensity and three sub-metering channels: kitchen (sub-meter 1), laundry room (sub-meter 2), and electric water heater and air conditioner (sub-meter 3). Minutes were averaged to hourly values, giving 34,589 hours. An hour with fewer than 30 observed minutes was set to missing.

To test whether the findings generalise, a second dataset was used: the cleaned release of the REFIT electrical load measurements [@murray2017; @refit2016], which records the aggregate load and nine appliance circuits of 20 homes in the United Kingdom every 8 seconds between 2013 and 2015. Houses 1 to 5, the first five identifiers, were chosen before any result was seen. Readings were averaged to 1-minute values in kW, and exact zeros in the aggregate were treated as missing because the cleaned release writes 0 W for gaps longer than 2 minutes. The hourly aggregate load was the forecast target; each house gives 14,752 to 15,560 hours. REFIT has no voltage, current or reactive power, so the inputs were the aggregate and the nine appliance channels, with the same calendar features and English bank holidays in place of French holidays. The protocol of Sections 2.2 to 2.6 was applied to each house separately: the same split, imputation and scaling, 50 tuning trials per learned model, refits with seeds 0 to 2, and Diebold-Mariano tests, at 1 and 24 hours ahead, with the median-quantile LightGBM of Section 2.5 included. The REFIT test sets fall between late February and early July 2015; 18% to 30% of their hours were imputed and therefore not scored.

### 2.2. Leakage-free pipeline

Figure 1 summarises the pipeline. The hourly series was split chronologically into training (70%), validation (15%) and test (15%) sets before any imputation. The test set starts at 17:00 on 24 April 2010. Missing hours were then forward-filled causally inside each split, using only earlier values. Imputed hours could appear as model inputs but were never used as forecast targets; the test set contains 208 imputed hours, which were excluded from scoring. Feature scalers were fitted on training rows only. The exact timestamps of every set are released with the code (see Data availability).

![Figure 1. Leakage-free forecasting pipeline used in every experiment.](FIG_PIPELINE)

Inputs were the previous 24 hours of all seven electrical channels plus calendar features: hour of day, day of week and month as sine and cosine pairs, a weekend flag and a French public-holiday flag. The window length was tested on validation data with 12, 24, 48 and 168 hours: the LSTM was best at 24 hours (MAE 0.3643 kW, with all four windows within 0.003 kW), LightGBM varied by less than 0.002 kW between 12 and 48 hours, and the one-week window was worst for both, so 24 hours was kept. For tree models, Optuna also chose between a flat window of all lagged values and a compact set of lag features (Section 2.4).

### 2.3. Models

Ten forecasters were compared. The naive model repeats the last observed hour, and the seasonal naive model repeats the value 24 hours earlier. The tree ensembles were random forest [@breiman2001], LightGBM [@ke2017], XGBoost [@chen2016] and CatBoost [@prokhorenkova2018]. The deep models were an LSTM network [@hochreiter1997], a GRU network [@cho2014], a temporal convolutional network (TCN) [@bai2018] and a small patch-based transformer in the style of PatchTST [@nie2023]. Every model forecasts one target hour from the same input window; separate models were trained for each horizon of 1, 3, 6 and 24 hours.

### 2.4. Equal-budget tuning

Each learned model received 50 trials of Bayesian optimisation with Optuna's tree-structured Parzen estimator [@akiba2019], with sampler seed 0. The objective was validation mean absolute error (MAE). Trees and networks were fitted on the first 85% of training targets, with the last 15% used for early stopping. Unpromising neural trials were pruned by Optuna's median pruner. The best configuration of each model was then refitted with seeds 0, 1 and 2. Table 1 lists the validation results.

{{TABLE:stage2}}

For the test evaluation (Section 3.2), every model was refitted on the training and validation sets together, again with the last 15% reserved for early stopping, and the scaler was refitted on those rows. Hyperparameters tuned at 1 hour ahead were reused for all horizons.

### 2.5. Peak-aware objectives

Peak hours were defined as targets at or above the 75th percentile (P75) of training targets. Four alternatives to squared error were tested for LightGBM and GRU:

- Quantile (pinball) loss with τ ∈ {0.5, 0.7, 0.9}.
- An asymmetric loss that multiplies the squared error by α ∈ {2, 4, 8} when the target is a peak hour and the model under-predicts.
- A peak-weighted loss that multiplies the squared error of every peak target by β ∈ {2, 4, 8}.
- A hybrid that trains a peak classifier and separate regressors for peak and non-peak hours.

Each variant reused the tuned hyperparameters of its base model, was fitted with three seeds and was selected on validation data only.

### 2.6. Evaluation

Accuracy was measured by MAE, root mean squared error (RMSE), the coefficient of determination (R²) and weighted absolute percentage error (WAPE), which divides the total absolute error by total load. WAPE was used instead of mean absolute percentage error because the latter is unstable when hourly load approaches zero [@hyndman2006]. Peak MAE and peak bias (mean of forecast minus actual) were computed over peak hours. All figures are means over three seeds.

Differences between two models were tested with the Diebold-Mariano test [@diebold1995] on absolute-error loss, with a heteroskedasticity- and autocorrelation-consistent variance using h−1 lags and the Harvey-Leybourne-Newbold small-sample correction [@harvey1997]. The test was run separately for each seed, and a difference is called significant only if it holds for all three seeds at the 5% level.

Three robustness checks were run. A rolling-origin evaluation [@tashman2000] used twelve quarterly test folds from 2008Q1 to 2010Q4, training each model on all data before the fold with seed 0. A data-scaling test retrained models on the most recent 25%, 50%, 75% and 100% of the training and validation data. A resolution test repeated the 1-hour-ahead task at 15-minute and 30-minute resolution, with a window of 24 hours in each case.

### 2.7. Explanation and timing

LightGBM forecasts were explained with exact tree SHAP values [@lundberg2020]. For both LightGBM and GRU, permutation importance was measured as the rise in test MAE when a feature group was shuffled (five repeats), and feature ablation retrained each model with a group replaced by a constant. Training time, batch inference time and single-sample latency were measured under one protocol (Section 3.6) on an Intel Core Ultra 9 275HX processor (24 logical cores, 31.4 GB memory) and an NVIDIA GeForce RTX 5070 Ti Laptop graphics card (12 GB).

## 3. RESULTS AND DISCUSSION

### 3.1. Validation and tuning

Table 1 shows that, after equal tuning, LightGBM had the lowest validation MAE and all four tree ensembles were ahead of the four deep networks. The GRU was the best deep model. Both naive baselines were clearly worse than every learned model.

### 3.2. Test accuracy across horizons

Table 2 reports test accuracy 1 hour ahead. LightGBM had the lowest MAE (0.298 kW) among the standard models, and the Diebold-Mariano test confirmed that it beat every other standard model with p < 0.001 for all seeds. Its MAE was 23.2% below that of the naive forecast.

{{TABLE:test_h1}}

The advantage narrowed at longer horizons (Table 3). At 3 hours, LightGBM still had the lowest MAE but its lead over CatBoost was not significant (p between 0.07 and 0.12). At 6 and 24 hours CatBoost had the lowest MAE, but it was not significantly better than LightGBM or any deep network for all seeds. Beyond the first hour, the choice between gradient boosting and recurrent networks therefore makes no detectable difference on this house.

{{TABLE:horizons}}

Figure 2(a) shows one test week. All learned models follow the daily cycle but smooth the sharpest spikes. Figure 2(b) plots every test hour for LightGBM and GRU; both clouds bend below the diagonal at high load, which is the peak under-prediction analysed in Section 3.4. Figure 3 shows that the residual distributions of all models are centred close to zero but skewed, with long negative tails.

![Figure 2. (a) Actual and forecast load for one test week, 5 to 11 July 2010, 1 hour ahead. (b) Forecast against actual load for all test hours, LightGBM and GRU.](FIG_AVP)

![Figure 3. Distribution of test residuals 1 hour ahead. Boxes show quartiles; whiskers show the 5th and 95th percentiles.](FIG_RESID)

### 3.3. Robustness

Rolling origin. Across the twelve quarterly folds (Figure 4), LightGBM had the lowest mean MAE (0.338 kW), won eight folds and had a mean rank of 1.83. CatBoost won two folds, both in winter, and GRU won two, both in summer. The ranking of Table 2 is therefore not an artefact of the single test period.

![Figure 4. Rolling-origin MAE, 1 hour ahead, for twelve quarterly test folds.](FIG_ROLLING)

Training data. Figure 5 shows that LightGBM needed little data: with only the most recent 25% of data its test MAE was 0.310 kW, against 0.298 kW with all data. The LSTM gained more from data (0.345 to 0.318 kW), so the gap between the two models fell from 0.035 to 0.018 kW. The gap stopped narrowing between 75% and 100%, so more data from this house alone is unlikely to close it.

![Figure 5. Test MAE, 1 hour ahead, against the share of training data (error bars: standard deviation over three seeds).](FIG_SCALING)

Resolution. Table 4 shows that LightGBM remained the best of the three tested models at 15-minute and 30-minute resolution, with a skill of 23% to 25% over the naive forecast at every resolution.

{{TABLE:resolution}}

### 3.4. Peak hours and peak-aware objectives

Every model over-predicted low-load hours and under-predicted peak hours. On test data 1 hour ahead, the peak bias was −0.341 kW for LightGBM and −0.395 kW for GRU (Figure 6(b)).

Figure 6(a) shows the validation trade-off between overall and peak accuracy. Two results stand out. First, the median-quantile objective (τ = 0.5) reduced overall MAE for both models, because MAE is minimised by the conditional median rather than the mean. Second, asymmetric and peak-weighted losses moved the models along a trade-off curve: they cut peak MAE and peak bias at some cost in overall MAE. The largest asymmetric weight for LightGBM (α = 8) failed, because early stopping halted training after about 100 rounds; it is reported for completeness. The hybrid classifier-regressor gave no gain over plain LightGBM.

![Figure 6. (a) Overall against peak MAE for every objective on validation data (τ = 0.9 lies off the plotted range; its values are in the released results). (b) Peak MAE and peak bias on test data, 1 hour ahead.](FIG_PEAK)

Figure 6(b) and Table 5 confirm these results on the test set: the figure shows the peak errors and the table the overall accuracy and the bias on low-load hours. LightGBM with τ = 0.5 had the lowest MAE of any model (0.284 kW) and was significantly better than every other model at every horizon (Table 3). The median-quantile objective did not help peaks: its peak MAE (0.501 kW) and peak bias (−0.404 kW) were slightly worse than with squared error. The asymmetric loss with α = 2 lowered LightGBM's peak MAE from 0.481 to 0.445 kW (−7%) while raising overall MAE from 0.298 to 0.311 kW (+4%). Stronger settings moved further along the trade-off: α = 4 cut peak MAE to 0.401 kW (−17%) but raised overall MAE to 0.376 kW (+26%), mainly by over-forecasting low-load hours, and the peak-weighted loss with β = 4 gave a peak MAE of 0.413 kW (−14%) at an overall MAE of 0.333 kW (+12%). For GRU, α = 4 nearly removed the peak bias (−0.094 kW). Which variant to deploy therefore depends on how the user prices peak errors against average errors.

{{TABLE:peak}}

### 3.5. Explanations

Figure 7(a) shows the SHAP summary for LightGBM by input group. Grouped by input channel, current intensity accounted for 35.1% of the mean absolute SHAP value, followed by hour of day (13.1%), sub-meter 3 (13.0%) and the history of the target itself (12.8%). Voltage, sub-meter 2 and reactive power each contributed about 5%, and the weekend and holiday flags under 0.1%. Figure 7(b) shows where in the input window the contributions come from: the most recent hour accounted for 47.6% of the total and the hour before it for 6.5%. Lags of 18 and 19 hours contributed 5.1% and 6.9%, partly through the hour-of-day inputs, whose two most important features sit at these lags.

![Figure 7. SHAP explanation of LightGBM on test data, 1 hour ahead: (a) sum of mean absolute SHAP values by input group; (b) mean absolute SHAP value by channel and lag.](FIG_SHAP)

Permutation importance (Figure 8) agreed for LightGBM: shuffling intensity raised MAE by 0.244 kW, the target history by 0.078 kW and hour of day by 0.060 kW. The GRU relied most on the target history (0.176 kW), then on intensity (0.152 kW) and hour of day (0.104 kW). Ablation (Table 6) showed that removing sub-meter 3 raised MAE by 0.017 kW for LightGBM and 0.006 kW for GRU, whereas removing the other electrical channels had almost no effect. The added calendar features changed MAE by less than the seed-to-seed spread.

![Figure 8. Permutation importance on test data, 1 hour ahead: rise in MAE when a feature group is shuffled (five repeats).](FIG_PERM)

{{TABLE:ablation}}

### 3.6. Computational cost

Table 7 gives training and inference costs under one protocol: each model was fitted three times (seeds 0 to 2) on the training and validation sets for the 1-hour task, timing only the fit call. Single-sample latency is the median of 200 calls after 10 warm-up calls. On the central processing unit LightGBM trained in about 10 s, 19 times faster than the LSTM and 27 times faster than the GRU. On the graphics card the recurrent networks trained in 18 to 28 s, so the advantage of LightGBM over GRU fell to 2.8 times. All models except random forest answered a single request in under 2 ms; random forest needed about 47 ms because of library overhead.

{{TABLE:timing}}

### 3.7. Second dataset

Table 8 repeats the comparison on the five REFIT houses. One hour ahead, a tree ensemble had the lowest MAE of the ten standard models in every house, and the best model reduced the MAE of the naive forecast by 17% to 39%. The best tree model differed between houses (random forest, CatBoost or XGBoost), but LightGBM was never significantly worse than the best. The best deep network was significantly worse than the best model in Houses 2 and 5. In each of Houses 1, 3 and 4, one deep network was statistically tied with the best model: the LSTM in House 1 and the TCN in Houses 3 and 4. The 1-hour advantage of gradient boosting thus carries over, but it is smaller than in the French house.

At 24 hours, a tree ensemble had the lowest MAE in four houses and the LSTM in House 4, and in every house at least two deep networks were not significantly worse than the best model. In House 3, not even the seasonal naive forecast was significantly worse, matching the main finding for longer horizons.

The median-quantile LightGBM had the lowest MAE in all ten house-and-horizon cases and was significantly better than every standard model in six of them. As in the main study, this gain came from ordinary hours: its peak MAE was higher than that of standard LightGBM in all ten cases (last column of Table 8).

{{TABLE:refit}}

### 3.8. Interpretation

On this house, a tuned LightGBM is the most accurate and cheapest model for the next hour, and gradient boosting and recurrent networks are statistically tied beyond it. Three findings explain the pattern. First, the forecast is dominated by the most recent intensity and load (Figure 7), a short-memory relation that trees capture directly. Second, the data-scaling curve (Figure 5) shows that the deep models are data-limited: they improve with more data but plateau short of LightGBM on a single household. Third, at longer horizons the signal from recent readings fades and all models fall back on the daily cycle, which every architecture learns equally well. These findings agree with studies of tabular and forecasting benchmarks [@makridakis2022; @shwartz2022; @shiblee2025] and with the warning that deep models need fair baselines [@hewamalage2021; @zeng2023].

The SHAP and ablation results have a physical reading. Sub-meter 3 measures the electric water heater and air conditioner, the largest controllable loads in the house, so it carries information about upcoming consumption that the aggregate signal lacks. Intensity is almost proportional to active power at near-constant voltage, so its dominance mainly reflects the persistence of load from one hour to the next. This redundancy also explains why removing intensity, voltage and reactive power together barely changed accuracy (Table 6): the target history carries the same information, and SHAP simply credits whichever of the two correlated inputs the trees split on.

### 3.9. Comparison with published studies

Table 9 lists published results on the same dataset. Direct comparison is limited because the studies differ in resolution, splits, preprocessing and metric definitions. The closest is Nathan and Pathmanaban [@nathan2026], who also forecast hourly load and studied peaks with an asymmetric loss, but only for deep and transformer models. Their best CNN-LSTM reached an MAE of 0.3214 kW; under the protocol used here, LightGBM reached 0.298 kW and the median-quantile LightGBM 0.284 kW. Their peak threshold (load above 2.0 kW) also differs from the P75 definition used here, so peak errors cannot be compared directly. This study differs from theirs in three ways: it includes gradient boosting with equal tuning, it tests significance, and it evaluates peak-aware objectives for trees as well as networks.

{{TABLE:literature}}

### 3.10. Practical implications

For household energy management, the results favour LightGBM: it was the most accurate model 1 hour ahead, trained in seconds on a laptop processor and answered in about a millisecond. A median-quantile objective costs nothing and improves accuracy. If peak errors are expensive, an asymmetric loss with a small weight (α = 2) reduces peak errors by 7% for a 4% loss of average accuracy; larger weights buy further peak reductions at a much higher cost. Deep networks offer no accuracy gain on this data and require a graphics card to train in comparable time.

### 3.11. Limitations

- **Household sample.** The full analysis covers one house. The second dataset adds five homes from one region of the United Kingdom, but only for the 1- and 24-hour comparisons and the median-quantile objective; the other peak-aware losses, explanations, robustness checks and timing were not repeated on it. Its test sets cover late winter to early summer, and 18% to 30% of their hours were imputed and not scored.
- **Test season.** The test set runs from late April to November 2010 and contains no winter months. The rolling-origin folds cover all seasons, but with a single seed.
- **Tuning horizon.** Hyperparameters were tuned 1 hour ahead and reused for longer horizons, which may favour models whose best settings transfer well.
- **Peak objectives.** Only LightGBM and GRU were tested with peak-aware losses, and the strongest asymmetric weight (α = 8) failed for LightGBM because of early stopping.
- **Software environments.** Tuning ran on a central-processing-unit build of PyTorch (2.15.0) and later stages on a CUDA build (2.11.0). The GRU validation MAE was the same in both (0.3604 and 0.3607 kW), but tiny numeric differences remain.
- **Deployment.** Latency was measured on a laptop; no embedded or edge device was tested, so no claim is made about such hardware.
- **Point forecasts.** The study evaluates point forecasts only; full probabilistic forecasts were not assessed.

## 4. CONCLUSION

Under equal tuning and a leakage-free protocol, LightGBM was the most accurate of ten forecasters for next-hour household load (MAE 0.298 kW) and beat all deep networks with statistical significance. From 3 hours ahead, gradient boosting and recurrent networks were statistically indistinguishable. The ranking held across twelve quarterly origins, three resolutions and reduced training data. On five further households from the REFIT dataset, a tree ensemble was again the most accurate 1 hour ahead, although in three houses a deep network was statistically tied with it. All models under-predicted peaks; a median-quantile objective lowered overall error to 0.284 kW, and asymmetric losses cut peak error by 7% to 17% for a 4% to 26% rise in overall error. LightGBM also trained 19 to 27 times faster than recurrent networks on a processor. Future work should extend the comparison to more households and climates, add probabilistic forecasts and evaluate peak-aware objectives for more architectures.

## ACKNOWLEDGMENTS

Generative AI was used in this work, as required to be disclosed by the journal policy. The author used Claude Opus 5.5 (Anthropic; model identifier claude-opus-5-5), through the Claude Code application, for coding assistance (writing and debugging the analysis and plotting scripts), for checking bibliographic metadata against Crossref and for language editing of the manuscript. It was used to speed up software development and editing. All experiments were run by the author on the author's computer, every reported number was taken from the saved outputs of those runs, and the author checked and revised all code and text and takes full responsibility for the content. No image, figure or data value was generated by the AI tool; all figures were produced by the released plotting scripts from the saved results.

## FUNDING INFORMATION

[TODO: state the funding source and grant number, or "The author states no funding is involved."]

## AUTHOR CONTRIBUTIONS STATEMENT

This journal uses the Contributor Roles Taxonomy (CRediT) to recognize individual author contributions, reduce authorship disputes, and facilitate collaboration.

{{CREDIT}}

## CONFLICT OF INTEREST STATEMENT

The author states no conflict of interest.

## DATA AVAILABILITY

The data that support the findings of this study are openly available in the UCI Machine Learning Repository at https://doi.org/10.24432/C58K54 [@hebrail2006] and in Zenodo at https://doi.org/10.5281/zenodo.5063428 [@refit2016]. The code, configuration files, run logs, split timestamps and saved predictions that support the findings are openly available in [TODO: repository name] at [TODO: URL/DOI].

## REFERENCES

{{REFERENCES}}

## BIOGRAPHIES OF AUTHORS

{{BIO}}
