# IAES IJ-AI reviewer comments (rejected submission)

Pasted by the author on 2026-11-17. Kept verbatim for the response-to-reviewers table.

## Editor's general guidance

A good research paper has a clear statement of the problem the paper is
addressing, the proposed solution(s), and the results achieved. It describes
clearly what has been done before on the problem, and what is new.

1. Introduction section: explain the context of the study and state the
precise objective. An Introduction should contain the following three (3)
parts:
- Background: Authors have to make clear what the context is. Ideally,
authors should give an idea of the state-of-the art of the field the report
is about.
- The Problem: If there was no problem, there would be no reason for writing
a manuscript, and definitely no reason for reading it. So, please tell
readers why they should proceed reading. Experience shows that for this part
a few lines are often sufficient.
- The Proposed Solution: Now and only now! - authors may outline the
contribution of the manuscript. Here authors have to make sure readers point
out what are the novel aspects of authors work.
Authors should place the paper in proper context by citing relevant papers.
At least 5 references (recently journal articles) are referred to in this
section.

2. Method section: the presentation of the experimental methods should be
clear and complete in every detail facilitating reproducibility by other
scientists.

3. Results and discussion section: The presentation of results should be
simple and straightforward in style. This section report the most important
findings, including the results of statistical analyses as appropriate and
comparisons to other research results. This is where the author(s) should
explain in words what he/she/they discovered in the research. It should be
clearly laid out and in a logical sequence. Discussion should be supported
suitable references. You should improve your analyzing and present a
comparison of your results to those obtained in similar studies. The
"result and discussion" section reports the most important findings,
including analysing results as appropriate. It is very important to prove
that your manuscript has a significant value and not trivial.

## Reviewer D

D1. The main contribution of the manuscript is a comparative evaluation of
established forecasting algorithms rather than the development of a new
artificial intelligence methodology. The authors should strengthen the
scientific contribution by introducing a methodological improvement, such as
a hybrid forecasting architecture, adaptive feature-selection strategy, or
peak-aware learning mechanism, and demonstrate its advantages over the
existing approaches.

D2. The reported training and inference times are important to the claimed
computational advantage of gradient boosting, but the implementation
environment is insufficiently documented. The authors should specify the CPU
model, memory configuration, software versions, library implementations,
thread settings, and timing procedures to ensure that the reported 86-fold
training-time advantage can be independently reproduced.

D3. The manuscript claims that gradient boosting is suitable for deployment on
smart-meter or edge hardware, but no actual edge-device or
resource-constrained deployment experiment is reported. The authors should
evaluate memory consumption, processor utilization, inference latency, and
energy requirements on representative deployment hardware before making
strong claims about practical deployment feasibility.

D4. The analysis of forecasting errors is limited to average performance in
steady-state and peak-demand periods, while the qualitative prediction
illustration focuses only on the LSTM network. The authors should provide
comparable actual-versus-predicted plots and residual analyses for all
models to demonstrate their respective strengths and weaknesses in capturing
daily patterns and sudden appliance-driven consumption changes.

D5. The study does not investigate how changes in household consumption behavior
affect the stability of the learned forecasting models. The authors should
evaluate performance across different temporal segments and investigate
potential concept drift associated with seasonal changes, occupancy
patterns, and changes in appliance usage.

D6. The proposed forecasting framework could benefit from additional
explainability analysis, especially because household electricity demand is
influenced by several electrical sub-metering variables and recurring
temporal patterns. The authors should examine feature importance or
model-agnostic explanations to identify which historical measurements and
temporal features contribute most to the predictions made by gradient
boosting and LSTM.

D7. The reproducibility of the comparative experiments should be improved
through more comprehensive implementation documentation. The authors should
provide the preprocessing code, exact model configurations, hyperparameter
settings, random seeds, data-split indices, and scripts for the
Diebold-Mariano tests so that other researchers can independently verify the
reported results.

D8. The related-work section relies substantially on established forecasting and
LSTM references, while the manuscript does not sufficiently position its
findings against more recent AI-based electricity forecasting studies. The
authors should expand the literature review to include recent
gradient-boosting, hybrid, and Transformer-based load forecasting methods
and critically compare their datasets, forecasting horizons, evaluation
protocols, and methodological contributions.

D9. The manuscript currently contains only 10 references. It is recommended to
expand the reference list to at least 25 references from reputable
international journals and ensure that DOI information is included whenever
available.

D10. Attached the biographies of all the authors and add a brief description of
each author, his/her email and link of researcher social media accounts as
complete as possible (Scopus, ORCID [required], Google Scholar, and Web of
Science(WoS)), and his/her photo (make sure all photos are in good
resolution).

## Reviewer E

E1. The study relies exclusively on the Individual Household Electric Power
Consumption dataset, which represents electricity usage from a single
household in Sceaux, France, over approximately two years. This limited
coverage does not establish that the findings generalize to other
households, geographical regions, consumption profiles, or residential
electricity systems; the authors should validate the models using additional
independent multi-household datasets.

E2. The missing-value treatment requires further investigation because
time-based linear interpolation is performed before the chronological data
partitioning. The authors should clarify whether interpolation uses
observations occurring after the missing timestamps and evaluate a causal
imputation strategy to ensure that future information does not influence
historical training features.

E3. The conversion of minute-level measurements into hourly averages may remove
important short-duration consumption variations, particularly
appliance-driven demand spikes. The authors should justify the hourly
aggregation strategy and investigate whether alternative temporal
resolutions affect the comparative performance of gradient boosting and LSTM
models.

E4. The forecasting model uses only the previous 24 hours of electrical
measurements and hour-of-day cyclical features. The authors should justify
the selected input window and investigate the contribution of additional
temporal information, including day-of-week, weekends, seasonal patterns,
and relevant calendar variables, to improve household load forecasting.

E5. Figure 1 consists of subfigures (a) and (b). Therefore, it is very important
to refer to them by their complete numbering in the main text. After
mentioning the main figure, continue by describing each subfigure.

E6. The dataset contains seven electrical measurements, but the manuscript does
not adequately explain the relative contribution and predictive relevance of
the individual sub-metering channels. The authors should investigate whether
kitchen, laundry-room, and water-heater/air-conditioner measurements
contribute differently to next-hour global active power forecasting through
feature-ablation or feature-importance experiments.

E7. The evaluation focuses on a single next-hour forecasting horizon, which
limits the broader applicability of the comparative findings. The authors
should examine additional forecasting horizons, such as 3-hour, 6-hour, and
24-hour prediction, to determine whether the advantage of gradient boosting
remains consistent as the forecasting problem becomes more challenging.

## Reviewer F

F1. It is recommended to use the latest version of the journal template and
follow its formatting requirements as closely as possible. Please ensure
that the manuscript complies with the most recent submission guidelines
provided by the target journal.

F2. The comparative study includes only Random Forest, one gradient boosting
implementation, and a stacked LSTM architecture, which is insufficient to
establish a comprehensive comparison between modern machine learning and
deep learning approaches. The authors should consider additional strong
forecasting algorithms, such as XGBoost, LightGBM, CatBoost, GRU, temporal
convolutional networks, or Transformer-based forecasting models.

F3. The hyperparameter optimization strategy is not sufficiently balanced across
the compared model families. The authors explicitly acknowledge that each
model was evaluated using one reasonable configuration rather than an
equal-budget search; therefore, the performance advantage of gradient
boosting may partly reflect differences in model tuning. A fair comparison
requires systematic hyperparameter optimization under comparable
computational or search budgets.

F4. The tree-based models receive flattened 24 x 9 input vectors, whereas the
LSTM processes the observations as sequential inputs. Although this provides
the same historical information to both approaches, the authors should
justify the representation strategy and investigate whether alternative
lag-based feature engineering, temporal aggregation, or recurrent input
configurations would change the comparative results.

F5. The evaluation relies primarily on MAE, RMSE, and R2, which do not
sufficiently characterize all relevant aspects of household electricity
forecasting. The authors should incorporate additional measures, such as
mean absolute percentage error where appropriate, peak-demand error, and
prediction bias, to provide a more complete assessment of forecasting
reliability under different consumption conditions.

F6. The finding that all learned models underestimate peak demand by
approximately 0.45 kW is important but is not followed by a sufficient
investigation of how this systematic bias can be reduced. The authors should
investigate alternative loss functions, such as quantile loss or asymmetric
loss, and evaluate whether peak-aware training objectives can improve
prediction accuracy during high-consumption periods.

F7. The manuscript attributes the superior performance of gradient boosting
partly to the relatively small training dataset, but this explanation is not
supported by experiments involving different training-set sizes. The authors
should conduct data-scaling experiments to investigate how the relative
performance of gradient boosting and LSTM changes as more historical
observations become available.
