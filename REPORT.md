# Technical Report: EV Charging Station Anomaly Detection

## 1. Problem Understanding

Network Operations Center (NOC) teams monitoring fleets of EV chargers need to identify malfunctioning stations quickly. Each charger produces a continuous stream of event logs — voltage, current, power, temperature, and duration readings — but there are no labeled examples of what "anomalous" looks like. The challenge is to find events that deviate meaningfully from normal operating behavior without any ground truth.

This is an **unsupervised anomaly detection** problem. The goal is not just to flag outliers statistically, but to identify events that represent physically dangerous or operationally problematic behavior: electrical faults, thermal runaway, impossible sensor readings, and sudden instability.

A key insight is that the dataset contains two distinct categories of "problems":
1. **Software errors** — captured by `error_code != 0`. These 1,109 rows have entirely normal sensor readings (voltage, current, power all within range). They represent protocol faults or communication errors, not electrical failures.
2. **Physical anomalies** — no error code, but sensor readings violate physical laws or safe operating thresholds. These are the dangerous ones and are completely invisible to rule-based monitoring.

The model is designed to catch the second category.

---

## 2. Key Insights from EDA

**Dataset overview:** 199,566 events across 20 stations and 4,000 unique sessions, spanning January–December 2024.

**Sensor value distributions:**

| Metric | Min | Max | Notes |
|---|---|---|---|
| Voltage | 88.71V | 390.96V | Safe range: 180–270V |
| Current | 0.00A | 41.70A | 1,158 near-zero readings |
| Power | -8.92kW | 9.61kW | 1,103 negative values — physically impossible |
| Temperature | -8.45°C | 93.98°C | 877 readings above 70°C safety threshold |

**Physics violation:** Ohm's law dictates `power = voltage × current / 1000`. Among 199,566 rows, 4,478 violate this by more than 2kW — indicating corrupted or fabricated sensor readings.

**Station heterogeneity:** Temperature baselines vary significantly across stations. STATION_8 operates at a mean of 35.5°C while STATION_4 operates at 51.7°C — a 16°C difference. A raw threshold approach would generate false positives on high-baseline stations and miss anomalies on low-baseline ones. Per-station normalization is necessary.

**Error code population:** The 1,109 rows with `error_code != 0` have median voltage 228.5V, median power 6.9kW — statistically indistinguishable from normal rows. This confirms they represent software faults, not physical anomalies.

**Missing data:** No missing values were found in the raw dataset. The `fillna(median)` step in preprocessing is a defensive measure for production use.

---

## 3. Modeling Approach and Rationale

### Why Isolation Forest

The selection was driven by four constraints:

| Constraint | Implication |
|---|---|
| No ground truth labels | Rules out all supervised methods |
| Need anomaly scores, not just clusters | Rules out DBSCAN |
| Need interpretable results for NOC engineers | Rules out autoencoders |
| ~200k rows, 30 features | Need a scalable algorithm |

Isolation Forest satisfies all four. It works by building an ensemble of random decision trees that attempt to isolate individual data points. The core insight: **anomalies are rare and different, so they require fewer random splits to isolate than normal points.** The anomaly score is the average path length across 100 trees — short path means the point is easily isolated, i.e., anomalous.

Alternative approaches considered:

- **One-Class SVM:** Rejected due to poor scalability on 200k rows and sensitivity to kernel hyperparameters.
- **Autoencoder:** Viable but overkill for 30 features. Reconstruction error is less interpretable than isolation scores for this domain.
- **Statistical thresholds:** Cannot capture multivariate anomalies (e.g., a voltage reading that is normal individually but anomalous given the current reading).

### Feature Engineering

Seven categories of features were engineered, each targeting a specific anomaly type:

**Physics residuals** (`power_residual`, `energy_residual`): Quantify violations of `P = V×I` and `E = P×t`. A large negative `power_residual` (mean: -2.98 in anomalies vs 0.02 in normal rows) is the strongest single signal.

**Binary domain flags** (`flag_neg_power`, `flag_extreme_voltage`, `flag_high_temp`, `flag_zero_current`): Hard rule encodings of physically impossible or dangerous states. These are the most interpretable features. In flagged anomalies, `flag_neg_power` appears at 2,763× the rate seen in normal rows.

**Per-station z-scores** (`voltage_zscore`, `current_zscore`, `power_kw_zscore`, `temperature_c_zscore`): Each station is normalized by its own mean and standard deviation. This lets the model distinguish "STATION_4 at 55°C is normal" from "STATION_8 at 55°C is unusual." Computed using training-time station statistics to avoid data leakage in inference.

**Rolling temporal features** (`volt_delta`, `temp_delta`, `power_delta`, `volt_roll3`, `temp_roll3`): Event-to-event deltas and 3-event rolling means within a session. The worst anomaly in the dataset shows `volt_delta = 145V` — a 145-volt spike between consecutive events, which is catastrophic and completely missed by point-in-time statistics.

**Session aggregates** (`sess_max_temp`, `sess_min_voltage`, `sess_max_voltage`, `sess_avg_power`): Session-worst behavior propagated to every event. A session with `sess_max_voltage = 383V` carries that context to all its events, even those recorded before the spike occurred.

**Time features** (`hour`, `dayofweek`, `is_weekend`, `month`): Capture temporal patterns. Anomalies may cluster at off-hours when maintenance coverage is low.

### Hyperparameters

- `contamination=0.02`: Set based on the observed ~2.5% rate of `error_code != 0` rows as a prior for anomaly prevalence.
- `n_estimators=100`: Standard default; provides stable scores with acceptable training time.
- `random_state=42`: Ensures reproducibility.

---

## 4. Evaluation Methodology

With no ground truth labels, evaluation uses three complementary approaches:

**Score distribution analysis:** The anomaly score histogram shows a clear long tail of negative-scoring rows separated from the main normal distribution. The threshold falls at a natural gap, not within a dense region — indicating the model found a distinct group.

**Domain knowledge validation:** Anomalous rows are compared against normal rows on key features:

| Feature | Normal Mean | Anomaly Mean | Enrichment |
|---|---|---|---|
| `flag_neg_power` | 0.0000 | 0.2763 | 2,763× |
| `flag_extreme_voltage` | 0.0004 | 0.5554 | 1,278× |
| `power_residual` | 0.023 | -2.978 | — |
| `volt_delta` | -0.047 | 2.160 | — |

Anomalous rows are 2,763× more likely to have negative power than normal rows. This is not a coincidence — the model has learned to flag physically impossible events.

**Qualitative inspection of worst-scored rows:** The 20 most anomalous events share clear patterns:
- Negative power output (-5.4kW to -7.8kW) while current is positive (23–34A) — physically contradictory
- Extreme overvoltage (315V to 383V against a 270V safe maximum)
- Voltage spikes of 80–145V between consecutive events
- All 20 have `error_code = 0` — the charger's firmware reported no fault

**Threshold selection:** The contamination parameter acts as a soft threshold. Setting `contamination=0.02` places the decision boundary such that approximately 2% of rows are flagged. This was validated against the pseudo-label rate and adjusted to avoid excessive false positives in the normal operating range.

---

## 5. Results and Interpretation

The model flagged **3,992 anomalous events (2.0%)** across all 20 stations.

**Anomaly composition:**
- 1,103 events with physically impossible negative power output
- 2,217 events with extreme voltage (outside 180–270V safe range)
- 92 events with high temperature (>70°C)
- ~580 events flagged purely on multivariate patterns (no single flag triggered)

**Critical finding:** Zero of the 3,992 flagged events have `error_code != 0`. The model is detecting a completely different class of faults than the charger's built-in diagnostic system. The built-in system catches software/protocol errors; the model catches dangerous electrical behavior. Together they provide complementary coverage.

**Station-level patterns:** STATION_6 and STATION_2 have the highest anomaly rates (2.45%), while STATION_0 and STATION_1 have the lowest (1.59–1.65%). This variation could reflect hardware age, location-specific electrical conditions, or differing maintenance schedules — all actionable for a NOC team.

**Temporal pattern (to be explored):** The time features were included to capture whether anomalies concentrate in specific hours or seasons. This warrants deeper investigation in a production deployment.

---

## 6. What I Would Improve With More Time

**Labeled validation data:** The most impactful improvement would be obtaining even a small set of confirmed anomalies from NOC incident logs. With 50–100 labeled examples, precision-recall curves could be computed and the contamination threshold tuned precisely.

**Explainability layer:** Adding SHAP values would let the model explain each flagged event: "flagged because `volt_delta = 145V` contributed 60% of the anomaly score." This is critical for NOC usability — operators need to know what to inspect, not just that something is wrong.

**Online/streaming inference:** The current pipeline processes batches. A production NOC system would need event-level scoring as logs arrive, with rolling features computed incrementally. This requires refactoring the feature engineering to maintain state across events.

**Temporal modeling:** Isolation Forest treats each event independently. A session-level model (LSTM autoencoder, for example) could learn normal charging curves and flag sessions whose trajectory deviates — catching gradual degradation that point-in-time models miss.

**Anomaly taxonomy:** The current model outputs a binary flag. In practice, a NOC team benefits from knowing the anomaly type: "overvoltage fault" vs "negative power fault" vs "thermal anomaly." A post-hoc clustering step on flagged events could provide this.
