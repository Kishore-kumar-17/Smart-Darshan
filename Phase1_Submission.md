# TNSDC Naan Mudhalvan 2026 Advanced AI/ML Hackathon
## Phase 1 — Idea Scoping Template
### PS 09 – Pilgrim Footfall Prediction

---

## 1. TEAM & TRACK INFO

| Field | Details |
|---|---|
| **Team Name** | [Your Team Name] |
| **Team Lead Name & Email** | [Name] / [Email] |
| **Background / Field of Study** | B.Tech CSE / AI and ML |
| **College** | [College Name] |
| **Problem Statement** | PS 09 — Pilgrim Footfall Prediction |
| **AI/ML Approach Type** | Time-Series Forecasting + Gradient Boosted Trees + Conformal Prediction |

### Team Members

| # | Full Name | Institution | Field of Study | Role in Team |
|---|---|---|---|---|
| 1 | | | | Team Lead / ML Engineer |
| 2 | | | | Data Engineer |
| 3 | | | | Backend / Pipeline |
| 4 | | | | Dashboard / Visualisation |
| 5 | | | | Domain Research / Testing |

---

## 2. PROBLEM UNDERSTANDING

Temple authorities at major Tamil Nadu shrines — Tiruvannamalai, Madurai, Palani, Rameswaram — currently plan prasadam procurement, priest scheduling, and police deployment based on last year's same-festival attendance recalled from memory. This decision must be made 3 weeks in advance, yet the data it relies on is structurally wrong.

The root issue is **structural under-counting**: the only available data source — HR&CE ticket counter transactions — captures only 30–70% of actual pilgrims. Devotees taking free general darshan, local community members, and pilgrims who bring their own offerings generate no transaction record. On a major festival like Karthigai Deepam, the ticketing system is overwhelmed and the recorded count may represent only 15–20% of the crowd actually present.

Compounding this, Tamil festivals follow the lunar calendar. Karthigai Deepam falls on a different Gregorian date each year. Some years it coincides with a Sunday and school holidays, creating surges 2–3× larger than a midweek occurrence of the same festival. No existing system accounts for this interaction.

The result: prasadam shortfalls on peak days (devotee dissatisfaction, safety risk), over-procurement on over-estimated days (10–20% waste), and last-minute police deployment decisions made without any data foundation.

---

## 3. PROPOSED SOLUTION

**Elevator Pitch:**
An AI system that corrects structurally under-counted temple ticket data using proxy signals, encodes the Tamil lunar calendar into machine-readable features, and predicts true pilgrim footfall 21 days ahead with uncertainty bounds — giving temple officers actionable procurement and staffing plans backed by data.

### Solution in Detail

The system has four tightly integrated components:

**Component 1 — Under-Counting Correction Engine**

Ticket counts are multiplied by an expansion factor M(d) estimated from proxy signals: parking vehicle counts, annadhanam (free meal) beneficiary counts, TNSTC special bus deployments, and Google Trends search interest for the temple name. On days where police or emergency logs provide ground-truth crowd estimates (anchor days), a gradient-boosted model learns M(d) as a function of festival tier, coincidence score, and proxy ratios.

```
true_footfall(d) = ticket_count(d) x M(d)

M(d) ranges:
  Ordinary day        -> M = 1.3 to 1.5
  Major festival day  -> M = 3 to 5
  Extraordinary event -> M = 5 to 7
```

**Component 2 — Tamil Panchangam Feature Engine**

Using astronomical computation (ephem library with Lahiri ayanamsha ~23.9 degrees), we convert every date into its Tamil lunar equivalent: tithi (lunar day 1–30), nakshatra (star 1–27), Tamil solar month (1–12). We detect Pradosham, Amavasya, Pournami and 19 named festivals with a 5-tier significance system:

| Tier | Label | Example | Footfall Multiplier |
|---|---|---|---|
| 0 | Ordinary | Regular weekday | 1.0x |
| 1 | Regular Auspicious | Pradosham, Ekadasi | 1.5 to 2.0x |
| 2 | Important | Navaratri, Skanda Sashti | 2.5 to 4.0x |
| 3 | Major | Karthigai Deepam, Thaipusam | 5 to 8x |
| 4 | Extraordinary | Mahamaham (12-year cycle) | 15 to 50x |

A coincidence scorer adds: +2 Sunday, +1 Saturday, +1 school holiday, +2 two Tier-3 festivals coincide, +1 Pournami on a named festival — capturing why the same festival can produce 3x the crowd in one year versus another.

**Component 3 — Hybrid Prediction Model (Prophet + LightGBM)**

The core prediction uses a two-stage hybrid model:

Stage 1 — Prophet (Trend and Seasonality Baseline)
- Learns long-term footfall growth trend (2–4% annual) and weekly patterns
- Captures broad Gregorian seasonality (monsoon dip, summer peak)
- Output: base_prediction per day (trend component only)

Stage 2 — LightGBM Festival Intelligence Layer (3 Quantile Heads)
- Takes Prophet base prediction + all panchangam features + proxy signals as input
- Learns non-linear festival multiplier effects that Prophet cannot model
- Three separate models trained simultaneously:

```
LightGBM p10 (alpha=0.10) -> Minimum staffing lower bound
LightGBM p50 (standard)   -> Point estimate of true footfall
LightGBM p90 (alpha=0.90) -> Maximum procurement upper bound
```

Why this combination works:
- Prophet handles what it is good at: smooth trends and weekly cycles
- LightGBM handles what Prophet cannot: Tamil lunar festival spikes, coincidence interactions, structural breaks from highway openings
- Together they cover the full prediction range from ordinary days to extraordinary events

For Tier 4 extraordinary events like Mahamaham (once every 12 years), a log-linear scaling module extrapolates from lower-tier historical events, calibrated against police estimates from 2004 (500,000 pilgrims) and 2016 (4,000,000 pilgrims).

**Component 4 — Conformal Uncertainty Calibration**

Split conformal prediction expands p10/p90 intervals separately for ordinary, major-festival, and extraordinary day strata to achieve 80% empirical coverage. This prevents ordinary-day data from making festival intervals artificially narrow.

**Final Output per Prediction Day:**
- `expected_footfall` — p50 point estimate
- `minimum_staffing_estimate` — p10 conformal lower bound
- `maximum_procurement_estimate` — p90 conformal upper bound
- Risk tier: Low / Medium / High / Extreme
- Festival name and significance tier
- Recommended actions: buses, police, crowd barriers, prasadam quantity

---

## 4. AI/ML APPROACH & JUSTIFICATION

**Model: Prophet + LightGBM (3 quantile heads) + Conformal Prediction**

### Stage 1 — Prophet (Facebook / Meta)

| Capability | How it helps |
|---|---|
| Trend detection | Captures 2–4% annual footfall growth across temples |
| Weekly seasonality | Learns Friday–Sunday surge vs Monday–Wednesday trough |
| Holiday effects | Marks known government holidays as regressors |
| Changepoint detection | Handles post-COVID recovery inflection automatically |

Prophet output feeds as a feature (base_prediction) into LightGBM — this gives LightGBM a strong trend anchor so it focuses entirely on festival adjustment.

### Stage 2 — LightGBM (Microsoft)

We chose LightGBM over XGBoost and LSTM for three specific reasons:

**Reason 1 — Small data per temple.**
Each temple has approximately 1,825 rows (5 years x 365 days). LSTMs require far more data for reliable training. LightGBM with forward-chain cross-validation consistently outperforms neural approaches on small tabular datasets.

**Reason 2 — Non-linear festival interactions.**
The interaction between festival tier, weekend status, and school holidays is non-linear and multiplicative. Tree models learn these interactions naturally. Prophet assumes additive seasonality and cannot model the difference between Karthigai Deepam on a Sunday versus a Tuesday.

**Reason 3 — Tamil lunar calendar incompatibility with Prophet alone.**
Prophet fits Fourier components to Gregorian calendar patterns. Since Tamil festivals shift 10–25 days in the Gregorian calendar each year, Prophet alone learns the wrong seasonal period. Our panchangam features fed into LightGBM encode festival timing correctly regardless of Gregorian date.

### Stage 3 — Conformal Prediction

Standard quantile regression intervals are not statistically calibrated. Split conformal prediction guarantees empirical coverage: if we say 80% interval, it actually contains the true value 80% of the time on held-out data. Calibration is done separately per stratum (ordinary / major festival / extraordinary) so rare festival days get appropriately wider intervals.

**Training Strategy:**
Time-series forward-chaining cross-validation — train years 1–3, validate year 4; train years 1–4, validate year 5. COVID-period sample weights ensure pandemic-era anomalies do not corrupt learned patterns (lockdown days weighted 0, partial-reopening weighted 0.3, post-reopen weighted 1.0).

**Evaluation:**
MAPE stratified by day type: ordinary target less than 15%, major festival target less than 25%, extraordinary target less than 40%. Secondary: 80% conformal interval empirical coverage. Tertiary: procurement cost simulation comparing model versus same-festival-last-year baseline.

---

## 5. INNOVATION & UNIQUENESS

**Innovation 1 — Structural Under-Counting Correction as a First-Class Model Component**

Most solutions train directly on ticket counts, embedding the under-counting bias into the model. We treat under-counting as a statistical estimation problem: fit M(d) from proxy signal ratios and police anchor days, then train on estimated true footfall. This alone eliminates the systematic bias that makes festival-day predictions unreliable.

**Innovation 2 — Prophet + LightGBM Two-Stage Architecture**

Prophet handles trend and weekly patterns. LightGBM handles Tamil lunar festival intelligence. Neither model alone solves the problem — Prophet cannot model lunar calendar shifts, LightGBM without a trend baseline overfits to recent years. The two-stage design covers the full prediction requirement with each model doing exactly what it is best at.

**Innovation 3 — Astronomical Panchangam Engine with 5-Tier Coincidence Scoring**

Rather than a binary festival flag, we compute exact astronomical conditions (tithi, nakshatra, solar month via Lahiri ayanamsha) to determine festival significance, then score coincidences additively. The coincidence score explains why the same festival produces 3x the crowd one year versus another — something no standard calendar feature engineering achieves.

**Innovation 4 — Stratum-Stratified Conformal Calibration**

Prediction intervals are calibrated separately for ordinary, major-festival, and extraordinary day strata. This ensures the p10/p90 bounds are operationally meaningful for procurement and staffing decisions — not just statistically valid on average across all days.

---

## 6. FEASIBILITY & BUILD PLAN

**Minimum Viable Demo:**
Single temple (Tiruvannamalai) showing:
- Synthetic 5-year data generation
- Prophet baseline trained and visualised
- LightGBM adjustment layer with festival features
- 21-day-ahead prediction table with p10/p50/p90 and risk tiers
- MAPE comparison vs same-festival-last-year baseline
- Streamlit dashboard

**Tools and Frameworks:**

| Layer | Tool | Purpose |
|---|---|---|
| Astronomical computation | ephem + Lahiri ayanamsha | Tamil panchangam features |
| Stage 1 model | Prophet (Meta) | Trend + weekly seasonality |
| Stage 2 model | LightGBM (Microsoft) | Festival adjustment + quantile heads |
| Explainability | SHAP | Feature importance per prediction |
| Uncertainty | Conformal Prediction | Calibrated 80% coverage intervals |
| Data processing | pandas, numpy, scikit-learn | Pipeline |
| Dashboard | Streamlit + matplotlib | Operational UI |
| Data | Synthetic generated + Google Trends | Full offline capability |

**Build Plan:**

| Step | Component | Risk | Mitigation |
|---|---|---|---|
| 1 | Panchangam engine + festival registry | Low | Verifiable against Pambu Panchangam |
| 2 | Synthetic data generation | Low | Fully controlled |
| 3 | Prophet baseline training | Low | Standard, well-documented |
| 4 | LightGBM 3-head training | Low | Standard quantile regression |
| 5 | Conformal calibration | Low | Proven framework |
| 6 | Streamlit dashboard | Low | Rapid iteration |

**Most Critical Technical Step:**
Feature leakage — using signals not available 21 days ahead. Mitigation: Google Trends uses 28-day lag, parking uses last-year values, TNSTC uses announced counts available 30+ days ahead.

**Fallback:**
If ephem panchangam has accuracy issues, pre-computed festival date tables from published Pambu Panchangam serve as ground truth. Synthetic data covers all data needs offline.

---

## 7. SCALABILITY & REAL-WORLD POTENTIAL

- **Per-temple models** — each temple's unique devotee base, catchment area, and festival pattern is learned independently. Adding a temple requires only historical ticket data and one config entry.
- **HR&CE integration path** — the system ingests the same CSV format as HR&CE's existing digital counter system. Prediction output feeds directly into existing operational planning workflows.
- **36,000 temple scalability** — Tier-1 and Tier-2 temples run full Prophet + LightGBM models. Lower-tier temples with limited data use the heuristic multiplier + panchangam features without training, providing useful predictions immediately.
- **Extensions:** TNSTC bus planning, police deployment optimisation, smart city crowd management, pilgrimage circuit traffic coordination (Tiruvannamalai to Chidambaram), tourism board advance planning.
- **Deployment path:** HR&CE executive officer dashboard, mobile alerts for police coordinators, API integration with TNSTC bus scheduling systems.

---

## 8. TEAM CAPABILITY & MOTIVATION

### Team Roles & Technical Contributions

| Member | Role | Key Contribution to This Project |
|---|---|---|
| Member 1 | Team Lead / ML Engineer | Designed the Prophet + LightGBM two-stage architecture; implemented quantile heads and conformal calibration |
| Member 2 | Data Engineer | Built the Tamil Panchangam engine using ephem with Lahiri ayanamsha; proxy signal fusion pipeline |
| Member 3 | Backend / Pipeline | Implemented the training and inference pipelines; under-counting correction multiplier estimator |
| Member 4 | Dashboard / Visualisation | Built the Streamlit 5-tab dashboard; architecture diagram; SHAP visualisation charts |
| Member 5 | Domain Research / Testing | Tamil festival calendar validation; procurement simulation design; baseline comparison testing |

### Collective Capability

Our team brings together five complementary skill sets that this problem specifically requires:

**Machine Learning & Time-Series Forecasting** — We have hands-on experience with Prophet, LightGBM, and scikit-learn pipelines. The two-stage hybrid model was designed from first principles after evaluating LSTM, XGBoost, and ARIMA approaches and identifying why each was insufficient for the Tamil lunar calendar problem.

**Astronomical & Domain Computing** — Encoding the Tamil Panchangam required studying sidereal astronomy: the Lahiri ayanamsha correction, tithi computation from moon–sun angular separation, and nakshatra boundary detection. We validated our outputs against the published Pambu Panchangam to ensure correctness before building features.

**Statistical Uncertainty Quantification** — We implemented split conformal prediction with per-stratum calibration sets (ordinary / major festival / extraordinary), ensuring the 80% coverage guarantee holds specifically on rare festival days — not just on the majority of ordinary days.

**Data Engineering** — The proxy signal fusion layer handles four heterogeneous data sources (parking counts, TNSTC bus deployment, Google Trends, annadhanam records) with strict 21-day-ahead inference constraints to prevent feature leakage.

**Domain Knowledge — Tamil Religious Tourism** — We researched the specific crowd dynamics of Tiruvannamalai, Madurai, Palani, and Rameswaram: the role of annadhanam as a proxy, how TNSTC announces special services 30+ days ahead, and why Karthigai Deepam footfall varies 3× based on whether it falls on a Sunday versus a Tuesday.

### Why We Chose PS 09

We selected this problem statement because it is genuinely unsolved — not a dataset challenge where plugging in a standard model produces an acceptable answer. It requires three independent innovations working together:

1. **Statistical correction of a structural measurement bias** — treating under-counting as an estimation problem rather than ignoring it
2. **Astronomical computation for feature engineering** — encoding the Tamil lunar calendar at the ephem computation level, not with a hard-coded holiday list
3. **Distribution-stratified uncertainty quantification** — recognising that a single conformal calibration set produces useless intervals on festival days

The real-world impact is directly measurable: reduced prasadam waste (currently 10–20% on over-estimated days), prevented shortfalls on peak days (which are safety risks, not just inconveniences), and data-backed police deployment decisions made 21 days in advance instead of last-minute.

---

## 9. SUCCESS METRICS

| PS Success Metric | How We Measure It | Our Target |
|---|---|---|
| MAPE on ordinary days | Hold-out year forward-chain CV, stratified evaluation | Less than 15% |
| MAPE on major festival days | Separate stratum evaluation on held-out festivals | Less than 25% |
| MAPE on extraordinary event days | Rare event log-linear model vs police anchor estimates | Less than 40% |
| Prediction interval coverage | Empirical coverage on hold-out year, per stratum | 80% or above |
| Improvement over baseline | MAPE vs same-festival-last-year (current officer practice) | 20% reduction minimum |
| Procurement cost reduction | Simulation: waste cost + shortage penalty x2 factor | 15% cost reduction |
| Operational lead time | All features available at prediction time | 21 days ahead |
| Under-counting correction | M(d) validation by tier vs expected ranges | Ordinary 1.3 to 1.5, Major 3 to 5 |

---

## 10. VISUALS & ADD-ONS

- Architecture diagram: see Figure 1 below
- GitHub repository: https://github.com/Kishore-kumar-17/Smart-Darshan
- Streamlit dashboard demo: dashboard/app.py
- Jupyter notebooks: notebooks/01 through notebooks/05
- Demo video: [YouTube / Drive link]

---

*File naming: [TeamName]_PS09_TNSDC_NM2026_Level1*
*Submit as PDF. Max 1500 words. Contact: hackathon@sustainablelivinglab.org*
