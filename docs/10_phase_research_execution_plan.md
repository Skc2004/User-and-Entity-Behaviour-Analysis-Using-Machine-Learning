# 10-Phase Research Execution Master Plan
## Explainable Multi-Modal User & Entity Behaviour Analytics (UEBA)

**Project:** User and Entity Behaviour Analysis Using Machine Learning: Detecting Time, Count and Pattern Anomalies in Enterprise Activity Logs  
**Institution:** SRM Institute of Science and Technology, School of Computing  
**Department:** Computational Intelligence  
**Supervision:** Dr. Priyadharshini B (Assistant Professor)  
**Investigators:** Navaneet Roy (`RA2311026010947`) & Tejas Khatri (`RA2311026010967`)

---

```
Phase 1: Data Pipeline (Chronological CERT Loader & LDAP Tree)
    │
    ▼
Phase 2: Feature Engineering & Sessionization (User-Day & Entity Profiles)
    │
    ▼
Phase 3: SOTA Comparative Baselines (Isolation Forest, DAE, DeepLog)
    │
    ├─────────────────────────────┬─────────────────────────────┐
    ▼                             ▼                             ▼
Phase 4: Sub-Detector 1       Phase 5: Sub-Detector 2       Phase 6: Sub-Detector 3
(Circular von Mises KDE)      (Robust Peer-MAD + IF)        (Context Sequence Net)
    │                             │                             │
    └─────────────────────────────┼─────────────────────────────┘
                                  │
                                  ▼
Phase 7: Extreme Value Theory (EVT) Fusion & Explainability Matrix
    │
    ▼
Phase 8: Rigorous SOC-Centric Benchmarking & Ablation Suite
    │
    ▼
Phase 9: Interactive SOC Analyst Dashboard & XAI Visualization
    │
    ▼
Phase 10: Academic Manuscript Drafting & Q1 Journal Submission
```

---

### Phase 1: Environment Setup & Zero-Leakage Data Ingestion Engine
* **Goal:** Ingest CMU SEI CERT logs (`r4.2` and `r5.2`), build LDAP organizational hierarchies, and enforce strict chronological streaming splits.
* **Key Tasks:**
  1. Standardize workspace directory layout (`src/ingestion`, `src/detectors`, `src/fusion`, `tests`).
  2. Implement `CertLogLoader` supporting chunked streaming of `logon.csv`, `device.csv`, `file.csv`, `email.csv`, and `http.csv`.
  3. Parse `LDAP/*.csv` to construct user-to-role mappings, organizational department graphs, and supervisor relationships.
  4. Enforce temporal split boundary $T_{\text{split}}$ (e.g., Months 1–11 for unsupervised historical baseline warm-up, Months 12–17 for sequential evaluation).
* **Deliverable Artifacts:**
  * `src/ingestion/cert_loader.py`
  * `src/ingestion/ldap_parser.py`
  * `src/ingestion/temporal_splitter.py`
* **Validation / Exit Criteria:** Ingestion pipeline runs under 16 GB RAM without out-of-memory errors; chronological verification test passes with zero future records leaking into historical baselines.
* **Lead Owner:** Tejas Khatri (Supported by Navaneet Roy)

---

### Phase 2: Multi-Modal Feature Extraction & Sessionization
* **Goal:** Transform raw, heterogeneous log lines into structured daily activity vectors, session sequence tokens, and entity interaction profiles.
* **Key Tasks:**
  1. **User-Day Aggregation:** Extract volumetric vectors $\mathbf{v}_{u,t} \in \mathbb{R}^D$ (logons, after-hours events, USB connects, file copies, external emails, HTTP downloads).
  2. **Sessionization:** Chunk user actions into continuous activity sessions separated by idle windows ($\Delta \tau > 30\text{ min}$) or explicit `Logoff`.
  3. **Entity Profiling:** Build user-device bipartite affiliation matrix tracking historical machines and USB IDs touched.
  4. **Peer-Group Clustering:** Aggregate role-level statistics across departments derived from LDAP.
* **Deliverable Artifacts:**
  * `src/features/user_day_extractor.py`
  * `src/features/sessionizer.py`
  * `src/features/entity_tracker.py`
* **Validation / Exit Criteria:** Generates dense user-day Parquet/NumPy matrices with schema validation and complete coverage across the test timeline.
* **Lead Owner:** Tejas Khatri

---

### Phase 3: State-of-the-Art Baseline Suite Implementation
* **Goal:** Build and tune benchmark anomaly detection models on the identical dataset and chronological split to establish the performance baseline.
* **Key Tasks:**
  1. **Univariate Rule Engine:** Threshold alerts reflecting standard SIEM heuristics (e.g., USB copies $> 50$, logon outside 8 AM–6 PM).
  2. **Traditional ML Baselines:** Scikit-learn `IsolationForest`, `OneClassSVM` (RBF kernel), and PCA reconstruction error on daily count vectors.
  3. **Deep Learning Baselines:** 
     * Deep Autoencoder (DAE) with bottleneck reconstruction loss.
     * DeepLog (Du et al., ACM CCS 2017) next-log prediction LSTM.
     * Tuor et al. (AAAI 2017) streaming recurrent neural network.
  4. Standardize output format: every baseline outputs a continuous anomaly score for each user-day $(u, t)$.
* **Deliverable Artifacts:**
  * `baselines/rule_engine.py`
  * `baselines/isolation_forest.py`
  * `baselines/autoencoder.py`
  * `baselines/deeplog_lstm.py`
* **Validation / Exit Criteria:** Baseline PR-AUC and ROC-AUC curves recorded on CERT test window; results align with published literature.
* **Lead Owner:** Tejas Khatri

---

### Phase 4: Sub-Detector 1 — Hierarchical Circular Temporal Modeling
* **Goal:** Build the specialized temporal anomaly engine using circular probability distributions to identify abnormal hours and days.
* **Key Tasks:**
  1. **Trigonometric Transformation:** Map event timestamps to the unit circle: $\theta_i = 2\pi \cdot (\text{hour} + \text{minute}/60)/24$.
  2. **von Mises Kernel Density Estimation:** Fit circular probability densities $f_u(\theta)$ per user for weekday and weekend activity.
  3. **Hierarchical LDAP Bayesian Prior:** Formulate adaptive prior blending individual history with role peers:
     $$P(\theta \mid u) = (1 - \lambda_u) f_u(\theta) + \lambda_u f_{g(u)}(\theta), \quad \lambda_u = \exp(-\eta \cdot N_u)$$
  4. Compute daily negative log-likelihood score $s_{\text{time}}(u, t)$ capturing outlier timestamps (e.g., 2:30 AM logon or weekend USB connection).
* **Deliverable Artifacts:**
  * `src/detectors/time_detector.py`
  * `tests/test_time_detector.py`
* **Validation / Exit Criteria:** Injected after-hours logons trigger an anomaly score $> 99\text{th}$ percentile while normal working-hour shifts remain low.
* **Lead Owner:** Navaneet Roy

---

### Phase 5: Sub-Detector 2 — Robust Peer-Normalized Volumetric Engine
* **Goal:** Build the volumetric anomaly engine to catch abnormal data exfiltration and spike activities while filtering out false alarms caused by busy workdays.
* **Key Tasks:**
  1. **Robust Centrality & Spread:** Compute rolling rolling median and Median Absolute Deviation (MAD) for each feature per user:
     $$z_{u,t}^{(d)} = \frac{v_{u,t}^{(d)} - \tilde{\mu}_u^{(d)}}{1.4826 \cdot \text{MAD}_u^{(d)} + \epsilon}$$
  2. **Peer Contextualization:** Calculate deviation from peer-group role median $z_{g(u),t}^{(d)}$ to differentiate legitimate spikes (e.g., payroll admins at month-end) from rogue actions.
  3. **Peer-Relative Isolation Forest:** Train ensemble on normalized relative deviations.
  4. Fuse metrics into calibrated daily volumetric score $s_{\text{count}}(u, t)$.
* **Deliverable Artifacts:**
  * `src/detectors/count_detector.py`
  * `tests/test_count_detector.py`
* **Validation / Exit Criteria:** Accurately isolates bulk file copies and email attachment bursts with zero false alerts triggered by department-wide busy days.
* **Lead Owner:** Navaneet Roy

---

### Phase 6: Sub-Detector 3 — Contextualized Action-Entity Sequence Transformer
* **Goal:** Detect stealthy pattern anomalies (unusual action order and first-time device/workstation access) that do not trigger volume or time alarms.
* **Key Tasks:**
  1. **Action-Entity Vocabulary:** Construct discrete tokens representing action types (`Logon`, `Connect_USB`, `Copy_File`, `Send_Email`) co-embedded with entity categories.
  2. **Sequence Architecture:** Build a PyTorch bidirectional recurrent network with self-attention (Bi-GRU / Transformer encoder) to compute sequence transition surprise:
     $$\mathcal{L}_{\text{seq}} = -\frac{1}{K}\sum_{k=1}^K \log P(a_k \mid a_{<k})$$
  3. **Entity Novelty Scoring:** Calculate inverse-user-frequency penalties for accessing workstations or USB storage never previously touched by the user.
  4. Combine sequence surprise and entity novelty into pattern score $s_{\text{pattern}}(u, t)$.
* **Deliverable Artifacts:**
  * `src/detectors/sequence_model.py`
  * `src/detectors/pattern_detector.py`
  * `tests/test_pattern_detector.py`
* **Validation / Exit Criteria:** Successfully detects malicious sequences (e.g., `Logon -> Connect USB -> Bulk Read -> Logoff` on an unfamiliar PC) even when activity counts are low.
* **Lead Owner:** Tejas Khatri

---

### Phase 7: Extreme Value Theory (EVT) Calibration & Explainable Risk Fusion
* **Goal:** Replace ad-hoc weighted averages with mathematically sound tail-risk estimation, delivering a unified risk score with root-cause attribution.
* **Key Tasks:**
  1. **Peaks-Over-Threshold (POT) Modeling:** Fit a Generalized Pareto Distribution (GPD) on upper-tail anomaly scores exceeding high threshold $t_k$:
     $$G(s \mid \xi_k, \sigma_k) = 1 - \left(1 + \frac{\xi_k(s - t_k)}{\sigma_k}\right)^{-1/\xi_k}$$
  2. **Score Calibration:** Map raw sub-detector scores to uniform tail exceedance probabilities $p_{\text{time}}, p_{\text{count}}, p_{\text{pattern}} \in [0, 1]$.
  3. **Probabilistic Risk Fusion:** Calculate unified daily risk score $R(u, t)$ using copula / evidential reasoning.
  4. **Attribution Vector & Root-Cause Extraction:** Decompose alerts into exact percentage weights $[\% \text{Time}, \% \text{Count}, \% \text{Pattern}]$ and isolate the specific log events responsible.
* **Deliverable Artifacts:**
  * `src/fusion/evt_calibrator.py`
  * `src/fusion/risk_fusion.py`
  * `src/explainability/attribution.py`
* **Validation / Exit Criteria:** Calibration produces well-distributed probabilities; attribution sums to 100% and identifies the exact outlier logs for every alert.
* **Lead Owner:** Navaneet Roy

---

### Phase 8: Rigorous SOC-Centric Benchmarking & Ablation Suite
* **Goal:** Execute the full comparative experimental matrix and statistical significance tests required for Q1 journal acceptance.
* **Key Tasks:**
  1. **Benchmark Evaluation:** Run comparative analysis against all Phase 3 baselines across CERT r4.2 and r5.2.
  2. **Operational SOC Metrics Calculation:**
     * Detection Rate at Fixed Analyst Budget ($\text{DR@}0.5\%$, $\text{DR@}1\%$, $\text{DR@}2\%$).
     * Precision@k ($k = 10, 25, 50$).
     * Area Under the Precision-Recall Curve (PR-AUC).
     * Mean Time to Detect (MTTD).
  3. **Ablation Studies:**
     * Sub-detector ablations (Time only, Count only, Pattern only, Pairwise).
     * Peer-group contribution (With vs. Without LDAP prior).
     * Fusion strategy comparison (EVT Pareto vs. Weighted Sum vs. Max).
  4. **Statistical Significance Testing:** Compute $p$-values via the Wilcoxon signed-rank test and McNemar's test.
* **Deliverable Artifacts:**
  * `src/evaluation/benchmark_runner.py`
  * `src/evaluation/metrics.py`
  * `src/evaluation/ablation_suite.py`
  * `results/tables/benchmark_results.csv`
  * `results/figures/pr_curves.png`
* **Validation / Exit Criteria:** Proposed framework outperforms all baselines at $\text{DR@}1\%$ budget with statistical significance ($p < 0.01$).
* **Lead Owner:** Navaneet Roy (Supported by Tejas Khatri)

---

### Phase 9: Interactive SOC Analyst Dashboard & XAI Visualization
* **Goal:** Deliver an intuitive, production-ready Security Operations Center dashboard to visualize ranked alerts, risk trends, and explainability evidence.
* **Key Tasks:**
  1. **Priority Queue View:** Ranked list of user-days sorted by risk score $R(u, t)$, filtered by analyst inspection budget.
  2. **Explainability Radar & Breakdown:** Interactive radar charts displaying the relative contributions of Time, Count, and Pattern anomalies.
  3. **Timeline & Log Drilldown:** Detailed chronological log viewer highlighting specific outlier actions (e.g., 2 AM logon, unusual USB device ID).
  4. **Peer Comparison Charts:** Visual comparison of user activity against their role-based median baseline.
* **Deliverable Artifacts:**
  * `dashboard/app.py` (Streamlit / FastAPI)
  * `dashboard/components/radar_chart.py`
  * `dashboard/components/log_drilldown.py`
* **Validation / Exit Criteria:** Dashboard launches locally in one command, loads under 2 seconds, and demonstrates interactive explainability for sample attack scenarios.
* **Lead Owner:** Joint (Navaneet Roy & Tejas Khatri)

---

### Phase 10: Academic Manuscript Drafting, Formatting & Q1 Journal Submission
* **Goal:** Synthesize the research into an IEEE Transactions / Elsevier formatted paper and prepare all Major Project defense materials.
* **Key Tasks:**
  1. **LaTeX Template Configuration:** Set up IEEE Transactions (`bare_jrnl.tex`) or Elsevier standard formatting.
  2. **Manuscript Sections Drafting:**
     * *Abstract & Introduction:* Real-world insider crisis, limitations of rule-based SIEMs, 4 primary scientific contributions.
     * *Related Work:* Comprehensive taxonomy table benchmarking 12 landmark papers.
     * *Methodology:* Mathematical formulations for von Mises KDE, Sequence Attention, and EVT GPD fusion.
     * *Experimental Setup:* Strict chronological zero-leakage protocol, CERT dataset parameters, SOC-realistic metrics.
     * *Results & Discussion:* Benchmark tables, PR curves, ablation analysis, and statistical significance.
     * *Deployment & XAI Case Study:* End-to-end walkthrough of a real attack scenario.
  3. **Figure & Vector Art Preparation:** High-resolution vector diagrams for architecture, risk radar, and PR curves.
  4. **Thesis / Major Project Report:** Final thesis documentation adhering to university formatting guidelines.
  5. **Review & Submission:** Internal review with guide **Dr. Priyadharshini B** and formal submission to target journal.
* **Deliverable Artifacts:**
  * `paper/manuscript.tex`
  * `paper/figures/`
  * `paper/references.bib`
  * `docs/Final_Major_Project_Report.pdf`
* **Validation / Exit Criteria:** Camera-ready manuscript formatted without LaTeX errors; submission confirmation received from journal portal; project defense presentation ready.
* **Lead Owner:** Joint (Navaneet Roy & Tejas Khatri)
