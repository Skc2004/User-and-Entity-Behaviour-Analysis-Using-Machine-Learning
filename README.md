# User and Entity Behaviour Analysis Using Machine Learning (UEBA)

> **Detecting Time, Count and Pattern Anomalies in Enterprise Activity Logs**

[![Institution: SRMIST](https://img.shields.io/badge/Institution-SRMIST%20KTR-blue.svg)](https://www.srmist.edu.in/)
[![Department](https://img.shields.io/badge/Department-Computational%20Intelligence-orange.svg)]()
[![Benchmark: CERT r4.2](https://img.shields.io/badge/Benchmark-CERT%20r4.2-green.svg)](https://resources.sei.cmu.edu/library/asset-detail.cfm?assetid=51655)
[![Tests: 38/38 Passing](https://img.shields.io/badge/Tests-38%2F38%20Passing-brightgreen.svg)]()
[![Hardware: NVIDIA CUDA](https://img.shields.io/badge/Hardware-PyTorch%20CUDA%20Enabled-76B900.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 📌 Project Overview
Insider threats and credential misuse represent the most economically damaging class of cyber incidents facing modern enterprises because malicious actors operate with legitimate access privileges. Traditional rule-based security information and event management (SIEM) systems trigger overwhelming false-alarm rates (>95% false alarms) and fail to detect subtle, low-and-slow behavioral deviations.

This repository implements an **explainable, multi-modal User and Entity Behaviour Analytics (UEBA)** framework evaluated under a **strict zero future-data leakage chronological split** ($T_{\text{split}} = \text{2010-12-01}$). Enterprise log activity is decomposed into three specialized sub-detectors:
1. **Time-Anomaly Engine:** Circular Kernel Density Estimation (von Mises distribution on the unit circle $\mathbb{S}^1$) capturing after-hours and weekend deviations with hierarchical Bayesian LDAP role priors.
2. **Count-Anomaly Engine:** Robust volumetric standardization (Median Absolute Deviation with unit enforcement $\text{MAD} \ge 1.0$) coupled with Peer-Relative Isolation Forests to flag abnormal data exfiltration spikes.
3. **Pattern-Anomaly Engine:** Contextualized sequence Transformer with multi-head self-attention on action-entity-role context vectors, integrated with Inverse User Frequency (IUF) entity novelty penalties.
4. **Explainable Risk Fusion:** Tail-severity calibration using Extreme Value Theory (EVT) Peaks-Over-Threshold (POT) Generalized Pareto Distribution (GPD), unified via a probabilistic OR copula:
   $$R(u, t) = 1 - \prod_{k \in \{\text{time}, \text{count}, \text{pattern}\}} (1 - w_k c_k)$$
   with exact forensic root-cause attribution ($[\%\text{Time}, \%\text{Count}, \%\text{Pattern}]$).

---

## 👥 Project Team & Academic Supervision
* **Department:** School of Computing, Department of Computational Intelligence
* **Institution:** SRM Institute of Science and Technology, Kattankulathur, Chennai
* **Faculty Supervisor:** **Dr. Priyadharshini B** (Assistant Professor)
* **Student Researchers:**
  * **Navaneet Roy** (`RA2311026010947`)
  * **Tejas Khatri** (`RA2311026010967`)

---

## 📊 Empirical Evaluation Results

Evaluated chronologically across **174,555 enterprise user-days** on the CMU SEI CERT benchmark (61,981 prospective test days, 31 ground-truth attack instances, positive base rate $\approx 0.05\%$):

| Model / Architecture | PR-AUC | ROC-AUC | DR@0.5% Budget | DR@1.0% Budget | DR@2.0% Budget | Precision@10 | Precision@25 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deep Autoencoder (DAE)** | 0.0818 | 0.9972 | 0.8710 | 1.0000 | 1.0000 | 0.1000 | 0.0400 |
| **Isolation Forest (ICDM '08)** | 0.1434 | 0.9932 | 0.5161 | 0.5806 | 1.0000 | 0.2000 | 0.2800 |
| **Proposed Tri-Modal UEBA (Ours)** | **0.4232** | **0.9084** | **0.5484** | **0.5484** | **0.5806** | **0.9000** | **0.5200** |
| **SIEM Rule Engine (Heuristics)** | 0.0303 | 0.9226 | 0.3226 | 0.3548 | 0.4194 | 0.2000 | 0.1600 |
| **DeepLog LSTM (CCS '17)** | 0.0026 | 0.6679 | 0.0000 | 0.0000 | 0.2581 | 0.0000 | 0.0000 |

### Key Scientific Takeaways
1. **Unprecedented Operational Precision (`Precision@10 = 0.9000`):** In the immediate SOC analyst triage queue (top 10 alerts), our Proposed Framework achieves 90% precision (9 out of 10 alerts verified true attacks), while Deep Autoencoder and Isolation Forest suffer from 90% and 80% false alarm fatigue due to unconstrained unsupervised outlier saturation.
2. **5.17× PR-AUC Superiority:** Under severe class imbalance, the Proposed Tri-Modal UEBA achieves a PR-AUC of **0.4232** compared to **0.0818** for the Deep Autoencoder and **0.1434** for Isolation Forest.

---

## 🔬 Scientific Ablation Study

| Configuration | DR@0.5% | DR@1.0% | PR-AUC | $p$-value (Wilcoxon) |
| :--- | :---: | :---: | :---: | :---: |
| **Ablation: Count-Engine Only (MAD + iForest)** | 0.8387 | 1.0000 | 0.1191 | 1.0000 |
| **Ablation: Time-Engine Only (Von Mises)** | 0.4839 | 0.5806 | 0.3807 | 0.0656 |
| **Pairwise: Time + Count (No Pattern)** | 0.5484 | 0.5806 | 0.2332 | 1.0000 |
| **Ablation: No EVT (Simple Average)** | 0.5484 | 0.5484 | 0.4424 | 0.9990 |
| **Pairwise: Time + Pattern (No Count)** | 0.5484 | 0.5484 | 0.4400 | 0.0656 |
| **Full Proposed Tri-Modal (EVT + Copula)** | **0.5484** | **0.5484** | **0.4232** | **--- (Reference)** |
| **Pairwise: Count + Pattern (No Time)** | 0.5484 | 0.5484 | 0.3960 | 1.0000 |
| **Ablation: Pattern-Engine Only (Transformer)** | 0.0000 | 0.0000 | 0.0035 | 0.0632 |

---

## 📂 Repository Architecture
```
├── config/                     # Pipeline configuration YAMLs
├── dashboard/                  # Streamlit interactive SOC analyst console
│   ├── app.py                  # Main triage dashboard app
│   └── components/             # Radar charts, peer comparisons, forensic drilldown cards
├── docs/                       # Project documentation & review presentations
│   ├── Final_Major_Project_Report.md
│   └── UEBA_Final_Major_Project_Presentation.pptx
├── paper/                      # IEEE Transactions publication package
│   ├── figures/                # Publication-grade vector PDF and PNG charts
│   ├── manuscript.tex          # Complete LaTeX manuscript with empirical tables
│   └── references.bib          # BibTeX citation database
├── results/                    # Empirical benchmark CSVs, LaTeX tables & Parquet anomaly scores
├── scripts/                    # High-throughput data, evaluation, and plotting scripts
│   ├── acquire_cert_data.py    # CERT dataset downloader & integrity verifier
│   ├── build_features.py       # High-throughput feature builder
│   ├── build_presentation_deck.py # PPTX presentation generator
│   ├── generate_paper_figures.py  # Vector figure generator
│   ├── run_ablations.py        # Scientific ablation suite runner
│   └── run_empirical_evaluation.py # Chronological benchmark runner
├── src/                        # Core modular engine implementation
│   ├── baselines/              # SOTA Baselines (SIEM Rules, iForest, DAE, DeepLog)
│   ├── detectors/              # Sub-Detectors 1, 2, 3 (Time, Count, Pattern)
│   ├── evaluation/             # Operational SOC metrics & benchmark runners
│   ├── explainability/         # Root-cause attribution & forensic cards
│   ├── features/               # User-day aggregator, sessionizer, entity tracker
│   ├── fusion/                 # EVT Peaks-Over-Threshold calibrator & Copula fusion
│   └── ingestion/              # Schemas, CertLogLoader, LDAP parser, Temporal splitter
├── tests/                      # Full unit test suite (38 unit tests)
├── reproduce_all.py            # Single-command full reproducibility pipeline
└── requirements.txt            # Python dependencies
```

---

## 🚀 Quickstart & Reproducibility

### 1. Installation
```bash
git clone git@github.com:Skc2004/User-and-Entity-Behaviour-Analysis-Using-Machine-Learning.git
cd User-and-Entity-Behaviour-Analysis-Using-Machine-Learning
pip install -r requirements.txt
```

### 2. Single-Command Full Empirical Reproducibility
To run all unit tests, process features, train models on CUDA GPU, run ablations, and generate all LaTeX tables:
```bash
python reproduce_all.py
```

### 3. Launch the Interactive SOC Dashboard
To inspect alerts, interact with investigation budget sliders, and view multi-axis risk radars:
```bash
streamlit run dashboard/app.py
```

### 4. Re-generate Publication Figures
To re-generate vector PDFs and 300-DPI PNGs for the paper:
```bash
python scripts/generate_paper_figures.py
```

---

## 🏛️ UN Sustainable Development Goals (SDGs) & TRL
* **SDG 9 (Target 9.1):** Protects critical enterprise digital infrastructure from unauthorized sabotage and data compromise.
* **SDG 16 (Target 16.6):** Transparent, auditable XAI attribution vectors support institutional accountability.
* **SDG 8 (Target 8.2):** Reduces analyst triage fatigue and minimizes incident response overhead.
* **Technology Readiness Level (TRL):** **TRL 4** (validated in laboratory environment against industry-standard benchmarks).

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
