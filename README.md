# User and Entity Behaviour Analysis Using Machine Learning (UEBA)

> **Detecting Time, Count and Pattern Anomalies in Enterprise Activity Logs**

[![Institution: SRMIST](https://img.shields.io/badge/Institution-SRMIST%20KTR-blue.svg)](https://www.srmist.edu.in/)
[![Department](https://img.shields.io/badge/Department-Computational%20Intelligence-orange.svg)]()
[![Dataset: CERT r4.2](https://img.shields.io/badge/Benchmark-CERT%20r4.2-green.svg)](https://resources.sei.cmu.edu/library/asset-detail.cfm?assetid=51655)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 📌 Project Overview
Insider threats and compromised enterprise credentials remain one of the most critical vulnerabilities in modern cybersecurity because malicious actors operate with legitimate access privileges. Traditional rule-based security information and event management (SIEM) systems trigger excessive false alarms and fail to detect stealthy, low-and-slow behavioral anomalies.

This repository implements a **multi-modal, explainable User and Entity Behaviour Analytics (UEBA)** framework that decomposes enterprise log activity into three specialized sub-detectors:
1. **Time-Anomaly Engine:** Circular Kernel Density Estimation (von Mises distribution) capturing after-hours and weekend deviations with hierarchical peer-group priors.
2. **Count-Anomaly Engine:** Robust volumetric baselining (Median/MAD) paired with peer-normalized Isolation Forests to flag abnormal data exfiltration spikes.
3. **Pattern-Anomaly Engine:** Contextualized sequence networks (Bi-GRU / Transformer) on user action sequences integrated with first-time entity novelty scoring.
4. **Explainable Risk Fusion:** Tail-probability calibration using Extreme Value Theory (EVT) and Peaks-Over-Threshold (POT) Generalized Pareto Distribution, delivering a unified risk score with root-cause attribution ($[\%\text{Time}, \%\text{Count}, \%\text{Pattern}]$).

---

## 👥 Project Team & Supervision
* **Department:** School of Computing, Department of Computational Intelligence
* **Institution:** SRM Institute of Science and Technology, Kattankulathur
* **Faculty Guide:** **Dr. Priyadharshini B** (Assistant Professor)
* **Student Researchers:**
  * **Navaneet Roy** (`RA2311026010947`)
  * **Tejas Khatri** (`RA2311026010967`)

---

## 📂 Repository Architecture
```
├── docs/                   # Presentation slide deck and academic plan
├── src/
│   ├── ingestion/          # Log loaders and chronological streaming pipeline
│   ├── detectors/          # Time, Count, and Pattern anomaly sub-engines
│   ├── fusion/             # EVT Peaks-Over-Threshold risk fusion and calibration
│   └── explainability/     # Feature attribution and counterfactual explanations
├── baselines/              # Benchmark models (Isolation Forest, DAE, DeepLog)
├── dashboard/              # Streamlit interactive SOC analyst dashboard
├── tests/                  # Unit and integration test suites
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Experimental Benchmark Protocol
* **Dataset:** Carnegie Mellon University SEI CERT Insider Threat Test Dataset (`r4.2` and `r5.2`).
* **Evaluation Protocol:** Strict **chronological train/test split** (zero future-data leakage) with an unsupervised warm-up window followed by continuous day-by-day online inference.
* **Operational Metrics:** Detection Rate at Fixed Investigation Budget ($\text{DR@}0.5\%$, $\text{DR@}1\%$, $\text{DR@}2\%$), Precision@k, PR-AUC, and Mean Time to Detect (MTTD).
