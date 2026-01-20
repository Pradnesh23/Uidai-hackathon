# UIDAI Hackathon: Unlocking Societal Trends in Aadhaar Enrolment

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-purple.svg)

**Comprehensive Data Analysis of 49.3 Million Aadhaar Enrolments**

</div>

---

## 📋 Problem Statement

Identify meaningful **patterns**, **trends**, **anomalies**, and **predictive indicators** in Aadhaar enrolment data to support informed decision-making and system improvements for UIDAI.

---

## 🎯 Key Findings

| Metric | Value |
|--------|-------|
| **Total Enrolments Analyzed** | 49.3 Million |
| **States/UTs Covered** | 36 |
| **Districts Covered** | 975 |
| **Pincodes Covered** | 19,741 |
| **Date Range** | March - December 2025 |

### Critical Insights

1. **Youth Gap**: Only **9.9%** of enrolments are minors (5-17 years) vs **90.1%** adults
2. **Weekend Accessibility**: Weekday activity is **5x higher** than weekends
3. **Regional Concentration**: Top **12 states** contribute **80%** of total enrolments (Pareto effect)
4. **Anomalies Detected**: **5 unusual days** identified via Z-score analysis
5. **30-Day Forecast**: Positive growth trend with **4.4M** predicted enrolments

---

## 🛠️ Methodology

```
Data Pipeline:
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Data Cleaning  │ ──▶ │  Exploratory    │ ──▶ │   Advanced      │
│  & Preprocessing│     │  Data Analysis  │     │   Analytics     │
└─────────────────┘     └─────────────────┘     └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
   65 → 36 states        Univariate +           K-Means Clustering
   Feature Engineering   Bivariate +            Time Series Forecast
   2M+ records cleaned   Trivariate Analysis    Anomaly Detection
```

### Techniques Applied

- **State Standardization**: Mapped 65 name variations to 36 canonical names
- **Anomaly Detection**: Z-Score + IQR methods
- **Clustering**: K-Means with 4 clusters (High Volume, Growth Markets, Stable, Emerging)
- **Forecasting**: Linear regression with 30-day predictions (MAE: 402K)
- **District Scoring**: Composite performance index (Volume + Youth + Coverage)

---

## 📁 Project Structure

```
uidai/
├── UIDAI_Analysis_Notebook.ipynb    # Complete Jupyter notebook with explanations
├── UIDAI_Hackathon_Submission.pdf   # 11-page submission PDF
├── uidai_analysis.py                # Consolidated analysis script
├── README.md                        # This file
│
├── output/
│   ├── cleaned_aadhaar_data.csv     # Cleaned dataset (200MB)
│   ├── insights.json                # Key metrics
│   ├── state_clusters.csv           # Clustering results
│   └── district_scores.csv          # District performance scores
│
├── visualizations/                   # Generated charts (20+ PNGs)
│   ├── 00_summary_dashboard.png
│   ├── 01_daily_trend.png
│   ├── ...
│   └── 19_district_scoring.png
│
└── api_data_*.csv                    # Raw data files (5 CSVs)
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

### Run Analysis

```bash
# Run consolidated script
python uidai_analysis.py

# Or open Jupyter notebook
jupyter notebook UIDAI_Analysis_Notebook.ipynb
```

---

## 📊 Sample Visualizations

### Executive Dashboard

![Dashboard](visualizations/00_summary_dashboard.png)

### State Clustering

![Clustering](visualizations/17_clustering_analysis.png)

### Anomaly Detection

![Anomalies](visualizations/04_anomaly_detection.png)

---

## 📈 Recommendations

Based on our analysis, we recommend:

1. **Youth Outreach**: Partner with schools for 5-17 age group enrollment drives
2. **Weekend Services**: Pilot extended hours in high-demand urban centers
3. **Cluster Strategy**: Differentiated approaches for each state cluster
4. **District Investment**: Prioritize "Needs Attention" tier districts
5. **Anomaly Monitoring**: Real-time dashboard for unusual pattern detection
6. **Predictive Planning**: Use forecasts for capacity and resource allocation

---

## 👥 Team

Data Analytics Team - UIDAI Hackathon 2025

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">

**Made with ❤️ for UIDAI Hackathon**

</div>
