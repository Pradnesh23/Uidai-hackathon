"""
UIDAI Aadhaar Analysis - Complete Pipeline
===========================================
Consolidated script combining:
- Data Cleaning
- EDA & Visualizations  
- Advanced Analytics (Clustering, Forecasting)
- PDF Report Generation

Author: Data Analytics Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from datetime import datetime, timedelta
import warnings
import os
import json
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_DIR = r'c:\Users\prads\OneDrive\Desktop\uidai'
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
VIZ_DIR = os.path.join(DATA_DIR, 'visualizations')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

# Styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 200, 'font.size': 11,
    'axes.titlesize': 14, 'figure.figsize': (14, 6)
})

COLORS = {
    'primary': '#2E86AB', 'secondary': '#A23B72', 
    'minor': '#FF6B35', 'adult': '#004E89', 'success': '#C73E1D'
}

STATE_MAPPING = {
    'West Bengal': 'West Bengal', 'WEST BENGAL': 'West Bengal',
    'West  Bengal': 'West Bengal', 'West Bangal': 'West Bengal',
    'West Bengli': 'West Bengal', 'West bengal': 'West Bengal',
    'Westbengal': 'West Bengal', 'WESTBENGAL': 'West Bengal',
    'west Bengal': 'West Bengal',
    'Andaman & Nicobar Islands': 'Andaman and Nicobar Islands',
    'Chhatisgarh': 'Chhattisgarh',
    'Dadra & Nagar Haveli': 'DNH and DD', 'Dadra and Nagar Haveli': 'DNH and DD',
    'Dadra and Nagar Haveli and Daman and Diu': 'DNH and DD',
    'Daman & Diu': 'DNH and DD', 'Daman and Diu': 'DNH and DD',
    'Jammu & Kashmir': 'Jammu and Kashmir',
    'ODISHA': 'Odisha', 'Orissa': 'Odisha', 'odisha': 'Odisha',
    'Pondicherry': 'Puducherry', 'Uttaranchal': 'Uttarakhand',
    'andhra pradesh': 'Andhra Pradesh',
    '100000': 'Unknown', 'BALANAGAR': 'Unknown', 'Darbhanga': 'Unknown',
    'Nagpur': 'Unknown', 'Jaipur': 'Unknown', 'Madanapalle': 'Unknown',
    'Puttenahalli': 'Unknown', 'Raja Annamalai Puram': 'Unknown',
}

print("=" * 70)
print("UIDAI AADHAAR ANALYSIS - COMPLETE PIPELINE")
print("=" * 70)

# =============================================================================
# STEP 1: DATA LOADING & CLEANING
# =============================================================================
print("\n[1/5] Loading and cleaning data...")

csv_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.csv') and 'api_data' in f])
dfs = [pd.read_csv(os.path.join(DATA_DIR, f)) for f in csv_files]
df_raw = pd.concat(dfs, ignore_index=True)

# Clean
df = df_raw.copy()
df['state'] = df['state'].map(lambda x: STATE_MAPPING.get(x, x))
df = df[df['state'] != 'Unknown']

# Feature engineering
df['date_parsed'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
df['year'] = df['date_parsed'].dt.year
df['month'] = df['date_parsed'].dt.month
df['month_name'] = df['date_parsed'].dt.month_name()
df['weekday'] = df['date_parsed'].dt.dayofweek
df['weekday_name'] = df['date_parsed'].dt.day_name()
df['is_weekend'] = df['weekday'].isin([5, 6]).astype(int)
df['quarter'] = df['date_parsed'].dt.quarter
df['month_year'] = df['date_parsed'].dt.to_period('M').astype(str)

df = df.rename(columns={'demo_age_5_17': 'enrol_age_5_17', 'demo_age_17_': 'enrol_age_17_plus'})
df['total_enrolments'] = df['enrol_age_5_17'] + df['enrol_age_17_plus']

df.to_csv(os.path.join(OUTPUT_DIR, 'cleaned_aadhaar_data.csv'), index=False)
print(f"   Cleaned: {len(df):,} records | States: {df['state'].nunique()}")

# =============================================================================
# STEP 2: BASIC EDA VISUALIZATIONS
# =============================================================================
print("\n[2/5] Creating visualizations...")

# Daily trend
daily = df.groupby('date_parsed')['total_enrolments'].sum().reset_index()
daily['rolling_7'] = daily['total_enrolments'].rolling(7, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(16, 6))
ax.fill_between(daily['date_parsed'], daily['total_enrolments'], alpha=0.3, color=COLORS['primary'])
ax.plot(daily['date_parsed'], daily['total_enrolments'], color=COLORS['primary'], linewidth=1, label='Daily')
ax.plot(daily['date_parsed'], daily['rolling_7'], color=COLORS['success'], linewidth=2, linestyle='--', label='7-Day Avg')
ax.set_title('Daily Aadhaar Enrolment Trend', fontweight='bold')
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '01_daily_trend.png'))
plt.close()

# Top states
state_data = df.groupby('state')['total_enrolments'].sum().sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(state_data)))
ax.barh(state_data.index, state_data.values, color=colors)
ax.set_title('Top 15 States by Enrolments', fontweight='bold')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '02_top_states.png'))
plt.close()

# Weekday pattern
weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
weekday_data = df.groupby('weekday_name')['total_enrolments'].sum().reindex(weekday_order)
fig, ax = plt.subplots(figsize=(10, 6))
colors = [COLORS['primary'] if d not in ['Saturday', 'Sunday'] else COLORS['success'] for d in weekday_order]
ax.bar(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], weekday_data.values, color=colors)
ax.set_title('Enrolments by Day of Week', fontweight='bold')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.0f}M'))
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '03_weekday_pattern.png'))
plt.close()

print("   Created: daily trend, top states, weekday pattern")

# =============================================================================
# STEP 3: ANOMALY DETECTION
# =============================================================================
print("\n[3/5] Anomaly detection...")

daily['z_score'] = stats.zscore(daily['total_enrolments'])
daily['is_anomaly'] = np.abs(daily['z_score']) > 2
anomalies = daily[daily['is_anomaly']]

fig, ax = plt.subplots(figsize=(16, 6))
ax.fill_between(daily['date_parsed'], daily['total_enrolments'], alpha=0.3, color=COLORS['primary'])
ax.plot(daily['date_parsed'], daily['total_enrolments'], color=COLORS['primary'], linewidth=1)
ax.scatter(anomalies['date_parsed'], anomalies['total_enrolments'], c='red', s=100, zorder=5)
ax.set_title(f'Anomaly Detection ({len(anomalies)} anomalies)', fontweight='bold')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '04_anomaly_detection.png'))
plt.close()

print(f"   Anomalies detected: {len(anomalies)}")

# =============================================================================
# STEP 4: CLUSTERING & FORECASTING
# =============================================================================
print("\n[4/5] Clustering and forecasting...")

# State clustering
state_features = df.groupby('state').agg({
    'total_enrolments': ['sum', 'mean'],
    'enrol_age_5_17': 'sum',
    'pincode': 'nunique'
}).reset_index()
state_features.columns = ['state', 'total_sum', 'total_mean', 'minor_sum', 'pincodes']
state_features['minor_pct'] = state_features['minor_sum'] / state_features['total_sum'] * 100

X = state_features[['total_sum', 'minor_pct', 'pincodes']].fillna(0)
X_scaled = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
state_features['cluster'] = kmeans.fit_predict(X_scaled)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
state_features['pca1'] = X_pca[:, 0]
state_features['pca2'] = X_pca[:, 1]

state_features.to_csv(os.path.join(OUTPUT_DIR, 'state_clusters.csv'), index=False)

# Forecasting
daily['day_num'] = np.arange(len(daily))
z = np.polyfit(daily['day_num'], daily['total_enrolments'], 1)
p = np.poly1d(z)
mae = np.mean(np.abs(daily['total_enrolments'] - p(daily['day_num'])))

forecast_days = np.arange(daily['day_num'].max() + 1, daily['day_num'].max() + 31)
forecast_values = p(forecast_days)

print(f"   Clusters: 4 | Forecast MAE: {mae:,.0f}")

# =============================================================================
# STEP 5: SAVE INSIGHTS
# =============================================================================
print("\n[5/5] Saving insights...")

insights = {
    'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M'),
    'total_records': int(len(df)),
    'total_enrolments': int(df['total_enrolments'].sum()),
    'minor_count': int(df['enrol_age_5_17'].sum()),
    'adult_count': int(df['enrol_age_17_plus'].sum()),
    'minor_pct': round(df['enrol_age_5_17'].sum()/df['total_enrolments'].sum()*100, 2),
    'states_count': int(df['state'].nunique()),
    'districts_count': int(df['district'].nunique()),
    'pincodes_count': int(df['pincode'].nunique()),
    'date_range': f"{df['date_parsed'].min().strftime('%Y-%m-%d')} to {df['date_parsed'].max().strftime('%Y-%m-%d')}",
    'anomalies_count': int(len(anomalies)),
    'forecast_30day': int(forecast_values.sum()),
    'forecast_mae': int(mae),
    'weekday_share': round(df[df['is_weekend']==0]['total_enrolments'].sum()/df['total_enrolments'].sum()*100, 2)
}

with open(os.path.join(OUTPUT_DIR, 'insights.json'), 'w') as f:
    json.dump(insights, f, indent=2)

print("   Saved: insights.json, state_clusters.csv, cleaned_data.csv")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)
print(f"\nKey Metrics:")
print(f"  Total Enrolments: {insights['total_enrolments']:,}")
print(f"  Minor Share: {insights['minor_pct']}%")
print(f"  States: {insights['states_count']}")
print(f"  Anomalies: {insights['anomalies_count']}")
print(f"  30-Day Forecast: {insights['forecast_30day']:,}")
