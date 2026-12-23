"""
Battery SOC & SOH Calculation + ML Prediction Pipeline
=======================================================
Data    : B_LA1.mat  (Lead-Acid, ~4.4 Ah, 46 cycles)
Method  : SOC via Coulomb Counting | SOH via Miner's Rule (A=1400, b=0.83)
Model   : GradientBoosting (SOC) + RandomForest (SOH)

Requirements:
    pip install scipy numpy pandas scikit-learn matplotlib joblib

Usage:
    python battery_soc_soh_pipeline.py
"""

import scipy.io, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib, warnings; warnings.filterwarnings('ignore')

# ─── CONFIG ───────────────────────────────────────────────
MAT_PATH  = 'B_LA1.mat'   # update path if needed
C_NOM     = 4.4            # Nominal capacity (Ah)
A_PARAM   = 1400           # Wöhler coefficient (lead-acid)
B_PARAM   = 0.83           # Wöhler exponent
INIT_SOC  = 0.5            # Initial SOC estimate (0–1)

# ─── 1. LOAD ──────────────────────────────────────────────
mat = scipy.io.loadmat(MAT_PATH, simplify_cells=True)
cycles = mat['B_LA1']['cycle']
print(f"Loaded {len(cycles)} cycles")

# ─── 2. COULOMB COUNTING + MINER'S RULE ──────────────────
all_rows, D_cum, Q_current = [], 0.0, C_NOM * INIT_SOC

for cyc_idx, cyc in enumerate(cycles):
    data = cyc['data']
    time = data['Time']; V = data['Voltage_measured']
    I    = data['Current_measured']; Temp = data['Temperature_measured']
    dt   = np.diff(time, prepend=time[0]); dt[0] = dt[1] if len(dt)>1 else 1.0

    # SOC via Coulomb Counting
    SOC = np.zeros(len(time))
    for k in range(len(time)):
        Q_current = np.clip(Q_current + I[k]*dt[k]/3600, 0, C_NOM)
        SOC[k] = Q_current / C_NOM

    # SOH via Miner's Rule (cycle level)
    d_i = max(SOC.max() - SOC.min(), 1e-6)
    N_i = A_PARAM * d_i**(-B_PARAM) * 2**((25 - Temp.mean())/10)
    D_cum += 1.0 / N_i
    SOH = float(np.clip(1 - D_cum, 0, 1))

    cycle_frac = (time - time.min()) / max(time.max() - time.min(), 1e-6)
    cum_dt = np.diff(time, prepend=time[0]); cum_dt[0]=0
    cum_Ah = np.cumsum(I * cum_dt / 3600)

    rows = pd.DataFrame({'cycle_idx': cyc_idx, 'cycle_type': cyc['type'],
        'time_in_cyc': time, 'voltage': V, 'current': I,
        'temperature': Temp, 'ambient_temp': cyc['ambient_temperature'],
        'SOC': SOC, 'SOH': SOH, 'cycle_frac': cycle_frac, 'cum_Ah': cum_Ah})
    all_rows.append(rows)

df = pd.concat(all_rows, ignore_index=True)
print(f"Dataset: {len(df):,} timesteps | SOH range: {df['SOH'].min():.4f}–{df['SOH'].max():.4f}")

# ─── 3. FEATURE ENGINEERING ──────────────────────────────
WIN = 30
grp = df.groupby('cycle_idx')
for col, lbl in [('voltage','V'),('current','I'),('temperature','T')]:
    df[f'{lbl}_roll_mean'] = grp[col].transform(lambda x: x.rolling(WIN,min_periods=1).mean())
    df[f'{lbl}_roll_std']  = grp[col].transform(lambda x: x.rolling(WIN,min_periods=1).std().fillna(0))
df['dV_dt'] = grp['voltage'].transform(lambda x: x.diff().fillna(0))
df['dI_dt'] = grp['current'].transform(lambda x: x.diff().fillna(0))
df['cycle_type_enc'] = (df['cycle_type']=='charge').astype(int)
df_start = grp['SOC'].first().rename('cycle_start_SOC')
df = df.merge(df_start, on='cycle_idx')
df['cum_Ah_norm'] = df['cum_Ah'] / C_NOM
df['soc_cc_est']  = (df['cycle_start_SOC'] + df['cum_Ah_norm']).clip(0, 1)

FEATURES = ['voltage','current','temperature','ambient_temp',
            'V_roll_mean','V_roll_std','I_roll_mean','I_roll_std','T_roll_mean','T_roll_std',
            'dV_dt','dI_dt','cycle_frac','cycle_type_enc',
            'cum_Ah_norm','cycle_start_SOC','soc_cc_est']

X, y_soc = df[FEATURES].values, df['SOC'].values
y_soh = (1 - df['SOH'].values) * 1e4   # scale damage for model signal

# ─── 4. TRAIN / TEST (cycle-wise 70/30 split) ────────────
split_cyc = int(df['cycle_idx'].max() * 0.70)
tr, te = df['cycle_idx'] <= split_cyc, df['cycle_idx'] > split_cyc

scaler = StandardScaler()
X_tr = scaler.fit_transform(X[tr][::3])   # subsample every 3rd for speed
X_te = scaler.transform(X[te])

# ─── 5. TRAIN MODELS ─────────────────────────────────────
print("Training SOC model (GradientBoosting)...")
soc_model = GradientBoostingRegressor(n_estimators=150, max_depth=5,
                                       learning_rate=0.1, subsample=0.8, random_state=42)
soc_model.fit(X_tr, y_soc[tr][::3])

print("Training SOH model (RandomForest)...")
soh_model = RandomForestRegressor(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42)
soh_model.fit(X_tr, y_soh[tr][::3])

# ─── 6. EVALUATE ─────────────────────────────────────────
soc_pred = soc_model.predict(X_te)
soh_pred = soh_model.predict(X_te)

print(f"\nSOC  MAE={mean_absolute_error(y_soc[te], soc_pred):.4f}  "
      f"R²={r2_score(y_soc[te], soc_pred):.4f}")
print(f"SOH  MAE={mean_absolute_error(y_soh[te], soh_pred)*1e-4:.6f}  "
      f"(small range — see note below)")

# ─── 7. SAVE ─────────────────────────────────────────────
joblib.dump({'soc': soc_model, 'soh': soh_model,
             'scaler': scaler, 'features': FEATURES}, 'battery_models.pkl')
df.to_csv('battery_soc_soh_data.csv', index=False)
print("\nModels saved to battery_models.pkl")
print("Data saved to battery_soc_soh_data.csv")
print("\nNOTE: SOH barely changes in this 46-cycle window (Δ≈0.003).")
print("For meaningful SOH prediction, a multi-100-cycle dataset is needed.")
