import pandas as pd
import numpy as np
from scipy.optimize import curve_fit


def log_growth(t, I0, L, k):
    return L/(1 + (L/I0 - 1) * np.exp(-k*L*t))


# calculate when 99% of L is reached
def find_saturation_year(L, I0, k, percent=0.99):
    # t when log_growth(t) = percent*L
    return np.log((percent/(1-percent))*(L/I0 - 1))/(k*L)


# prepare data
df = pd.read_csv('data_china.csv')
years_all = df['year'].values
years_all_norm = years_all - years_all[0]
years_ev = years_all[~np.isnan(df['EVs'])]
years_ev_norm = years_ev - years_ev[0]
total = df['total'].values
evs = df['EVs'].dropna().values

# fit total EVs
params_total, *_ = curve_fit(log_growth, years_all_norm, total, p0=[20000, 400000, 1e-6])
I0_1, L_1, k_1 = params_total

# find saturation year
saturation_time_norm = find_saturation_year(L_1, I0_1, k_1, 0.99995)
saturation_time = years_all[0] + saturation_time_norm
print(saturation_time)


def log_growth_fixed_L(t, I0, k, L=L_1):
    return L/(1 + (L/I0 - 1) * np.exp(-k*L*t))


params_evs, *_ = curve_fit(log_growth_fixed_L, years_ev_norm, evs, p0=[23, 1.6e-6])
I0_2, k_2 = params_evs
print(params_evs)


year_2024_norm = 2024 - years_ev[0]  # Normalize relative to first EV data year
year_2025_norm = 2025 - years_ev[0]
ev_inventory_2024 = log_growth_fixed_L(year_2024_norm, I0_2, k_2)
ev_inventory_2025 = log_growth_fixed_L(year_2025_norm, I0_2, k_2)
ev_sales_2025 = ev_inventory_2025 - ev_inventory_2024

print(f"EV inventory prediction for 2024: {ev_inventory_2024/1000:.1f} million")
print(f"EV inventory prediction for 2025: {ev_inventory_2025/1000:.1f} million")
print(f"EV sales prediction for 2025: {ev_sales_2025/1000:.1f} million")
