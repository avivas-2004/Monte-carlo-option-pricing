import numpy as np
import scipy as scp
from functions import mc_call, bs_call, mc_asset_or_nothing, underlying_asset
from pathlib import Path

out_path = Path(__file__).resolve().parent.parent / 'results' / 'stage2.tex'

seed = 12345

S_0 = 100
r = 0.03
std = 0.2
T = 1
N = 100000

K_arr = np.array([100, 80, 120])
rng = np.random.default_rng(seed)
Z = rng.normal(0, 1, size=N)
p = np.empty(len(K_arr))
C_pos = np.empty(len(K_arr))
error_p = np.empty(len(K_arr))
error_C = np.empty(len(K_arr))
error_MC = np.empty(len(K_arr))

S_T = underlying_asset(S_0=S_0, r=r,std=std,T=T, Z=Z)
d1 = (np.log(S_0/K_arr) + (r + std**2 / 2) * T)/std/np.sqrt(T)
d2 = d1 - std*np.sqrt(T)

for i, K in enumerate(K_arr):
    p[i], C_pos[i], error_p[i], error_C[i] = mc_asset_or_nothing(S_0=S_0, K=K, r=r,std=std,T=T, Z=Z)
    error_MC[i] = mc_call(S_0=S_0, K=K, r=r, std=std, T=T, Z=Z, N=N)[1]
print(f'Probabilities that S_T>K using Monte Carlo: {p}')
print(f'N(d2) calculated from the exact formula: {scp.stats.norm.cdf(d2)}', '\n')

print(f'Positive component of the payoff calculated using Monte Carlo: {C_pos}')
print(f'S_0*N(d_1) using the exact formula: {S_0*scp.stats.norm.cdf(d1)}','\n')

MC_price = C_pos - K_arr*np.exp(-r*T)*p

BS_price = bs_call(S_0=S_0, K=K_arr, r=r, std=std, T=T)
print(f'Exact price of the call using Black-Scholes: {BS_price}', '\n')

z_score = (MC_price-BS_price)/error_MC

print(f'z-score: {z_score}')

# LaTeX macro names can't contain digits, so each strike gets a spelled-out name.
K_names = {80: 'Eighty', 100: 'Hundred', 120: 'OneTwenty'}
N_d2 = scp.stats.norm.cdf(d2)

with out_path.open('w') as f:
    for i, K in enumerate(K_arr):
        name = K_names[K]
        f.write(f'\\newcommand{{\\twoP{name}}}{{{p[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\twoNdTwo{name}}}{{{N_d2[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\twoPrice{name}}}{{{MC_price[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\twoSe{name}}}{{{error_MC[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\twoBS{name}}}{{{BS_price[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\twoZ{name}}}{{{z_score[i]:.2f}}}\n')