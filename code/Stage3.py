import numpy as np
import scipy as scp
import matplotlib.pyplot as plt
from functions import mc_call, bs_call, mc_asset_or_nothing, underlying_asset
from pathlib import Path

S_0, r, std, T= 100, 0.03, 0.2, 1
N_arr = np.array([1e3, 1e4, 1e5, 1e6])
seed_arr = np.array([21543, 2149, 5332, 123])

K=100

p = np.empty(len(N_arr))
C_pos = np.empty(len(N_arr))
p_error = np.empty(len(N_arr))
C_error = np.empty(len(N_arr))
MC_error = np.empty(len(N_arr))

d1 = (np.log(S_0/K) + (r + std**2 / 2) * T)/std/np.sqrt(T)
d2 = d1 - std*np.sqrt(T)

for i, (N, seed) in enumerate(zip(N_arr, seed_arr)):
    S_T = underlying_asset(S_0=S_0, r=r,std=std,T=T, N=int(N), seed=seed)
    p[i], C_pos[i], p_error[i], C_error[i] = mc_asset_or_nothing(S_0=S_0, K=K, r=r,std=std,T=T, N=int(N), seed=seed)
    MC_error[i] = mc_call(S_0=S_0, K=K, r=r, std=std, T=T, N=int(N), seed=seed)[1]

MC_price = C_pos - K*np.exp(-r*T)*p
BS_price = bs_call(S_0=S_0, K=K, r=r, std=std, T=T)

error = np.abs(MC_price-BS_price)

print(f'Monte Carlo prices for K=100: {MC_price}, s.e.: {MC_error}', '\n')
print(f'Exact price: {BS_price:.4f}')
print(f'real error for K=100: {error}')

ref_x = np.geomspace(N_arr[0], N_arr[len(N_arr)-1], 100)
coeffs = np.polyfit(np.log(N_arr), np.log(MC_error), 1)
poly = np.poly1d(coeffs)

# Written before plotting so the table updates even if the plot window stays open.
out_path = Path(__file__).resolve().parent.parent / 'results' / 'stage3.tex'
N_names = {1000: 'Thousand', 10000: 'TenThousand', 100000: 'HundredThousand', 1000000: 'Million'}

with out_path.open('w') as f:
    for i, N in enumerate(N_arr):
        name = N_names[int(N)]
        f.write(f'\\newcommand{{\\threePrice{name}}}{{{MC_price[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\threeSe{name}}}{{{MC_error[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\threeErr{name}}}{{{error[i]:.4f}}}\n')
        f.write(f'\\newcommand{{\\threeRatio{name}}}{{{error[i]/MC_error[i]:.2f}}}\n')
    f.write(f'\\newcommand{{\\threeSlope}}{{{coeffs[0]:.4f}}}\n')

plt.figure()
plt.loglog(N_arr, MC_error, marker = 'o', label='N vs standard error')
plt.scatter(N_arr, error, c='red', label=f'Real Error')
plt.loglog(ref_x, 14/np.sqrt(ref_x), c='green', linestyle='--', label=r'$14/\sqrt{N}$')
plt.plot(N_arr, np.exp(poly(np.log(N_arr))), c='purple', linestyle='--', label=f'ln(s.e.) = {coeffs[1]:.4f} {coeffs[0]:+.4f}ln(N)')
plt.title('Number of paths plotted against standard error in the simulation')
plt.xlabel('Number of paths N')
plt.ylabel('Errors')
plt.legend()
plt.grid()
fig_dir = Path(__file__).resolve().parent.parent / 'figures'
fig_dir.mkdir(exist_ok=True)
plt.savefig(fig_dir / 'convergence.pdf', dpi=200, bbox_inches='tight')
plt.show()
