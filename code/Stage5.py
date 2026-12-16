from cProfile import label
import numpy as np
import matplotlib.pyplot as plt
from functions import simulate_path, bs_call
from pathlib import Path

seed=12345

S_0, r, std, T, N = 100, 0.03, 0.2, 1, 200000
K=100

m = 12

#Asian Call

paths = simulate_path(S_0=S_0, r=r, std=std, T=T, m=m, N=N, seed=seed)
#check
check = paths[:, -1]
check_payoff = np.maximum(check-K,0)
check_disc = np.exp(-r*T)*check_payoff
check_price = check_disc.mean()
check_error = check_disc.std(ddof=1)/np.sqrt(N)
price_bs = bs_call(S_0=S_0, K=K, r=r, std=std, T=T)

print(f'Check last column: {check_price:.4f} \\pm {check_error:.4f}')
print(f'Exact price: {price_bs:.4f}', '\n')
#end check: price_bs is within 3 s.e. of check_price

A = paths.mean(axis=1)
payoff = np.maximum(A-K, 0)
discounted_payoff = np.exp(-r*T)*payoff

price = discounted_payoff.mean()
error = discounted_payoff.std(ddof=1)/np.sqrt(N)

print(f'Asian call price: {price:.4f}')
print(f'Asian call price error: {error:.4f}', '\n')

#Up-and-out call
B=130
m_arr = np.array([12, 52, 252])
seed_arr = np.array([2342, 387, 12])
price_up = np.empty(len(m_arr))
error_up = np.empty(len(m_arr))
for i, (m, seed) in enumerate(zip(m_arr, seed_arr)):
    paths = simulate_path(S_0=S_0, r=r, std=std, T=T, m=m, N=N, seed=seed)
    alive = paths.max(axis=1) < B
    payoff = alive*np.maximum(paths[:, -1]-K, 0)
    discounted_payoff = np.exp(-r*T)*payoff

    price_up[i] = discounted_payoff.mean()
    error_up[i] = discounted_payoff.std(ddof=1)/np.sqrt(N)

for m, p, e in zip(m_arr, price_up, error_up):
    print(f'Up-and-out call, B={B}, m={m}: {p:.4f} \\pm {e:.4f}')

#Export to LaTeX (macro names cannot contain digits)
m_names = {12: 'Twelve', 52: 'FiftyTwo', 252: 'TwoFiftyTwo'}
out_path = Path(__file__).resolve().parent.parent / 'results' / 'stage5.tex'
with out_path.open('w') as f:
    f.write(f'\\newcommand{{\\fivePriceCheck}}{{{check_price:.4f}}}\n')
    f.write(f'\\newcommand{{\\fiveSeCheck}}{{{check_error:.4f}}}\n')
    f.write(f'\\newcommand{{\\fiveBS}}{{{price_bs:.4f}}}\n')
    f.write(f'\\newcommand{{\\fivePriceAsian}}{{{price:.4f}}}\n')
    f.write(f'\\newcommand{{\\fiveSeAsian}}{{{error:.4f}}}\n')
    for m, p, e in zip(m_arr, price_up, error_up):
        name = m_names[int(m)]
        f.write(f'\\newcommand{{\\fivePriceUp{name}}}{{{p:.4f}}}\n')
        f.write(f'\\newcommand{{\\fiveSeUp{name}}}{{{e:.4f}}}\n')

plt.figure()
plt.errorbar(m_arr, price_up, yerr=error_up, marker = 'o',label = 'Discrete monitoring price')
plt.axhline(3.203, label='Continuous monitoring price', color ='red', linestyle='--')
plt.xscale('log')
plt.title('Up-and-out call, m vs price')
plt.xlabel('m')
plt.ylabel('Price')
plt.legend()
plt.grid()
fig_dir = Path(__file__).resolve().parent.parent / 'figures'
fig_dir.mkdir(exist_ok=True)
plt.savefig(fig_dir / 'barrier.pdf', bbox_inches='tight')
plt.show()