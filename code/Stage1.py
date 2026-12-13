import numpy as np
from functions import mc_call
from pathlib import Path

out_path = Path(__file__).resolve().parent.parent / 'results' / 'stage1.tex'

S_0 = 100
K = 100
r = 0.03
std = 0.2
T = 1
N = 100000

seeds = np.array([14235, 865908, 342, 12, 9785])
results =  np.empty((len(seeds), 2))

for i, seed in enumerate(seeds):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N)
    x = mc_call(S_0=S_0, K=K, r=r, std=std, T=T, Z=Z, N=N)
    results[i] = x
    print(f'Price: {x[0]:.4f} ± {x[1]:.4f}')
print(f'Price spread: {np.std(results[:, 0], ddof=1):.4f}')

with out_path. open('w') as f:
    for name, seed, (p, se) in zip('ABCDE', seeds, results):
        f.write(f'\\newcommand{{\\seed{name}}}{{{seed}}}\n')
        f.write(f'\\newcommand{{\\price{name}}}{{{p:.4f}}}\n')
        f.write(f'\\newcommand{{\\se{name}}}{{{se:.4f}}}\n')
    f.write(f'\\newcommand{{\\priceSpread}}{{{np.std(results[:, 0], ddof=1):.4f}}}\n')