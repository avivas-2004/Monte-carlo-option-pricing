import numpy as np
from functions import mc_call_antithetic, mc_call, mc_call_control_variate
import time
from pathlib import Path

seed=12345

S_0, r, std, T, N = 100, 0.03, 0.2, 1, 1000000
K=100

sample_size=10
elapsed_plain = np.empty(sample_size)
for i in range(sample_size):
    start_plain = time.perf_counter()
    mc_plain = mc_call(S_0=S_0, K=K, r=r, std=std, T=T, N=N, seed=seed)
    elapsed_plain[i] = time.perf_counter() - start_plain


elapsed_ant = np.empty(sample_size)
for i in range(sample_size):
    start_ant = time.perf_counter()
    mc_ant = mc_call_antithetic(S_0=S_0, K=K, r=r, std=std, T=T, N=N, seed=seed)
    elapsed_ant[i] = time.perf_counter() - start_ant

mc_plain_err = mc_plain[1]
mc_ant_err = mc_ant[1]

var_red = (mc_plain_err/mc_ant_err)**2
print(f'variance reduction factor: {var_red:.4f}')
print(f'Elapsed time for plain Monte Carlo: {elapsed_plain.min():.6f} seconds')
print(f'Elapsed time for antithetic Monte Carlo: {elapsed_ant.min():.6f} seconds', '\n')
print(f'Efficiency for plain Monte Carlo: {1/mc_plain_err**2/elapsed_plain.min():.6f}')
print(f'Efficiency for antithetic Monte Carlo: {1/mc_ant_err**2/elapsed_ant.min():.6f}', '\n')

efficiency_gain = var_red * elapsed_plain.min() / elapsed_ant.min()

elapsed_opt = np.empty(sample_size) 
for i in range(sample_size):
    start_opt = time.perf_counter()
    optional = mc_call_control_variate(S_0=S_0, K=K, r=r, std=std, T=T, N=N, seed=seed)
    elapsed_opt[i] = time.perf_counter() - start_opt

var_red2 = (mc_plain_err/optional[1])**2

print(f'Price using Control Variate: {optional[0]}')
print(f'Variance reduction factor using Control variate: {var_red2:.4f}')
print(f'Efficiency for Control variate: {1/optional[1]**2/min(elapsed_opt)}')
print(f'Control variate efficiency / antithetic efficiency: {1/optional[1]**2/min(elapsed_opt)/(1/mc_ant_err**2/elapsed_ant.min()):.4f}')

out_path = Path(__file__).resolve().parent.parent / 'results' / 'stage4.tex'
with out_path.open('w') as f:
    f.write(f'\\newcommand{{\\fourPricePlain}}{{{mc_plain[0]:.4f}}}\n')
    f.write(f'\\newcommand{{\\fourSePlain}}{{{mc_plain_err:.4f}}}\n')
    f.write(f'\\newcommand{{\\fourTimePlain}}{{{elapsed_plain.min():.4f}}}\n')
    f.write(f'\\newcommand{{\\fourPriceAnti}}{{{mc_ant[0]:.4f}}}\n')
    f.write(f'\\newcommand{{\\fourSeAnti}}{{{mc_ant_err:.4f}}}\n')
    f.write(f'\\newcommand{{\\fourTimeAnti}}{{{elapsed_ant.min():.4f}}}\n')
    f.write(f'\\newcommand{{\\fourFactor}}{{{var_red:.2f}}}\n')
    f.write(f'\\newcommand{{\\fourGain}}{{{efficiency_gain:.2f}}}\n')