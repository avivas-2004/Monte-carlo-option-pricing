import numpy as np
import scipy as scp

def underlying_asset(S_0, r, std, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N)
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)
    return S_T

def mc_call(S_0, K, r, std, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N)
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)

    payoff = np.maximum(S_T - K, 0)
    discounted_payoffs = np.exp(-r*T) * payoff
    price = discounted_payoffs.mean()
    error = discounted_payoffs.std(ddof=1)/np.sqrt(N)
    return np.array([price, error])

def bs_call(S_0, K, r, std, T):
    d1 = (np.log(S_0/K) + (r + std**2 / 2) * T)/std/np.sqrt(T)
    d2 = d1 - std*np.sqrt(T)
    C = S_0*scp.stats.norm.cdf(d1) - K*np.exp(-r*T)*scp.stats.norm.cdf(d2)
    return C

def mc_asset_or_nothing(S_0, K, r, std, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N)
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)

    success = S_T > K
    success_arr = S_T*success

    p = success.mean()
    C_pos = np.exp(-r*T)*np.mean(success_arr)
    error_p = success.std(ddof=1)/np.sqrt(len(Z))
    error_C = np.exp(-r*T)*success_arr.std(ddof=1)/np.sqrt(len(Z))
    return p, C_pos, error_p, error_C

def mc_call_antithetic(S_0, K, r, std, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N//2)

    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)
    S_T_neg = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*-Z)

    payoff = np.maximum(S_T - K, 0)
    payoff_neg = np.maximum(S_T_neg-K, 0)
    payoff_avg = (payoff + payoff_neg)/2

    discounted_payoff = np.exp(-r*T) * payoff_avg
    price = discounted_payoff.mean()
    error = np.exp(-r*T) * payoff_avg.std(ddof=1)/np.sqrt(N//2)
    return np.array([price, error])

def mc_call_control_variate(S_0, K, r, std, T, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=N)
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)

    payoffs = np.maximum(S_T - K, 0)
    discounted_payoffs = np.exp(-r*T) * payoffs
    C = np.exp(-r*T)*S_T
    cov_mat = np.cov(discounted_payoffs, C)
    b = cov_mat[0, 1]/ cov_mat[1, 1]
    corrected = discounted_payoffs - b*(C-S_0)
    price = corrected.mean()
    error = corrected.std(ddof=1)/np.sqrt(N)
    return np.array([price, error]) 

def simulate_path(S_0, r, std, T, m, N, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, size=(N,m))
    path_arr = (r-std**2/2)*T/m + std*np.sqrt(T/m)*Z
    path_arr = np.cumsum(path_arr, axis=1)
    return S_0*np.exp(path_arr)