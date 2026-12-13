import numpy as np
import scipy as scp

def underlying_asset(S_0, r, std, T, Z):
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)
    return S_T

def mc_call(S_0, K, r, std, T, Z, N):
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

def mc_asset_or_nothing(S_0, K, r, std, T, Z):
    S_T = S_0 *  np.exp((r - std**2 / 2)*T + std*np.sqrt(T)*Z)
    success = S_T > K
    success_arr = S_T*success
    p = success.mean()
    C_pos = np.exp(-r*T)*np.mean(success_arr)
    error_p = success.std(ddof=1)/np.sqrt(len(Z))
    error_C = np.exp(-r*T)*success_arr.std(ddof=1)/np.sqrt(len(Z))
    return p, C_pos, error_p, error_C

#def mc_call_antithetic(S_0, K, r, std, T, Z, N):
#    S_T = underlying_asset(S_0=S_0, r=r, std=std, T=T,Z=Z)
#    d1 = (np.log(S_0/K) + (r + std**2 / 2) * T)/std/np.sqrt(T)
#    d2 = d1 - std*np.sqrt(T)
#    f = np.exp(r*T)*S_0*scp.stats.norm.cdf(d1) - K*scp.stats.norm.cdf(d2)
#    f_neg = 
