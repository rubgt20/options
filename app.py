
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Optional imports (yfinance, scipy); handle gracefully if missing
try:
    import yfinance as yf
except Exception:
    yf = None

try:
    from scipy.stats import norm
except Exception:
    norm = None

st.set_page_config(page_title="Options on Oil Futures", page_icon="🛢️", layout="wide")
st.title("🛢️ Options on Oil Futures — Replication, RN, and Binomial Convergence (Fixed)")

with st.expander("About this app / What changed"):
    st.markdown(
        """
        This app prices **European options on commodity futures** (e.g., WTI) using:
        1. **One-period replication** with a futures hedge (Δ) and a cash account.
        2. **One-period risk-neutral** valuation (CRR one-step).
        3. **CRR binomial** with *N* steps and a **Black–76** reference price.

        **Fix implemented:** for **futures** underlyings, the CRR risk-neutral probability is
        \\( q = \\frac{1 - d}{u - d} \\) (not \\(\\frac{e^{r\\Delta t}-d}{u-d}\\), which is for spot underlyings).
        With this change, binomial prices converge to Black–76 as N increases.
        """
    )

# -----------------------------
# Utilities
# -----------------------------
def crr_u_d_q_futures(sigma, dt):
    """CRR up/down and RN probability for a futures underlying."""
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    q = (1.0 - d) / (u - d)   # futures: E[F_{t+dt} | t] = F_t under RN
    return u, d, q

def black76_option_on_futures(F0, K, r, sigma, T, option_type="call"):
    """Black (1976) closed-form price for European option on futures."""
    if sigma is None or sigma <= 0 or T <= 0 or F0 <= 0 or K <= 0 or norm is None:
        return float("nan")
    d1 = (math.log(F0 / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    if option_type.lower() == "call":
        return disc * (F0 * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F0 * norm.cdf(-d1))

def binomial_futures_option(F0, K, r, sigma, T, N, option_type="call"):
    """CRR binomial for European option on futures with N steps (correct RN q for futures)."""
    dt = T / N
    u, d, q = crr_u_d_q_futures(sigma, dt)
    disc = math.exp(-r * dt)
    # Terminal futures levels
    F = np.array([F0 * (u ** j) * (d ** (N - j)) for j in range(N + 1)])
    # Terminal payoffs
    if option_type.lower() == "call":
        values = np.maximum(F - K, 0.0)
    else:
        values = np.maximum(K - F, 0.0)
    # Backward induction
    for _ in range(N):
        values = disc * (q * values[1:] + (1 - q) * values[:-1])
    return float(values[0])

def one_period_replication_values(F0, K, r, sigma, T):
    """Compute one-period quantities using futures-style q for display."""
    u, d, q = crr_u_d_q_futures(sigma, T)
    Fu, Fd = F0 * u, F0 * d
    Cu, Cd = max(Fu - K, 0.0), max(Fd - K, 0.0)
    Pu, Pd = max(K - Fu, 0.0), max(K - Fd, 0.0)
    disc = math.exp(-r * T)
    return u, d, q, Fu, Fd, Cu, Cd, Pu, Pd, disc

# -----------------------------
# Inputs
# -----------------------------
colL, colR = st.columns([1.1, 1])

with colL:
    st.subheader("Market Inputs")
    data_source = st.radio("How do you want to set inputs for Futures price and Vol?",
                           ["Fetch from Yahoo Finance", "Manual input"], index=0)

    default_ticker = "CL=F"  # WTI continuous front-month
    ticker = st.text_input("Yahoo Finance ticker (futures contract or continuous):", value=default_ticker)

    T = st.number_input("Maturity (years)", min_value=0.01, max_value=5.0, value=1.0, step=0.25)
    r = st.number_input("Risk-free rate (annual, cont. comp. r)", min_value=-0.05, max_value=0.20, value=0.05, step=0.005)

    vol_mode = st.radio("Volatility (σ)", ["Manual", "Estimate from historical data"], index=0)
    manual_sigma = st.number_input("Manual σ (annualized, e.g., 0.30 = 30%)", min_value=0.001, max_value=3.0, value=0.30, step=0.01)
    hist_window = st.number_input("Historical window (trading days) for σ estimate", min_value=30, max_value=2000, value=252, step=21)

with colR:
    st.subheader("Strike & Steps")
    use_atm = st.checkbox("Use ATM strike (K = Futures)", value=True)
    K_manual = st.number_input("Strike K (ignored if ATM is checked)", min_value=0.01, max_value=10000.0, value=80.0, step=1.0)
    N = st.slider("Binomial steps N", min_value=1, max_value=500, value=100, step=1)

st.divider()

# -----------------------------
# Fetch/Prepare market values
# -----------------------------
F0 = None
sigma = None
fetch_error = ""

if data_source == "Fetch from Yahoo Finance":
    if yf is None:
        fetch_error = "yfinance is not installed. Please `pip install yfinance` or switch to Manual input."
    else:
        try:
            data = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False)
            if data is None or data.empty:
                fetch_error = f"No data returned for ticker '{ticker}'. Try a different futures symbol."
            else:
                F0 = float(data["Close"].dropna().iloc[-1])
                if vol_mode == "Estimate from historical data":
                    rets = np.log(data["Close"].dropna()).diff().dropna()
                    if len(rets) < 30:
                        fetch_error = "Not enough data to estimate volatility. Use Manual σ."
                    else:
                        window = min(int(hist_window), len(rets))
                        sigma = float(rets.tail(window).std() * np.sqrt(252))
        except Exception as e:
            fetch_error = f"Error fetching data for '{ticker}': {e}"

if data_source == "Manual input" or F0 is None:
    default_F0 = 80.0 if F0 is None else F0
    F0 = st.number_input("Futures Price F0 (manual or fallback)", min_value=0.01, max_value=10000.0, value=float(default_F0), step=1.0)

# Sigma resolution
if vol_mode == "Manual" or sigma is None:
    sigma = float(manual_sigma)

# Strike
K = float(F0) if use_atm else float(K_manual)

# Show resolved inputs
st.subheader("Resolved Inputs")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Futures F0", f"{F0:,.4f}")
c2.metric("Strike K", f"{K:,.4f}")
c3.metric("σ (annualized)", f"{sigma:.4f}")
c4.metric("r (cont. comp.)", f"{r:.4f}")
if fetch_error:
    st.warning(fetch_error)

# -----------------------------
# One-Period Pricing — Two Views (Replication vs RN)
# -----------------------------
st.header("One-Period Pricing — Two Views")

u, d, q, Fu, Fd, Cu, Cd, Pu, Pd, disc = one_period_replication_values(F0, K, r, sigma, T)
col_rep, col_rn = st.columns(2)

with col_rep:
    st.subheader("Replication (Δ futures + cash)")
    Delta_c = (Cu - Cd)/(Fu - Fd) if Fu != Fd else 0.0
    Bc_T = Cu - Delta_c*Fu
    Bc_0 = disc * Bc_T
    C0_rep = Bc_0

    Delta_p = (Pu - Pd)/(Fu - Fd) if Fu != Fd else 0.0
    Bp_T = Pu - Delta_p*Fu
    Bp_0 = disc * Bp_T
    P0_rep = Bp_0

    st.metric("Δ (call)", f"{Delta_c:.6f}")
    st.metric("Cash today (call)", f"{Bc_0:.6f}")
    st.metric("Price today (call)", f"{C0_rep:.6f}")
    st.write("---")
    st.metric("Δ (put)", f"{Delta_p:.6f}")
    st.metric("Cash today (put)", f"{Bp_0:.6f}")
    st.metric("Price today (put)", f"{P0_rep:.6f}")

with col_rn:
    st.subheader("Risk-Neutral Valuation")
    C0_rn = disc * (q*Cu + (1-q)*Cd)
    P0_rn = disc * (q*Pu + (1-q)*Pd)
    pi_up, pi_down = disc*q, disc*(1-q)
    st.metric("q (up prob)", f"{q:.6f}")
    st.metric("1−q (down prob)", f"{1-q:.6f}")
    st.metric("π_up", f"{pi_up:.6f}")
    st.metric("π_down", f"{pi_down:.6f}")
    st.write("---")
    st.metric("Price today (call)", f"{C0_rn:.6f}")
    st.metric("Price today (put)", f"{P0_rn:.6f}")

# Parity & method agreement checks
st.caption(
    f"Put-Call Parity (Futures): C0−P0 = e^(−rT)(F0−K) → "
    f"{(C0_rep-P0_rep):.6f} vs {math.exp(-r*T)*(F0-K):.6f}"
)
st.caption(
    f"Method agreement: Call (rep vs RN) {C0_rep:.6f} vs {C0_rn:.6f} · "
    f"Put (rep vs RN) {P0_rep:.6f} vs {P0_rn:.6f}"
)

# -----------------------------
# Binomial convergence vs Black–76
# -----------------------------
st.header("Binomial Convergence (CRR, Futures q) vs Black–76")

N_max = max(N, 50)
Ns = np.arange(1, N_max + 1)
call_prices = np.array([binomial_futures_option(F0, K, r, sigma, T, int(n), "call") for n in Ns])
put_prices  = np.array([binomial_futures_option(F0, K, r, sigma, T, int(n), "put")  for n in Ns])

call_black = black76_option_on_futures(F0, K, r, sigma, T, "call")
put_black  = black76_option_on_futures(F0, K, r, sigma, T, "put")

sample_idx = [1, 2, 3, 5, 10, 25, 50, min(100, N_max), N_max]
conv_df = pd.DataFrame({
    "N": sample_idx,
    "Call_Binomial": [call_prices[i-1] for i in sample_idx],
    "Put_Binomial":  [put_prices[i-1]  for i in sample_idx],
})
conv_df["Call_Black76"] = call_black
conv_df["Put_Black76"]  = put_black

st.subheader("Selected Steps")
st.dataframe(conv_df.round(6), use_container_width=True)

fig1 = plt.figure()
plt.plot(Ns, call_prices, label="Binomial Call (CRR, futures q)")
if not math.isnan(call_black):
    plt.axhline(call_black, linestyle="--", label="Black-76 Call")
plt.xlabel("Number of Steps (N)")
plt.ylabel("Call Price")
plt.title("Convergence of Call Price vs Steps")
plt.legend()
st.pyplot(fig1)

fig2 = plt.figure()
plt.plot(Ns, put_prices, label="Binomial Put (CRR, futures q)")
if not math.isnan(put_black):
    plt.axhline(put_black, linestyle="--", label="Black-76 Put")
plt.xlabel("Number of Steps (N)")
plt.ylabel("Put Price")
plt.title("Convergence of Put Price vs Steps")
plt.legend()
st.pyplot(fig2)

st.subheader("Current-Step Prices")
colA, colB, colC, colD = st.columns(4)
colA.metric(f"Binomial Call (N={N})", f"{binomial_futures_option(F0, K, r, sigma, T, N, 'call'):.6f}")
colB.metric(f"Binomial Put (N={N})",  f"{binomial_futures_option(F0, K, r, sigma, T, N, 'put'):.6f}")
colC.metric("Black-76 Call", f"{call_black:.6f}" if not math.isnan(call_black) else "n/a")
colD.metric("Black-76 Put",  f"{put_black:.6f}" if not math.isnan(put_black) else "n/a")

st.caption("With the futures-correct risk-neutral probability, binomial prices converge to Black–76 as N increases.")
