
import numpy as np
import matplotlib.pyplot as plt

# ============================
#   SIGNALDATA (sågtand)
# ============================

T0 = 5e-3                        # period [s]
w0 = 2 * np.pi / T0              # grundfrekvens = 400π rad/s

# Vi måste ha minst upp till |n| = 20 för syntesen
Nmax = 20
n = np.arange(-Nmax, Nmax + 1)
wn = n * w0

# Fouriertransformen för sågtanden:
#   X(nω0) = 2j (-1)^n / n , n ≠ 0
Xn = np.zeros_like(wn, dtype=complex)
mask = n != 0
sign = np.where(n[mask] % 2 == 0, 1, -1)     # (-1)^n
Xn[mask] = 2j * sign / n[mask]

# ============================
#   SYSTEMETS H(ω)
# ============================

alpha = 1000 * np.pi
Hn = alpha**2 / (alpha + 1j * wn)**2

# ============================
#   OUTPUTSPEKTRUM Y(ω)
# ============================

Yn = Hn * Xn

# ============================
#   TASK 3b: y(t)-syntes
# ============================

# tidsvektor: 0–15 ms
t = np.linspace(0, 15e-3, 2000)

def synthesize_y(N, n, wn, Yn, t):
    """y_N(t) = (1/2π) * sum_{|n|<=N} Y(nω0) e^{jnω0 t}"""
    mask = np.abs(n) <= N
    wn_sel = wn[mask]
    Yn_sel = Yn[mask]

    exp_mat = np.exp(1j * np.outer(wn_sel, t))
    y = (1/(2*np.pi)) * (Yn_sel @ exp_mat)

    imag_max = np.max(np.abs(np.imag(y)))
    print(f"N={N}: max imaginary part = {imag_max:.2e}")

    return np.real(y)

N_values = [1, 2, 10, 20]
ys = [synthesize_y(N, n, wn, Yn, t) for N in N_values]

# ============================
#   PLOT
# ============================

plt.figure(figsize=(9,5))
for yN, N in zip(ys, N_values):
    plt.plot(t * 1000, yN, label=f"N = {N}")

plt.xlabel("t [ms]")
plt.ylabel("y(t)")
plt.title("Output signal y(t) for N = 1, 2, 10, 20")
plt.legend()
plt.grid(True)
plt.show()
