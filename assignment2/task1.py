import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---
T0 = 5e-3                  # Period [s]
w0 = 2 * np.pi / T0        # Fundamental angular frequency [rad/s]
Nmax = int(np.floor(15000 / w0))   # Maximum n for |n*w0| ≤ 15e3 rad/s

# --- Fourier Series Coefficients ---
n = np.arange(-Nmax, Nmax + 1)
cn = np.zeros_like(n, dtype=complex)
nz = n != 0                                # exclude n=0 to avoid division by zero
cn[nz] = 1j * np.power((-1.0), n[nz]) / (np.pi * n[nz])  # c_n = j(-1)^n / (π n)
# c0 = 0 automatically

# --- Continuous-Time Fourier Transform weights ---
# X(ω) = 2π Σ c_n δ(ω - nω0)
wn = n * w0
Xn = 2 * np.pi * cn                        # impulse weights

# --- Plot Magnitude and Phase Spectrum ---
fig, ax = plt.subplots(2, 1, figsize=(8, 6))
plt.subplots_adjust(hspace=0.4)

# Magnitude spectrum
ax[0].stem(wn, np.abs(Xn), basefmt=" ", linefmt="C1-", markerfmt="C1o")
ax[0].set_title('Magnitude Spectrum |X(ω)|')
ax[0].set_xlabel('ω [rad/s]')
ax[0].set_ylabel('|X(ω)|')
ax[0].grid(True)

# Phase spectrum
ax[1].stem(wn, np.angle(Xn), basefmt=" ", linefmt="C0-", markerfmt="C0o")
ax[1].set_title('Phase Spectrum ∠X(ω)')
ax[1].set_xlabel('ω [rad/s]')
ax[1].set_ylabel('Phase [rad]')
ax[1].grid(True)

plt.show()

# --- Print a few coefficients ---
print(f"Fundamental frequency ω₀ = {w0:.3f} rad/s")
for k in range(-5, 6):
    if k in n:
        i = np.where(n == k)[0][0]
        print(f"n={k:2d}: c_n = {cn[i]:.6f},  2πc_n = {Xn[i]:.6f}")
