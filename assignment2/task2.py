import numpy as np
import matplotlib.pyplot as plt

# Parameter
alpha = 1000 * np.pi

# Frekvensgrid
dw = 1.0               # steg i rad/s (kan göras mindre vid behov)
w = np.arange(-15e3, 15e3, dw)

# Frequency response H(w)
H = (alpha**2) / (alpha + 1j*w)**2

# Plotting
fig, ax = plt.subplots(2, 1, figsize=(10, 8))

# Magnitude
ax[0].plot(w, np.abs(H))
ax[0].set_title("Magnitude Response $|H(\\omega)|$")
ax[0].set_xlabel("$\\omega$ (rad/s)")
ax[0].set_ylabel("$|H(\\omega)|$")
ax[0].grid(True)

# Phase
ax[1].plot(w, np.angle(H))
ax[1].set_title("Phase Response $\\angle H(\\omega)$")
ax[1].set_xlabel("$\\omega$ (rad/s)")
ax[1].set_ylabel("Phase (rad)")
ax[1].grid(True)

plt.tight_layout()
plt.show()

