import numpy as np
import matplotlib.pyplot as plt

rr = np.random.normal(0.8,0.05,100)
plt.figure(figsize=(6,3))
plt.plot(rr, marker='o')
plt.title("Heart rate variablility")
plt.xlabel("Beat Number")
plt.ylabel("Interval (seconds)")
plt.grid(alpha=0.3)
plt.show()