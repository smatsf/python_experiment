import numpy as np
import matplotlib.pyplot as plt

image =np.random.randint(0,255,(256,256))

plt.imshow(image,cmap="gray")
plt.title("DICM Medical Image (Simulated)")
plt.axis("off")
plt.show()