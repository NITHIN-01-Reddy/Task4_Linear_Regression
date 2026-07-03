import os
import numpy as np
import matplotlib.pyplot as plt


def plot_sigmoid():

    os.makedirs("images", exist_ok=True)

    x = np.linspace(-10, 10, 200)

    y = 1 / (1 + np.exp(-x))

    plt.figure(figsize=(7,5))

    plt.plot(x, y)

    plt.title("Sigmoid Function")

    plt.xlabel("x")

    plt.ylabel("σ(x)")

    plt.grid()

    plt.savefig(
        "images/sigmoid_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSigmoid Curve Saved.")