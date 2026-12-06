import numpy as np


def softmax_stable(x):
    shifted = x - np.max(x)
    e = np.exp(shifted)
    return e / np.sum(e)


if __name__ == "__main__":
    print(softmax_stable(np.array([1000.0, 1001.0, 1002.0])))
    print(softmax_stable(np.array([0.0, 1.0, 2.0])))