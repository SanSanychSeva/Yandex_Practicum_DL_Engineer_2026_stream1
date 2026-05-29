import numpy as np

def mse(y, y_pred):
    return np.mean((y - y_pred)**2)

def mae(y, y_pred):
    return np.mean(np.abs(y - y_pred))

# Функция Huber с настраиваемым delta
def huber(y_pred, y_true, delta):
    diff = y_pred - y_true
    small = np.abs(diff) <= delta
    sq = 0.5 * diff**2
    lin = delta*(np.abs(diff) - 0.5*delta)
    return np.mean(np.where(small, sq, lin))
