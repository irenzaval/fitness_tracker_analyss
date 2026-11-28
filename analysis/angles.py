import numpy as np

def calculate_angle(a, b, c):
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)

    if not np.all(np.isfinite([a, b, c])):
        return float('nan')

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return float('nan')

    cos = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos = np.clip(cos, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos)))