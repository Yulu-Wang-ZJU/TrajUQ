"""Per-prefix Bernoulli Brier loss from independent counts (Appendix C.2)."""
import numpy as np


def brier(p,failures,count):
    # Mean over individual Bernoulli labels, NOT (p - mean(label))**2.
    r=np.asarray(failures)/np.asarray(count)
    return np.asarray(p)**2-2*np.asarray(p)*r+r
