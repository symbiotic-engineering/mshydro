import numpy as np
from scipy.special import hankel2e, hankel1e 

class BesselFunctions:

    def __init__(self):
        raise NotImplementedError("BesselFunctions cannot be instanteated since it only contains static methods.")

    @staticmethod
    def H2e(order, arg):
        return hankel2e(order, arg) * np.exp(-1j * arg)

    @staticmethod
    def H1e(order, arg):
        return hankel1e(order, arg) * np.exp(1j * arg)

    @staticmethod
    def H2eEnvelope(k0Lij):
        return np.sqrt(2/(np.pi*k0Lij))