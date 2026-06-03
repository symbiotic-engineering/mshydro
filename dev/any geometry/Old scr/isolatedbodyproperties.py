# IsolatedBodyProperties Class

from .isolatedbodyproblem import IsolatedBodyProblem

class IsolatedBodyProperties:

    def __init__(self,
                 isolatedbodyproblem:IsolatedBodyProblem,
                 RadiationCharacteristics:dict,
                 DiffractionCharacteristics:dict):
        
        # instance variables
        self.isolatedbodyproblem = isolatedbodyproblem
        self.RadiationCharacteristics = RadiationCharacteristics
        self.DiffractionCharacteristics = DiffractionCharacteristics