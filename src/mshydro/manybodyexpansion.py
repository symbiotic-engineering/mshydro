import itertools
import numpy as np

class ManyBodyExpansion:
    def __init__(self):
        pass

    # all combinations with MBE_order bodies, where 0<=MBE_order<=MBE_max_order
    def generate_list_of_all_indices(self, MBE_max_order, num_bodies): 
        MBE_orders = np.arange(0,MBE_max_order)+1
        list_of_combinations = []
        for MBE_order in MBE_orders:
            list_of_combinations.extend(self.generate_list_of_indices(MBE_order, num_bodies))
        return list_of_combinations

    # all combinations with MBE_order bodies
    def generate_list_of_indices(self, MBE_order, num_bodies):        
        indices = list(np.arange(0,num_bodies))
        return self.generate_combinations_of_indices(indices, MBE_order)
    
    # all combinations of indices
    def generate_combinations_of_indices(self, indices, MBE_order): 
        return list(itertools.combinations(indices,MBE_order))