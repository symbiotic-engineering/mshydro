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

    # True if every body in the group is linked to the others, directly or through other bodies in the
    # group. coupled_bodies is a (num_bodies, num_bodies) boolean matrix, False beyond the cut-off.
    def is_connected(self, group, coupled_bodies):
        reached = {group[0]}
        to_visit = [group[0]]
        while to_visit:
            i = to_visit.pop()
            for j in group:
                if j not in reached and coupled_bodies[i, j]:
                    reached.add(j)
                    to_visit.append(j)
        return len(reached) == len(group)

    # Groups of MBE_order bodies whose MBE correction (delta) can be non-zero. If a group is not
    # connected, its correction is exactly zero, so it can be skipped. coupled_bodies=None: no cut-off.
    def generate_list_of_connected_indices(self, MBE_order, num_bodies, coupled_bodies=None):
        groups = self.generate_list_of_indices(MBE_order, num_bodies)
        if coupled_bodies is None:
            return groups
        return [group for group in groups if self.is_connected(group, coupled_bodies)]

    # Groups of MBE_order bodies that must be solved: the connected ones, plus every subgroup of a
    # connected higher-order group (the correction of the larger group subtracts its subgroups, even
    # those that are not connected themselves).
    def generate_list_of_indices_to_solve(self, MBE_order, MBE_max_order, num_bodies, coupled_bodies=None):
        groups = self.generate_list_of_connected_indices(MBE_order, num_bodies, coupled_bodies)
        if coupled_bodies is None:
            return groups
        groups_to_solve = set(groups)
        for higher_order in range(MBE_order+1, MBE_max_order+1):
            for group in self.generate_list_of_connected_indices(higher_order, num_bodies, coupled_bodies):
                groups_to_solve.update(self.generate_combinations_of_indices(group, MBE_order))
        return sorted(groups_to_solve)
