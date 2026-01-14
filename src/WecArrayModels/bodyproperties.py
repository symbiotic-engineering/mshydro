# BodyProperties Class
class BodyProperties:

    def __init__(self,
                 cm_list,
                 rot_cen_list,
                 dof_list,
                 name_list):
        
        # instance variables
        self.cm_list = cm_list #list: list of center of mass of each WEC [m] (i.e. [[0,0,0],[0,1,2]])
        self.rot_cen_list = rot_cen_list #list: list of rotation center [X,Y,Z] of each WEC [m] (i.e. [[0,0,0],[0,1,2]])
        self.dof_list = dof_list #list: list of lists of degrees of freedom for each WEC (i.e. [['Heave', 'Surge'], ['Pitch']])
        self.name_list = name_list #list: list of names for each WEC (these do not need to be unique i.e. [['body_1'], ['body_1'], ['body_2']])
    

