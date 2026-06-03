# ArrayLayout Class
class ArrayLayout:

    def __init__(self,
                 X,
                 Y,
                 gamma):
        
        # instance variables
        self.X = X # numpy.ndarray: x coordinates of the center of each WEC [m]
        self.Y = Y # numpy.ndarray: y coordinates of the center of each WEC [m]
        self.gamma = gamma # numpy.ndarray: incident wave angle [rad]
