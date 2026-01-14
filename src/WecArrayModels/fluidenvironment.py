# FluidEnvironment Class
class FluidEnvironment:
        
        def __init__(self,
                     omega,
                     h,
                     beta):

            # instance variables
            self.omega = omega # float: wave frequency [rad/s]
            self.h = h # float: sea depth [m]
            self.beta = beta # float: incident wave angle measured from positive x-axis [rad]


