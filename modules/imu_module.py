from config import SIMULATED_VELOCITY

class IMUSimulator:
    def __init__(self):
        self.velocity = SIMULATED_VELOCITY

    def get_velocity(self):
        return self.velocity
