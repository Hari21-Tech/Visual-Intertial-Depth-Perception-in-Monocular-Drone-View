RATIO_THRESHOLD = 1.15  
FLOW_EMERGENCY_THRESHOLD = 6.0

class DecisionEngine:
    def decide(self, metrics):

        ld = metrics["left_depth"]
        cd = metrics["center_depth"]
        rd = metrics["right_depth"]

        cf = metrics["center_flow"]


        if cf > FLOW_EMERGENCY_THRESHOLD:
            return "EMERGENCY STOP"

        if cd > ld * RATIO_THRESHOLD and cd > rd * RATIO_THRESHOLD:


            if ld < rd:
                return "GO LEFT"
            else:
                return "GO RIGHT"

        return "SAFE"
