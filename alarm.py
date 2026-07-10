import time
import winsound

from config import (
    ALARM_INTERVAL,
    ALARM_FREQUENCY,
    ALARM_DURATION
)

# ----------------------------------
# Alarm Controller
# ----------------------------------

class Alarm:

    def __init__(self):

        self.last_alarm_time = 0

    def play(self):
        
        current_time = time.time()

        if current_time - self.last_alarm_time >= ALARM_INTERVAL:

            winsound.Beep(
                ALARM_FREQUENCY,
                ALARM_DURATION
            )

            self.last_alarm_time = current_time