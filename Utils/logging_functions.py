
from datetime import datetime

def get_time_str():
    now = datetime.now()
    date_time = now.strftime("%m_%d_%Y__%H_%M_%S")
    # print("date and time:",date_time)
    return date_time