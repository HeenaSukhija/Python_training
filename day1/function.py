def average_handle_time(total_second,calls):
    if calls==0:
        return 0
    return round(total_second/calls/60,1)

print(average_handle_time(5400,12))
print(average_handle_time(0,0))

def great(name,greeting="Hello"):
    return f"{greeting},{name}"

print(great("Heena"))
print(great("Heena",greeting="welcome"))