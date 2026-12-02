## wait_minutes=10
wait_minute=input("enter priority:")
wait_minutes=int(wait_minute)
is_premium=True

if wait_minutes>10:
    priority="High"
elif wait_minutes>5 or is_premium:
    priority="Medium"
else:
    priority="low"

print("priority:",priority)
