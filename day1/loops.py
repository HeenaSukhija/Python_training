channels=["voice","chat","email"]

for channel in channels:
    print("Checking:",channel)

for n in range(1,4):
    print("round:",n)

for i, ch in enumerate(channels,start=1):
    print(i,ch.upper())