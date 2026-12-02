attempts=0

while attempts<5:
    attempts+=1
    if attempts==2:
        continue
    print("Attempt",attempts)
    if attempts==4:
        break
print("done",attempts,"attempts")