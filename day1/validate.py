raw="abc"

try:
    calls=int(raw)
except ValueError:
    print("Please enter whole number")
else:
    print("calls Today:",{calls})
finally:
    print("Validation Finished")