name=input("Agent name: ")
calls=int(input("Calls handled: "))
target=40

if calls>=target:
    print(f"Great Job ,{name}! Target met.")
else:
    print(f"{name},{target-calls} calls to go")
    