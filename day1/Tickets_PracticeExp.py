tickets=[
    {"id":101,"wait":12,"premium":False},
    {"id":102,"wait":3,"premium":True},
    {"id":103,"wait":2,"premium":False}
]

def trigde(tickets):
    if(tickets["wait"]>10):
        return "High"
    elif(tickets["premium"]):
        return "Medium"
    else:
        return "Low"
    
count={}
for t in tickets:
    level=trigde(t)
    count[level]=count.get(level,0)+1
    print(f"Ticket:{t['id']},{level}")

print("summary: ",count)
