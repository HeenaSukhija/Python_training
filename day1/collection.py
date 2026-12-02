task=["review","test","deploy"]
task.append("monitor")
task[1]="run test" 
print(task)
print(task[0],len(task))

agent={"name":"Heena","calls":42}

agent["calls"]+=1
print(agent["name"],agent["calls"])
print(agent.get("shift","not assigned"))

      
      