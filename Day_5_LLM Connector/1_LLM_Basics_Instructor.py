import instructor
from pydantic import BaseModel
from openai import OpenAI

class userInfo(BaseModel):
    name:str
    age:int

client=instructor.from_openai(OpenAI())

user_info=client.chat.completions.create(
    model="gpt-4o-mini",
    response_model=userInfo,
    max_retries=3,
    messages=[{"role":"user","content":"Heena sukhija is 30 years old"}]
)

print(user_info.name)
print(user_info.age)
print(user_info.model_dump)
print(type(user_info))
print(user_info)