import instructor
from pydantic import BaseModel
from openai import OpenAI

class userInfo(BaseModel):
    name:str
    age:int

class UserList(BaseModel):
    users: list[userInfo]

client=instructor.from_openai(OpenAI())

user_info=client.chat.completions.create(
    model="gpt-4o-mini",
    response_model=UserList,
    max_retries=3,
    messages=[{"role":"user","content":"Create 2 Users"}]
)

for userInfo in user_info:
    print(userInfo)



