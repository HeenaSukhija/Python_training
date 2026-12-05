from pydantic import BaseModel
import instructor
from openai import OpenAI

class user(BaseModel):
    name:str
    age:str

client=instructor.from_openai(OpenAI())

users=client.chat.completions.create_iterable(
    model="gpt-4o-mini",
    messages=[{"role":"user","content":"create 3 user"}],
    response_model=user
)

for user in users:
    print(user)
