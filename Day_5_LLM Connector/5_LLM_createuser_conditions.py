from pydantic import BaseModel
import instructor
from openai import OpenAI

class user(BaseModel):
    name:str
    age:str

client=instructor.from_openai(OpenAI())

users=client.chat.completions.create_iterable(
    model="gpt-4o-mini",
    messages=[{"role":"user","content":"create 3 user with maxican names and keep the age between 30 to 50"}],
    response_model=user
)

for user in users:
    print(user)
