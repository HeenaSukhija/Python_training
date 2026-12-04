from openai import OpenAI
client = OpenAI(
base_url="http://localhost:11434/v1", # Ollama's OpenAI-compatible endpoint
api_key="ollama", # required by the library, ignored by Ollama
)
response = client.chat.completions.create(
model="llama3.2",
messages=[
{"role": "system", "content": "You are a concise assistant."},
{"role": "user", "content": "Explain what a token is in one sentence."},
],
temperature=0.2,
max_tokens=100,
)
print(response.choices[0].message.content)
print(response.usage) # prompt, completion and total tokens