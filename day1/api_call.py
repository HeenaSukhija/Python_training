import requests

url="https://api.github.com"
resp=requests.get(url,timeout=10)

print(resp.status_code)
print(resp.json()["current_user_url"])