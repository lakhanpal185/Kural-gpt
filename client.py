import requests

response=requests.post(
    "http://localhost:8000/explanation/invoke",
    json={'input':
          {'content':"my best friend"}
    }
)

print(response.content)