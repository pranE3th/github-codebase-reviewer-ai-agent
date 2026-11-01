import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
print(f"Key found: {bool(api_key)}")
print(f"Key starts with: {api_key[:10]}..." if api_key else "NO KEY")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)

print("Sending request...")

try:
    completion = client.chat.completions.create(
        model="nvidia/llama-3.1-nemotron-70b-instruct",
        messages=[{"role": "user", "content": "Say hello in one sentence."}],
        max_tokens=50,
        stream=False,
    )
    print("Response received!")
    print("Full response:", completion)
    print("Answer:", completion.choices[0].message.content)
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
