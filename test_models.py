"""
Try several NVIDIA-hosted models with a short timeout.
Goal: find ONE that actually responds, so we can use it for the project.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

# Models to try — mix of sizes and providers, most likely to be available
candidates = [
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "deepseek-ai/deepseek-v4.1-flash",
    "meta/llama-3.2-11b-vision-instruct",
    "nvidia/nemotron-3.5-bolt-e4b",
    "ibm/granite-3.0-8b-instruct",
    "mistralai/mistral-large-2-instruct",
]

for model in candidates:
    print(f"Trying {model}... ", end="", flush=True)
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi in 5 words."}],
            max_tokens=20,
            timeout=15,  # 15 seconds max — skip if slow
        )
        print(f"✅ {r.choices[0].message.content}")
    except Exception as e:
        # Just the error type, not the full stack trace
        print(f"❌ {type(e).__name__}")
