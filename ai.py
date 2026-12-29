"""
LLM client config — shared across the project.
Uses NVIDIA's free API with nemotron-3.5-bolt.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    timeout=30,
)

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


# Quick test — only runs if you execute this file directly
if __name__ == "__main__":
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": input()}],
        max_tokens=50,
    )
    print(reply.choices[0].message.content)
