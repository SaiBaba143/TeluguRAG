
import os
import json
from dotenv import load_dotenv
from urllib.request import Request, urlopen

load_dotenv()

class LLM:
    def __init__(self):
        self.api_key = os.environ["GROQ_API_KEY"]
        self.base_url = "https://api.groq.com/openai/v1"

        # Select an active model from Groq's model catalogue.
        self.model = os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        )

    def generate(self, prompt, temperature=0.2, max_tokens=300):
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        request = Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with urlopen(request) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["choices"][0]["message"]["content"]

if __name__ == "__main__":
    llm = LLM()
    prompt = "Write a short poem about the beauty of nature."
    response = llm.generate(prompt)
    print(response)
