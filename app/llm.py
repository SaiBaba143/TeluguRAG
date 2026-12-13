import requests
from app.config import LLM_SERVER_URL


class LLM:

    def generate(self, prompt, temperature=0.2, max_tokens=300):

        response = requests.post(
            f"{LLM_SERVER_URL}/completion",
            json={
                "prompt": prompt,
                "temperature": temperature,
                "repeat_penalty": 1.1,
                "n_predict": max_tokens
            },
            timeout=300
        )

        response.raise_for_status()

        result = response.json()

        return result["content"].strip()
