import os
from urllib import response
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class LLM:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    def generate(self, prompt, temperature=0.2, max_tokens=1200):
        print(f"[LLM] Input characters: {len(prompt)}")
        print(f"[LLM] Model: {self.model}")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        if response.usage:
            print(
                f"[LLM] Prompt tokens: {response.usage.prompt_tokens}, "
                f"Completion tokens: {response.usage.completion_tokens}, "
                f"Total tokens: {response.usage.total_tokens}"
            )
        choice = response.choices[0]
        answer = choice.message.content
        if answer is None or not answer.strip():
            raise RuntimeError(
                f"LLM returned an empty response. "
                f"finish_reason={choice.finish_reason}, model={self.model}"
            )
        return answer.strip()


if __name__ == "__main__":
    llm = LLM()
    print(llm.generate("Write a short poem about the beauty of nature."))
