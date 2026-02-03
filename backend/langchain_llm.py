from langchain.chat_models import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

class LLMProvider:
    def __init__(self, provider="local", openai_key=None):
        self.provider = provider
        self.openai_key = openai_key
        self.llm = self._init_llm()

    def _init_llm(self):
        if self.provider == "openai" and self.openai_key:
            return ChatOpenAI(openai_api_key=self.openai_key, temperature=0)
        elif self.provider == "hf":
            pipe = pipeline("text-generation", model="google/flan-t5-small")
            return HuggingFacePipeline(pipeline=pipe)
        else:
            # local offline placeholder
            return None

    def generate(self, prompt):
        if self.llm:
            return self.llm(prompt)
        else:
            return "OFFLINE MODE: " + prompt
