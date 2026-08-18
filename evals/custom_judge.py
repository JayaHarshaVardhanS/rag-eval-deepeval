from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM


class GeminiJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            temperature=0,
        )

    def load_model(self):
        return self.model

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        llm = self.load_model()

        if schema is not None:
            llm = llm.with_structured_output(
                schema,
                method="json_mode",
            )

        return llm.invoke(prompt)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        llm = self.load_model()

        if schema is not None:
            llm = llm.with_structured_output(
                schema,
                method="json_mode",
            )

        return await llm.ainvoke(prompt)

    def get_model_name(self):
        return "Gemini 3.5 Flash"


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
        )

    def load_model(self):
        return self.model

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        llm = self.load_model()

        if schema is not None:
            llm = llm.with_structured_output(
                schema,
                method="json_schema",
            )

        return llm.invoke(prompt)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ):
        llm = self.load_model()

        if schema is not None:
            llm = llm.with_structured_output(
                schema,
                method="json_schema",
            )

        return await llm.ainvoke(prompt)

    def get_model_name(self):
        return "openai/gpt-oss-120b"