from __future__ import annotations

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

MODEL_NAME = "gemini-3.8-flash"

SYSTEM_RULES = (
    "You are helping a computer science student with a data science project on KenPom college "
    "basketball ratings. Only use the numbers in the summary you are given. If something is not in "
    "the summary, say you can't tell. Keep it short, plain language, no more than 150 words."
)

TASKS = {
    "cleaning": {
        "title": "Cleaning decisions",
        "template": (
            SYSTEM_RULES + "\n\nHere is a summary of the dataset:\n{summary}\n\n"
            "Task: look at the missing values and the seasons I plan to drop. Is my cleaning plan "
            "reasonable? Name one risk I might be missing. Plan: {plan}"
        ),
    },
    "stats": {
        "title": "Statistical test",
        "template": (
            SYSTEM_RULES + "\n\nHere is a summary of the dataset:\n{summary}\n\n"
            "Task: I ran this test and got these results: {plan}\n"
            "Is a Welch t-test a good choice here? What does the result mean in plain words, and "
            "what is one limitation?"
        ),
    },
    "models": {
        "title": "Model choice",
        "template": (
            SYSTEM_RULES + "\n\nHere is a summary of the dataset:\n{summary}\n\n"
            "Task: I trained these models to predict if a team makes the NCAA tournament. Results: {plan}\n"
            "Which model would you trust more and why? Is there any sign of a problem like leakage or "
            "misleading accuracy?"
        ),
    },
}


def get_api_key() -> str | None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        try:  
            import streamlit as st
            key = st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            key = None
    return key


def get_llm(api_key: str | None = None):
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = api_key or get_api_key()
    if not key:
        raise RuntimeError("No GOOGLE_API_KEY found. Add it to a .env file or your environment.")
    return ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.1, google_api_key=key)


def build_prompt(task: str) -> PromptTemplate:
    return PromptTemplate.from_template(TASKS[task]["template"])


def render_prompt(task: str, summary: str, plan: str) -> str:
    return build_prompt(task).format(summary=summary, plan=plan)


def run_task(llm, task: str, summary: str, plan: str) -> str:
    chain = build_prompt(task) | llm | StrOutputParser()
    return chain.invoke({"summary": summary, "plan": plan})
