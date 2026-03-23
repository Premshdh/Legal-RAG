from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm(api_key: str, model_name: str):
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=1
    )
