from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts.chat import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.runnables.base import Runnable


def build_rag_chain(llm: BaseChatModel, retriever: VectorStoreRetriever) -> Runnable:
    """
    Builds a history-aware RAG chain using LangChain.
    """
    retriever_prompt = (
        "Given a chat history and the latest user question, reformulate it into a standalone question. "
        "Do NOT answer, only rewrite if necessary."
    )

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say you don't know. Keep answers concise.\n\n{context}"
    )

    # Prompt for contextual question rewriting
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", retriever_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    # Prompt for answering with context
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    # Create history-aware retriever and QA chain
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # Combine retriever and QA chain into full RAG chain
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


def build_fallback_chain(llm: BaseChatModel) -> Runnable:
    """
    Builds a fallback chain for non-RAG conversations.
    """
    fallback_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Answer the user's questions."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    return fallback_prompt | llm
