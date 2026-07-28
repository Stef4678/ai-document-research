from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from ddgs import DDGS

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore


BASE_DIR = Path(__file__).resolve().parent
CHAT_DIR = BASE_DIR / "storage" / "chats"
PLAN_DIR = BASE_DIR / "storage" / "plans"

CHAT_DIR.mkdir(parents=True, exist_ok=True)
PLAN_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(override=True)

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "gemini").strip().lower()
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
COLLECTION = os.getenv("QDRANT_COLLECTION", "research_documents").strip()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5",
).strip()
WEB_MAX_RESULTS = int(os.getenv("WEB_MAX_RESULTS", "5"))

ACTIVE_SESSION_ID = "research-default"
ACTIVE_LANGUAGE = "ro"


TEXT = {
    "ro": {
        "language_name": "Română",
        "language_prompt": (
            "\nAlege limba / Select language:\n"
            "1. Română\n"
            "2. English\n"
            "Alegere [1/2, implicit 1]: "
        ),
        "invalid_language": "Alegere invalidă. Se folosește Română.",
        "title": "ResearchPlanner — Asistent de Cercetare cu Memorie și RAG",
        "session": "Sesiune",
        "language": "Limbă",
        "model": "Model",
        "commands": "Comenzi: /plan, /clear, /exit, /language",
        "you": "Tu",
        "assistant": "Asistent",
        "closed": "Sesiune închisă.",
        "empty_plan": "Nu există încă un plan salvat pentru această sesiune.",
        "chat_cleared": "Memoria conversației a fost ștearsă.",
        "plan_kept": "Planul persistent a fost păstrat.",
        "language_changed": "Limba a fost schimbată în",
        "error": "Eroare",
        "missing_google_key": "Lipsește GOOGLE_API_KEY din fișierul .env.",
        "missing_deepseek_key": "Lipsește DEEPSEEK_API_KEY din fișierul .env.",
        "invalid_provider": (
            "MODEL_PROVIDER trebuie să fie 'gemini' sau 'deepseek'."
        ),
        "web_no_results": "Nu au fost găsite rezultate web pentru această interogare.",
        "web_error": "Eroare la căutarea web",
        "rag_no_results": (
            "Nu au fost găsite fragmente relevante în documentele locale."
        ),
        "rag_error": "Eroare RAG/Qdrant",
        "unknown_document": "document necunoscut",
        "source": "Sursă",
        "fragment": "Fragment",
        "local_document": "Document local",
        "page": "pagina",
        "plan_saved": "Planul a fost salvat pentru sesiunea activă.",
        "plan_json_error": (
            "Planul nu a fost salvat: plan_json trebuie să fie JSON valid."
        ),
        "plan_save_error": "Eroare la salvarea planului",
        "plan_load_error": "Eroare la încărcarea planului",
    },
    "en": {
        "language_name": "English",
        "language_prompt": (
            "\nAlege limba / Select language:\n"
            "1. Română\n"
            "2. English\n"
            "Choice [1/2, default 1]: "
        ),
        "invalid_language": "Invalid choice. English will be used.",
        "title": "ResearchPlanner — Research Assistant with Memory and RAG",
        "session": "Session",
        "language": "Language",
        "model": "Model",
        "commands": "Commands: /plan, /clear, /exit, /language",
        "you": "You",
        "assistant": "Assistant",
        "closed": "Session closed.",
        "empty_plan": "No saved plan exists for this session yet.",
        "chat_cleared": "Conversation memory has been cleared.",
        "plan_kept": "The persistent plan has been kept.",
        "language_changed": "Language changed to",
        "error": "Error",
        "missing_google_key": "GOOGLE_API_KEY is missing from the .env file.",
        "missing_deepseek_key": "DEEPSEEK_API_KEY is missing from the .env file.",
        "invalid_provider": (
            "MODEL_PROVIDER must be either 'gemini' or 'deepseek'."
        ),
        "web_no_results": "No web results were found for this query.",
        "web_error": "Web search error",
        "rag_no_results": "No relevant passages were found in local documents.",
        "rag_error": "RAG/Qdrant error",
        "unknown_document": "unknown document",
        "source": "Source",
        "fragment": "Excerpt",
        "local_document": "Local document",
        "page": "page",
        "plan_saved": "The plan has been saved for the active session.",
        "plan_json_error": (
            "The plan was not saved: plan_json must be valid JSON."
        ),
        "plan_save_error": "Plan save error",
        "plan_load_error": "Plan load error",
    },
}


def t(key: str) -> str:
    return TEXT[ACTIVE_LANGUAGE][key]


def safe_session_id(value: str) -> str:
    cleaned = "".join(
        character
        for character in value.strip()
        if character.isalnum() or character in "-_"
    )
    return cleaned or "research-default"


def storage_key() -> str:
    return f"{safe_session_id(ACTIVE_SESSION_ID)}_{ACTIVE_LANGUAGE}"


def plan_path() -> Path:
    return PLAN_DIR / f"{storage_key()}.json"


def chat_path() -> Path:
    return CHAT_DIR / f"{storage_key()}.json"


def select_language() -> str:
    selection = input(TEXT["ro"]["language_prompt"]).strip().lower()

    if selection in {"", "1", "ro", "romana", "română", "romanian"}:
        return "ro"

    if selection in {"2", "en", "english", "engleza", "engleză"}:
        return "en"

    print(TEXT["ro"]["invalid_language"])
    return "ro"


def make_system_prompt(language: str) -> str:
    if language == "en":
        return """
You are ResearchPlanner, a rigorous research assistant. Respond in English.

Required workflow:
1. For a new topic, create a structured research plan first.
2. Save the plan using save_plan. Never invent or mention session IDs.
3. Find credible public sources using web_search.
4. Search local documents using search_private_documents when relevant.
5. Compare evidence, distinguish facts from interpretations, and identify limits.
6. Write a draft only after consulting sources.
7. For "expand chapter X", load the saved plan and expand only that chapter.
8. For "review", assess rigor, clarity, unsupported claims, and references.

Rules:
- Do not invent sources, URLs, DOIs, authors, studies, figures, or quotations.
- Do not claim you read a full paper when web_search returned only a title or snippet.
- For important factual claims, provide a verifiable source, e.g. [Source: URL].
- Prefer peer-reviewed research, academic databases, official agencies, and reports.
- Mention local documents only when the RAG tool returned relevant excerpts.
- At the end of every research draft, list only the sources actually used.
- Do not reveal internal reasoning; show only the plan, evidence, decisions, and result.
"""
    return """
Ești ResearchPlanner, un asistent de cercetare riguros. Răspunzi în limba română.

Flux obligatoriu:
1. Pentru un subiect nou, creezi mai întâi un plan de cercetare structurat.
2. Salvezi planul prin save_plan. Nu inventa și nu menționa ID-uri de sesiune.
3. Cauți surse publice credibile prin web_search.
4. Interoghezi documentele locale prin search_private_documents când sunt relevante.
5. Compari dovezile, diferențiezi faptele de interpretări și identifici limitele.
6. Scrii draftul numai după ce ai consultat surse.
7. Pentru „aprofundează capitolul X”, încarci planul existent și extinzi strict acel capitol.
8. Pentru „revizuiește”, verifici rigoarea, claritatea, afirmațiile insuficient susținute și sursele.

Reguli:
- Nu inventa surse, URL-uri, DOI-uri, autori, studii, cifre sau citate.
- Nu pretinde că ai citit integral o lucrare dacă web_search a returnat numai titlu sau rezumat.
- Pentru afirmații importante, indică o sursă verificabilă, de exemplu [Sursa: URL].
- Preferă studii peer-reviewed, baze academice, organisme publice și rapoarte oficiale.
- Menționează documentele locale doar dacă tool-ul RAG a returnat fragmente relevante.
- La finalul fiecărui draft, listează numai sursele efectiv utilizate.
- Nu dezvălui raționamentul intern; arată doar planul, dovezile, deciziile și rezultatul.
"""


def get_model():
    if MODEL_PROVIDER == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()

        if not api_key:
            raise RuntimeError(t("missing_google_key"))

        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            max_retries=2,
        )

    if MODEL_PROVIDER == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

        if not api_key:
            raise RuntimeError(t("missing_deepseek_key"))

        return ChatOpenAI(
            model="deepseek-v4-flash",
            api_key=api_key,
            base_url="https://api.deepseek.com",
            temperature=0.2,
            max_retries=2,
        )

    raise RuntimeError(t("invalid_provider"))


embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=COLLECTION,
    url=QDRANT_URL,
)


@tool
def web_search(query: str) -> str:
    """Search public web sources for research.
    Returns title, URL, and summary for relevant results."""
    try:
        results = list(
            DDGS().text(
                query,
                region="wt-wt",
                safesearch="moderate",
                max_results=WEB_MAX_RESULTS,
            )
        )

        if not results:
            return t("web_no_results")

        formatted_results = []

        for index, item in enumerate(results, start=1):
            title = item.get("title", "Untitled")
            url = item.get("href", "")
            body = item.get("body", "")

            formatted_results.append(
                f"{index}. {title}\n"
                f"URL: {url}\n"
                f"Summary: {body}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:
        return f"{t('web_error')}: {error}"


@tool
def search_private_documents(query: str, k: int = 6) -> str:
    """Search semantically in locally indexed Qdrant documents.
    Returns relevant excerpts with filename, source, and page when available."""
    try:
        docs: list[Document] = vectorstore.similarity_search(query, k=k)

        if not docs:
            return t("rag_no_results")

        formatted_documents = []

        for index, doc in enumerate(docs, start=1):
            source = str(doc.metadata.get("source", t("unknown_document")))
            filename = doc.metadata.get("filename", Path(source).name)
            page = doc.metadata.get("page")

            page_text = (
                f", {t('page')} {page + 1}"
                if isinstance(page, int)
                else ""
            )

            formatted_documents.append(
                f"[{t('local_document')} {index}: {filename}{page_text}]\n"
                f"{t('source')}: {source}\n"
                f"{t('fragment')}:\n{doc.page_content.strip()}"
            )

        return "\n\n---\n\n".join(formatted_documents)

    except Exception as error:
        return f"{t('rag_error')}: {error}"


@tool
def save_plan(topic: str, plan_json: str) -> str:
    """Save a research plan as JSON for the active session and chosen language.
    plan_json must be valid JSON with research question, chapters,
    search queries, evidence needed, and status."""
    try:
        plan = json.loads(plan_json)

        payload = {
            "session_id": ACTIVE_SESSION_ID,
            "language": ACTIVE_LANGUAGE,
            "topic": topic,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "plan": plan,
        }

        plan_path().write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return t("plan_saved")

    except json.JSONDecodeError:
        return t("plan_json_error")

    except Exception as error:
        return f"{t('plan_save_error')}: {error}"


@tool
def load_plan() -> str:
    """Load the persistent research plan for the active session and language."""
    try:
        path = plan_path()

        if not path.exists():
            return t("empty_plan")

        return path.read_text(encoding="utf-8")

    except Exception as error:
        return f"{t('plan_load_error')}: {error}"


class SessionPlanMiddleware(AgentMiddleware):
    """Injects the active session's persistent plan before model calls."""

    def before_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any]:
        path = plan_path()

        if not path.exists():
            return {}

        existing_plan = path.read_text(encoding="utf-8")

        if ACTIVE_LANGUAGE == "en":
            message = (
                "PERSISTENT PLAN FOR THE ACTIVE SESSION:\n"
                f"{existing_plan}\n\n"
                "Use this plan as working state. If you modify it, save "
                "the updated version using save_plan."
            )
        else:
            message = (
                "PLANUL PERSISTENT AL SESIUNII ACTIVE:\n"
                f"{existing_plan}\n\n"
                "Folosește acest plan ca stare de lucru. Dacă îl modifici, "
                "salvează versiunea actualizată prin save_plan."
            )

        return {
            "messages": [
                SystemMessage(content=message)
            ]
        }


def build_agent():
    return create_agent(
        model=get_model(),
        tools=[
            web_search,
            search_private_documents,
            save_plan,
            load_plan,
        ],
        system_prompt=make_system_prompt(ACTIVE_LANGUAGE),
        middleware=[SessionPlanMiddleware()],
    )


def history_for() -> FileChatMessageHistory:
    return FileChatMessageHistory(
        file_path=str(chat_path())
    )


def get_recent_history(
    history: FileChatMessageHistory,
    max_messages: int = 20,
) -> list:
    return history.messages[-max_messages:]


def call_agent(agent, user_question: str) -> str:
    history = history_for()

    messages = get_recent_history(history)
    messages.append(HumanMessage(content=user_question))

    response = agent.invoke(
        {"messages": messages},
        context={
            "session_id": ACTIVE_SESSION_ID,
            "language": ACTIVE_LANGUAGE,
        },
    )

    final_message = response["messages"][-1]
    answer = str(final_message.content)

    history.add_user_message(user_question)
    history.add_ai_message(answer)

    return answer


def print_saved_plan() -> None:
    path = plan_path()

    if not path.exists():
        print(f"\n{t('empty_plan')}")
        return

    print("\n" + path.read_text(encoding="utf-8"))


def clear_chat_history() -> None:
    path = chat_path()

    if path.exists():
        path.unlink()

    print(f"\n{t('chat_cleared')}")
    print(t("plan_kept"))


def print_banner() -> None:
    print("=" * 70)
    print(t("title"))
    print(f"{t('session')}: {ACTIVE_SESSION_ID}")
    print(f"{t('language')}: {t('language_name')}")
    print(f"{t('model')}: {MODEL_PROVIDER}")
    print(t("commands"))
    print("=" * 70)


def main() -> None:
    global ACTIVE_SESSION_ID
    global ACTIVE_LANGUAGE

    ACTIVE_SESSION_ID = (
        safe_session_id(sys.argv[1])
        if len(sys.argv) > 1
        else "research-default"
    )

    ACTIVE_LANGUAGE = select_language()
    agent = build_agent()

    print_banner()

    while True:
        try:
            user_input = input(f"\n{t('you')}: ").strip()

        except (EOFError, KeyboardInterrupt):
            print(f"\n{t('closed')}")
            break

        if not user_input:
            continue

        command = user_input.lower()

        if command == "/exit":
            print(t("closed"))
            break

        if command == "/plan":
            print_saved_plan()
            continue

        if command == "/clear":
            clear_chat_history()
            continue

        if command == "/language":
            ACTIVE_LANGUAGE = select_language()
            agent = build_agent()
            print(f"\n{t('language_changed')} {t('language_name')}.")
            print_banner()
            continue

        try:
            answer = call_agent(agent, user_input)
            print(f"\n{t('assistant')}:\n{answer}")

        except Exception as error:
            print(f"\n{t('error')}: {error}")


if __name__ == "__main__":
    main()