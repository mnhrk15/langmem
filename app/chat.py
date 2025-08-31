import os
import uuid
import typer
from typing import Optional
from rich.console import Console
from rich.markdown import Markdown
import logging
import json
import time

from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.base import BaseStore
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage
from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langmem import create_manage_memory_tool, create_search_memory_tool
from langchain_openai import ChatOpenAI
from langgraph.config import get_config


console = Console()
app = typer.Typer(help="LangMem long-term memory CLI chat (InMemory MVP)")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("langmem.app")


def _init_store() -> InMemoryStore:
    return InMemoryStore(
        index={
            "dims": 1536,
            "embed": "openai:text-embedding-3-large",
        }
    )


def _init_pg_store_and_saver():
    db_uri = os.getenv("DATABASE_URL")
    if not db_uri:
        console.print("[yellow]DATABASE_URL 未設定のためInMemoryStoreを使用します[/yellow]")
        return None, None
    pstore = PostgresStore.from_conn_string(db_uri)
    psaver = PostgresSaver.from_conn_string(db_uri)
    return pstore, psaver


def build_graph(model: AzureChatOpenAI, store: BaseStore, checkpointer: InMemorySaver | None = None):
    def call_model(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
        user_id = config["configurable"].get("user_id", "default")
        ns = ("memories", user_id)
        last = state["messages"][-1]

        # semantic recall by latest user content
        t0 = time.time()
        recalls = store.search(ns, query=str(last.content), limit=3)
        recall_ms = int((time.time() - t0) * 1000)
        info = "\n".join([str(item.value) for item in recalls])
        sys = {"role": "system", "content": f"You are helpful. Memories:\n{info}"}

        # simple remember pattern
        content_str = str(last.content)
        if ("remember" in content_str.lower()) or ("覚えて" in content_str):
            t1 = time.time()
            store.put(ns, str(uuid.uuid4()), {"content": content_str})
            put_ms = int((time.time() - t1) * 1000)
            logger.info(json.dumps({"event": "memory_put", "ns": list(ns), "latency_ms": put_ms}))

        t2 = time.time()
        response = model.invoke([sys] + state["messages"])
        llm_ms = int((time.time() - t2) * 1000)
        logger.info(json.dumps({"event": "call_model", "ns": list(ns), "recall": len(recalls), "recall_ms": recall_ms, "llm_ms": llm_ms}))
        return {"messages": response}

    builder = StateGraph(MessagesState)
    builder.add_node(call_model)
    builder.add_edge(START, "call_model")
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), store=store)


def _extract_ai_content(response) -> str:
    """Agentの戻り値からアシスタントのcontent文字列を取り出す。"""
    # 直接AIMessageが返るケース
    if isinstance(response, AIMessage) or getattr(response, "type", "") == "ai":
        return getattr(response, "content", str(response))
    # 辞書で {"messages": [...]} が返るケース（create_react_agent典型）
    if isinstance(response, dict) and response.get("messages"):
        last = response["messages"][-1]
        if isinstance(last, AIMessage) or getattr(last, "type", "") == "ai":
            return getattr(last, "content", str(last))
        if isinstance(last, dict):
            return str(last.get("content", last))
        return getattr(last, "content", str(last))
    # それ以外は文字列化
    return str(response)


def prepare_messages(state, *, store: BaseStore):
    """Agent実行前に長期記憶を検索してSystemに注入する。"""
    configurable = get_config().get("configurable", {})
    user_id = configurable.get("user_id", "default")
    ns = ("memories", user_id)

    try:
        last = state["messages"][-1]
        if isinstance(last, dict):
            last_content = last.get("content", "")
        else:
            last_content = getattr(last, "content", "")
    except Exception:
        last_content = ""

    recalls = store.search(ns, query=str(last_content), limit=3)
    info = "\n".join([str(item.value) for item in recalls])
    system = {"role": "system", "content": f"You are helpful. Memories:\n{info}"}
    return [system, *state["messages"]]


@app.command()
def run(
    user_id: str = typer.Option("user-1", help="User ID namespace for memories"),
    env_file: str = typer.Option(".env", help="Path to .env file"),
    pg_setup: bool = typer.Option(False, help="Run store.setup()/saver.setup() once for Postgres"),
):
    load_dotenv(env_file)
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")

    if endpoint and api_key and api_version and model_deployment:
        model = AzureChatOpenAI(
            azure_deployment=model_deployment,
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=api_key,
            temperature=0,
        )
    else:
        # Fallback to public OpenAI if Azure env not ready
        public_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            console.print("[red]OPENAI_API_KEY が未設定です（Azure未設定時のフォールバック用）[/red]")
            raise typer.Exit(code=1)
        model = ChatOpenAI(model=public_model, openai_api_key=openai_key, temperature=0)

    # Prefer Postgres if DATABASE_URL is set
    pstore, psaver = _init_pg_store_and_saver()
    if pstore and psaver:
        with pstore as store, psaver as saver:
            if pg_setup:
                try:
                    store.setup()
                except Exception:
                    pass
                try:
                    saver.setup()
                except Exception:
                    pass
            graph = build_graph(model, store, checkpointer=saver)
            console.print(Markdown("**LangMem Chat**: type 'exit' to quit"))
            while True:
                text = typer.prompt("you")
                if text.strip().lower() in {"exit", "quit"}:
                    break
                config = {"configurable": {"thread_id": "cli", "user_id": user_id}}
                for chunk in graph.stream({"messages": [{"role": "user", "content": text}]}, config, stream_mode="values"):
                    msg = chunk["messages"][-1]
                    if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
                        console.print(f"assistant: {getattr(msg, 'content', msg)}")
            return

    store = _init_store()
    graph = build_graph(model, store)

    console.print(Markdown("**LangMem Chat**: type 'exit' to quit"))
    while True:
        text = typer.prompt("you")
        if text.strip().lower() in {"exit", "quit"}:
            break
        config = {"configurable": {"thread_id": "cli", "user_id": user_id}}
        for chunk in graph.stream({"messages": [{"role": "user", "content": text}]}, config, stream_mode="values"):
            msg = chunk["messages"][-1]
            if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
                console.print(f"assistant: {getattr(msg, 'content', msg)}")


@app.command()
def agent(
    user_id: str = typer.Option("user-1", help="User ID namespace for memories"),
    env_file: str = typer.Option(".env", help="Path to .env file"),
    pg_setup: bool = typer.Option(False, help="Run store.setup()/saver.setup() once for Postgres"),
):
    """LangMemツール統合版の簡易ReActエージェント。"""
    load_dotenv(env_file)
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")

    if endpoint and api_key and api_version and model_deployment:
        model = AzureChatOpenAI(
            azure_deployment=model_deployment,
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=api_key,
            temperature=0,
        )
    else:
        public_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            console.print("[red]OPENAI_API_KEY が未設定です（Azure未設定時のフォールバック用）[/red]")
            raise typer.Exit(code=1)
        model = ChatOpenAI(model=public_model, openai_api_key=openai_key, temperature=0)

    # Prefer Postgres if DATABASE_URL is set
    pstore, psaver = _init_pg_store_and_saver()
    if pstore and psaver:
        with pstore as store, psaver as checkpointer:
            tools = [
                create_manage_memory_tool(namespace=("memories", "{user_id}"), store=store),
                create_search_memory_tool(namespace=("memories", "{user_id}"), store=store),
            ]
            if pg_setup:
                try:
                    store.setup()
                except Exception:
                    pass
                try:
                    checkpointer.setup()
                except Exception:
                    pass

            agent_app = create_react_agent(
                model,
                tools=tools,
                store=store,
                checkpointer=checkpointer,
                prompt=prepare_messages,
            )

            console.print(Markdown("**LangMem Agent**: type 'exit' to quit"))
            while True:
                text = typer.prompt("you")
                if text.strip().lower() in {"exit", "quit"}:
                    break
                response = agent_app.invoke(
                    {"messages": [{"role": "user", "content": text}]},
                    config={"configurable": {"thread_id": "cli-agent", "user_id": user_id}},
                )
                console.print(f"assistant: {_extract_ai_content(response)}")
            return

    store = _init_store()
    checkpointer = InMemorySaver()

    tools = [
        create_manage_memory_tool(namespace=("memories", "{user_id}"), store=store),
        create_search_memory_tool(namespace=("memories", "{user_id}"), store=store),
    ]

    agent_app = create_react_agent(
        model,
        tools=tools,
        store=store,
        checkpointer=checkpointer,
        prompt=prepare_messages,
    )

    console.print(Markdown("**LangMem Agent**: type 'exit' to quit"))
    while True:
        text = typer.prompt("you")
        if text.strip().lower() in {"exit", "quit"}:
            break
        response = agent_app.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config={"configurable": {"thread_id": "cli-agent", "user_id": user_id}},
        )
        console.print(f"assistant: {_extract_ai_content(response)}")


if __name__ == "__main__":
    app()


