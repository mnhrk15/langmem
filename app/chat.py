import os
import uuid
import typer
from typing import Optional
from rich.console import Console
from rich.markdown import Markdown

from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.base import BaseStore
from langchain_core.runnables import RunnableConfig
from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langmem import create_manage_memory_tool, create_search_memory_tool


console = Console()
app = typer.Typer(help="LangMem long-term memory CLI chat (InMemory MVP)")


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
        recalls = store.search(ns, query=str(last.content), limit=3)
        info = "\n".join([str(item.value) for item in recalls])
        sys = {"role": "system", "content": f"You are helpful. Memories:\n{info}"}

        # simple remember pattern
        if "remember" in str(last.content).lower():
            store.put(ns, str(uuid.uuid4()), {"content": str(last.content)})

        response = model.invoke([sys] + state["messages"])
        return {"messages": response}

    builder = StateGraph(MessagesState)
    builder.add_node(call_model)
    builder.add_edge(START, "call_model")
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), store=store)


@app.command()
def run(
    user_id: str = typer.Option("user-1", help="User ID namespace for memories"),
    env_file: str = typer.Option(".env", help="Path to .env file"),
):
    load_dotenv(env_file)
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")
    if not (endpoint and api_key and api_version):
        console.print("[red]Azure OpenAI環境変数が未設定です[/red]")
        raise typer.Exit(code=1)
    if not model_deployment:
        console.print("[red]AZURE_OPENAI_DEPLOYMENT_CHAT が未設定です[/red]")
        raise typer.Exit(code=1)

    model = AzureChatOpenAI(
        azure_deployment=model_deployment,
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
        temperature=0,
    )

    # Prefer Postgres if DATABASE_URL is set
    pstore, psaver = _init_pg_store_and_saver()
    if pstore and psaver:
        with pstore as store, psaver as saver:
            # 初回のみ必要に応じてセットアップ（コメント解除で実行）
            # store.setup(); saver.setup()
            graph = build_graph(model, store, checkpointer=saver)
            console.print(Markdown("**LangMem Chat**: type 'exit' to quit"))
            while True:
                text = typer.prompt("you")
                if text.strip().lower() in {"exit", "quit"}:
                    break
                config = {"configurable": {"thread_id": "cli", "user_id": user_id}}
                for chunk in graph.stream({"messages": [{"role": "user", "content": text}]}, config, stream_mode="values"):
                    msg = chunk["messages"][-1]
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
            console.print(f"assistant: {getattr(msg, 'content', msg)}")


@app.command()
def agent(
    user_id: str = typer.Option("user-1", help="User ID namespace for memories"),
    env_file: str = typer.Option(".env", help="Path to .env file"),
):
    """LangMemツール統合版の簡易ReActエージェント。"""
    load_dotenv(env_file)
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")
    if not (endpoint and api_key and api_version and model_deployment):
        console.print("[red]Azure OpenAI環境変数が未設定です[/red]")
        raise typer.Exit(code=1)

    model = AzureChatOpenAI(
        azure_deployment=model_deployment,
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
        temperature=0,
    )

    # Prefer Postgres if DATABASE_URL is set
    pstore, psaver = _init_pg_store_and_saver()
    if pstore and psaver:
        with pstore as store, psaver as checkpointer:
            tools = [
                create_manage_memory_tool(namespace=("memories", "{user_id}"), store=store),
                create_search_memory_tool(namespace=("memories", "{user_id}"), store=store),
            ]

            agent_app = create_react_agent(
                model,
                tools=tools,
                store=store,
                checkpointer=checkpointer,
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
                console.print(f"assistant: {getattr(response, 'content', response)}")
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
        console.print(f"assistant: {getattr(response, 'content', response)}")


if __name__ == "__main__":
    app()


