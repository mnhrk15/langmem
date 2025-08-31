import os
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.markdown import Markdown

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.prebuilt import create_react_agent

# 既存の初期化・補助関数を再利用
from app.chat import (
    _init_store,
    _init_pg_store_and_saver,
    prepare_messages,
    _extract_ai_content,
)


console = Console()
app = typer.Typer(help="LongMemEval ベンチ実行ハーネス")


def _init_model() -> AzureChatOpenAI | ChatOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")

    if endpoint and api_key and api_version and model_deployment:
        return AzureChatOpenAI(
            azure_deployment=model_deployment,
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=api_key,
            temperature=0,
        )

    public_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        console.print("[red]OPENAI_API_KEY が未設定です（Azure未設定時のフォールバック用）[/red]")
        raise typer.Exit(code=1)
    return ChatOpenAI(model=public_model, openai_api_key=openai_key, temperature=0)


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if path.endswith(".jsonl"):
        items: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
        return items
    # .json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # よくあるラッパー: { "data": [...] }
        if isinstance(data.get("data"), list):
            return data["data"]
    raise ValueError("Unsupported JSON structure. Expect list or {data: list}.")


def _extract_io_fields(item: Dict[str, Any]) -> Tuple[str, Optional[str], Optional[List[Dict[str, Any]]], Optional[str]]:
    """入力/期待値/メッセージ/明示thread_idを汎用的に取り出す。

    優先キー例:
      - input: input | question | prompt
      - expected: expected | answer | gold | label
      - messages: messages ([{role, content}, ...])
      - thread_id: thread_id | tid
    """
    input_text = (
        item.get("input")
        or item.get("question")
        or item.get("prompt")
        or ""
    )
    expected_text = (
        item.get("expected")
        or item.get("answer")
        or item.get("gold")
        or item.get("label")
    )
    messages = item.get("messages")
    thread_id = item.get("thread_id") or item.get("tid")
    return str(input_text), (str(expected_text) if expected_text is not None else None), messages, (str(thread_id) if thread_id is not None else None)


def _match_score(output_text: str, expected_text: str, mode: str) -> bool:
    o = (output_text or "").strip()
    e = (expected_text or "").strip()
    if mode == "none":
        return False
    if mode == "exact":
        return o == e
    # substring (デフォルト): 大文字小文字・前後空白を無視
    return e.lower() in o.lower()


@app.command()
def run(
    suite: str = typer.Option("longmemeval", help="ベンチスイート名"),
    data_file: str = typer.Option(..., help="データファイル（.json/.jsonl）へのパス"),
    output: str = typer.Option("bench_results.json", help="結果JSONの出力先"),
    limit: int = typer.Option(0, help="実行上限件数（0は無制限）"),
    env_file: str = typer.Option(".env", help=".envファイルパス"),
    user_id: str = typer.Option("bench-user", help="デフォルトのユーザID"),
    match: str = typer.Option("substring", help="評価モード: exact|substring|none"),
    pg_setup: bool = typer.Option(False, help="Postgres store/checkpointer の setup() を実行"),
):
    """LongMemEval 互換のシンプルなベンチ実行ハーネス。

    データ形式は柔軟に対応（JSON/JSONL）。各行/要素に対して、`messages` があればそれを使用、
    無ければ `input`（or question/prompt）を単発ユーザ発話として使用。
    期待値（expected/answer/gold/label）がある場合は簡易スコアリングを行う。
    """
    load_dotenv(env_file)

    if match not in {"exact", "substring", "none"}:
        console.print("[yellow]match は exact|substring|none のいずれかです。substring に変更します[/yellow]")
        match = "substring"

    # モデル初期化
    model = _init_model()

    # ストア/チェックポインタ
    pstore, psaver = _init_pg_store_and_saver()

    use_pg = bool(pstore and psaver)
    if use_pg:
        store_ctx = pstore
        saver_ctx = psaver
    else:
        store_ctx = None
        saver_ctx = None

    # データ読込
    try:
        items = _read_json_or_jsonl(data_file)
    except Exception as e:
        console.print(f"[red]データ読込に失敗: {e}[/red]")
        raise typer.Exit(code=1)

    if limit and limit > 0:
        items = items[:limit]

    started = time.time()
    results: List[Dict[str, Any]] = []
    total = len(items)
    evaluated = 0
    correct = 0

    console.print(Markdown("**LongMemEval Bench** 実行を開始します"))

    if use_pg:
        with store_ctx as store, saver_ctx as checkpointer:
            if pg_setup:
                try:
                    store.setup()
                except Exception:
                    pass
                try:
                    checkpointer.setup()
                except Exception:
                    pass

            tools = []  # LangMem ツールは prepare_messages での想起と独立
            agent_app = create_react_agent(
                model,
                tools=tools,
                store=store,
                checkpointer=checkpointer,
                prompt=prepare_messages,
            )

            for idx, raw in enumerate(items):
                inp, exp, msgs, tid = _extract_io_fields(raw)
                messages = msgs if isinstance(msgs, list) else [{"role": "user", "content": inp}]
                config = {"configurable": {"thread_id": tid or f"{suite}-{idx}", "user_id": raw.get("user_id", user_id)}}

                t0 = time.time()
                response = agent_app.invoke({"messages": messages}, config=config)
                elapsed_ms = int((time.time() - t0) * 1000)
                out_text = _extract_ai_content(response)

                score = None
                if exp is not None:
                    score = _match_score(out_text, exp, match)
                    evaluated += 1
                    if score:
                        correct += 1

                results.append({
                    "id": raw.get("id", idx),
                    "thread_id": config["configurable"]["thread_id"],
                    "input": inp,
                    "expected": exp,
                    "output": out_text,
                    "latency_ms": elapsed_ms,
                    "correct": score,
                })
    else:
        store = _init_store()
        checkpointer = InMemorySaver()

        tools = []
        agent_app = create_react_agent(
            model,
            tools=tools,
            store=store,
            checkpointer=checkpointer,
            prompt=prepare_messages,
        )

        for idx, raw in enumerate(items):
            inp, exp, msgs, tid = _extract_io_fields(raw)
            messages = msgs if isinstance(msgs, list) else [{"role": "user", "content": inp}]
            config = {"configurable": {"thread_id": tid or f"{suite}-{idx}", "user_id": raw.get("user_id", user_id)}}

            t0 = time.time()
            response = agent_app.invoke({"messages": messages}, config=config)
            elapsed_ms = int((time.time() - t0) * 1000)
            out_text = _extract_ai_content(response)

            score = None
            if exp is not None:
                score = _match_score(out_text, exp, match)
                evaluated += 1
                if score:
                    correct += 1

            results.append({
                "id": raw.get("id", idx),
                "thread_id": config["configurable"]["thread_id"],
                "input": inp,
                "expected": exp,
                "output": out_text,
                "latency_ms": elapsed_ms,
                "correct": score,
            })

    duration_ms = int((time.time() - started) * 1000)
    accuracy = (correct / evaluated) if evaluated > 0 else None

    summary: Dict[str, Any] = {
        "suite": suite,
        "total": total,
        "evaluated": evaluated,
        "correct": correct,
        "accuracy": accuracy,
        "duration_ms": duration_ms,
        "results": results,
    }

    try:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        console.print(f"[green]結果を書き出しました: {output}[/green]")
    except Exception as e:
        console.print(f"[red]結果の書き出しに失敗: {e}[/red]")
        raise typer.Exit(code=1)

    # 目視用の簡易テーブル
    table = Table(title="Bench Summary")
    table.add_column("suite")
    table.add_column("total")
    table.add_column("evaluated")
    table.add_column("correct")
    table.add_column("accuracy")
    table.add_column("duration_ms")
    table.add_row(
        summary["suite"],
        str(summary["total"]),
        str(summary["evaluated"]),
        str(summary["correct"]),
        (f"{summary['accuracy']:.3f}" if summary["accuracy"] is not None else "-"),
        str(summary["duration_ms"]),
    )
    console.print(table)


if __name__ == "__main__":
    app()


