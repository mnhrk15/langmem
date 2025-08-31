## LangMem API 開発ガイド

本書はLangMemのメモリ関連API（ツール/マネージャ）を、LangGraphの `BaseStore`（開発: InMemoryStore、本番: PostgresStore）と組み合わせて利用するための実用ガイドです。

### 1. 目的と前提

- **目的**: 会話から抽出した長期記憶を保存/検索/更新するためのエージェント用ツール群と、バックグラウンド抽出（ストアマネージャ）を利用可能にする。
- **前提**:
  - ストアの埋め込み次元は本プロジェクト要件に合わせて **1536**。
  - 名前空間でユーザ・用途を分離（例: `("memories", "{user_id}")`）。

### 2. 主要API（要点）

- `create_manage_memory_tool(namespace, store)`
  - 役割: 記憶の作成・更新・削除を行うツールを生成
  - 引数: `namespace`（tuple推奨）、`store`（`BaseStore` 実装）
  - 用途: エージェントがツール呼び出しを通じて明示的に記憶を操作

- `create_search_memory_tool(namespace, store)`
  - 役割: 記憶検索ツールを生成
  - 引数: 上に同じ
  - 用途: エージェントが既存記憶を検索して回答に反映

- `create_memory_store_manager(model_name, namespace, schemas=?, instructions=?, enable_inserts=?, enable_deletes=?)`
  - 役割: 会話からの記憶抽出を自動化し、指定ストアへ upsert/delete
  - 用途: 対話後にバックグラウンドで `manager.invoke({"messages": messages})` を実行

### 3. ストア構成（開発/本番）

```python
from langgraph.store.memory import InMemoryStore

# 開発用: InMemoryStore（1536次元 + OpenAI埋め込み）
store = InMemoryStore(index={
    "dims": 1536,
    "embed": "openai:text-embedding-3-large",
})

namespace = ("memories", "{user_id}")
```

本番では `PostgresStore`（pgvector）を利用（LangGraph側の `PostgresStore.from_conn_string`）。

### 4. ツール統合（エージェント）

```python
from langgraph.prebuilt import create_react_agent
from langmem import create_manage_memory_tool, create_search_memory_tool

tools = [
    create_manage_memory_tool(namespace=("memories", "{user_id}"), store=store),
    create_search_memory_tool(namespace=("memories", "{user_id}"), store=store),
]

agent = create_react_agent(
    "openai:text-embedding-3-large",
    tools=tools,
    store=store,
)

# 実行時にユーザを指定
agent.invoke(
    {"messages": [{"role": "user", "content": "私の好きな色は青だと覚えて"}]},
    config={"configurable": {"user_id": "user-a", "thread_id": "t-1"}},
)
```

### 5. バックグラウンド抽出（プロフィール/エピソード等）

```python
from langchain.chat_models import init_chat_model
from langmem import create_memory_store_manager

manager = create_memory_store_manager(
    "openai:text-embedding-3-large",
    namespace=("users", "{user_id}", "profile"),
    schemas=[UserProfile],  # 必要に応じて定義
    enable_inserts=True,
    enable_deletes=False,
)

def on_conversation_ended(messages: list[dict]):
    # 対話終了後などに実行
    manager.invoke({"messages": messages})
```

### 6. 検索と前処理（プロンプト注入）

```python
def prepare_messages(state, store):
    user_id = state["config"]["configurable"]["user_id"]
    ns = ("memories", user_id)
    recalls = store.search(ns, query=state["messages"][-1]["content"], limit=3)
    info = "\n".join([str(it.value) for it in recalls])
    system = {"role": "system", "content": f"<Memories>\n{info}\n</Memories>"}
    return [system, *state["messages"]]
```

### 7. 設計上の注意

- **次元統一**: 1536。埋め込み生成時にも `dimensions=1536` を指定。
- **名前空間**: `("memories", "{user_id}")` などテンプレートでユーザ隔離。
- **二重管理回避**: LangGraphの `PostgresStore` を正とし、独自テーブルは補助的に。

### 8. 参考（一次情報）

- ツール: `create_manage_memory_tool` / `create_search_memory_tool`
- マネージャ: `create_memory_store_manager`
- 事例: CrewAI/カスタムエージェント統合、プロフィール管理、エピソード/セマンティック抽出ガイド

（詳細はLangMem公式リファレンス/ガイドを参照）


