## LangGraph API 開発ガイド（Python中心）

本書は本プロジェクトでLangGraphを利用するうえで必要な最小〜実用情報をまとめたものです。ローカル実行のPythonを主としつつ、Cloud/SDKの概念も把握できるように構成しています。

### 1. 概要

- **目的**: エージェントの状態管理（スレッド履歴）と長期記憶（任意データ）をLangGraphのチェックポインタ/ストアで扱う。
- **構成要素**:
  - **チェックポインタ（短期/スレッド状態）**: `InMemorySaver`（開発）/ `PostgresSaver`（本番）
  - **ストア（長期/任意データ）**: `InMemoryStore`（開発）/ `PostgresStore`（本番）
  - **メモリ検索**: `store.search(namespace, query=..., limit=...)`
  - **スレッド実行**: `StateGraph` / `@entrypoint` / `create_react_agent`

### 2. インストール（例）

- Python（最低限）
  - `pip install -U langgraph langchain-openai openai`（必要に応じて `psycopg[binary]`）
  - Postgres 永続化: `pip install -U langgraph-checkpoint-postgres`

### 3. 永続化（チェックポインタ / ストア）

- **開発（メモリ）**:
  - チェックポインタ: `InMemorySaver`
  - ストア: `InMemoryStore(index={"dims":1536, "embed":"openai:text-embedding-3-large"})`
    - 注: 本プロジェクトでは埋め込み次元は1536に統一

- **本番（Postgres）**:
  - チェックポインタ: `PostgresSaver.from_conn_string(DB_URI)`
  - ストア: `PostgresStore.from_conn_string(DB_URI)`
  - 暗号化（任意）: `LANGGRAPH_AES_KEY` を設定 → `EncryptedSerializer` 経由で保存暗号化可能

### 4. ストア利用の基本（長期記憶）

- 名前空間の設計例: `("memories", "{user_id}")`
- 代表操作（同期版イメージ）:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore(index={
    "dims": 1536,
    "embed": "openai:text-embedding-3-large",
})

namespace = ("memories", "user-123")

# 追加
memory_id = "...unique id..."
store.put(namespace, memory_id, {"text": "ユーザはチェリーパイが好き"})

# 検索（クエリは自然文でOK / limit指定で上位k件）
items = store.search(namespace, query="何が好き?", limit=3)
```

### 5. チェックポインタ（スレッド状態）

- 代表構成（同期）:

```python
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

builder = StateGraph(MessagesState)
# builder.add_node(...)
# builder.add_edge(START, "...")

graph = builder.compile(checkpointer=checkpointer, store=store)

config = {"configurable": {"thread_id": "t-1", "user_id": "user-123"}}
for chunk in graph.stream({"messages": [{"role": "user", "content": "hello"}]}, config, stream_mode="values"):
    pass
```

- Postgres 使用時（同期）:

```python
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

DB_URI = "postgresql://langmem_user:langmem_pass@localhost:5432/langmem_db"
with PostgresStore.from_conn_string(DB_URI) as pstore, PostgresSaver.from_conn_string(DB_URI) as psaver:
    graph = builder.compile(checkpointer=psaver, store=pstore)
```

### 6. pgvector 利用時の要点（Postgres）

- 次元数: 1536（本プロジェクト指定）
- 距離演算子: `<=>`（コサイン距離なら `vector_cosine_ops`）
- 近似索引: HNSW（推奨）/ IVFFlat（大規模時）
  - 例: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);`

### 7. LangGraph Cloud / SDK（概要）

- **主要リソース**: Assistants / Threads / Runs
- **典型操作**:
  - Assistant作成/更新、Thread作成・取得、Run実行（任意でThread紐付け）
- **用途**: 同じグラフ構造でもAssistant設定（モデル/プロンプト）を分離し、多用途展開

（ローカル開発中心の本プロジェクトでは必須ではないが、運用/配信時の外部制御に有用）

### 8. 実装Tips / ベストプラクティス

- **次元統一**: すべて1536。埋め込み生成時も `dimensions=1536` の指定を徹底。
- **スコープ分離**: `("memories", "{user_id}")` のような名前空間でユーザ単位に隔離。
- **短期と長期の分離**: チェックポインタ（短期）とストア（長期）を明確に使い分け。
- **暗号化/TTL**: Cloud/本番では暗号化キーやTTLでコンプラとデータライフサイクルを管理。

### 9. 参考（一次情報）

- Persistence / Memory / Postgres（Python/TS両系）
  - PostgresSaver / PostgresStore の利用例
  - InMemoryStore での semantic search 構成（dims/embeddings）
- Cloud API（Assistants/Threads/Runs クライアント、エンドポイント概念）

（詳細は公式ドキュメント群を参照）


