## LangMem 長期記憶ベンチマーク・エージェント

本リポジトリは、LangGraph と LangMem を用いた長期記憶対応エージェントのMVP/検証用プロジェクトです。評価は LongMemEval を想定し、データは PostgreSQL + pgvector に永続化します。

### 1. クイックスタート

#### 1.1 依存関係

- Python 3.9+
- Docker（PostgreSQL 17 + pgvector 用）

#### 1.2 セットアップ

```bash
# Postgres + pgvector を起動
docker compose up -d

# Python 仮想環境（任意）
python -m venv .venv && source .venv/bin/activate

# 主要ライブラリ（例）
pip install -U langgraph langchain-openai openai psycopg[binary]
# Postgres 永続化を使う場合
pip install -U langgraph-checkpoint-postgres
```

#### 1.3 環境変数

```bash
# Azure OpenAI
export AZURE_OPENAI_ENDPOINT=...
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_API_VERSION=...
# 生成/埋め込みのデプロイ名（例）
export AZURE_OPENAI_DEPLOYMENT_CHAT=...   # gpt-4.1 / gpt-4.1-mini など
export AZURE_OPENAI_DEPLOYMENT_EMBED=...  # text-embedding-3-large

# Postgres
export DATABASE_URL=postgresql://langmem_user:langmem_pass@localhost:5432/langmem_db

# （任意）LangGraph チェックポイント暗号化
export LANGGRAPH_AES_KEY=...
```

### 2. 埋め込み設定（重要）

- 本プロジェクトは埋め込みベクトルの次元を **1536** に統一します。
- モデルは `text-embedding-3-large` を使用し、埋め込み生成時に `dimensions=1536` を指定してください。
- ストア初期化例（開発時）:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore(index={
    "dims": 1536,
    "embed": "openai:text-embedding-3-large",
})
```

参考:
- OpenAI Embeddings: `text-embedding-3-large` はデフォルト3072だが、dimensions指定で変更可能（Azure/OpenAI）。
- pgvector: コサイン距離 `<=>` と `vector_cosine_ops`、HNSW/IVF の近似索引に対応。

### 3. 永続化（LangGraph）

- 短期/スレッド状態は **チェックポインタ**（開発: `InMemorySaver` / 本番: `PostgresSaver`）
- 長期/任意データは **ストア**（開発: `InMemoryStore` / 本番: `PostgresStore`）

代表構成（同期・抜粋）:

```python
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

checkpointer = InMemorySaver()
store = InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-large"})

builder = StateGraph(MessagesState)
# builder.add_node(...)
# builder.add_edge(START, "...")
graph = builder.compile(checkpointer=checkpointer, store=store)

config = {"configurable": {"thread_id": "t-1", "user_id": "user-123"}}
```

Postgres 利用（同期・抜粋）:

```python
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

DB_URI = "postgresql://langmem_user:langmem_pass@localhost:5432/langmem_db"
with PostgresStore.from_conn_string(DB_URI) as pstore, PostgresSaver.from_conn_string(DB_URI) as psaver:
    graph = builder.compile(checkpointer=psaver, store=pstore)
```

### 4. LangMem ツール統合

- ツール:
  - `create_manage_memory_tool(namespace, store)`：記憶の作成・更新・削除
  - `create_search_memory_tool(namespace, store)`：記憶の検索
- バックグラウンド抽出:
  - `create_memory_store_manager(...)`：会話から記憶を抽出し、ストアに反映

エージェント統合（抜粋）:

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
```

### 5. pgvector 設定とDDL例

- 次元数は 1536（本プロジェクト）
- コサイン距離: `vector_cosine_ops`、演算子: `<=>`
- 近似索引: HNSW 推奨（大規模時は IVFFlat も検討）

```sql
CREATE TABLE IF NOT EXISTS memory_items (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  content JSONB NOT NULL,
  embedding vector(1536),
  created_at TIMESTAMPTZ DEFAULT now(),
  updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX CONCURRENTLY IF NOT EXISTS memory_items_embedding_hnsw
  ON memory_items USING hnsw (embedding vector_cosine_ops);
```

### 6. ドキュメント

- 設計/要件:
  - `docs/requirements.md`
  - `docs/design.md`
- APIガイド:
  - `docs/langgraph_api.md`（チェックポインタ/ストア、Cloud/SDK概要）
  - `docs/langmem_api.md`（メモリツール/マネージャ）

### 7. ベンチマーク（LongMemEval）

- 本リポジトリは LongMemEval 互換のベンチ実行ハーネス（CLI）を提供します。
- 実運用時はスレッドID/ユーザIDの分離を徹底し、結果をJSON保存します。

実行例:

```bash
# 事前準備
docker compose up -d                        # 任意: Postgres + pgvector
source .venv/bin/activate                   # 任意: Python venv
export OPENAI_API_KEY=...                   # Azure未設定時のフォールバック用
export AZURE_OPENAI_*=...                   # 任意: Azureを使う場合

# 実行（JSONL/JSONをサポート）
python -m app.bench run \
  --suite longmemeval \
  --data-file path/to/data.jsonl \
  --limit 100 \
  --output bench_results.json \
  --env-file .env \
  --match substring \
  --pg-setup
```

データフォーマット（例）:

```json
{"id": 1, "input": "ユーザの好みは？", "expected": "青"}
{"id": "ex1", "messages": [{"role": "user", "content": "..."}], "answer": "...", "thread_id": "t-1"}
```

注意:
- InMemoryStore の semantic search は埋め込み生成（`text-embedding-3-large` 1536次元）に依存します。Azure のみ設定の場合でも、InMemory での検索には `OPENAI_API_KEY` が必要になる場合があります。安全のため `.env` に両方を設定するか、PostgresStore を利用してください。

### 8. 参考（一次情報）

- LangGraph
  - 永続化・メモリ（`PostgresSaver`/`PostgresStore`、`InMemorySaver`/`InMemoryStore`）
  - Cloud/SDK: Assistants / Threads / Runs（クライアント/概念）
- LangMem
  - `create_manage_memory_tool` / `create_search_memory_tool`
  - `create_memory_store_manager`
- pgvector
  - コサイン距離 `<=>` / `vector_cosine_ops`、HNSW/IVF
- OpenAI Embeddings
  - `text-embedding-3-large` はデフォルト3072、dimensions指定で1536に調整可能

（各詳細は `docs/langgraph_api.md`, `docs/langmem_api.md` を参照）


