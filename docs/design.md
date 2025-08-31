## 設計書（LangMem 長期記憶ベンチマーク・エージェント）

本ドキュメントは、`docs/requirements.md`（要件定義書）に基づき、LangMem を用いた長期記憶対応エージェントの設計を示す。

### 1. 目的・範囲

- 目的: LangMem を活用して長期記憶を備えた CLI ベースの会話エージェントを構築し、LongMemEval/LoCoMo で性能検証する。
- 範囲: 会話、長期記憶（セマンティック/エピソード/プロシージャル）、プロフィール管理、過去参照、ログ、ベンチマーク評価。データは PostgreSQL 17 + pgvector で永続化。

### 2. 全体アーキテクチャ

- フロントエンド: CLI
- AI エンジン: Azure OpenAI（GPT-4.1/GPT-4.1-mini、埋め込み: text-embedding-3-large（dimensions=1536））
- エージェント実装: LangGraph（チェックポインタ/ストア連携）+ LangMem（メモリ抽出/管理ツール）
- データベース: PostgreSQL 17（pgvector 拡張）Docker コンテナ
- ログ/モニタリング: 構造化ログ（JSON）+ DB/ベクトル検索/LLM レイテンシ指標

構成ポイント（一次情報根拠）:
- LangMem は `create_manage_memory_tool`/`create_search_memory_tool` により、明示的な記憶の作成/検索をツール経由で行える。
- 記憶ストア（長期）とチェックポインタ（スレッド短期）の役割を分離（LangGraph）。開発は InMemory、運用は Postgres バックエンド（`PostgresStore`/`PostgresSaver`）を推奨。
- OpenAI の `text-embedding-3-large` はデフォルトで 3072 次元だが、本プロジェクトでは 1536 に設定。
- pgvector の近似探索は HNSW/IVFFlat を選択可能。コサイン距離は `vector_cosine_ops`、クエリ演算子は `<=>`。

### 3. コンポーネント設計

3.1 CLI アプリケーション
- コマンド例: `python -m app.chat`（対話開始）、`python -m app.bench --suite longmemeval`（ベンチ実行）
- 環境変数で Azure OpenAI/DB を設定

3.2 エージェント（LangGraph + LangMem）
- グラフ: `StateGraph(MessagesState)`/もしくは `create_react_agent` を採用
- チェックポインタ: 開発 `InMemorySaver`、運用 `PostgresSaver`
- ストア: 開発 `InMemoryStore(index={"dims":1536,"embed":"openai:text-embedding-3-large"})`、運用 `PostgresStore`
- メモリツール:
  - `create_manage_memory_tool(namespace=("memories","{user_id}"))`
  - `create_search_memory_tool(namespace=("memories","{user_id}"))`
- 名前空間: `("memories","{user_id}")` を基本とし、用途に応じ `("memories","{org_id}","{user_id}")` などを採用
- プロンプト前処理: 直近ユーザ発話をクエリとして `store.search(namespace, query=...)` 実行 → 想起結果を System メッセージに注入

3.3 記憶の種類
- セマンティック記憶: ユーザ属性/嗜好/知識（JSON で保持、検索対象フィールドを明示）
- エピソード記憶: 会話エピソードの要約・重要事項
- プロシージャル記憶: 操作手順・ルール
- LangMem のバックグラウンド抽出（`create_memory_store_manager`）を必要に応じ併用

### 4. データモデル / DB 設計（pgvector）

4.1 スキーマ方針
- 運用時は LangGraph の `PostgresStore`/`PostgresSaver` を優先採用（スキーマ管理を簡素化）。
- 追加の分析/運用要件に応じ、補助テーブルを設計。

4.2 代表テーブル案（必要に応じ導入）
- `users`（ユーザ基本情報、識別子・属性）
- `conversations`（スレッド/会話メタ）
- `messages`（ユーザ/AI 発話、タイムスタンプ、関連スレッド）
- `memory_items`（長期記憶 JSONB + `embedding vector(1536)`）
- `system_logs`（構造化ログ、レベル/コンポーネント/レイテンシなど）

4.3 ベクトル索引（例）
- コサイン距離 HNSW（推奨）
  - `CREATE INDEX CONCURRENTLY memory_items_embedding_hnsw ON memory_items USING hnsw (embedding vector_cosine_ops);`
  - チューニング例: `SET hnsw.ef_search = 200;`
- 代替: IVFFlat（大量データでの高速探索、`lists`/`probes` 調整が必要）

4.4 検索方針
- クエリ演算子: 近傍検索は `ORDER BY embedding <=> $query LIMIT k`
- ハイブリッド検索（必要時）: テキスト検索と RRF / 再ランクで組合せ

### 5. 外部サービス（Azure OpenAI）

5.1 モデル・埋め込み
- 生成: `gpt-4.1` / `gpt-4.1-mini`（Azure デプロイ名に紐付け）
- 埋め込み: `text-embedding-3-large`（1536 次元に設定）

5.2 設定（環境変数例）
- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`
- デプロイ名（生成/埋め込み）は `langchain-openai` 等のラッパ設定と整合

### 6. アプリケーション・フロー

1) CLI でユーザ入力
2) （スレッド別）チェックポインタから履歴読込 → メッセージ合成
3) LangMem ツールで長期記憶検索/注入（必要時、作成/更新）
4) LLM 呼び出し（Azure OpenAI）
5) 応答返却、記憶の保存/更新（明示ツール or バックグラウンド抽出）
6) ログ/メトリクス記録

### 7. ロギング / モニタリング

- 構造化ログ（JSON）: 会話、記憶操作（保存/取得/更新）、性能（LLM 応答時間・メモリ検索時間）、例外
- DB 監視: 接続/レプリカ（該当時）/pgvector 索引統計、`pg_stat_statements` による重いクエリ検出
- ベクトル検索メトリクス: recall/latency（HNSW `ef_search`、IVF `probes` の調整に反映）

### 8. ベンチマーク計画（LongMemEval / LoCoMo）

- LongMemEval: 情報抽出、マルチセッション推論、時系列推論、知識更新、棄権の各能力を評価（要件定義書の評価観点と整合）
- LoCoMo: 超長期対話（複数セッション、長文）での QA・要約等の能力評価
- 実装方針:
  - ベンチハーネス: CLI からベンチスイート指定、入出力は JSON で保存（スコア・エラー含む）
  - 事前準備: データ取得/前処理・ライセンス遵守
  - 実行: スレッド分離（`thread_id`）とユーザ分離（`{user_id}` 名前空間）を保証
  - 指標: 精度（LongMemEval/LoCoMo スコア）、継続性（スレッド跨ぎ正答率）、性能（レイテンシ）

※ 公式実装/公開場所に依存する実行手順/メトリクス定義は、導入時に一次情報へ追従し更新する。

### 9. セキュリティ / プライバシー

- 機密情報: API キー/秘密情報は環境変数/秘密管理に隔離、ログへ出力禁止
- データ保護: PII を含む場合、分類と最小収集・マスキング・保持期間の定義
- 通信/保管: DB 通信の暗号化（必要に応じて）、バックアップ/復旧計画
- アクセス制御: DB ユーザ/権限分離、監査ログ

### 10. エラー処理 / 再試行 / フォールバック

- LLM 呼び出し: レート/一時失敗は指数バックオフ再試行、致命時はメッセージ提示
- DB/検索: 接続リトライ・タイムアウト設定、クエリ計測/タイムアウト
- メモリ整合性: 書込失敗時の補償（再実行/キューイング）

### 11. 環境/設定

- Python: 3.9+
- 主要ライブラリ（候補）:
  - `langmem`, `langgraph`, `langchain`, `langchain-openai`, `openai`, `psycopg[binary]`
- Docker: `pgvector/pgvector:pg17`（既存 compose を使用）
- 環境変数:
  - Azure: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, デプロイ名
  - DB: `DATABASE_URL=postgresql://langmem_user:langmem_pass@localhost:5432/langmem_db`

### 12. 非機能要件への対応

- 性能: 連続会話 100 回で無障害動作、LLM/検索の P95 レイテンシ可視化
- 可用性: DB ボリューム永続化、チェックポインタによりスレッド状態復元
- 拡張性: 名前空間でユーザ/組織スコープを柔軟化、ストア差替（InMemory→Postgres）

### 13. リスクと対策

- ベクトル索引のリコール変動: 初期データ少量時は HNSW を優先、IVF は `lists`/`probes` を後追い調整
- モデル/API 変更: 埋め込み次元・モデル更新に伴う互換性崩れ→埋め込み再計算計画を用意
- 記憶の過剰想起: 検索 `limit`/フィールド選択/スコア閾値で制御

### 14. 実装スコープ / ロードマップ

フェーズ 1（MVP）
- InMemoryStore + InMemorySaver で E2E（CLI 対話/記憶保存/検索/想起/ログ）
- Azure OpenAI 疎通（生成/埋め込み）

フェーズ 2（永続化）
- PostgresStore/PostgresSaver への切替、pgvector 索引作成（HNSW）
- プロフィール管理 API/CLI、過去参照コマンド

フェーズ 3（ベンチ/運用）
- LongMemEval/LoCoMo ベンチ実装・結果 JSON 出力
- 運用ログ・メトリクス整備、チューニング（HNSW/IVF）

### 15. 付録（代表スニペット）

埋め込み次元（1536）を前提にしたテーブル/索引（例）:

```sql
-- 長期記憶テーブル例
CREATE TABLE IF NOT EXISTS memory_items (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  kind TEXT NOT NULL,           -- semantic/episodic/procedural 等
  content JSONB NOT NULL,
  embedding vector(1536),       -- OpenAI text-embedding-3-large (dimensions=1536)
  created_at TIMESTAMPTZ DEFAULT now(),
  updated_at TIMESTAMPTZ DEFAULT now()
);

-- コサイン距離 HNSW 索引
CREATE INDEX CONCURRENTLY IF NOT EXISTS memory_items_embedding_hnsw
  ON memory_items USING hnsw (embedding vector_cosine_ops);
```

LangMem/LangGraph の代表構成（概念）:

```python
# store: InMemoryStore(...)/PostgresStore、checkpointer: InMemorySaver/PostgresSaver
# ツール: manage/search、namespace=("memories", "{user_id}")
# プロンプト直前で store.search により想起し System に注入
```
