## .env 設定サンプル

以下の内容をリポジトリ直下に `.env` として作成してください。

```
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=2024-06-01
AZURE_OPENAI_DEPLOYMENT_CHAT=
AZURE_OPENAI_DEPLOYMENT_EMBED=text-embedding-3-large

# Azure未準備の場合にOpenAI本家へフォールバックするための設定
OPENAI_API_KEY=
# 任意（未指定時は gpt-4o-mini）
OPENAI_MODEL=gpt-4o-mini

# データベース（任意）
DATABASE_URL=postgresql://langmem_user:langmem_pass@localhost:5432/langmem_db
```

CLI起動例:

```bash
python -m app.chat run --env-file .env --user-id user-1

# LongMemEval ベンチ
python -m app.bench --suite longmemeval --data-file data.jsonl --output bench_results.json --env-file .env
```


