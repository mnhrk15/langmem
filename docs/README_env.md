## .env 設定サンプル

以下の内容をリポジトリ直下に `.env` として作成してください。

```
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=2024-06-01
AZURE_OPENAI_DEPLOYMENT_CHAT=
AZURE_OPENAI_DEPLOYMENT_EMBED=text-embedding-3-large
```

CLI起動例:

```bash
python -m app.chat run --env-file .env --user-id user-1
```


