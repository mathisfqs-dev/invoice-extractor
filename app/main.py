from fastapi import FastAPI
import psycopg
from app.config import settings

app = FastAPI(title="invoice-extractor")


@app.get("/health")
def health() -> dict[str, str]:
    print("bonjour x2")
    with psycopg.connect(settings.database_url) as conn:
        # 2. Run a tiny ping query ("SELECT 1;") on Postgres to prove the DB is alive and answering SQL
        conn.execute("SELECT 1;")
    return {"status": "ok", "db":"connected"}