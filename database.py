import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL not found. Add it to your .env file, e.g.:\n"
        "DATABASE_URL=postgresql://user:password@host/dbname"
    )

def get_connection():
    return psycopg2.connect(DATABASE_URL)

def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks(
            id SERIAL PRIMARY KEY,
            file_path TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding VECTOR(1536),
            start_line INTEGER,
            end_line INTEGER
        );
    """)

    conn.commit()
    cur.close()
    conn.close()
    print("Connected. pgvector enabled. 'chunks' table ready.")

if __name__ == "__main__":
    init_db()