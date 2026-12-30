import json
from pathlib import Path
import lancedb
from sentence_transformers import SentenceTransformer

DB_DIR = Path("lancedb_store")
CHUNKS_PATH = Path("data/chunks.jsonl")
TABLE_NAME = "model3_kb"

def load_chunks(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append({
                "chunk_id": item["chunk_id"],
                "source_type": item.get("source_type", "pdf_text"),
                "section": item.get("section") or "",
                "pdf_page": int(item.get("pdf_page") or -1),
                "manual_page": int(item.get("manual_page") or -1),
                "conditional": bool(item.get("conditional", False)),
                "text": item.get("text", ""),
            })
    return rows

def main():
    rows = load_chunks(CHUNKS_PATH)
    if not rows:
        raise RuntimeError(f"{CHUNKS_PATH} 为空，请先跑 step1_build_jsonl.py")

    model = SentenceTransformer("BAAI/bge-m3", device="cpu") # 中英混合手册推荐；也可换其他句向量模型
    texts = [r["text"] for r in rows]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)

    for r, vec in zip(rows, vectors):
        r["vector"] = vec.tolist()

    db = lancedb.connect(str(DB_DIR))
    table = db.create_table(TABLE_NAME, data=rows, mode="overwrite")
    table.create_fts_index("text", replace=True)  # 便于做关键词/混合检索

    print(f"Indexed {table.count_rows()} rows into {DB_DIR}/{TABLE_NAME}")

if __name__ == "__main__":
    main()