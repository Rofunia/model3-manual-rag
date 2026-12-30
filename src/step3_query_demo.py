from pathlib import Path
import lancedb
from sentence_transformers import SentenceTransformer

DB_DIR = Path("lancedb_store")
TABLE_NAME = "model3_kb"

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    db = lancedb.connect(str(DB_DIR))
    table = db.open_table(TABLE_NAME)

    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    q_vec = model.encode([query], normalize_embeddings=True)[0].tolist()

    vec_hits = table.search(q_vec).limit(top_k * 2).to_list()
    fts_hits = table.search(query, query_type="fts").limit(top_k * 2).to_list()

    # 简单 RRF 融合（兼容不同小版本的 reranker 参数差异）
    scores = {}
    by_id = {}
    for rank, h in enumerate(vec_hits):
        cid = h["chunk_id"]
        by_id[cid] = h
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
    for rank, h in enumerate(fts_hits):
        cid = h["chunk_id"]
        by_id[cid] = h
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [by_id[cid] for cid in ranked_ids]

if __name__ == "__main__":
    q = "钥匙卡读卡器在哪里？"
    hits = retrieve(q, top_k=5)
    for i, h in enumerate(hits, 1):
        print(
            f"[{i}] {h['chunk_id']} | type={h['source_type']} "
            f"| manual_p={h['manual_page']} pdf_p={h['pdf_page']}"
        )
        print("   ", h["text"][:160].replace("\n", " "))