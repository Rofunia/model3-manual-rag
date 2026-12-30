import os
import re
from pathlib import Path
import lancedb
from sentence_transformers import SentenceTransformer
from google import genai

DB_DIR = Path("lancedb_store")
TABLE_NAME = "model3_kb"
MODEL_NAME = "gemini-3.5-flash-lite"  # 如需更强推理可换对应可用模型

EMBED_MODEL = SentenceTransformer("BAAI/bge-m3", device="cpu")


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    db = lancedb.connect(str(DB_DIR))
    table = db.open_table(TABLE_NAME)

    q_vec = EMBED_MODEL.encode([query], normalize_embeddings=True)[0].tolist()
    vec_hits = table.search(q_vec).limit(top_k * 2).to_list()
    fts_hits = table.search(query, query_type="fts").limit(top_k * 2).to_list()

    scores, by_id = {}, {}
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


def ask(query: str, top_k: int = 5) -> None:
    hits = retrieve(query, top_k=top_k)

    context_blocks = []
    ref_map = {}
    for i, h in enumerate(hits, 1):
        tag = f"C{i}"
        ref_map[tag] = h
        snippet = re.sub(r"\s+", " ", h["text"]).strip()[:700]
        context_blocks.append(
            f"[{tag}] chunk_id={h['chunk_id']} | type={h['source_type']} "
            f"| manual_p={h['manual_page']} | pdf_p={h['pdf_page']}\n{snippet}"
        )

    prompt = (
        "你是 Tesla Model 3 车主手册问答助手。只能依据下方提供的资料回答，"
        "每句关键结论末尾必须附带 [C1] 这类引用标记；若资料不足请明确说明，"
        "涉及 if equipped 或地区差异时必须标出。\n\n"
        f"问题：{query}\n\n"
        "参考资料：\n" + "\n\n".join(context_blocks)
    )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)

    print("\n=== 回答 ===")
    print(resp.text)

    print("\n=== 引用明细 ===")
    for tag, h in ref_map.items():
        excerpt = re.sub(r"\s+", " ", h["text"]).strip()[:140]
        print(
            f"[{tag}] {h['chunk_id']} | manual_p={h['manual_page']} "
            f"| pdf_p={h['pdf_page']} | {excerpt}"
        )


if __name__ == "__main__":
    while True:
        q = input("\n输入问题（回车退出）：").strip()
        if not q:
            break
        ask(q, top_k=5)