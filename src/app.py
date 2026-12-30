import os
import re
from pathlib import Path
import fitz  # PyMuPDF
import lancedb
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "lancedb_store"
PDF_PATH = BASE_DIR / "Owners_Manual.pdf"
TABLE_NAME = "model3_kb"
MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Model 3 手册问答 Demo", layout="wide")


@st.cache_resource(show_spinner="正在加载 Embedding 模型与知识库...")
def load_resources():
    embed_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    db = lancedb.connect(str(DB_DIR))
    table = db.open_table(TABLE_NAME)
    pdf_doc = fitz.open(str(PDF_PATH)) if PDF_PATH.exists() else None
    return embed_model, table, pdf_doc


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    embed_model, table, _ = load_resources()
    q_vec = embed_model.encode([query], normalize_embeddings=True)[0].tolist()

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


def generate_answer(query: str, hits: list[dict], api_key: str) -> str:
    context_blocks = []
    for i, h in enumerate(hits, 1):
        tag = f"C{i}"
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

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return resp.text or ""


def render_pdf_page_png(pdf_page: int, zoom: float = 1.4) -> bytes | None:
    _, _, pdf_doc = load_resources()
    if pdf_doc is None or pdf_page < 1 or pdf_page > len(pdf_doc):
        return None
    page = pdf_doc[pdf_page - 1]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    return pix.tobytes("png")


def linkify_citations(answer: str) -> str:
    # 将 [C1] / [C1, C3] 转成可读徽章样式，方便视觉对照
    def _repl(match):
        inner = match.group(1)
        return f"**`[{inner}]`**"

    return re.sub(r"\[(C\d+(?:\s*,\s*C\d+)*)\]", _repl, answer)


def main():
    st.title("Tesla Model 3 (2024+) 手册问答 Demo")
    st.caption("混合检索（LanceDB Vector + FTS/RRF）+ Gemini 文本引用 + PDF 原页按需回溯")

    default_key = os.environ.get("GEMINI_API_KEY", "")
    with st.sidebar:
        st.header("设置")
        api_key = st.text_input("GEMINI_API_KEY", value=default_key, type="password")
        top_k = st.slider("召回条数 (top_k)", min_value=3, max_value=8, value=5)
        st.divider()
        st.markdown("快捷示例：")
        examples = [
            "钥匙卡读卡器在哪里？",
            "怎么重启触摸屏？",
            "后排有哪些配置（if equipped）？",
        ]
        for ex in examples:
            if st.button(ex, use_container_width=True):
                st.session_state["pending_query"] = ex

    if "history" not in st.session_state:
        st.session_state.history = []

    query = st.chat_input("输入关于 Model 3 手册或内饰的问题...")
    if "pending_query" in st.session_state:
        query = st.session_state.pop("pending_query")

    if query:
        if not api_key:
            st.error("请先在左侧填入 GEMINI_API_KEY 或设置环境变量。")
        else:
            with st.spinner("检索并生成带引用的回答..."):
                hits = retrieve(query, top_k=top_k)
                answer = generate_answer(query, hits, api_key=api_key)
            st.session_state.history.append({"q": query, "a": answer, "hits": hits})

    col_chat, col_ref = st.columns([1.35, 1], gap="large")

    with col_chat:
        st.subheader("问答区")
        if not st.session_state.history:
            st.info("在下方输入框提问，或点击左侧快捷示例开始。")
        for idx, turn in enumerate(st.session_state.history):
            with st.chat_message("user"):
                st.write(turn["q"])
            with st.chat_message("assistant"):
                st.markdown(linkify_citations(turn["a"]))
                if st.button("查看本轮引用", key=f"sel_{idx}"):
                    st.session_state.active_turn = idx

    with col_ref:
        st.subheader("引用面板")
        if not st.session_state.history:
            st.caption("暂无引用。")
        else:
            active_idx = st.session_state.get("active_turn", len(st.session_state.history) - 1)
            active_turn = st.session_state.history[active_idx]
            st.caption(f"当前对照问题：{active_turn['q']}")

            for i, h in enumerate(active_turn["hits"], 1):
                tag = f"C{i}"
                title = (
                    f"[{tag}] {h['chunk_id']} · manual_p={h['manual_page']} · pdf_p={h['pdf_page']}"
                )
                with st.expander(title, expanded=(i == 1)):
                    st.write(h["text"])
                    pdf_p = int(h.get("pdf_page", -1))
                    if pdf_p > 0 and PDF_PATH.exists():
                        if st.checkbox(f"预览 PDF 第 {pdf_p} 页", key=f"img_{active_idx}_{i}"):
                            png = render_pdf_page_png(pdf_p)
                            if png:
                                st.image(png, use_container_width=True)
                    else:
                        st.caption("该条目为结构化标注或缺少有效 pdf_page，暂无对应原页预览。")


if __name__ == "__main__":
    main()