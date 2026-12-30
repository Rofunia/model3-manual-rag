import json
import re
from pathlib import Path
import fitz  # PyMuPDF

PDF_PATH = "Owners_Manual.pdf"
OUT_PAGES = "data/pdf_pages.jsonl"
OUT_CHUNKS = "data/chunks.jsonl"

# 可直接合入上一轮整理好的内饰结构化条目
INTERIOR_CALLOUTS = [
    {
        "chunk_id": "m3_2026_interior_front_01",
        "source_type": "interior_callout",
        "section": "Interior",
        "view": "front",
        "callout_id": 1,
        "manual_page": 4,
        "ref_manual_pages": [25],
        "conditional": False,
        "aliases": ["开门按钮", "电子开门", "Door open button"],
        "text": "前排标注1：开门按钮（Door open button），位于车门内把手上方；详情见 Opening Doors from the Interior（第25页）。",
    },
    {
        "chunk_id": "m3_2026_interior_front_18",
        "source_type": "interior_callout",
        "section": "Interior",
        "view": "front",
        "callout_id": 18,
        "manual_page": 4,
        "ref_manual_pages": [11, 20],
        "conditional": False,
        "aliases": ["无线充电", "手机充电器", "钥匙卡读卡器", "Wireless phone charger", "key card reader"],
        "text": "前排标注18：无线手机充电器与钥匙卡读卡器；详情见第11页与第20页。",
    },
    {
        "chunk_id": "m3_2026_interior_rear_01",
        "source_type": "interior_callout",
        "section": "Interior",
        "view": "rear",
        "callout_id": 1,
        "manual_page": 5,
        "ref_manual_pages": [9],
        "conditional": True,
        "aliases": ["后排屏", "后排触摸屏", "Rear touchscreen"],
        "text": "后排标注1：后排触摸屏（视配置而定）；详情见第9页。",
    },
]

def extract_manual_page(text: str) -> int | None:
    # 常见页脚/页眉会出现单独的页码行，按需微调
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[-3:] + lines[:3]:
        if re.fullmatch(r"\d{1,3}", ln):
            return int(ln)
    return None

def simple_chunks(page_record: dict, max_chars: int = 1200, overlap: int = 150):
    text = page_record["text"]
    if not text:
        return
    start = 0
    idx = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        yield {
            "chunk_id": f"pdf_p{page_record['pdf_page']}_c{idx}",
            "source_type": "pdf_text",
            "pdf_page": page_record["pdf_page"],
            "manual_page": page_record["manual_page"],
            "text": text[start:end],
        }
        if end == len(text):
            break
        start = max(0, end - overlap)
        idx += 1

def main():
    Path("data").mkdir(exist_ok=True)
    doc = fitz.open(PDF_PATH)

    page_records = []
    chunk_records = []

    for i, page in enumerate(doc, start=1):
        raw = page.get_text("text")
        cleaned = re.sub(r"[ \t]+", " ", raw).strip()
        rec = {
            "pdf_page": i,
            "manual_page": extract_manual_page(raw),
            "char_len": len(cleaned),
            "text": cleaned,
        }
        page_records.append(rec)
        chunk_records.extend(simple_chunks(rec))

    # 合入内饰结构化条目
    for item in INTERIOR_CALLOUTS:
        item["vehicle"] = "Tesla Model 3"
        item["model_year"] = "2024+"
        item["software_version"] = "2026.44.25"
        item["region"] = "North America"
        chunk_records.append(item)

    with open(OUT_PAGES, "w", encoding="utf-8") as f:
        for r in page_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(OUT_CHUNKS, "w", encoding="utf-8") as f:
        for r in chunk_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    empty_pages = sum(1 for r in page_records if r["char_len"] < 50)
    print(f"Pages: {len(page_records)}, Low-text/image pages: {empty_pages}, Total chunks: {len(chunk_records)}")

if __name__ == "__main__":
    main()