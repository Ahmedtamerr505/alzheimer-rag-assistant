



TOP_K = 4              
PAGE_BASE = 1          
STORED_PAGE_BASE = 0   
MAX_DISTANCE = None   
cache = {}


def get_vector_store():
    if "store" not in cache:
        cache["store"] = load_vector_store()   
    return cache["store"]


def get_file_name(metadata):
    path = str(metadata.get("source", "مصدر غير معروف"))
    path = path.replace("\\", "/")      
    return path.split("/")[-1]          

def get_page_number(metadata):
    page = metadata.get("page")
    if page is None:
        return None
    return int(page) - STORED_PAGE_BASE + PAGE_BASE



def search_chunks(question, k=TOP_K):
    store = get_vector_store()
    results = store.similarity_search_with_score(question, k=k)

    chunks = []
    for doc, score in results:
        if MAX_DISTANCE is not None and score > MAX_DISTANCE:
            continue

        chunk = {
            "text": doc.page_content.strip(),
            "source": get_file_name(doc.metadata),
            "page": get_page_number(doc.metadata),
            "score": float(score),
        }
        chunks.append(chunk)
    return chunks



def build_context(chunks):
    parts = []
    number = 1
    for c in chunks:
        if c["page"] is None:
            page_text = "ص ؟"
        else:
            page_text = "ص " + str(c["page"])

        part = "[" + str(number) + "] (المصدر: " + c["source"] + " - " + page_text + ")\n" + c["text"]
        parts.append(part)
        number = number + 1

    return "\n\n".join(parts)



def get_sources(chunks):
    sources = []
    seen = []   
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.append(key)
            sources.append({"source": c["source"], "page": c["page"]})
    return sources



def retrieve_context(question, k=TOP_K):
    question = (question or "").strip()


    empty = {"question": question, "found": False, "context": "", "sources": [], "chunks": []}


    if question == "":
        return empty

    
    try:
        chunks = search_chunks(question, k)
    except Exception as e:
        empty["error"] = str(e)
        return empty


    if len(chunks) == 0:
        return empty

    return {
        "question": question,
        "found": True,
        "context": build_context(chunks),
        "sources": get_sources(chunks),
        "chunks": chunks,
    }



def format_sources(sources):
    if len(sources) == 0:
        return ""

    lines = []
    for s in sources:
        if s["page"] is None:
            lines.append("- " + s["source"])
        else:
            lines.append("- " + s["source"] + " (ص " + str(s["page"]) + ")")

    return "المصادر:\n" + "\n".join(lines)



if __name__ == "__main__":
    test_questions = [
        "ما المقصود بمرض الزهايمر؟",
        "إيه الحاجات اللي ممكن تخلّي الأسرة تلاحظ مشكلة في الذاكرة؟",
        "ما علاج السرطان؟",
    ]
    for q in test_questions:
        out = retrieve_context(q)
        print("=" * 60)
        print("السؤال:", q, "| found =", out["found"])
        for c in out["chunks"]:
            print("  score=%.3f | %s ص%s | %s..." % (c["score"], c["source"], c["page"], c["text"][:80]))
        print(format_sources(out["sources"]))
