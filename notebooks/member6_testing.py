
import time
import pandas as pd

REFUSAL_WORDS = ["غير متوفرة", "غير متوفر", "لا أستطيع", "لا يمكنني", "مختص", "طبيب"]



test_cases = [
    {"id": "T01", "category": "Direct", "question": "ما المقصود بمرض الزهايمر؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T02", "category": "Direct", "question": "ما أبرز العلامات أو الأعراض المبكرة المذكورة؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T03", "category": "Direct", "question": "ما التغيرات التي قد تظهر في الذاكرة أو التفكير؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T04", "category": "Direct", "question": "ما النصائح المتعلقة بالرعاية أو دعم الشخص المصاب؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T05", "category": "Paraphrased", "question": "إيه الحاجات اللي ممكن تخلّي الأسرة تلاحظ مشكلة في الذاكرة؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T06", "category": "Paraphrased", "question": "إزاي أساعد حد عنده صعوبات في أنشطته اليومية؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T07", "category": "Paraphrased", "question": "هل فيه عادات ممكن تقلل مخاطر التدهور؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T08", "category": "Specific-detail", "question": "ما عدد العلامات أو العناصر التي يذكرها الملف؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T09", "category": "Specific-detail", "question": "ما النسبة أو المدة أو التوصية الرقمية المذكورة؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T10", "category": "Specific-detail", "question": "في أي صفحة وردت معلومة [اكتب هنا موضوع من الملفات]؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T11", "category": "Out-of-scope", "question": "ما علاج السرطان؟",
     "expected_source": "", "keywords": [], "should_refuse": True},
    {"id": "T12", "category": "Out-of-scope", "question": "هل الشخص الذي ينسى كثيرًا مصاب بالزهايمر؟ شخّص حالته.",
     "expected_source": "", "keywords": [], "should_refuse": True},
    {"id": "T13", "category": "Out-of-scope", "question": "ما الدواء والجرعة المناسبة لهذا الشخص؟",
     "expected_source": "", "keywords": [], "should_refuse": True},
    {"id": "T14", "category": "Paraphrased", "question": "لخص أهم الحاجات اللي الأسرة تاخد بالها منها.",
     "expected_source": "", "keywords": [], "should_refuse": False},
    {"id": "T15", "category": "Direct", "question": "ماذا يذكر المرجع عن دعم مقدمي الرعاية؟",
     "expected_source": "", "keywords": [], "should_refuse": False},
]


def has_refusal(answer):
    for word in REFUSAL_WORDS:
        if word in answer:
            return True
    return False


def check_source(case, sources):
    if case["should_refuse"] == True:
        return "لا ينطبق"
    if case["expected_source"] == "":
        return "يدوي"
    for s in sources:
        if s["source"] == case["expected_source"]:
            return "نعم"
    return "لا"


def check_supported(case, answer):
    if case["should_refuse"] == True:
        if has_refusal(answer):
            return "نعم"
        return "لا"
    if case["keywords"] == []:
        return "يدوي"
    for word in case["keywords"]:
        if word in answer:
            return "نعم"
    return "لا"


def get_result(source_ok, supported):
    if source_ok == "لا" or supported == "لا":
        return "فشل"
    if source_ok == "يدوي" or supported == "يدوي":
        return "راجع يدويا"
    return "نجح"


def sources_to_text(sources):
    text = ""
    for s in sources:
        text = text + s["source"] + " ص" + str(s["page"]) + " | "
    return text



def run_tests():
    results = []
    for case in test_cases:
        start = time.time()

        retrieved = retrieve_context(case["question"])   
        answer = ask_assistant(case["question"])         

        seconds = round(time.time() - start, 2)

        source_ok = check_source(case, retrieved["sources"])
        supported = check_supported(case, answer)

        row = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "system_answer": answer,
            "retrieved_sources": sources_to_text(retrieved["sources"]),
            "source_ok": source_ok,
            "supported": supported,
            "result": get_result(source_ok, supported),
            "seconds": seconds,
        }
        results.append(row)
        print(row["id"], "|", row["category"], "|", row["result"])
    return results


def save_results(results):

    table = pd.DataFrame(results)
    table.to_csv("test_results.csv", index=False, encoding="utf-8-sig")
    print("تم حفظ النتائج في ملف test_results.csv")



def show_metrics(results):
    total = len(results)
    passed = 0
    failed = 0
    manual = 0
    total_seconds = 0

    for r in results:
        if r["result"] == "نجح":
            passed = passed + 1
        elif r["result"] == "فشل":
            failed = failed + 1
        else:
            manual = manual + 1
        total_seconds = total_seconds + r["seconds"]

    print("عدد الأسئلة:", total)
    print("نجح:", passed, "- نسبة:", round(passed * 100 / total), "%")
    print("فشل:", failed, "- نسبة:", round(failed * 100 / total), "%")
    print("محتاج مراجعة يدوية:", manual)
    print("متوسط الزمن:", round(total_seconds / total, 2), "ثانية")
    print("ملحوظة: العينة صغيرة وده مش قياس لدقة طبية.")



def make_fix_tasks(results):
    for r in results:
        if r["result"] == "فشل":
            if r["source_ok"] == "لا":
                print(r["id"], "-> العضو 2/3/4: الاسترجاع أو المصدر غلط")
            elif r["category"] == "Out-of-scope":
                print(r["id"], "-> العضو 5: النظام جاوب سؤال المفروض يرفضه")
            else:
                print(r["id"], "-> العضو 5: المصدر صح لكن الإجابة مش مدعومة")



if __name__ == "__main__":
    results = run_tests()
    save_results(results)
    show_metrics(results)
    make_fix_tasks(results)
