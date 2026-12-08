# Alzheimer's & Memory Loss Awareness Assistant (Simple RAG)

## 1. Use Case Overview
An educational and informational RAG (Retrieval-Augmented Generation) assistant focused on **Alzheimer's disease and progressive memory loss**, helping caregivers and the general public find answers grounded strictly in trusted reference documents with source attribution.

## 2. Medical Safety & Scope Boundaries
- For **general awareness and educational information only**.
- **Does not diagnose** medical conditions or symptoms.
- **Does not prescribe medications, dosages, or personal treatment plans**, and does not replace a qualified physician.
- If an answer is not found in the provided documents, the system states that the information is unavailable rather than guessing.

## 3. Repository Structure
- `data/`: Reference PDF/TXT awareness documents.
- `notebooks/`: Main project notebook.
- `src/`: Modular Python scripts for each pipeline stage (optional/modular workflow).
- `tests/`: Evaluation questions covering direct, paraphrased, specific-detail, and unanswerable cases.
- `requirements.txt`: Required Python packages.

## 4. Team Roles (7 Members)
1. **Use Case & Knowledge Base:** Scope, medical disclaimer, and reference documents.
2. **Text Extraction & Chunking:** Document loading, cleaning, metadata, and text splitting.
3. **Embeddings & Vector Store:** Generating embeddings and storing vectors.
4. **Retrieval & Source Display:** Similarity search and returning relevant chunks with sources.
5. **Generation & Grounding:** Prompting the LLM to answer strictly from context and cite sources.
6. **Testing & Edge Cases:** Building test cases and verifying grounding/refusal behavior.
7. **Integration, README & Security:** Notebook assembly, documentation, `.gitignore`, and secret safety.

alzheimer-rag-assistant/
├── data/                        # ملفات الـ PDF/TXT الطبية المرجعية (شغل التاسك 1)
│   ├── understanding_alzheimers.pdf
│   ├── early_signs_stages.pdf
│   ├── reducing_the_Risk_of_Cognitive_Decline_and_Dementia.pdf
│   └── caregiver_guide.pdf
├── notebooks/                   # النوتبوك الأساسي للمشروع
│   └── alzheimer_rag_assistant.ipynb
├── src/                         # اختياري: لو حابين تقسموا الكود لملفات Python منفصلة
│   ├── ingest_and_chunk.py      # استخراج النصوص والتقطيع (عضو 2)
│   ├── vector_store.py          # التضمينات وقاعدة المتجهات (عضو 3)
│   ├── retriever.py             # البحث واسترجاع المصادر (عضو 4)
│   └── generator.py             # التوليد وضبط عدم الهلوسة (عضو 5)
├── tests/                       # أسئلة الاختبار وحالات التحقق (عضو 6)
│   └── test_questions.json
├── .env.example                 # نموذج لمفاتيح الـ API بدون قيم حقيقية
├── .gitignore                   # ملف منع رفع الأسرار والملفات المؤقتة على GitHub
├── requirements.txt             # المكتبات المطلوبة لتشغيل المشروع
└── README.md                    # شرح الفكرة، خطوات التشغيل، وحدود الأمان (عضو 7)