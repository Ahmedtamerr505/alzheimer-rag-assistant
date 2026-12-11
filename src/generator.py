    if not api_key:
        raise EnvironmentError(
            "Missing GEMINI_API_KEY. Add it to your environment or Colab Secrets."
        )

    client = genai.Client(api_key=api_key)
    response = client.interactions.create(
        model=model or DEFAULT_MODEL,
        input=prompt,
    )

    answer = getattr(response, "output_text", None)
    if not answer or not answer.strip():
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()


def generate_answer(
    question: str,
    retrieved: dict[str, Any],
    model: str | None = None,
) -> str:
    """
    Generate a grounded answer from a retrieval result.
    Returns a plain string to match Member 6's testing script.
    """
    question = (question or "").strip()
    if not question:
        return "من فضلك اكتب سؤالًا أولًا."

    if _is_out_of_scope(question):
        return OUT_OF_SCOPE_MESSAGE + "\n\n" + MEDICAL_DISCLAIMER

    if not isinstance(retrieved, dict) or not retrieved.get("found"):
        return NO_INFORMATION_MESSAGE + "\n\n" + MEDICAL_DISCLAIMER

    context = str(retrieved.get("context") or "").strip()
    if not context:
        return NO_INFORMATION_MESSAGE + "\n\n" + MEDICAL_DISCLAIMER

    prompt = SYSTEM_PROMPT.format(context=context, question=question)
    answer = _call_gemini(prompt, model=model)

    sources_text = _format_sources(retrieved.get("sources") or [])
    if sources_text:
        answer = answer + "\n\n" + sources_text

    return answer + "\n\n" + MEDICAL_DISCLAIMER


def ask_assistant(
    question: str,
    retrieved: dict[str, Any] | None = None,
    retriever: Callable[[str], dict[str, Any]] | None = None,
    model: str | None = None,
) -> str:
    """
    End-to-end function expected by Member 6:
        answer = ask_assistant(question)

    Optional retrieved/retriever arguments allow testing without FAISS or an
    LLM call. The normal team workflow calls ask_assistant(question).
    """
    question = (question or "").strip()
    if not question:
        return "من فضلك اكتب سؤالًا أولًا."

    if _is_out_of_scope(question):
        return OUT_OF_SCOPE_MESSAGE + "\n\n" + MEDICAL_DISCLAIMER

    try:
        if retrieved is None:
            retrieval_function = retriever or _load_default_retriever()
            retrieved = retrieval_function(question)
    except Exception:
        return (
            "تعذر استرجاع المعلومات من قاعدة المعرفة حاليًا. "
            "يرجى التأكد من تجهيز قاعدة البيانات ثم المحاولة مرة أخرى.\n\n"
            + MEDICAL_DISCLAIMER
        )

    if not isinstance(retrieved, dict) or retrieved.get("error"):
        return (
            "تعذر استرجاع المعلومات من قاعدة المعرفة حاليًا. "
            "يرجى التأكد من تجهيز قاعدة البيانات ثم المحاولة مرة أخرى.\n\n"
            + MEDICAL_DISCLAIMER
        )

    return generate_answer(question, retrieved, model=model)


if __name__ == "__main__":
    print(
        "Generator module is ready. Set GEMINI_API_KEY, build the vector store, "
        "then call ask_assistant('ما المقصود بمرض ألزهايمر؟')."
    )

