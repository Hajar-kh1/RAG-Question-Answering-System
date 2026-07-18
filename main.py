import os
import re
import sys
import ctypes
from collections import Counter

import faiss
import google.generativeai as genai
import gradio as gr
import arabic_reshaper
import numpy as np
from bidi.algorithm import get_display
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


if os.name == "nt":
    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    ctypes.windll.kernel32.SetConsoleCP(65001)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


PDF_FOLDER = "university_files"
NOT_FOUND_MESSAGE = "لم أجد الإجابة في لوائح الجامعة المتاحة."
ASSISTANT_INTRODUCTION = (
    "أنا مساعد الأنظمة الجامعية، ووظيفتي مساعدتك في البحث عن المعلومات "
    "والإجابة عن أسئلتك بالاعتماد على لوائح الجامعة وملفات PDF المتاحة، "
    "مثل شروط التدريب والتسجيل والتخرج."
)


load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("The GOOGLE_API_KEY environment variable is missing from the .env file.")

genai.configure(api_key=api_key)


def clean_extracted_text(text, repeated_lines=None):
    cleaned_lines = []
    repeated_lines = repeated_lines or set()

    for raw_line in text.splitlines():
        line = " ".join(raw_line.split()).strip()

        if not line:
            continue
        if line in repeated_lines:
            continue
        if re.fullmatch(r"[0-9٠-٩]+", line):
            continue
        if line == "مقرر التدريب التعاوني":
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def load_pdf_documents(folder_path):
    pdf_pages = []

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"The PDF folder does not exist: {folder_path}")

    for file_name in sorted(os.listdir(folder_path)):
        if not file_name.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(folder_path, file_name)
        reader = PdfReader(file_path)
        raw_pages = [page.extract_text() or "" for page in reader.pages]
        line_counts = Counter()

        for raw_text in raw_pages:
            unique_page_lines = {
                " ".join(line.split()).strip()
                for line in raw_text.splitlines()
                if line.strip()
            }
            line_counts.update(unique_page_lines)

        repeated_lines = {
            line for line, count in line_counts.items()
            if count >= 3 and len(line) <= 120
        }
        seen_pages = set()

        for page_number, raw_text in enumerate(raw_pages, start=1):
            text = clean_extracted_text(raw_text, repeated_lines)

            if text and text not in seen_pages:
                seen_pages.add(text)
                pdf_pages.append({
                    "text": text,
                    "source": file_name,
                    "page": page_number,
                })

    return pdf_pages


def split_text(text, chunk_size=900, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


pdf_documents = load_pdf_documents(PDF_FOLDER)
documents = []

for pdf_document in pdf_documents:
    for chunk in split_text(pdf_document["text"]):
        documents.append({
            "text": chunk,
            "source": pdf_document["source"],
            "page": pdf_document["page"],
        })

if not documents:
    raise ValueError("No readable text was extracted from the available PDF files.")

document_texts = [document["text"] for document in documents]
embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

embeddings = embedding_model.encode(
    document_texts,
    show_progress_bar=True,
    convert_to_numpy=True,
).astype("float32")

faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)


def normalize_arabic(text):
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[ًٌٍَُِّْـ]", "", text)
    return re.sub(r"[^\w\s]", " ", text.lower())


def is_identity_question(query):
    normalized_query = normalize_arabic(query)
    identity_phrases = (
        "من انت",
        "مين انت",
        "وش انت",
        "ما اسمك",
        "وش اسمك",
        "ما وظيفتك",
        "وش وظيفتك",
        "ايش وظيفتك",
        "ماذا تفعل",
        "وش تسوي",
        "عرف بنفسك",
    )
    return any(phrase in normalized_query for phrase in identity_phrases)


def lexical_overlap(query, text):
    ignored_terms = {"ماهي", "ماذا", "ما", "هي", "عن", "في", "من", "على"}
    query_terms = {
        term
        for term in normalize_arabic(query).split()
        if len(term) > 2 and term not in ignored_terms
    }

    if not query_terms:
        return 0.0

    document_terms = set(normalize_arabic(text).split())
    return len(query_terms & document_terms) / len(query_terms)


def retrieve_documents(query, top_k=5):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
    ).astype("float32")
    faiss.normalize_L2(query_embedding)

    candidate_count = min(max(top_k * 4, 20), len(documents))
    scores, indices = index.search(query_embedding, candidate_count)
    results = []

    for position, document_index in enumerate(indices[0]):
        if document_index < 0:
            continue

        document = documents[document_index]
        semantic_score = float(scores[0][position])
        keyword_score = lexical_overlap(query, document["text"])

        results.append({
            **document,
            "score": semantic_score,
            "ranking_score": semantic_score + (0.20 * keyword_score),
        })

    results.sort(key=lambda item: item["ranking_score"], reverse=True)
    return results[:top_k]


model = genai.GenerativeModel("gemini-2.5-flash")


def generate_answer(query, retrieved_docs):
    if not retrieved_docs or retrieved_docs[0]["score"] < 0.30:
        return NOT_FOUND_MESSAGE

    context_parts = []

    for document in retrieved_docs:
        context_parts.append(
            f"المصدر: {document['source']}\n"
            f"الصفحة: {document['page']}\n"
            f"النص:\n{document['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)
    prompt = f"""
أنت مساعد متخصص في الأنظمة واللوائح الجامعية.
أجب عن السؤال اعتمادًا فقط على النصوص الموجودة في السياق.

التعليمات:
- استخرج الإجابة المباشرة من السياق ولا تكتفِ بتكرار السؤال.
- لا تستخدم معلومات من خارج السياق.
- إذا لم تكن الإجابة موجودة بوضوح، أجب فقط: {NOT_FOUND_MESSAGE}
- اجعل الإجابة واضحة ومنظمة، واستخدم نقاطًا عند وجود عدة شروط.
- اذكر اسم الملف ورقم الصفحة التي استندت إليها.
- أجب باللغة نفسها التي استخدمها المستخدم.

السياق:
{context}

السؤال:
{query}

الإجابة:
"""

    try:
        response = model.generate_content(prompt)
        answer = getattr(response, "text", "").strip()
        return answer or NOT_FOUND_MESSAGE
    except Exception as error:
        print(f"Gemini error: {error}")
        return "Error generating the answer. Please verify your Gemini API key and try again."


def chatbot_interface(query):
    query = (query or "").strip()

    if not query:
        return "اكتبي سؤالًا أولًا.", ""

    if is_identity_question(query):
        return ASSISTANT_INTRODUCTION, ""

    retrieved_docs = retrieve_documents(query)
    answer = generate_answer(query, retrieved_docs)
    source_blocks = []

    for document in retrieved_docs:
        source_blocks.append(
            f"المصدر: {document['source']}\n"
            f"الصفحة: {document['page']}\n"
            f"درجة التشابه: {document['score']:.4f}\n"
            f"النص: {document['text']}"
        )

    return answer, ("\n" + "-" * 50 + "\n").join(source_blocks)


EVALUATION_CASES = [
    ("متى يصل الطالب للحرمان؟", ["الحرمان"], "academic-procedures-2025.pdf"),
    ("ما شروط التدريب التعاوني؟", ["التدريب", "التعاوني"], "coop_training.pdf"),
    ("ما متطلبات التخرج؟", ["التخرج"], "academic-procedures-2025.pdf"),
]


def calculate_faithfulness(answer, retrieved_docs, threshold=0.35):
    """Estimate how many answer statements are semantically supported by the context."""
    statements = [
        statement.strip()
        for statement in re.split(r"[.!؟\n]+", answer)
        if len(statement.split()) >= 3 and not statement.startswith(("المصدر", "الصفحة"))
    ]

    if not statements or not retrieved_docs:
        return 0.0

    statement_embeddings = embedding_model.encode(
        statements, convert_to_numpy=True
    ).astype("float32")
    context_embeddings = embedding_model.encode(
        [doc["text"] for doc in retrieved_docs], convert_to_numpy=True
    ).astype("float32")
    faiss.normalize_L2(statement_embeddings)
    faiss.normalize_L2(context_embeddings)
    similarities = np.matmul(statement_embeddings, context_embeddings.T)
    supported_statements = np.max(similarities, axis=1) >= threshold
    return float(np.mean(supported_statements))


def evaluate_system():
    """Evaluate retrieval, relevance, and semantic faithfulness on three questions."""
    results = []

    for question, expected_terms, expected_source in EVALUATION_CASES:
        retrieved_docs = retrieve_documents(question)
        answer, _ = chatbot_interface(question)
        context = normalize_arabic(" ".join(doc["text"] for doc in retrieved_docs))
        normalized_answer = normalize_arabic(answer)
        terms = [normalize_arabic(term) for term in expected_terms]
        generation_ok = not answer.startswith("Error generating the answer.")
        source_hit = any(doc["source"] == expected_source for doc in retrieved_docs)
        retrieval_quality = sum(term in context for term in terms) / len(terms)
        answer_relevance = (
            sum(term in normalized_answer for term in terms) / len(terms)
            if generation_ok else None
        )
        faithfulness = (
            calculate_faithfulness(answer, retrieved_docs) if generation_ok else None
        )

        if not source_hit:
            finding = "Failed: the expected PDF was not retrieved."
            improvement = "Improve retrieval or add more representative document chunks."
        elif retrieval_quality < 1.0:
            finding = "Partial: retrieved context is missing expected terms."
            improvement = "Review chunking and retrieval ranking."
        elif not generation_ok:
            finding = "Not scored: Gemini API did not generate an answer."
            improvement = "Retry when the API key and quota are available."
        elif answer_relevance < 1.0:
            finding = "Partial: the answer is missing expected terms."
            improvement = "Strengthen the prompt or review the expected answer terms."
        elif faithfulness < 0.70:
            finding = "Partial: some answer statements have weak contextual support."
            improvement = "Use stricter grounding instructions or a higher retrieval threshold."
        else:
            finding = "Passed: retrieval and generated answer met the checks."
            improvement = "No immediate change required; keep manual review for final validation."

        results.append({
            "question": question,
            "answer": answer,
            "source_hit": source_hit,
            "retrieval_quality": retrieval_quality,
            "answer_relevance": answer_relevance,
            "faithfulness": faithfulness,
            "finding": finding,
            "improvement": improvement,
        })

    completed = [result for result in results if result["answer_relevance"] is not None]
    source_score = sum(result["source_hit"] for result in results) / len(results)
    retrieval_score = sum(result["retrieval_quality"] for result in results) / len(results)
    answer_score = (
        sum(result["answer_relevance"] for result in completed) / len(completed)
        if completed else None
    )
    faithfulness_score = (
        sum(result["faithfulness"] for result in completed) / len(completed)
        if completed else None
    )

    print("\n=== RAG EVALUATION ===")
    print(f"Questions: {len(results)}")
    print(f"Successful generations: {len(completed)}/{len(results)}")
    print(f"Source hit rate: {source_score:.1%}")
    print(f"Retrieval quality: {retrieval_score:.1%}")
    print(
        f"Answer relevance: {answer_score:.1%}"
        if answer_score is not None else "Answer relevance: Not scored (API errors)"
    )
    print(
        f"Context faithfulness: {faithfulness_score:.1%}"
        if faithfulness_score is not None else "Context faithfulness: Not scored (API errors)"
    )

    for result in results:
        relevance = (
            f"{result['answer_relevance']:.1%}"
            if result["answer_relevance"] is not None
            else "Not scored (API error)"
        )
        faithfulness = (
            f"{result['faithfulness']:.1%}"
            if result["faithfulness"] is not None
            else "Not scored (API error)"
        )
        displayed_question = get_display(arabic_reshaper.reshape(result["question"]))
        print(f"\nQuestion: {displayed_question}")
        print("Answer:")
        for answer_line in result["answer"].splitlines():
            displayed_line = get_display(arabic_reshaper.reshape(answer_line))
            print(f"  {displayed_line}")
        print(f"Source retrieved: {'Yes' if result['source_hit'] else 'No'}")
        print(f"Retrieval quality: {result['retrieval_quality']:.1%}")
        print(f"Answer relevance: {relevance}")
        print(f"Context faithfulness: {faithfulness}")
        print(f"Finding: {result['finding']}")
        print(f"Suggested improvement: {result['improvement']}")

    passed = sum(result["finding"].startswith("Passed") for result in results)
    print(f"\nOverall findings: {passed}/{len(results)} cases passed all automatic checks.")
    print("Semantic faithfulness is an automatic proxy; manually review final answers.\n")


APP_CSS = """
body, .gradio-container { direction: rtl; font-family: "Segoe UI", Tahoma, Arial, sans-serif !important; }
.gradio-container {
    max-width: 980px !important; margin: 0 auto !important; padding: 28px 18px 48px !important;
    background: radial-gradient(circle at 8% 5%, rgba(34,195,214,.12), transparent 28%), radial-gradient(circle at 92% 95%, rgba(91,64,190,.1), transparent 30%); }
#app-header {
    border: 1px solid rgba(14,165,183,.18); border-radius: 24px; padding: 26px 30px;
    margin-bottom: 22px; background: linear-gradient(135deg, rgba(8,38,60,.98), rgba(37,44,105,.96));
    box-shadow: 0 16px 45px rgba(15,23,42,.16); }
#logo { min-width: 130px; }
#logo img { width: 118px !important; height: 118px !important; object-fit: contain !important; margin: auto; }
#header-copy {
    color: white; padding: 7px 8px; text-align: center; display: flex; min-height: 118px;
    flex-direction: column; align-items: center; justify-content: center; }
#header-copy h1 { font-size: 2rem; margin: 0 0 9px; line-height: 1.35; }
#header-copy p { color: #d8f7fb; font-size: 1rem; margin: 0; line-height: 1.9; }
#main-card {
    border: 1px solid rgba(148,163,184,.22); border-radius: 22px; padding: 22px;
    background: rgba(255,255,255,.92); box-shadow: 0 12px 35px rgba(15,23,42,.08); }
#question textarea, #answer textarea, #sources textarea { line-height: 1.9 !important; font-size: 1rem !important; }
#ask-button {
    background: linear-gradient(100deg, #08a9bd, #5541ba) !important; border: 0 !important;
    color: white !important; font-weight: 700 !important; }
#ask-button, #clear-button { min-height: 44px; }
#suggestions button { border-radius: 999px !important; font-size: .9rem !important; }
#hint { color: #64748b; font-size: .9rem; text-align: center; margin-top: 14px; }
footer { display: none !important; }
@media (max-width: 640px) {
    #app-header { padding: 20px 16px; text-align: center; }
    #header-copy h1 { font-size: 1.55rem; }
    #logo img { width: 90px !important; height: 90px !important; } }
"""


with gr.Blocks(
    title="مساعد الأنظمة الجامعية",
    theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="indigo"),
    css=APP_CSS,
) as interface:
    with gr.Row(elem_id="app-header", equal_height=True):
        gr.Image(
            value="assets/university-logo.png", show_label=False, interactive=False,
            container=False, elem_id="logo",
        )
        gr.HTML(
            """<div id="header-copy"><h1>مساعد الأنظمة الجامعية</h1>
            <p>اسأل عن التدريب، والتسجيل، والتخرج، وكل ما ورد في لوائح الجامعة.</p></div>"""
        )

    with gr.Column(elem_id="main-card"):
        question = gr.Textbox(
            lines=3, placeholder="مثال: ماهي شروط التدريب التعاوني؟",
            label="اكتب سؤالك", rtl=True, elem_id="question",
        )
        with gr.Row(elem_id="suggestions"):
            deprivation_question = gr.Button("متى يصل الطالب للحرمان؟", size="sm")
            graduation_question = gr.Button("ما متطلبات التخرج؟", size="sm")
        with gr.Row():
            ask_button = gr.Button("إرسال السؤال", variant="primary", elem_id="ask-button")
            clear_button = gr.Button("مسح", variant="secondary", elem_id="clear-button")
        answer = gr.Textbox(
            label="الإجابة", lines=8, rtl=True, interactive=False, elem_id="answer",
        )
        with gr.Accordion("المصادر المسترجعة", open=False):
            sources = gr.Textbox(
                label="تفاصيل المصادر", lines=10, rtl=True, interactive=False, elem_id="sources",
            )
        gr.HTML("<p id='hint'>تُبنى الإجابات على ملفات ولوائح الجامعة المتاحة في النظام.</p>")

    ask_button.click(chatbot_interface, inputs=question, outputs=[answer, sources])
    question.submit(chatbot_interface, inputs=question, outputs=[answer, sources])
    deprivation_question.click(
        fn=lambda: ("متى يصل الطالب للحرمان؟", *chatbot_interface("متى يصل الطالب للحرمان؟")),
        outputs=[question, answer, sources],
    )
    graduation_question.click(
        fn=lambda: ("ما متطلبات التخرج؟", *chatbot_interface("ما متطلبات التخرج؟")),
        outputs=[question, answer, sources],
    )
    clear_button.click(
        fn=lambda: ("", "", ""), outputs=[question, answer, sources], queue=False,
    )


if __name__ == "__main__":
    evaluate_system()
    interface.launch()
