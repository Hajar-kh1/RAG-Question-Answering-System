# University Regulations RAG Assistant

An Arabic retrieval-augmented generation system that answers questions from
university regulations and guides. The knowledge base contains PDF documents
covering academic procedures, the student guide, and cooperative training.

## Pipeline

1. PDF text is extracted with `pypdf`.
2. Empty lines, page numbers, repeated headers/footers, and duplicate pages are removed.
3. Text is split into overlapping chunks before embedding.
4. `paraphrase-multilingual-MiniLM-L12-v2` creates multilingual embeddings.
5. Normalized embeddings are stored in a FAISS inner-product index for cosine search.
6. Retrieval combines semantic similarity with Arabic lexical overlap and returns five chunks.
7. Gemini 2.5 Flash answers using only the retrieved context.
8. Gradio displays the answer and its source chunks.

## Chunking rationale

The current implementation uses 900-character chunks with a 150-character overlap.
The overlap reduces information loss when a university rule crosses a chunk boundary.

## Setup and run

Create a `.env` file containing:

```text
GOOGLE_API_KEY=your_key_here
```

Install the dependencies and launch the application:

```powershell
uv sync
uv run python main.py
```

## Evaluation

The evaluation suite is integrated into `main.py`. It contains three domain questions
and measures:

- source hit rate: whether the expected PDF appears in the top-five results;
- retrieval quality: expected-term coverage in retrieved chunks;
- answer relevance: expected-term coverage in the generated answer;
- context faithfulness: semantic support for answer statements in retrieved chunks.

The evaluation runs automatically before the Gradio interface starts:

```powershell
uv run python main.py
```

The command prints the overall metrics, each question's result, failure reason, and
suggested improvement in the terminal, then launches the interface without creating
additional files. Manual
review of generated answers is recommended before presenting the final results.
