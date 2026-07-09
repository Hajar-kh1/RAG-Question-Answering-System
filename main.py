#import  libraries
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai
import os
from dotenv import load_dotenv
import gradio as gr
#load API key 
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

#load training dataset
df = pd.read_csv("train.csv")

print(df.head())
print(df.columns)
print(df.shape)

#clean the dataset
df = df.dropna(subset=["question", "answers"])
df = df.drop_duplicates(subset=["question", "answers"])
df = df.reset_index(drop=True)

#crate documents from questions and answers
documents = (
    "Question: " + df["question"].astype(str) +
    "\nAnswer: " + df["answers"].astype(str)
).tolist()

print(documents[0])
print(len(documents))

#create embeddings for all documents using SentenceTransformer
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedding_model.encode(documents, show_progress_bar=True , convert_to_numpy=True).astype("float32")
print(embeddings.shape)

#Store embeddings in FAISS vector database
faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

print("Number of vectors in the index:", index.ntotal)

#retrieve top-k most relevant documents 
def retrieve_document(query, top_k=3):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = [(documents[i], scores[0][j]) for j, i in enumerate(indices[0])]

    return results

#load the generative model
model = genai.GenerativeModel("gemini-2.5-flash")

#generate an answer based on the retrieved documents
def generate_answer(query):
    retrieved_docs = retrieve_document(query)

    best_score = retrieved_docs[0][1]

    if best_score < 0.65:
        return "I couldn't find the answer in the provided data."

    context = "\n\n".join([doc for doc, score in retrieved_docs])

    prompt = f"""
You are a helpful assistant.

Answer the question ONLY using the context below.
If the answer is not found in the context, say:
"I couldn't find the answer in the provided data."

Give a short and natural answer.
If there are multiple answers, separate them with commas.

Context:
{context}

Question:
{query}

Answer:
"""

    response = model.generate_content(prompt)

    answer = response.text.strip()
    answer = answer.replace("[", "").replace("]", "")
    answer = answer.replace("'", "").replace('"', "")

    return answer

#test the retrieval and answer generation
query = "Who is Justin Bieber's brother?"

results = retrieve_document(query)

for doc, score in results:
    print(f"Score: {score:.4f}, Document: {doc}")
    print("----------")

response = generate_answer(query)

print("Generated Answer:", response)
#create a Gradio interface for the chatbot
def chatbot_interface(query):
    answer = generate_answer(query)
    retrieve_docs = retrieve_document(query)
    sources = "" 
    for doc, score in retrieve_docs:
        sources += f"Score: {score:.4f}, Document: {doc}\n----------\n"
    return answer, sources

#evaluate the model on a test dataset
test_df = pd.read_csv("test.csv")

test_questions = test_df.head(5)
for i, row in test_questions.iterrows():
    query = row["question"]
    expected = row["answers"]
    prediction = generate_answer(query)

    print("Question:", query)
    print("Expected:", expected)
    print("Prediction:", prediction)
    print("====================")

#build the Gradio interface
interface= gr.Interface(
    fn=chatbot_interface,
    inputs=gr.Textbox(lines=2, placeholder="Enter your question here..."),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Retrieved Documents")],
    title="RAG Question Answering System",
    description="Ask a question and get an answer based on the provided context."
)

interface.launch()