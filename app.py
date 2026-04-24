from flask import Flask, request, render_template
import os
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Models
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

qa_pipeline = pipeline("text-generation", model="distilgpt2")

# Storage
chunks = []
index = None
chat_history = []
pdf_uploaded = False


# -------- Extract Text --------
def extract_text(pdf_path):
    text = ""
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text


# -------- Chunk Text --------
def chunk_text(text, size=200):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


@app.route("/", methods=["GET", "POST"])
def index_page():
    global chunks, index, chat_history, pdf_uploaded

    if request.method == "POST":

        # Upload PDF
        if "pdf" in request.files and request.files["pdf"].filename != "":
            file = request.files["pdf"]

            if not file.filename.endswith(".pdf"):
                chat_history.append(("System", "❌ Only PDF allowed"))
                return render_template("index.html", chat=chat_history)

            path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(path)

            text = extract_text(path)

            if text.strip() == "":
                chat_history.append(("System", "❌ No text found"))
                pdf_uploaded = False
            else:
                chunks = chunk_text(text)

                embeddings = embed_model.encode(chunks)
                embeddings = np.array(embeddings).astype("float32")

                index = faiss.IndexFlatL2(embeddings.shape[1])
                index.add(embeddings)

                pdf_uploaded = True
                chat_history.append(("System", "✅ PDF processed with FAISS"))

        # Ask Question
        if "question" in request.form and request.form["question"] != "":
            question = request.form["question"]

            if not pdf_uploaded:
                chat_history.append((question, "⚠️ Upload PDF first"))
            else:
                q_embed = embed_model.encode([question])
                q_embed = np.array(q_embed).astype("float32")

                D, I = index.search(q_embed, k=3)

                context = " ".join([chunks[i] for i in I[0]])

                prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"

                result = qa_pipeline(prompt, max_length=150)
                answer = result[0]["generated_text"]

                chat_history.append((question, answer))

    return render_template("index.html", chat=chat_history)


if __name__ == "__main__":
    import os
port = int(os.environ.get("PORT", 5000))
app.run(host="0.0.0.0", port=port)