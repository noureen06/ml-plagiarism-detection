from flask import Flask, render_template, request
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import PyPDF2

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def read_pdf(path):
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    tfidf_table = None
    semantic_table = None
    plot_path = None
    report = []

    if request.method == "POST":
        files = request.files.getlist("files")
        docs, names = [], []

        for file in files:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            if file.filename.endswith(".txt"):
                text = read_txt(path)
            else:
                text = read_pdf(path)

            docs.append(text)
            names.append(file.filename)

        # TF-IDF Similarity
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(docs)
        tfidf_sim = cosine_similarity(tfidf)

        tfidf_table = pd.DataFrame(
            tfidf_sim, index=names, columns=names
        ).to_html()

        # Heatmap only if more than 1 file
        if len(names) > 1:
            plt.figure(figsize=(6, 4))
            plt.imshow(tfidf_sim)
            plt.colorbar()
            plt.xticks(range(len(names)), names, rotation=45)
            plt.yticks(range(len(names)), names)
            plot_path = os.path.join("static", "heatmap.png")
            plt.savefig(plot_path)
            plt.close()

        # Semantic Similarity (AI-based)
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode(docs)
        semantic_sim = cosine_similarity(emb)

        semantic_table = pd.DataFrame(
            semantic_sim, index=names, columns=names
        ).to_html()

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if semantic_sim[i][j] >= 0.7:
                    report.append(
                        f"{names[i]} ↔ {names[j]} : {semantic_sim[i][j]*100:.2f}%"
                    )

    return render_template(
        "index.html",
        tfidf_table=tfidf_table,
        semantic_table=semantic_table,
        plot_path=plot_path,
        report=report
    )

if __name__ == "__main__":
app.run(host="0.0.0.0", port=5000)

