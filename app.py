from flask import Flask, render_template, request
import os
import docx2txt
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Flask app, current folder for templates and static
app = Flask(__name__, template_folder='.', static_folder='.')

# Folder to store uploaded resumes
UPLOAD_FOLDER = 'resumes'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Function to extract text from PDF or DOCX
def extract_text(file_path):
    if file_path.endswith('.pdf'):
        text = ''
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ''
        return text
    elif file_path.endswith('.docx'):
        return docx2txt.process(file_path)
    else:
        return ''

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        job_desc = request.form['job_description']
        files = request.files.getlist('resumes')
        texts = []
        filenames = []

        for file in files:
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)
            filenames.append(file.filename)
            texts.append(extract_text(file_path))

        # TF-IDF vectorization and cosine similarity
        vectorizer = TfidfVectorizer(stop_words='english')
        vectors = vectorizer.fit_transform([job_desc] + texts)
        similarity_scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
        ranked = sorted(zip(filenames, similarity_scores), key=lambda x: x[1], reverse=True)

        return render_template('result.html', ranked=ranked)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)