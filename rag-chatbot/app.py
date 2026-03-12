from flask import Flask, render_template, request, jsonify
import tempfile, os
from dotenv import load_dotenv
from backend.rag_pipeline import load_and_index_document, get_answer

load_dotenv()
app = Flask(__name__)
vectorstore = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    global vectorstore
    try:
        file = request.files['file']
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            file.save(tmp.name)
            vectorstore = load_and_index_document(tmp.name)
            os.unlink(tmp.name)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/ask', methods=['POST'])
def ask():
    global vectorstore
    try:
        query = request.json['query']
        answer, sources = get_answer(query, vectorstore)
        source_texts = [doc.page_content[:200] for doc in sources]
        return jsonify({'answer': answer, 'sources': source_texts})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)