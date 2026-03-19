import gradio as gr
import os
import PyPDF2
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import warnings
warnings.filterwarnings('ignore')

print("Gradio version:", gr.__version__)
print("✅ All imports done!")

# ── API Key ────────────────────────────────────────────
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
client = Groq(api_key=os.environ["GROQ_API_KEY"])
print("✅ Groq client initialized!")

# ── Load Embeddings Model ──────────────────────────────
print("⏳ Loading embeddings model...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Embeddings model loaded!")

# ── Global State ───────────────────────────────────────
chunks = []
index = None
chat_history = []

# ── Extract text from PDFs ─────────────────────────────
def extract_text_from_pdfs(pdf_files):
    all_text = ""
    for pdf_file in pdf_files:
        try:
            reader = PyPDF2.PdfReader(pdf_file)
            for page in reader.pages:
                all_text += page.extract_text() + "\n"
            print("✅ Extracted text successfully!")
        except Exception as e:
            print(f"❌ Error: {e}")
    return all_text

# ── Split text into chunks ─────────────────────────────
def split_text(text, chunk_size=500, overlap=50):
    words = text.split()
    result = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        result.append(chunk)
    return result

# ── Create FAISS index ─────────────────────────────────
def create_faiss_index(text_chunks):
    embeddings = encoder.encode(text_chunks)
    embeddings = np.array(embeddings).astype('float32')
    dim = embeddings.shape[1]
    idx = faiss.IndexFlatL2(dim)
    idx.add(embeddings)
    print(f"✅ FAISS index created with {len(text_chunks)} chunks!")
    return idx

# ── Find relevant chunks ───────────────────────────────
def get_relevant_chunks(question, top_k=3):
    global chunks, index
    question_embedding = encoder.encode([question])
    question_embedding = np.array(question_embedding).astype('float32')
    distances, indices = index.search(question_embedding, top_k)
    relevant = [chunks[i] for i in indices[0] if i < len(chunks)]
    return "\n\n".join(relevant)

# ── Process PDFs ───────────────────────────────────────
def process_pdfs(pdf_files):
    global chunks, index, chat_history
    if not pdf_files:
        return "⚠️ Please upload at least one PDF!"
    print("⏳ Processing PDFs...")
    text = extract_text_from_pdfs(pdf_files)
    if not text.strip():
        return "❌ Could not extract text from PDFs!"
    chunks = split_text(text)
    index = create_faiss_index(chunks)
    chat_history = []
    return f"✅ {len(pdf_files)} PDF(s) processed with {len(chunks)} chunks! Ask away!"

# ── Chat Function ──────────────────────────────────────
def chat(message, history):
    global chunks, index, chat_history
    if not message.strip():
        return ""
    try:
        if index is not None and len(chunks) > 0:
            context = get_relevant_chunks(message)
            system_prompt = f"""You are a helpful AI assistant.
Answer the question based on the context below.
If the answer is not in the context, say so clearly.

Context from PDFs:
{context}"""
            mode = "📄 PDF Mode"
        else:
            system_prompt = "You are a helpful AI assistant. Answer clearly and concisely."
            mode = "💬 Chat Mode"

        messages = [{"role": "system", "content": system_prompt}]
        for h in history[-5:]:
            if isinstance(h, dict):
                if h.get("role") == "user":
                    messages.append({"role": "user", "content": h["content"]})
                elif h.get("role") == "assistant":
                    messages.append({"role": "assistant", "content": h["content"]})
            elif isinstance(h, (list, tuple)) and len(h) == 2:
                messages.append({"role": "user", "content": h[0]})
                messages.append({"role": "assistant", "content": h[1]})

        messages.append({"role": "user", "content": message})

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=1024,
            temperature=0.7
        )
        answer = response.choices[0].message.content
        chat_history.append((message, answer))
        return f"{mode}\n\n{answer}"

    except Exception as e:
        return f"❌ Error: {str(e)}"

print("✅ All functions ready!")

# ── CSS ────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');
body, .gradio-container {
    font-family: 'Syne', sans-serif !important;
    background: #0a0a0f !important;
}
.gradio-container { max-width: 900px !important; margin: 0 auto !important; }
h1 { font-family: 'Syne', sans-serif !important; font-size: 2.8rem !important;
     font-weight: 800 !important;
     background: linear-gradient(135deg, #ffffff 0%, #a0a8ff 50%, #ff6b9d 100%);
     -webkit-background-clip: text !important;
     -webkit-text-fill-color: transparent !important;
     background-clip: text !important; text-align: center !important; }
.stat-row { display:flex; justify-content:center; gap:10px;
            flex-wrap:wrap; margin-bottom:1.5rem; }
.stat-chip { background:#16161f; border:1px solid #2a2a3a;
             border-radius:100px; padding:5px 14px; font-size:0.75rem;
             color:#aaa; font-family:'DM Mono',monospace; }
.stat-chip span { color:#a0a8ff; font-weight:600; }
textarea, input { background:#12121a !important; border:1px solid #2a2a3a !important;
                  border-radius:12px !important; color:#f0f0f0 !important;
                  font-family:'DM Mono',monospace !important; }
button.primary { background:linear-gradient(135deg,#a0a8ff,#ff6b9d) !important;
                 border:none !important; border-radius:12px !important;
                 font-family:'Syne',sans-serif !important; font-weight:700 !important;
                 color:#0a0a0f !important; font-size:1rem !important; }
button.primary:hover { opacity:0.85 !important; }
footer { display:none !important; }
"""

# ── UI ─────────────────────────────────────────────────
with gr.Blocks(css=css, title="DocuMind — AI PDF Chatbot") as demo:
    gr.HTML("""
        <h1>DocuMind</h1>
        <p style="text-align:center; color:#888;
        font-family:'DM Mono',monospace; font-size:0.9rem;">
        // AI-powered PDF chatbot with RAG</p>
        <div class="stat-row">
            <div class="stat-chip">powered by <span>Llama 3.3</span></div>
            <div class="stat-chip">RAG with <span>FAISS</span></div>
            <div class="stat-chip">embeddings <span>MiniLM</span></div>
            <div class="stat-chip">supports <span>multiple PDFs</span></div>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(
                label="📄 Upload PDFs (optional)",
                file_types=[".pdf"],
                file_count="multiple"
            )
            upload_btn = gr.Button("⚡ Process PDFs", variant="primary")
            upload_status = gr.Textbox(
                label="Status",
                lines=2,
                interactive=False
            )
            gr.HTML("""
                <div style="background:#16161f; border:1px solid #2a2a3a;
                border-radius:12px; padding:1rem; margin-top:0.5rem;">
                    <p style="color:#888; font-size:0.78rem;
                    font-family:'DM Mono',monospace; margin:0;">
                    💡 <span style="color:#a0a8ff;">PDF Mode</span>
                    — Upload PDFs and ask questions<br><br>
                    💬 <span style="color:#ff6b9d;">Chat Mode</span>
                    — Ask anything without PDFs
                    </p>
                </div>
            """)

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="DocuMind Chat",
                height=450,
                show_label=True
            )
            msg_input = gr.Textbox(
                placeholder="Ask anything... or ask about your PDFs!",
                label="Your message",
                lines=2
            )
            with gr.Row():
                send_btn = gr.Button("Send ↗", variant="primary")
                clear_btn = gr.Button("🗑️ Clear")

    # ── Event Handlers ─────────────────────────────────
    def respond(message, history):
        answer = chat(message, history)
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer}
        ]
        return history, ""

    def clear_chat():
        return [], ""

    upload_btn.click(
        fn=process_pdfs,
        inputs=[pdf_input],
        outputs=[upload_status]
    )
    send_btn.click(
        fn=respond,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input]
    )
    msg_input.submit(
        fn=respond,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input]
    )
    clear_btn.click(
        fn=clear_chat,
        outputs=[chatbot, msg_input]
    )

    gr.HTML("""
        <div style="text-align:center; color:#333; font-size:0.78rem;
        font-family:'DM Mono',monospace; margin-top:2rem;
        padding-top:1rem; border-top:1px solid #1a1a2a;">
            built with Python · Groq · FAISS · Gradio
        </div>
    """)

demo.launch()