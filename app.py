import streamlit as st
import shutil
from google.generativeai import GenerativeModel, configure
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from pypdf import PdfReader
import docx
import time

st.set_page_config(page_title="Chatbot Dokumen", page_icon="📄", layout="centered") 
st.title("📄 Chatbot Dokumen")
st.caption("Unggah PDF/DOCX lalu tanyakan isi dokumen tersebut.")

st.markdown("""
<style>
body {
    font-family: 'Segoe UI', sans-serif;
}
.stButton>button {
    border-radius: 8px;
}
.stFileUploader>div {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

CHROMA_DIR = "chroma_db"
try:
    client = PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection("documents")
except Exception as e:
    st.error(f"Gagal memuat database ChromaDB: {e}")
    st.stop()

with st.sidebar:
    st.subheader("🔑 API Key Gemini")
    google_api_key = st.text_input("Masukkan Google Gemini API Key:", type="password")
    st.markdown("[Buat API Key →](https://aistudio.google.com/app/apikey)")
    st.divider()
    st.subheader("🗃️ Database Dokumen")
    if "uploader_key_counter" not in st.session_state:
        st.session_state.uploader_key_counter = 0
    if st.button("🗑️ Hapus Semua Dokumen dan Histori"):
        try:
            client.delete_collection(name="documents")
            collection = client.get_or_create_collection("documents") 
            if "messages" in st.session_state:
                del st.session_state.messages
            st.session_state.uploader_key_counter += 1
            st.success("✅ Semua dokumen & histori berhasil dihapus!")
            st.rerun()
        except Exception as e:
            if "does not exist" in str(e):
                if "messages" in st.session_state:
                    del st.session_state.messages
                st.session_state.uploader_key_counter += 1
                st.success("✅ Histori dihapus (Database sudah kosong).")
                st.rerun()
            else:
                st.error(f"Gagal menghapus database: {e}")

if not google_api_key:
    st.info("Masukkan API Key terlebih dahulu untuk mulai.", icon="🔐")
    st.stop()

try:
    configure(api_key=google_api_key)
    model = GenerativeModel("gemini-2.5-flash") 
except Exception as e:
    st.error(f"Error konfigurasi API Key: {e}")
    st.stop()

@st.cache_resource
def get_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedder = get_embedder()

def embed_texts(texts):
    return embedder.encode(texts, convert_to_numpy=True).tolist()

def extract_pdf(file):
    try:
        pdf = PdfReader(file)
        return "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
    except Exception as e:
        st.error(f"Gagal membaca PDF: {e}")
        return None

def extract_docx(file):
    try:
        d = docx.Document(file)
        return "\n".join(p.text for p in d.paragraphs if p.text.strip())
    except Exception as e:
        st.error(f"Gagal membaca DOCX: {e}")
        return None

def chunk_text(text, chunk_size_chars=1000):
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_len = 0
    for para in paragraphs:
        para_len = len(para.strip())
        if not para.strip():
            continue
        if para_len > chunk_size_chars:
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_len = 0
            lines = para.split("\n")
            sub_chunk = []
            sub_len = 0
            for line in lines:
                line_len = len(line)
                if sub_len + line_len > chunk_size_chars:
                    if sub_chunk: chunks.append("\n".join(sub_chunk))
                    sub_chunk = [line]
                    sub_len = line_len
                else:
                    sub_chunk.append(line)
                    sub_len += line_len
            if sub_chunk: chunks.append("\n".join(sub_chunk))
        elif current_len + para_len > chunk_size_chars:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [para]
            current_len = para_len
        else:
            current_chunk.append(para)
            current_len += para_len
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
    return chunks

with st.expander("📤 Upload Dokumen", expanded=True):
    if "uploader_key_counter" not in st.session_state:
        st.session_state.uploader_key_counter = 0
    uploaded = st.file_uploader("Upload PDF atau DOCX", type=["pdf", "docx"], 
                              key=f"file_uploader_widget_{st.session_state.uploader_key_counter}")
    if uploaded:
        with st.spinner(f"Memproses {uploaded.name}..."):
            text = extract_pdf(uploaded) if uploaded.name.endswith(".pdf") else extract_docx(uploaded)
            if not text or not text.strip():
                st.error("Dokumen tidak dapat dibaca atau kosong.")
                st.stop()
            chunks = chunk_text(text)
            if not chunks:
                st.error("Gagal membuat potongan teks dari dokumen.")
                st.stop()
            embeddings = embed_texts(chunks)
            ids = [f"{uploaded.name}-{i}" for i in range(len(chunks))]
            collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
            st.success("✅ Dokumen berhasil diproses dan disimpan!")

def answer_question(question):
    try:
        count = collection.count()
    except Exception as e:
        count = 0 
    if count == 0:
        return "Tidak ada dokumen tersimpan. Silakan upload dokumen terlebih dahulu."
    q_emb = embed_texts([question])[0]
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    retrieved = results["documents"][0] if results["documents"] else []
    if not retrieved:
        return "Informasi tidak ditemukan dalam dokumen."
    context = "\n\n".join(retrieved)
    prompt = f"""
Kamu adalah AI yang **hanya boleh menjawab berdasarkan dokumen**.
Jika jawaban tidak ditemukan dalam dokumen, balas:
"Informasi tidak ditemukan dalam dokumen."

DOKUMEN:
{context}

PERTANYAAN:
{question}

JAWABAN:
"""
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error saat memanggil model: {e}"

with st.expander("💬 Ajukan Pertanyaan", expanded=True):
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        with st.chat_message("assistant"):
            with st.spinner("Mencari jawaban..."):
                last_question = st.session_state.messages[-1]["content"]
                response = answer_question(last_question)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()
    if question := st.chat_input("Tanyakan sesuatu tentang dokumen..."):
        st.session_state.messages.append({"role": "user", "content": question})
        st.rerun()
