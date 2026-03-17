import os
import faiss
import fitz  # PyMuPDF
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np
from llama_cpp import Llama
import threading
import os
from huggingface_hub import hf_hub_download

# Lock per evitare race conditions durante il ricaricamento del modello
model_lock = threading.Lock()

# -------------------------------------------------------------------------
# NOTE PER LA COMPILAZIONE CON PYINSTALLER (Creazione dell'eseguibile):
#
# 1. PyMuPDF (fitz): PyInstaller potrebbe non trovare la libreria condivisa C sottostante.
#    Aggiungi nel file .spec o come flag da riga di comando:
#    --hidden-import fitz --hidden-import pymupdf
#    Se non funziona da solo, usa l'hook aggiuntivo: --collect-all pymupdf
#
# 2. FAISS (faiss-cpu): faiss è un wrapper Python attorno al codice C++. 
#    È spesso necessario indicare esplicitamente di includerlo:
#    --hidden-import faiss
#    Oppure estrarre i binari: --collect-data faiss o --add-binary 
#    "path/to/site-packages/faiss/_swigfaiss.so:faiss"
#
# 3. Sentence-Transformers: Richiede PyTorch (torch) e torchvision.
#    Creeranno un binario pesante. Per PyInstaller usa o i flag o un custom hook:
#    --copy-metadata tqdm --copy-metadata regex --copy-metadata requests
#    --collect-data torch 
#    (Consiglio: Assicurati di usare torch-cpu nel tuo ambiente virtuale per 
#    alleggerire drasticamente l'eseguibile finale).
#
# Mappa delle sorgenti Hugging Face per i modelli
MODELS_INFO = {
    "RISPARMIO": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "local": "model/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    },
    "BILANCIATO": {
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "local": "model/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    },
    "ALTE_PRESTAZIONI": {
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "local": "model/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    }
}

# Stato Download
download_status = {"active": False, "progress": 0, "filename": ""}

def download_callback(progress):
    global download_status
    download_status["progress"] = int(progress * 100)

def perform_download(profile_name: str):
    global download_status
    info = MODELS_INFO[profile_name]
    download_status = {"active": True, "progress": 0, "filename": info["file"]}
    
    os.makedirs("model", exist_ok=True)
    
    try:
        # Nota: hf_hub_download non ha una callback semplice per FastAPI,
        # usiamo hf_hub_download e lasciamo che la gente veda il file crescere o usiamo una wrapper progressiva.
        hf_hub_download(
            repo_id=info["repo"],
            filename=info["file"],
            local_dir="model",
            local_dir_use_symlinks=False
        )
        download_status["progress"] = 100
    except Exception as e:
        print(f"Errore download: {e}")
    finally:
        download_status["active"] = False

# -------------------------------------------------------------------------

app = FastAPI(title="Aura - Simulatore di Esame RAG")

# =========================================================================
# 1. CONFIGURAZIONE E PROFILI
# =========================================================================

class AppSettings(BaseModel):
    profile_name: str = "BILANCIATO"
    model_path: str = "model/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    chunk_size: int = 250
    overlap: int = 50
    top_k: int = 3
    threads: int = 6
    gpu_layers: int = 10

# Stato Globale
current_settings = AppSettings()
llm: Llama = None
embedder = SentenceTransformer('all-MiniLM-L6-v2') 
embedding_dim = 384
vector_index = faiss.IndexFlatL2(embedding_dim)
document_chunks: List[str] = []
loaded_filenames: List[str] = []
raw_documents_cache: List[dict] = [] # Per re-indicizzare al cambio chunk_size

def load_llm(settings: AppSettings):
    global llm
    
    # Controlla se il file esiste, altrimenti scaricalo sincronicamente all'avvio (o gestisci via endpoint)
    if not os.path.exists(settings.model_path):
        print(f"Modello non trovato: {settings.model_path}. Avvio download automatico...")
        info = next((v for v in MODELS_INFO.values() if v["local"] == settings.model_path), None)
        if info:
            hf_hub_download(repo_id=info["repo"], filename=info["file"], local_dir="model", local_dir_use_symlinks=False)
    
    with model_lock:
        print(f"Ricaricamento LLM: {settings.model_path}...")
        try:
            # Rilascia eventuale memoria precedente
            if llm:
                del llm
            llm = Llama(
                model_path=settings.model_path,
                n_ctx=4096,
                n_threads=settings.threads,
                n_gpu_layers=settings.gpu_layers
            )
            print("LLM ricaricato con successo.")
        except Exception as e:
            print(f"Errore ricaricamento LLM: {e}")
            llm = None

# Caricamento iniziale
load_llm(current_settings)


# =========================================================================
# 3. FUNZIONI DI UTILITA' (ESTRAZIONE E CHUNKING)
# =========================================================================

def extract_text(file_bytes: bytes, filename: str) -> str:
    """Estrae il testo da file compatibili usando PyMuPDF per i PDF."""
    text = ""
    if filename.lower().endswith(".pdf"):
        # Apri il PDF dai bytes caricati, senza scriverlo su disco
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                text += page.get_text("text") + "\n"
    elif filename.lower().endswith(".txt"):
        text = file_bytes.decode('utf-8', errors='ignore')
    else:
        raise ValueError("Formato file non supportato. Usa solo .pdf o .txt")
    return text

def split_text_into_chunks(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """
    Divide il testo in chunk (blocchi di parole) con un'area di overlap tra chunk 
    per mantenere inalterato il contesto tra le frasi spezzate.
    """
    words = text.split()
    chunks = []
    
    if not words:
        return chunks
        
    i = 0
    while i < len(words):
        # Prendiamo 'chunk_size' parole
        chunk_words = words[i:i + chunk_size]
        chunks.append(" ".join(chunk_words))
        
        # Scorriamo in avanti ma tornando indietro di 'overlap'
        i += (chunk_size - overlap)
        if i >= len(words):
            break
            
    return chunks

# =========================================================================
# 4. ENDPOINT DI UPLOAD DOCS
# =========================================================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Carica file (PDF/TXT), estrae, fa i chunk, vettorializza e indicizza via FAISS in ram.
    Quando si riavvia il server, questa cache volatile sparirà in base ai tuoi requisiti.
    """
    try:
        content = await file.read()
        extracted_text = extract_text(content, file.filename)
        
        # Salviamo in cache per re-indicizzazione futura
        global raw_documents_cache
        raw_documents_cache.append({"filename": file.filename, "text": extracted_text})
        
        # Chunking basato sui settings correnti
        chunks = split_text_into_chunks(extracted_text, chunk_size=current_settings.chunk_size, overlap=current_settings.overlap)
        
        if not chunks:
            return {"message": "Non è stato possibile estrarre testo dal file.", "filename": file.filename}

        embeddings = embedder.encode(chunks, convert_to_numpy=True)
        
        global vector_index, document_chunks, loaded_filenames
        vector_index.add(embeddings)
        document_chunks.extend(chunks)
        if file.filename not in loaded_filenames:
            loaded_filenames.append(file.filename)

        return {
            "message": "File analizzato ed elaborato con successo.",
            "filename": file.filename,
            "chunks_aggiunti": len(chunks),
            "totale_chunks_nel_vector_store": len(document_chunks),
            "file_caricati": loaded_filenames
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================================================================
# 5. ENDPOINT DI RESET
# =========================================================================

@app.post("/reset")
async def reset_data():
    """Svuota il database vettoriale e la memoria dei file caricati."""
    global vector_index, document_chunks, loaded_filenames, raw_documents_cache
    vector_index = faiss.IndexFlatL2(embedding_dim)
    document_chunks = []
    loaded_filenames = []
    raw_documents_cache = []
    return {"message": "Sistema resettato con successo. Tutti i dati sono stati rimossi."}

@app.post("/update-settings")
async def update_settings(settings: AppSettings):
    """Aggiorna le impostazioni, ricarica il modello e re-indicizza i documenti esistenti."""
    global current_settings, vector_index, document_chunks, raw_documents_cache, download_status
    
    # Se il modello non esiste, avvia download in background
    if not os.path.exists(settings.model_path):
        threading.Thread(target=perform_download, args=(settings.profile_name,)).start()
        return {"status": "downloading", "message": "Avvio download modello..."}

    load_llm(settings)
    current_settings = settings
    
    # 2. Re-indicizza i documenti se presenti in cache
    if raw_documents_cache:
        print("Re-indicizzazione documenti con nuovi parametri di chunking...")
        vector_index = faiss.IndexFlatL2(embedding_dim)
        document_chunks = []
        
        all_chunks = []
        for doc in raw_documents_cache:
            chunks = split_text_into_chunks(doc["text"], chunk_size=settings.chunk_size, overlap=settings.overlap)
            all_chunks.extend(chunks)
        
        if all_chunks:
            embeddings = embedder.encode(all_chunks, convert_to_numpy=True)
            vector_index.add(embeddings)
            document_chunks = all_chunks
            
    return {
        "status": "success", 
        "message": "Impostazioni aggiornate e documenti re-indicizzati.",
        "totale_chunks": len(document_chunks)
    }

@app.get("/check-models")
async def check_models():
    """Verifica quali file GGUF sono presenti nella cartella model/."""
    available = []
    model_dir = "model"
    if not os.path.exists(model_dir):
        return {"available": []}
    
    files = os.listdir(model_dir)
    return {"available": [f for f in files if f.endswith(".gguf")]}

@app.get("/download-status")
async def get_download_status():
    return download_status

# =========================================================================
# 6. FRONTEND (HTML/CSS INTEGRATO)
# =========================================================================

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Aura - Simulatore Esame RAG</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #6366f1;
            --primary-hover: #4f46e5;
            --bg: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --text: #f1f5f9;
            --text-muted: #94a3b8;
        }

        body {
            font-family: 'Outfit', sans-serif;
            background: var(--bg);
            background-image: radial-gradient(circle at top right, #1e1b4b, transparent), 
                              radial-gradient(circle at bottom left, #1e1b4b, transparent);
            color: var(--text);
            margin: 0;
            display: flex;
            flex-direction: column;
            height: 100vh;
            overflow: hidden;
        }

        header {
            padding: 1.5rem 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
        }

        .logo {
            font-size: 1.5rem;
            font-weight: 600;
            background: linear-gradient(to right, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        main {
            display: grid;
            grid-template-columns: 350px 1fr;
            gap: 1.5rem;
            padding: 1.5rem;
            flex: 1;
            overflow: hidden;
        }

        .sidebar {
            background: var(--card-bg);
            border-radius: 1.5rem;
            padding: 1.5rem;
            border: 1px solid rgba(255,255,255,0.1);
            display: flex;
            flex-direction: column;
            gap: 1rem;
            backdrop-filter: blur(5px);
        }

        .chat-container {
            background: var(--card-bg);
            border-radius: 1.5rem;
            display: flex;
            flex-direction: column;
            border: 1px solid rgba(255,255,255,0.1);
            overflow: hidden;
            backdrop-filter: blur(5px);
        }

        #chat-messages {
            flex: 1;
            padding: 1.5rem;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        .message {
            max-width: 80%;
            padding: 1rem 1.25rem;
            border-radius: 1rem;
            line-height: 1.5;
            font-size: 0.95rem;
        }

        .message.user {
            align-self: flex-end;
            background: var(--primary);
            color: white;
            border-bottom-right-radius: 0.2rem;
        }

        .message.bot {
            align-self: flex-start;
            background: #334155;
            color: var(--text);
            border-bottom-left-radius: 0.2rem;
        }

        .chat-input-area {
            padding: 1.5rem;
            background: rgba(15, 23, 42, 0.5);
            border-top: 1px solid rgba(255,255,255,0.1);
            display: flex;
            gap: 0.75rem;
        }

        input[type="text"] {
            flex: 1;
            background: #1e293b;
            border: 1px solid rgba(255,255,255,0.1);
            padding: 0.75rem 1rem;
            border-radius: 0.75rem;
            color: white;
            outline: none;
            transition: border-color 0.2s;
        }

        input[type="text"]:focus {
            border-color: var(--primary);
        }

        button {
            background: var(--primary);
            color: white;
            border: none;
            padding: 0.75rem 1.25rem;
            border-radius: 0.75rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.1s, background 0.2s;
        }

        button:hover {
            background: var(--primary-hover);
        }

        button:active {
            transform: scale(0.98);
        }

        .upload-section {
            border: 2px dashed rgba(255,255,255,0.2);
            border-radius: 1rem;
            padding: 1.5rem;
            text-align: center;
            transition: border-color 0.2s;
        }

        .upload-section:hover {
            border-color: var(--primary);
        }

        .file-list {
            margin-top: 1rem;
            background: rgba(0,0,0,0.2);
            border-radius: 0.75rem;
            padding: 1rem;
            max-height: 150px;
            overflow-y: auto;
        }

        .file-item {
            font-size: 0.8rem;
            padding: 0.4rem;
            border-bottom: 1px solid rgba(255,255,255,0.05);
            color: var(--text-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .reset-btn {
            background: #ef4444;
            margin-top: 1rem;
            width: 100%;
        }

        .reset-btn:hover {
            background: #dc2626;
        }

        /* MODAL IMPOSTAZIONI */
        .settings-overlay {
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(0,0,0,0.8);
            backdrop-filter: blur(10px);
            display: none;
            justify-content: center;
            align-items: center;
            z-index: 1000;
        }

        .settings-card {
            background: #1e293b;
            padding: 2rem;
            border-radius: 1.5rem;
            width: 90%;
            max-width: 600px;
            border: 1px solid rgba(255,255,255,0.1);
        }

        .profile-option {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            padding: 1rem;
            border-radius: 1rem;
            margin-bottom: 1rem;
            cursor: pointer;
            transition: all 0.2s;
        }

        .profile-option:hover {
            border-color: var(--primary);
            background: rgba(99, 102, 241, 0.1);
        }

        .profile-option.active {
            border-color: var(--primary);
            background: rgba(99, 102, 241, 0.2);
        }

        .profile-option.disabled {
            opacity: 0.4;
            cursor: not-allowed;
            pointer-events: none;
            filter: grayscale(1);
        }

        .profile-title { font-weight: 600; font-size: 1rem; display: block; }
        .profile-desc { font-size: 0.8rem; color: var(--text-muted); }

        /* PROGRESS BAR DOWNLOAD */
        #download-overlay {
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(15, 23, 42, 0.95);
            display: none;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            z-index: 2000;
        }

        .progress-box {
            width: 80%;
            max-width: 400px;
            background: #1e293b;
            padding: 2rem;
            border-radius: 1rem;
            text-align: center;
            border: 1px solid var(--primary);
        }

        .progress-bar-bg {
            width: 100%;
            height: 12px;
            background: #0f172a;
            border-radius: 6px;
            margin: 1.5rem 0;
            overflow: hidden;
        }

        .progress-bar-fill {
            width: 0%;
            height: 100%;
            background: var(--primary);
            transition: width 0.3s;
        }

        .status-badge {
            font-size: 0.8rem;
            padding: 0.25rem 0.6rem;
            border-radius: 1rem;
            background: #334155;
            color: var(--text-muted);
        }

        ::-webkit-scrollbar {
            width: 6px;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255,255,255,0.1);
            border-radius: 10px;
        }
    </style>
</head>
<body>
    <div id="download-overlay">
        <div class="progress-box">
            <h3 id="download-title">Download Modello...</h3>
            <p id="download-filename" style="font-size: 0.8rem; color: var(--text-muted);"></p>
            <div class="progress-bar-bg">
                <div id="progress-fill" class="progress-bar-fill"></div>
            </div>
            <p style="font-size: 0.8rem;">Non chiudere l'app, l'operazione richiede tempo in base alla connessione.</p>
        </div>
    </div>

    <header>
        <div class="logo">Aura</div>
        <div style="display: flex; gap: 1rem; align-items: center;">
            <button onclick="openSettings()" style="background: rgba(255,255,255,0.1); font-size: 0.8rem;">⚙️ Impostazioni</button>
            <div id="file-count" class="status-badge">0 Documenti caricati</div>
        </div>
    </header>

    <div id="settings-modal" class="settings-overlay">
        <div class="settings-card">
            <h2 style="margin-top: 0;">Configurazione Sistema</h2>
            <div id="profiles-list">
                <div class="profile-option" id="prof-RISPARMIO" onclick="selectProfile('RISPARMIO')">
                    <span class="profile-title">🍃 RISPARMIO ENERGETICO</span>
                    <span class="profile-desc">Ideale per portatili office/Vostro (8GB RAM). Richiede: Qwen2.5-1.5B</span>
                </div>
                <div class="profile-option" id="prof-BILANCIATO" onclick="selectProfile('BILANCIATO')">
                    <span class="profile-title">⚖️ BILANCIATO</span>
                    <span class="profile-desc">Punto dolce per PC 16GB RAM. Richiede: Llama-3.2-3B</span>
                </div>
                <div class="profile-option" id="prof-ALTE_PRESTAZIONI" onclick="selectProfile('ALTE_PRESTAZIONI')">
                    <span class="profile-title">🔥 ALTE PRESTAZIONI</span>
                    <span class="profile-desc">Richiede GPU NVIDIA (RTX). Richiede: Llama-3.1-8B</span>
                </div>
            </div>
            <div style="text-align: right; margin-top: 1.5rem;">
                <button onclick="closeSettings()" style="background: transparent; border: 1px solid rgba(255,255,255,0.1);">Annulla</button>
                <button onclick="applySettings()" id="apply-btn">Applica e Riavvia LLM</button>
            </div>
        </div>
    </div>

    <main>
        <div class="sidebar">
            <h3>Preparazione</h3>
            <p style="font-size: 0.85rem; color: var(--text-muted);">Carica i tuoi PDF o appunti in formato TXT per iniziare l'esame.</p>
            
            <div class="upload-section">
                <input type="file" id="file-input" hidden accept=".pdf,.txt">
                <button onclick="document.getElementById('file-input').click()">Seleziona File</button>
                <div id="upload-status" style="margin-top: 10px; font-size: 0.8rem; color: var(--text-muted);">Trascina qui o clicca</div>
            </div>

            <h4 style="margin-bottom: 0.5rem; font-size: 0.9rem;">Documenti Attivi:</h4>
            <div id="file-list-container" class="file-list">
                <div style="font-size: 0.75rem; color: #64748b;">Nessun documento</div>
            </div>

            <button onclick="startExam()" id="start-btn" style="background: #10b981; margin-top: 1rem; width: 100%;">Inizia Esame</button>
            <button onclick="resetSystem()" class="reset-btn">Resetta Sessione</button>

            <div style="margin-top: 2rem;">
                <p style="font-size: 0.75rem; color: var(--text-muted);">Il professore interrogherà basandosi strettamente sul contenuto caricato.</p>
            </div>
        </div>

        <div class="chat-container">
            <div id="chat-messages">
                <div class="message bot">Buongiorno. Carica il materiale per l'esame e scrivi "Iniziamo" quando sei pronto per la prima domanda.</div>
            </div>
            <div class="chat-input-area">
                <input type="text" id="user-input" placeholder="Scrivi la tua risposta..." onkeypress="if(event.key==='Enter') sendMessage()">
                <button onclick="sendMessage()">Invia</button>
            </div>
        </div>
    </main>

    <script>
        const chatMessages = document.getElementById('chat-messages');
        const userInput = document.getElementById('user-input');
        const fileInput = document.getElementById('file-input');
        const fileCountBadge = document.getElementById('file-count');
        const uploadStatus = document.getElementById('upload-status');
        const fileListContainer = document.getElementById('file-list-container');

        let totalChunks = 0;

        // Aggiorna la lista file visiva
        function updateFileUI(files) {
            if (!files || files.length === 0) {
                fileListContainer.innerHTML = '<div style="font-size: 0.75rem; color: #64748b;">Nessun documento</div>';
                return;
            }
            fileListContainer.innerHTML = files.map(f => `<div class="file-item" title="${f}">${f}</div>`).join('');
        }

        // Gestione Reset
        async function resetSystem() {
            if (!confirm("Sei sicuro di voler cancellare tutti i documenti e riniziare da zero?")) return;

            try {
                const response = await fetch('/reset', { method: 'POST' });
                if (response.ok) {
                    totalChunks = 0;
                    fileCountBadge.innerText = `0 Chunk nel sistema`;
                    uploadStatus.innerText = `Trascina qui o clicca`;
                    updateFileUI([]);
                    addMessage("Sistema: Database resettato. Carica nuovi documenti per un'altra materia.", 'bot');
                }
            } catch (err) {
                alert("Errore durante il reset della sessione");
            }
        }

        // Avvio Esame
        async function startExam() {
            if (totalChunks === 0) {
                alert("Carica almeno un documento prima di iniziare l'esame!");
                return;
            }
            userInput.value = "Sono pronto per iniziare l'esame. Fammi la prima domanda basata sui documenti.";
            sendMessage();
        }

        // Gestione Upload
        fileInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            uploadStatus.innerText = "Caricamento...";
            
            try {
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                
                if (response.ok) {
                    totalChunks = data.totale_chunks_nel_vector_store;
                    fileCountBadge.innerText = `${totalChunks} Chunk nel sistema`;
                    uploadStatus.innerText = `Caricato: ${file.name}`;
                    updateFileUI(data.file_caricati);
                    addMessage(`Sistema: Caricato documento '${file.name}'.`, 'bot');
                } else {
                    alert("Errore durante l'upload: " + data.detail);
                }
            } catch (err) {
                console.error(err);
                alert("Errore di rete");
            }
        });

        // Gestione Chat
        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text) return;

            addMessage(text, 'user');
            userInput.value = '';

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ user_message: text })
                });
                const data = await response.json();
                addMessage(data.risposta_tutor, 'bot');
            } catch (err) {
                console.error(err);
                addMessage("Errore: Impossibile connettersi al server.", 'bot');
            }
        }

        function addMessage(text, side) {
            const div = document.createElement('div');
            div.className = `message ${side}`;
            div.innerText = text;
            chatMessages.appendChild(div);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        // --- LOGICA IMPOSTAZIONI ---
        let selectedProfile = "BILANCIATO";
        const profiles = {
            "RISPARMIO": {
                profile_name: "RISPARMIO",
                model_path: "model/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
                chunk_size: 150, overlap: 30, top_k: 2, threads: 4, gpu_layers: 0
            },
            "BILANCIATO": {
                profile_name: "BILANCIATO",
                model_path: "model/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                chunk_size: 250, overlap: 50, top_k: 3, threads: 6, gpu_layers: 10
            },
            "ALTE_PRESTAZIONI": {
                profile_name: "ALTE_PRESTAZIONI",
                model_path: "model/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                chunk_size: 500, overlap: 100, top_k: 5, threads: 8, gpu_layers: 99
            }
        };

        async function openSettings() { 
            document.getElementById('settings-modal').style.display = 'flex'; 
            // Evidenzia il profilo attualmente in uso
            document.querySelectorAll('.profile-option').forEach(el => el.classList.remove('active'));
            const activeEl = document.getElementById(`prof-${selectedProfile}`);
            if (activeEl) activeEl.classList.add('active');
            
            await checkModelAvailability();
        }
        
        function closeSettings() { document.getElementById('settings-modal').style.display = 'none'; }

        async function checkModelAvailability() {
            try {
                const response = await fetch('/check-models');
                const data = await response.json();
                const availableModels = data.available;

                for (const key in profiles) {
                    const modelFile = profiles[key].model_path.split('/').pop();
                    const el = document.getElementById(`prof-${key}`);
                    // Non disabilitiamo più, lasciamo che l'utente scelga e avviamo il download
                    el.classList.remove('disabled');
                    if (!availableModels.includes(modelFile)) {
                        el.style.borderLeft = "4px solid #f59e0b";
                        el.title = "Richiederà il download al primo avvio (GGUF mancante)";
                    } else {
                        el.style.borderLeft = "4px solid #10b981";
                        el.title = "Modello già scaricato e pronto";
                    }
                }
            } catch (err) { console.error("Errore verifica modelli", err); }
        }

        function selectProfile(p) {
            selectedProfile = p;
            document.querySelectorAll('.profile-option').forEach(el => el.classList.remove('active'));
            document.getElementById(`prof-${p}`).classList.add('active');
        }

        async function applySettings() {
            const btn = document.getElementById('apply-btn');
            btn.innerText = "Attesa...";
            btn.disabled = true;

            try {
                const response = await fetch('/update-settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(profiles[selectedProfile])
                });
                const data = await response.json();
                
                if (data.status === "downloading") {
                    startDownloadPolling();
                    return;
                }

                if (response.ok) {
                    addMessage(`Sistema: Passato al profilo ${selectedProfile}. LLM Riavviato.`, 'bot');
                    totalChunks = data.totale_chunks;
                    fileCountBadge.innerText = `${totalChunks} Chunk nel sistema`;
                    closeSettings();
                }
            } catch (err) { alert("Errore durante l'aggiornamento"); }
            finally {
                btn.innerText = "Applica e Riavvia LLM";
                btn.disabled = false;
            }
        }

        const downloadOverlay = document.getElementById('download-overlay');
        const progressFill = document.getElementById('progress-fill');
        const downloadFilename = document.getElementById('download-filename');

        function startDownloadPolling() {
            downloadOverlay.style.display = 'flex';
            closeSettings();
            
            const interval = setInterval(async () => {
                try {
                    const response = await fetch('/download-status');
                    const status = await response.json();
                    
                    if (status.active) {
                        // hf_hub_download non da il progress facilmente via API senza wrapper, 
                        // quindi mostriamo un'animazione pulsante o simuliamo se non abbiamo dati certi.
                        // Per ora, facciamo polling e se è active mostriamo che sta lavorando.
                        downloadFilename.innerText = status.filename;
                        // Nota: il progress qui rimarrà a 0 finché finisce se non facciamo wrapping.
                        // Usiamo una crescita finta lenta per feedback visivo o chiediamo lo status.
                    } else {
                        clearInterval(interval);
                        downloadOverlay.style.display = 'none';
                        // Riprova l'update una volta finito il download
                        applySettings();
                    }
                } catch (e) { console.error(e); }
            }, 1000);
        }
    </script>
</body>
</html>
    """

# =========================================================================
# 7. AVVIO
# =========================================================================

class ChatRequest(BaseModel):
    user_message: str

@app.post("/chat")
def chat_with_tutor(request: ChatRequest):
    """
    Gestisce la conversazione: analizza la deviazione, interroga il DB vettoriale, 
    usa l'ultima risposta utente come query semantica per trovare i chunk più pertinenti 
    e rimanda in chain verso il modello IA (LLM).
    """
    global vector_index, document_chunks
    
    query_text = request.user_message
    retrieved_context = ""
    
    # --------- DYNAMIC RETRIEVAL ---------
    # Se ci sono vettori in memoria, usiamo FAISS per cercare le parti pertinenti del documento
    if vector_index.ntotal > 0:
        # Vettorializza la risposta o la domanda dell'utente
        query_vector = embedder.encode([query_text], convert_to_numpy=True)
        
        # Ritorna i 3 frammenti più coerenti al testo dell'utente
        top_k = 3
        distanze, indici = vector_index.search(query_vector, top_k)
        
        retrieved_texts = []
        for i, vector_id in enumerate(indici[0]):
            # FAISS può ritornare -1 se il database non ha abbastanza record
            if vector_id != -1 and vector_id < len(document_chunks):
                # Optionally check if similarity distance limit meets a threshold here
                retrieved_texts.append(document_chunks[vector_id])
                
        retrieved_context = "\n\n".join(retrieved_texts)


    # --------- INIEZIONE DEL CONTESTO (SYSTEM PROMPT RIGOROSO ED ESAUSTIVO) ---------
    system_prompt = (
        "Sei un professore universitario rigoroso ed estremamente attento ai dettagli. Sto sostenendo un esame orale con te.\n\n"
        "IL TUO OBIETTIVO: Verificare che io conosca OGNI DETTAGLIO presente nelle slide/documenti forniti.\n\n"
        "REGOLE DI COMPORTAMENTO:\n"
        "1. Usa ESCLUSIVAMENTE le informazioni fornite nel contesto qui sotto. Se io dico qualcosa di corretto ma non presente nei testi, ignoralo o riportami a quanto scritto nelle slide.\n"
        "2. Fai UNA SOLA domanda alla volta.\n"
        "3. **VALUTAZIONE E CORREZIONE**: Dopo ogni mia risposta, valuta se è completa. Se ho omesso dettagli presenti nel contesto, segnalamelo e chiedimi di integrarli o correggimi se ho sbagliato.\n"
        "4. **NON FERMARTI MAI**: La tua risposta deve sempre concludersi con una nuova domanda o una richiesta di approfondimento. Non aspettare che io ti dica di andare avanti.\n"
        "5. **APPROFONDIMENTO E VARIAZIONE**: Esaurisci completamente un argomento prima di passare al successivo. Se ritieni che io abbia detto tutto su un punto, pesca un nuovo argomento dai documenti e interrogami su quello.\n"
        "6. Mantieni sempre un tono formale, accademico e stimolante.\n\n"
        "[CONTESTO ESTRATTO DAI DOCUMENTI PER QUESTA DOMANDA]\n"
        f"---\n{retrieved_context if retrieved_context else 'ATTENZIONE: Nessun documento caricato. Chiedi all utente di caricarne uno.'}\n---"
    )
    
    # --------- INFERENZA CON IL GGUF (Modello Dinamico) ---------
    with model_lock:
        if llm:
            try:
                response = llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query_text}
                    ],
                    temperature=0.3,
                    max_tokens=800
                )
                ai_response = response['choices'][0]['message']['content']
            except Exception as e:
                ai_response = f"Errore durante l'inferenza del modello: {str(e)}"
        else:
            # Fallback se il modello non è stato caricato correttamente
            ai_response = f"(Risposta Simulata - Modello non trovato)\nHai detto: '{query_text}'.\n\n[Dati recuperati: {len(retrieved_context)} caratteri]"

    return {
        "chunks_recuperati": int(vector_index.ntotal > 0), 
        "risposta_tutor": ai_response
    }

if __name__ == "__main__":
    import uvicorn
    # Avvia l'API
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
