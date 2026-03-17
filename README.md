# 🎓 Simulatore di Esame - RAG Locale

Un backend intelligente per il caricamento di slide e l'interrogazione automatizzata basata su documenti (PDF/TXT), progettato per essere **100% offline e portabile**.

## 🚀 Caratteristiche principali
- **RAG (Retrieval-Augmented Generation)**: Il sistema non inventa nulla, ma usa i tuoi appunti per farti le domande.
- **Veloce & Leggero**: Utilizza `FAISS` per la ricerca vettoriale in memoria e `Sentence-Transformers` per embedding rapidi su CPU.
- **Privacy Totale**: Tutto gira localmente. Nessun dato viene inviato a server esterni.
- **Portabilità**: Predisposto per essere trasformato in un unico eseguibile tramite PyInstaller.

## 🛠️ Requisiti & Setup

### 1. Creazione ambiente virtuale
Abbiamo isolato le dipendenze per evitare conflitti di sistema:
```bash
python -m venv venv
```

### 2. Installazione dipendenze
```bash
./venv/bin/pip install fastapi uvicorn python-multipart PyMuPDF faiss-cpu sentence-transformers
```

### 3. Avvio del software
Per lanciare il server:
```bash
./venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## 📂 Struttura Endpoint
- **POST `/upload`**: Invia un file PDF o TXT. Il testo viene estratto, diviso in chunk ed indicizzato nel database vettoriale in RAM.
- **POST `/chat`**: Invia un messaggio. Il sistema recupera i pezzi di documento più rilevanti e genera una risposta/domanda basata su quelli.
- **GET `/`**: Accedi all'interfaccia web integrata (Interfaccia di simulazione).

## 📦 Note per lo sviluppo (PyInstaller)
Se desideri creare un `.exe`:
- Usa `--hidden-import fitz --hidden-import faiss`.
- Assicurati di includere il modello di embedding nella cartella finale o di gestire il download automatico al primo avvio.
- Usa `--collect-all pymupdf` per garantire che le librerie C siano incluse.

---
*Sviluppato con dedizione per un apprendimento rigoroso e locale.*
