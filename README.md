# Campus Helpdesk Bot

An **offline, campus-focused FAQ chatbot** that instantly answers student queries using **local embeddings + vector search** (no APIs, no cloud, no cost).  
Built with **Streamlit**, **SentenceTransformers**, and **ChromaDB**.

---

## 🚀 Features

### 🔹 Fully Offline — Privacy-Friendly
- No OpenAI / Google / external APIs.
- Embedding model runs locally (`all-MiniLM-L6-v2`).
- ChromaDB stores vectors in `.chroma/` and loads instantly.

### 🔹 Smart FAQ Retrieval
- Finds the closest matching question using embeddings.
- Returns the **official answer** exactly as in your CSV.
- Includes a citation panel showing all retrieved matches.

### 🔹 Modern Streamlit Chat UI
- Dark-themed, glass-blur interface.
- Quick-suggestion chips.
- Single clean chat input.
- Info cards for “Quick tips”, “How it works”, and “Update dataset”.

### 🔹 Auto-Indexing
- If `.chroma/` is empty → bot auto-indexes your default `faq.csv`.
- No manual setup required for first-time users.
- Sidebar contains advanced settings for uploading new CSVs.

### 🔹 Dataset Expansion (New)
- Includes **800+ synthetic campus FAQ entries** (admissions, exams, library, hostel, fees, sports, IT, placements, labs, scholarships, timelines).
- All synthetic entries marked with `source="synthetic"`.
- Ensures high-quality retrieval even for new or uncommon queries.
---

## 📁 Folder Structure
```
campus-helpdesk-bot/
├─ app.py                      # Main Streamlit chatbot app
├─ faq.csv                     #  FAQ dataset
├─ data/
│   └─ faq_augmented.csv       # (optional) 800+ synthetic FAQs for rich coverage
├─ .chroma/                    # Auto-created vector DB (never edit manually)
├─ requirements.txt
├─ README.md
└─ .streamlit/
    └─ config.toml             # Optional Streamlit settings
```

## 🧠 How It Works (RAG Pipeline)

**1. Embed Input Query**  
User question → MiniLM encoder → numerical vector.

**2. Vector Search**  
Chroma retrieves closest FAQ entries via cosine distance.

**3. Return Exact Official Answer**  
Top match above threshold is shown.  
A "Show sources" panel lists retrieved Q/As with categories + similarity.

**4. Zero Hallucinations**  
Bot **never generates** answers.  
It only returns answers written in your CSV dataset.
---

## 🚀 Live demo / Deployment

A live version of the Campus Helpdesk Bot is deployed on Streamlit Community Cloud:

**Live demo:** https://campus-appdesk-bot-rj3hvhvdnxjda5zr7s4ckl.streamlit.app/

![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-brightgreen)

> Note: The demo is hosted on Streamlit Community Cloud (free tier). The app may take ~10–30 seconds to wake if idle.

## 🔧 Installation & Setup

### 1) Create Conda environment
```bash
conda create -n campus-bot python=3.10 -y
conda activate campus-bot
```
### 2) Install dependencies
```bash
pip install -r requirements.txt
```
### 3) Run the app
```bash
streamlit run app.py
```
The chatbot opens at:
👉 http://localhost:8501

## 📄 CSV Format
```
Your CSV must contain:
| column   | required | description                              |
| -------- | -------- | ---------------------------------------- |
| question | ✅ yes    | student question                         |
| answer   | ✅ yes    | official response                        |
| category | optional | e.g., Exams, Hostel, Library             |
| source   | optional | e.g., Transport Dept, website, synthetic |
```

## ⚙️ Using Your Own CSV
**Default behavior**

* On first launch, if .chroma/ folder is empty → auto-index faq.csv.

**Upload your CSV**

1. Open Sidebar → Dataset & advanced settings
2. Upload your CSV
3. Click (Re)build index

**Reset to default dataset**
* Click Reset to default FAQs in the sidebar.


## 🎯 Why This Chatbot Helps Students

* Faster than searching PDF handbooks or notices
* Provides instant answers to 1000+ campus FAQs
* User-friendly and works even on slow networks/hostel Wi-Fi
* Perfect for intranet kiosks, labs, and mobile apps
* Ensures consistent, official answers (no LLM hallucinations)
* Works 24/7

## 📌 Limitations

* Cannot invent new answers beyond CSV entries
* Single-turn question–answer flow
* Quality depends on dataset coverage

## 🔮 Future Scope

* Multi-language support
* WhatsApp/Telegram chatbot
* Google Sheet auto-sync
* Admin dashboard (usage analytics)
* Voice input / speech output
* Department-wise FAQ editor tool

## 🛠️ Troubleshooting
❗ **FAQ not found / inaccurate**

* Lower the threshold
* Increase Top-K
* Add more diverse entries to FAQ file
* Use the augmented dataset

❗ **Chroma errors**

Delete the `.chroma` folder and restart:
```bash
rm -rf .chroma
```
❗ **First run slow?**

Embedding model download (~90MB) happens only once.