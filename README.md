# The Symptom Oracle 🔮

An AI-powered medical symptom checker built with Flask. Answer a series of adaptive yes/no questions about your symptoms and the Oracle reveals the most likely conditions with doctor recommendations and personalised advice.

> ⚠️ **Disclaimer:** This app is for **informational purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment.

---

## ✨ Features

- 🔮 **Adaptive Questioning** — Starts with broad common symptoms, then hones in based on your answers
- 🤖 **xAI Grok Integration** — AI-generated medical advice bullets for each diagnosis
- 🏥 **Doctor Recommendations** — Maps each condition to the correct specialist
- 📊 **Similarity Engine** — Compares your symptoms against a dataset of 40+ conditions
- 🎨 **Premium UI** — Mystical oracle theme with glassmorphism and smooth animations

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/symptom-oracle.git
cd symptom-oracle
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example env file and fill in your API key:
```bash
cp .env.example .env
```

Edit `.env`:
```
XAI_API_KEY=your_xai_api_key_here
FLASK_SECRET_KEY=your_strong_random_secret
```

> Get a free xAI API key at [https://x.ai/api](https://x.ai/api).  
> If no key is provided, the app falls back to built-in generic advice.

### 5. Run the app
```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 📁 Project Structure

```
symptom-oracle/
├── app.py              # Flask application & routes
├── Training.csv        # Disease-symptom dataset (40+ conditions, 130+ symptoms)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
├── ml2.ipynb           # Model training notebook (reference only)
├── templates/
│   ├── base.html       # Base layout (nav, footer, CSS tokens)
│   ├── index.html      # Landing page
│   ├── question.html   # Adaptive question page
│   ├── result.html     # Diagnosis results page
│   └── no_result.html  # No-match fallback page
```

---

## ⚙️ How It Works

1. **Phase 1** — The Oracle asks 8–10 randomly sampled high-frequency symptoms to build a baseline.
2. **Phase 2** — It calculates similarity scores for all 40+ diseases and adaptively asks follow-up questions targeting the top-matched conditions.
3. **Result** — Once confidence passes 45% (or symptoms are exhausted), the top-3 diagnoses are shown with AI-generated advice.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+, Flask 3 |
| Data | pandas, Training.csv dataset |
| AI Advice | xAI Grok (via OpenAI-compatible API) |
| Frontend | Jinja2, Vanilla CSS (glassmorphism), Font Awesome |
| Fonts | Cinzel, Cinzel Decorative, Inter (Google Fonts) |

---

## 📜 License

MIT — feel free to use, modify, and distribute.
