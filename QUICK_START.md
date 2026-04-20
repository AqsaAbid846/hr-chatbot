# ⚡ QUICK START — HR Chatbot (Groq Edition)

## 🕐 You'll be running in under 10 minutes

---

### 1️⃣  Get FREE Groq API Key
→ https://console.groq.com/ → Sign up → API Keys → Create Key → Copy it

---

### 2️⃣  Add key to `.env`
Open `.env`, find this line and replace with your key:
```
GROQ_API_KEY=gsk_YOUR_ACTUAL_KEY_HERE
```

---

### 3️⃣  Create virtual environment & install
```bash
# Windows
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### 4️⃣  Run
```bash
python main.py
```

---

### 5️⃣  Open browser
**http://localhost:8000**

---

## ✅ File Checklist

```
hr-chatbot/
├── ✅ main.py
├── ✅ index.html
├── ✅ HR_POLICY_DOCUMENT.md
├── ✅ requirements.txt
├── ✅ .env                 ← ADD YOUR KEY HERE
└── ✅ README.md
```

---

## 🆘 Quick Fixes

| Problem | Fix |
|---------|-----|
| Module not found | Check `(venv)` in terminal prompt |
| API key error | Check `.env` has correct `GROQ_API_KEY=gsk_...` |
| Port in use | Set `API_PORT=8001` in `.env` |
| Can't connect | Make sure `python main.py` is still running |
