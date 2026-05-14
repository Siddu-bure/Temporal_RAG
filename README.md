# DyG-RAG: Temporal Question Answering System

Ask AI-powered questions about events and timelines in your documents.

**Powered by:** Google Gemini (Free!) + DyG-RAG Framework

---

## 🚀 Quick Start

### Web Interface (Recommended - Has Built-in Tutorial!)

```bash
cd "/media/anwesh2410/D/TRY BTP"
conda activate dygrag
export GEMINI_API_KEY='your-api-key-here'
streamlit run frontend/app.py
```

**Get your free API key:** https://aistudio.google.com/app/apikey

**Then open:** http://localhost:8501

**The web interface includes:**
- 📚 Complete tutorial built-in
- 📤 Dataset upload with examples
- 🔨 Visual graph building
- 💬 Interactive Q&A
- 📊 **Graph visualization** (NEW!)
- 📖 Full dataset format guide
- 💡 Example questions
- 📥 Downloadable templates

### Command Line (For Quick Use)

```bash
python run.py
```

Choose demo or your JSON file, then ask questions.

---

## 📖 What You Can Do

### Ask Temporal Questions

- **"When did X happen?"**
- **"What happened in [year]?"**
- **"Who was involved in Y?"**
- **"What happened after Z?"**
- **"What were the major events?"**

### Use Your Own Data

The system works with any temporal documents:
- Company timelines
- Historical events
- Personal biographies
- News archives
- Project milestones
- Any data with events and dates!

---

## 📄 Using Custom Datasets

### Quick Format

Create a JSON file:

```json
[
  {
    "title": "Event Name",
    "context": "In January 2020, something happened...",
    "timestamp": "2020-01"
  },
  {
    "title": "Another Event",
    "context": "In June 2020, something else occurred...",
    "timestamp": "2020-06"
  }
]
```

### Required Fields

- `title` - Event name
- `context` (or `content`) - Description with dates

### Optional but Recommended

- `timestamp` (or `date`) - Structured date (YYYY-MM-DD)
- `doc_id` (or `id`) - Unique identifier

**📖 See [CUSTOM_DATA_GUIDE.md](CUSTOM_DATA_GUIDE.md) for complete specification**

**🎨 Or use the web interface - it has templates and examples built-in!**

---

## 💰 Cost

- **Free Tier**: 1,500 requests/day (Gemini)
- **Demo (12 docs)**: ~$0.03 or free
- **Your data**: ~$0.003 per document

**No credit card needed for free tier!**

---

## 📁 Project Structure

```
TRY BTP/
├── frontend/              # 🎨 Web interface (recommended)
│   └── app.py            # Self-explanatory UI
├── DyG-RAG/               # Framework
├── run.py                 # CLI version
├── README.md              # This file
└── CUSTOM_DATA_GUIDE.md   # Dataset format guide
```

---

## 📚 Documentation

- **[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)** - Complete technical documentation (1221 lines)
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Project overview and summary
- **[CUSTOM_DATA_GUIDE.md](CUSTOM_DATA_GUIDE.md)** - Dataset format specification

## 🐛 Troubleshooting

**API Key Error?**
```bash
export GEMINI_API_KEY='your-key'
```

**Import Error?**
```bash
conda activate dygrag
```

**Rate Limit Issues?**
- Free tier: 15 requests/minute
- Process smaller batches (10-20 docs)
- Or upgrade at https://aistudio.google.com/app/apikey

**Want to Rebuild?**
- Use "🔄 Reset Current Project" in web interface
- Or delete `work_dir/project_name/`

---

## 🚀 Start Now!

**Web UI (Recommended):**
```bash
streamlit run frontend/app.py
```

**Features:**
- 📁 Multiple project support
- 📊 4 types of visualizations  
- 💬 Interactive Q&A
- 📚 Built-in tutorials

**CLI:**
```bash
python run.py
```

---

**Get API Key**: https://aistudio.google.com/app/apikey (Free!)  
**Source Code**: https://github.com/RingBDStack/DyG-RAG
