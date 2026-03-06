# Medical Coding RAG System

An AI-powered medical coding assistant that uses Retrieval-Augmented Generation (RAG) to accurately map clinical notes to ICD-10-CM diagnosis codes and ICD-10-PCS procedure codes.

## 🎯 Overview

This system combines:
- **Large Language Models (LLM)**: GROQ API for fast inference
- **Retrieval-Augmented Generation (RAG)**: FAISS vector search over official ICD-10 documentation
- **Clinical NLP Tools**: Entity extraction for diagnoses and procedures
- **FastAPI Backend**: Production-ready REST API
- **Interactive Frontend**: Chat-based UI for easy interaction

## 🏗️ Architecture

```
Clinical Note Input
    ↓
Entity Extraction (Diagnoses & Procedures)
    ↓
RAG Retrieval (FAISS + ICD-10 Documentation)
    ↓
LLM Processing (GROQ API)
    ↓
ICD Code Prediction + Validation
    ↓
Structured Output (ICD-10-CM & ICD-10-PCS codes)
```

## ✨ Features

- ✅ **Accurate ICD Coding**: Uses official ICD-10-CM and ICD-10-PCS documentation (2026)
- ✅ **Fast Inference**: Powered by GROQ's high-performance API
- ✅ **RAG-based**: Retrieves relevant documentation chunks for context-aware predictions
- ✅ **RESTful API**: Easy integration with existing healthcare systems
- ✅ **Interactive UI**: User-friendly chat interface
- ✅ **Confidence Scores**: Provides confidence metrics for each code
- ✅ **Execution Tracing**: Full reasoning trace for explainability

## 📋 Sample Clinical Notes

### Example 1: Acute Myocardial Infarction with CABG
```
Patient presents with acute myocardial infarction of the anterior wall. 
Underwent coronary artery bypass grafting.
```
**Expected Codes:**
- ICD-10-CM: I21.0 (Myocardial infarction of anterior wall)
- ICD-10-PCS: 02105Z0 (Bypass coronary artery)

---

### Example 2: Type 2 Diabetes with Complications
```
Type 2 diabetes mellitus with diabetic nephropathy. Patient requires 
hemodialysis three times per week. Also presents with peripheral 
neuropathy affecting both feet.
```
**Expected Codes:**
- ICD-10-CM: E11.21 (Type 2 diabetes mellitus with diabetic nephropathy)
- ICD-10-CM: E11.40 (Type 2 diabetes mellitus with diabetic neuropathy, unspecified)
- ICD-10-PCS: 5A1D70Z (Performance of urinary filtration, continuous)

---

### Example 3: Acute Appendicitis
```
Acute appendicitis with localized peritonitis. Laparoscopic 
appendectomy performed without complications.
```
**Expected Codes:**
- ICD-10-CM: K35.80 (Unspecified acute appendicitis)
- ICD-10-PCS: 0DTJ4ZZ (Resection of appendix, percutaneous endoscopic approach)

---

### Example 4: Community-Acquired Pneumonia
```
Community-acquired pneumonia, bilateral. Patient admitted for 
intravenous antibiotic therapy. Chest X-ray confirms bilateral 
infiltrates.
```
**Expected Codes:**
- ICD-10-CM: J18.9 (Pneumonia, unspecified organism)
- ICD-10-CM: J15.9 (Bacterial pneumonia, unspecified)

---

### Example 5: Hip Fracture with Surgery
```
Left femoral neck fracture sustained from fall. Open reduction and 
internal fixation performed. Patient is 82 years old with history of 
osteoporosis.
```
**Expected Codes:**
- ICD-10-CM: S72.002A (Fracture of unspecified part of neck of left femur, initial encounter)
- ICD-10-CM: M81.0 (Age-related osteoporosis without current pathological fracture)
- ICD-10-PCS: 0QS704Z (Reposition left femoral shaft with internal fixation device, open approach)

---

### Example 6: Hypertensive Emergency
```
Hypertensive emergency with acute kidney injury. Blood pressure 
210/120 mmHg. Admitted to ICU for blood pressure management and 
monitoring of renal function.
```
**Expected Codes:**
- ICD-10-CM: I16.9 (Hypertensive crisis, unspecified)
- ICD-10-CM: N17.9 (Acute kidney failure, unspecified)

---

### Example 7: Cesarean Delivery
```
Full-term pregnancy at 39 weeks. Emergency cesarean section for 
fetal distress. Delivery of live female infant, 3200 grams. 
Mother and baby stable postpartum.
```
**Expected Codes:**
- ICD-10-CM: O34.219 (Maternal care for scar from previous cesarean delivery)
- ICD-10-CM: Z37.0 (Single live birth)
- ICD-10-PCS: 10D00Z0 (Extraction of products of conception, classical, open approach)

---

### Example 8: Diabetic Foot Ulcer
```
Non-healing diabetic foot ulcer on right great toe. Type 2 diabetes 
mellitus with peripheral vascular disease. Wound debridement performed.
```
**Expected Codes:**
- ICD-10-CM: E11.621 (Type 2 diabetes mellitus with foot ulcer)
- ICD-10-CM: E11.51 (Type 2 diabetes mellitus with diabetic peripheral angiopathy without gangrene)
- ICD-10-PCS: 0HBQ3ZZ (Excision of right toe, subcutaneous tissue and fascia, percutaneous approach)

---

### Example 9: Stroke with Rehabilitation
```
Acute ischemic stroke affecting right hemisphere. Left-sided hemiparesis. 
Patient transferred to rehabilitation facility for physical therapy and 
occupational therapy.
```
**Expected Codes:**
- ICD-10-CM: I63.9 (Cerebral infarction, unspecified)
- ICD-10-CM: G81.94 (Hemiplegia, unspecified affecting left nondominant side)

---

### Example 10: Gallbladder Disease
```
Acute cholecystitis with cholelithiasis. Laparoscopic cholecystectomy 
performed. Intraoperative cholangiography showed no common bile duct stones.
```
**Expected Codes:**
- ICD-10-CM: K80.00 (Calculus of gallbladder with acute cholecystitis without obstruction)
- ICD-10-PCS: 0FT44ZZ (Resection of gallbladder, percutaneous endoscopic approach)

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- GROQ API Key (free at https://console.groq.com/)

### Installation

1. **Clone the repository**
```bash
git clone <your-repo>
cd medical-coding-rag
```

2. **Create conda environment**
```bash
conda create -n mc310 python=3.10 -y
conda activate mc310
```

3. **Install dependencies**
```bash
cd medical_coding_service
pip install -r requirements.txt
pip install groq
```

4. **Set up environment variables**
```bash
# Create .env file
cat > .env << EOF
USE_GROQ=true
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EOF
```

5. **Build FAISS indexes** (from project root)
```bash
cd ..
PYTHONPATH=medical_coding_service:$PYTHONPATH python -m medical_coding_service.app.rag.ingest --build-index
```

6. **Run the server**
```bash
cd medical_coding_service
python -m uvicorn medical_coding_service.app.main:app --reload --host 0.0.0.0 --port 8000
```

7. **Open the frontend**
```bash
open ../frontend/index.html
```

## 📡 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

Response:
```json
{
  "model_loaded": true,
  "vectorstore_loaded": true,
  "llm_type": "groq"
}
```

### Predict ICD Codes
```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "clinical_note": "Patient presents with acute myocardial infarction..."
}
```

Response:
```json
{
  "diagnosis_codes": [
    {
      "code": "I21.0",
      "description": "Myocardial infarction of anterior wall",
      "confidence": 0.85
    }
  ],
  "procedure_codes": [
    {
      "code": "02105Z0",
      "description": "Bypass coronary artery"
    }
  ],
  "reasoning_trace": [...],
  "confidence_score": 0.85,
  "execution_time": 2.34,
  "token_usage": {}
}
```

### Interactive API Documentation
Visit http://localhost:8000/docs for Swagger UI

## 🏥 Data Sources

- **ICD-10-CM 2026**: Official diagnosis codes from CMS
- **ICD-10-PCS 2026**: Official procedure codes from CMS
- **FAISS Indexes**: Pre-built vector embeddings of all documentation

## 🔧 Configuration

Edit `medical_coding_service/.env`:

```env
# LLM Configuration
USE_GROQ=true
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# Vector Store
INDEX_DIR=./data/indexes/faiss
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Data Paths
PDF_ROOT_CM=./data/icd-10-cm
PDF_ROOT_PCS=./data/icd-10-pcs
```

## 📊 Performance

- **Inference Time**: ~2-3 seconds per prediction
- **Accuracy**: Context-aware through RAG retrieval
- **Throughput**: Rate limited to 120 requests/minute
- **Model**: GROQ Llama-3.3-70B-Versatile

## 🛠️ Technology Stack

- **Backend**: FastAPI, Python 3.10
- **LLM**: GROQ API (Llama 3.3 70B)
- **Vector DB**: FAISS
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **NLP**: spaCy (optional), custom regex patterns
- **Frontend**: Vanilla HTML/CSS/JavaScript

## 📝 License

MIT License

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.

## 🔒 Security & Compliance

⚠️ **Important**: This system is for research and educational purposes. 
Always validate ICD codes with certified medical coders before use in 
production healthcare settings.

## 📞 Support

For issues or questions, please open a GitHub issue.

---

Built with ❤️ for healthcare professionals
