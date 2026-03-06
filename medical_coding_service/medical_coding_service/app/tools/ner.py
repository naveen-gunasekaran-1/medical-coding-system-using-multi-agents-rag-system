import logging
from typing import List, Dict, Any

logger = logging.getLogger("medical_coding_service.ner")


try:
    import spacy
    _SPACY_AVAILABLE = True
except Exception:
    _SPACY_AVAILABLE = False


class ClinicalNER:
    """Clinical NER: tries to use spaCy if available, otherwise falls back to regex heuristics."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self.nlp = None
        if _SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(model_name)
            except Exception:
                # If model not present, fall back to small core model if possible
                try:
                    spacy.cli.download("en_core_web_sm")
                    self.nlp = spacy.load("en_core_web_sm")
                except Exception:
                    self.nlp = None

    def extract_entities(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        entities = {"diagnoses": [], "procedures": []}
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                label = ent.label_.lower()
                payload = {"text": ent.text, "start": ent.start_char, "end": ent.end_char, "label": ent.label_}
                # Map common labels to diagnosis/procedure categories heuristically
                if label in ("disease", "condition", "diagnosis", "problem") or label.startswith("disease"):
                    entities["diagnoses"].append({"span": ent.text, "confidence": 0.9, "meta": payload})
                elif label in ("procedure", "treatment", "operation"):
                    entities["procedures"].append({"span": ent.text, "confidence": 0.85, "meta": payload})
        else:
            # Heuristic regex-based fallback: look for words like 'appendectomy', 'biopsy', 'pneumonia', 'fever'
            import re

            proc_regex = re.compile(r"(appendectomy|biopsy|laparoscopic|excision|resection|repair)", re.I)
            diag_regex = re.compile(r"(pneumonia|appendicitis|hypertension|diabetes|fever|sepsis)", re.I)
            for m in proc_regex.finditer(text):
                entities["procedures"].append({"span": m.group(0), "confidence": 0.6})
            for m in diag_regex.finditer(text):
                entities["diagnoses"].append({"span": m.group(0), "confidence": 0.6})

        return entities
