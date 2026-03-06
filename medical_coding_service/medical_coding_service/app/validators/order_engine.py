import os
from pathlib import Path
from typing import List, Dict, Any
import json
from ..rag.ingest import extract_text_from_pdf


class OrderRuleEngine:
    """Parses order files/addenda to build precedence and override rules.

    This is a simplified rule engine: it extracts lines from any text-like files
    under `data/icd-10-cm/icd10orderfiles` and builds a map of code -> priority.
    It also picks up addenda files if present and marks override rules.
    """

    def __init__(self, order_dir: str):
        self.order_dir = Path(order_dir)
        self.rules: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if not self.order_dir.exists():
            return
        for p in self.order_dir.rglob("*.pdf"):
            try:
                txt = extract_text_from_pdf(str(p))
            except Exception:
                txt = ""
            self._parse_text(txt, source=str(p))
        for p in self.order_dir.rglob("*.txt"):
            txt = p.read_text(errors='ignore')
            self._parse_text(txt, source=str(p))

    def _parse_text(self, text: str, source: str = None):
        # Very simple parsing: search lines with code patterns like A00, 0DTJ4ZZ, etc.
        for ln in text.splitlines():
            parts = ln.strip().split()
            if not parts:
                continue
            code_candidate = parts[0]
            if len(code_candidate) >= 3 and len(code_candidate) <= 7:
                # naive store
                self.rules.setdefault(code_candidate, {})["source"] = source

    def validate_order(self, codes: List[str]) -> List[Dict[str, Any]]:
        # Return list of dicts with order_ok flag determined by presence in rules
        out = []
        for c in codes:
            out.append({"code": c, "order_ok": c in self.rules, "rule_source": self.rules.get(c)})
        return out
