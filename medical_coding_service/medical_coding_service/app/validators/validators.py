from typing import List, Dict, Any
import re
from .order_engine import OrderRuleEngine
from ..config.config import Settings


class CodeValidators:
    @staticmethod
    def validate_icd10cm(code: str) -> bool:
        # ICD-10-CM codes: 3-7 chars, alphanumeric, dot optional
        return bool(re.match(r"^[A-Z0-9]{3}(?:\.[A-Z0-9]{1,4})?$", code, re.IGNORECASE))

    @staticmethod
    def validate_icd10pcs(code: str) -> bool:
        # PCS codes are 7 characters, alphanumeric
        return bool(re.match(r"^[A-Z0-9]{7}$", code, re.IGNORECASE))


class OrderFileValidator:
    @staticmethod
    def check_order_rules(code_list: List[str]) -> List[Dict[str, Any]]:
        # Use OrderRuleEngine to validate
        s = Settings()
        engine = OrderRuleEngine(order_dir=s.PDF_ROOT_CM + "/icd10orderfiles")
        return engine.validate_order(code_list)
