"""
ICD Code Lookup Tool - Maps ICD codes to their clinical descriptions
"""
import logging
from pathlib import Path
from typing import Dict, Optional, List
import json

logger = logging.getLogger("medical_coding_service.code_lookup")


class CodeLookupTool:
    """Lookup ICD-10 code descriptions from loaded files"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.cm_codes: Dict[str, str] = {}  # ICD-10-CM codes
        self.pcs_codes: Dict[str, str] = {}  # ICD-10-PCS codes
        self._load_codes()
    
    def _load_codes(self):
        """Load ICD codes from data files"""
        # Try to locate the data directory
        data_dir = Path(self.data_dir)
        
        # If relative path, try from current directory and from parent directories
        if not data_dir.is_absolute():
            # Try relative to current working directory
            if not data_dir.exists():
                # Try parent directory
                data_dir = Path("..") / self.data_dir
            if not data_dir.exists():
                # Try going up more
                data_dir = Path("../../") / self.data_dir
        
        self.data_dir = data_dir.resolve()
        logger.info(f"Looking for data in: {self.data_dir}")
        
        # Load ICD-10-CM codes
        cm_code_file = self.data_dir / "icd-10-cm" / "Code Descriptions 2" / "icd10cm_codes_2026.txt"
        if cm_code_file.exists():
            try:
                with open(cm_code_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        # Format: "CODE    Description"
                        parts = line.split(None, 1)
                        if len(parts) == 2:
                            code, desc = parts
                            self.cm_codes[code.strip()] = desc.strip()
                logger.info(f"Loaded {len(self.cm_codes)} ICD-10-CM codes from {cm_code_file}")
            except Exception as e:
                logger.error(f"Error loading CM codes from {cm_code_file}: {e}")
        else:
            logger.warning(f"CM code file not found: {cm_code_file}")
        
        # Also load addenda codes
        cm_addenda_file = self.data_dir / "icd-10-cm" / "Code Descriptions 2" / "icd10cm_codes_addenda_2026.txt"
        if cm_addenda_file.exists():
            try:
                with open(cm_addenda_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(None, 1)
                        if len(parts) == 2:
                            code, desc = parts
                            self.cm_codes[code.strip()] = desc.strip()
                logger.info(f"Loaded addenda - Total CM codes: {len(self.cm_codes)}")
            except Exception as e:
                logger.error(f"Error loading CM addenda: {e}")
        
        # Load ICD-10-PCS codes
        pcs_code_file = self.data_dir / "icd-10-pcs" / "zip-file-3-2026-icd-10-pcs-codes-file" / "icd10pcs_codes_2026.txt"
        if pcs_code_file.exists():
            try:
                with open(pcs_code_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(None, 1)
                        if len(parts) == 2:
                            code, desc = parts
                            self.pcs_codes[code.strip()] = desc.strip()
                logger.info(f"Loaded {len(self.pcs_codes)} ICD-10-PCS codes")
            except Exception as e:
                logger.error(f"Error loading PCS codes: {e}")
        
        # Also load PCS addenda
        pcs_addenda_file = self.data_dir / "icd-10-pcs" / "zip-file-3-2026-icd-10-pcs-codes-file" / "codes_addenda_2026.txt"
        if pcs_addenda_file.exists():
            try:
                with open(pcs_addenda_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(None, 1)
                        if len(parts) == 2:
                            code, desc = parts
                            self.pcs_codes[code.strip()] = desc.strip()
                logger.info(f"Loaded addenda - Total PCS codes: {len(self.pcs_codes)}")
            except Exception as e:
                logger.error(f"Error loading PCS addenda: {e}")
    
    def lookup(self, code: str) -> Optional[Dict[str, str]]:
        """
        Lookup a single ICD code (either CM or PCS)
        
        Args:
            code: ICD code to lookup (e.g., 'E11.21', '0DTJ')
        
        Returns:
            {
                "code": "E11.21",
                "type": "ICD-10-CM",
                "description": "Type 2 diabetes mellitus with diabetic nephropathy"
            }
        """
        code = code.strip().upper()
        
        # Check CM codes first
        if code in self.cm_codes:
            return {
                "code": code,
                "type": "ICD-10-CM",
                "description": self.cm_codes[code]
            }
        
        # Check PCS codes
        if code in self.pcs_codes:
            return {
                "code": code,
                "type": "ICD-10-PCS",
                "description": self.pcs_codes[code]
            }
        
        return None
    
    def lookup_batch(self, codes: List[str]) -> List[Dict]:
        """
        Lookup multiple ICD codes
        
        Args:
            codes: List of ICD codes
        
        Returns:
            List of code info dicts
        """
        results = []
        for code in codes:
            result = self.lookup(code)
            if result:
                results.append(result)
            else:
                results.append({
                    "code": code.upper(),
                    "type": "Unknown",
                    "description": "Code not found"
                })
        return results
    
    def search_by_description(self, query: str, code_type: str = "all", limit: int = 10) -> List[Dict]:
        """
        Search for codes by description keyword
        
        Args:
            query: Search term
            code_type: "cm", "pcs", or "all"
            limit: Max results
        
        Returns:
            List of matching codes
        """
        query_lower = query.lower()
        results = []
        
        # Search CM codes
        if code_type in ("all", "cm"):
            for code, desc in self.cm_codes.items():
                if query_lower in desc.lower():
                    results.append({
                        "code": code,
                        "type": "ICD-10-CM",
                        "description": desc
                    })
                    if len(results) >= limit:
                        return results[:limit]
        
        # Search PCS codes
        if code_type in ("all", "pcs"):
            for code, desc in self.pcs_codes.items():
                if query_lower in desc.lower():
                    results.append({
                        "code": code,
                        "type": "ICD-10-PCS",
                        "description": desc
                    })
                    if len(results) >= limit:
                        return results[:limit]
        
        return results[:limit]
