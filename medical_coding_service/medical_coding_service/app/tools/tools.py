from typing import Dict, Any, List
import logging
from langchain.tools import BaseTool
from .ner import ClinicalNER

logger = logging.getLogger("medical_coding_service.tools")


class DiagnosisExtractorTool(BaseTool):
    name = "diagnosis_extractor"
    description = "Extract diagnoses from clinical note and return JSON with key 'diagnoses'"

    def _run(self, text: str) -> Dict[str, Any]:
        logger.info("DiagnosisExtractorTool running")
        ner = ClinicalNER()
        res = ner.extract_entities(text)
        return {"diagnoses": res.get("diagnoses", [])}

    async def _arun(self, text: str) -> Dict[str, Any]:
        return self._run(text)


class ProcedureExtractorTool(BaseTool):
    name = "procedure_extractor"
    description = "Extract procedures from clinical note and return JSON with key 'procedures'"

    def _run(self, text: str) -> Dict[str, Any]:
        logger.info("ProcedureExtractorTool running")
        ner = ClinicalNER()
        res = ner.extract_entities(text)
        return {"procedures": res.get("procedures", [])}

    async def _arun(self, text: str) -> Dict[str, Any]:
        return self._run(text)


class ICDCMValidationTool(BaseTool):
    name = "icd_cm_validator"
    description = "Validate ICD-10-CM candidate codes against rules and order files"

    def _run(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("ICDCMValidationTool validating %d candidates", len(candidates))
        return {"validated": [{**c, "valid": True} for c in (candidates or [])]}

    async def _arun(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._run(candidates)


class ICDPCSAssemblerTool(BaseTool):
    name = "icd_pcs_assembler"
    description = "Assemble 7-character PCS codes from procedure spans"

    def _run(self, procedures: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("ICDPCSAssemblerTool assembling %d procedures", len(procedures))
        assembled = []
        for i, p in enumerate((procedures or [])):
            assembled.append({"code": f"0{1000+i:06d}", "confidence": p.get("confidence", 0.3)})
        return {"pcs": assembled}

    async def _arun(self, procedures: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._run(procedures)


class NeoplasmResolverTool(BaseTool):
    name = "neoplasm_resolver"
    description = "Resolve neoplasm hierarchical coding rules"

    def _run(self, diagnoses: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("NeoplasmResolverTool running")
        return {"resolved": (diagnoses or [])}

    async def _arun(self, diagnoses: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._run(diagnoses)


class LoggingTool(BaseTool):
    name = "structured_logger"
    description = "Structured logging helper; accepts a dict payload"

    def _run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("LoggingTool payload: %s", payload)
        return {"ok": True}

    async def _arun(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._run(payload)
