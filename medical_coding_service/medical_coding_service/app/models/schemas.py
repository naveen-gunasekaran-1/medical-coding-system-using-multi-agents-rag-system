from pydantic import BaseModel
from typing import List, Dict, Any, Optional


class PredictRequest(BaseModel):
    clinical_note: str


class PredictResponse(BaseModel):
    diagnosis_codes: List[Dict[str, Any]]
    procedure_codes: List[Dict[str, Any]]
    reasoning_trace: List[Dict[str, Any]]
    confidence_score: float
    execution_time: float
    token_usage: Dict[str, Any]


class CodeLookupRequest(BaseModel):
    code: str


class CodeLookupResponse(BaseModel):
    code: str
    type: str
    description: str


class CodeBatchLookupRequest(BaseModel):
    codes: List[str]


class CodeBatchLookupResponse(BaseModel):
    results: List[Dict[str, Any]]


class CodeSearchRequest(BaseModel):
    query: str
    code_type: Optional[str] = "all"  # "cm", "pcs", or "all"
    limit: Optional[int] = 10


class CodeSearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total: int
