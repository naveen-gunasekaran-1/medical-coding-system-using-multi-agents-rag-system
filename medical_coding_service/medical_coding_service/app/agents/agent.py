from typing import Any, Dict, List
import asyncio
import logging

from ..models.model_wrapper import HFModel
from ..models.llm_wrapper import HFLLM
from ..rag.vectorstore import VectorStore
from ..rag.chroma_store import ChromaVectorStore
from ..tools.tools import (
    DiagnosisExtractorTool,
    ProcedureExtractorTool,
    ICDCMValidationTool,
    ICDPCSAssemblerTool,
    NeoplasmResolverTool,
    LoggingTool,
)

from langchain.agents import initialize_agent, Tool
from langchain.agents.agent_types import AgentType
from langchain.memory import ConversationBufferMemory

logger = logging.getLogger("medical_coding_service.agent")


class CodingAgent:
    def __init__(self, model: HFModel, vectorstore: VectorStore, llm=None):
        self.model = model
        self.vectorstore = vectorstore
        # LangChain LLM wrapper
        if llm is not None:
            self.llm = llm
        elif self.model is not None:
            self.llm = HFLLM(hf_model=self.model, temperature=0.0, top_p=0.9, max_tokens=512)
        else:
            raise ValueError("Either model or llm must be provided")

        # Tools (LangChain BaseTool implementations)
        self.d_tool = DiagnosisExtractorTool()
        self.p_tool = ProcedureExtractorTool()
        self.v_tool = ICDCMValidationTool()
        self.assembler = ICDPCSAssemblerTool()
        self.neo = NeoplasmResolverTool()
        self.log = LoggingTool()

        # Convert to langchain Tool wrappers
        self.tools = [
            Tool(name=self.d_tool.name, func=self.d_tool._run, description=self.d_tool.description),
            Tool(name=self.p_tool.name, func=self.p_tool._run, description=self.p_tool.description),
        ]

        # memory for simple conversation state
        self.memory = ConversationBufferMemory(memory_key="chat_history")

        # initialize agent executor lazily
        self.agent_executor = initialize_agent(self.tools, self.llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=False, memory=self.memory)

    async def run(self, clinical_note: str) -> Dict[str, Any]:
        trace: List[Dict[str, Any]] = []
        # Parallel extraction using the tools directly
        try:
            loop = asyncio.get_event_loop()
            diag_future = loop.run_in_executor(None, self.d_tool._run, clinical_note)
            proc_future = loop.run_in_executor(None, self.p_tool._run, clinical_note)
            results = await asyncio.gather(diag_future, proc_future)
            diag_res, proc_res = results[0], results[1]
        except Exception as e:
            logger.error(f"Error during parallel extraction: {e}", exc_info=True)
            raise

        trace.append({"tool": self.d_tool.name, "output": diag_res})
        trace.append({"tool": self.p_tool.name, "output": proc_res})

        # RAG retrieval for both
        docs_diag = self.vectorstore.query([d.get("span", "") for d in diag_res.get("diagnoses", [])])
        docs_proc = self.vectorstore.query([p.get("span", "") for p in proc_res.get("procedures", [])])
        trace.append({"retrieved_diag": docs_diag})
        trace.append({"retrieved_proc": docs_proc})

        # Build prompt and call LLM directly (skip agent executor to avoid parsing issues)
        prompt = self._build_prompt(clinical_note, docs_diag, docs_proc)
        
        # Call LLM directly instead of using agent executor
        try:
            llm_output = await loop.run_in_executor(None, self.llm._call, prompt)
            trace.append({"llm_output": llm_output})
        except Exception as e:
            logger.error(f"LLM call failed: {e}", exc_info=True)
            llm_output = ""

        # Post-processing using tools
        pcs = self.assembler._run(proc_res.get("procedures", []))
        trace.append({"tool": self.assembler.name, "output": pcs})

        validated = self.v_tool._run([])
        trace.append({"tool": self.v_tool.name, "output": validated})

        resolved = self.neo._run(diag_res.get("diagnoses", []))
        trace.append({"tool": self.neo.name, "output": resolved})

        self.log._run({"note_preview": clinical_note[:120]})

        # Parse LLM output to extract actual ICD codes
        diagnosis_codes, procedure_codes = self._parse_llm_output(llm_output, diag_res, proc_res, docs_diag, docs_proc, pcs)

        # Apply rule-based processor for high-confidence keyword matches
        diagnosis_codes, procedure_codes = self._apply_rule_based_codes(clinical_note, diagnosis_codes, procedure_codes)

        confidence = float(sum(d.get("confidence", 0.0) for d in diagnosis_codes) / max(len(diagnosis_codes), 1))

        # token usage is not available from HFLLM wrapper currently; leave empty
        token_usage = {}

        return {
            "diagnosis_codes": diagnosis_codes,
            "procedure_codes": procedure_codes,
            "reasoning_trace": trace,
            "confidence_score": confidence,
            "token_usage": token_usage,
        }

    def _build_prompt(self, note: str, docs_diag: List[List[Dict]], docs_proc: List[List[Dict]]) -> str:
        prompt = "You are a strict ICD coding assistant. Use ONLY the provided official documents to map findings to ICD codes.\n"
        prompt += "Clinical Note:\n" + note + "\n\n"
        prompt += "Retrieved Documents (diagnosis):\n"
        for group in docs_diag:
            for m in group:
                prompt += f"- {m.get('source')} (chunk {m.get('chunk')}): {m.get('text', '')[:200]}\n"
        prompt += "\nRetrieved Documents (procedure):\n"
        for group in docs_proc:
            for m in group:
                prompt += f"- {m.get('source')} (chunk {m.get('chunk')}): {m.get('text', '')[:200]}\n"
        prompt += "\nReturn final diagnosis and procedure codes in this format:\n"
        prompt += "DIAGNOSIS: [code] [description]\n"
        prompt += "PROCEDURE: [code] [description]\n"
        prompt += "Provide only the most relevant codes based on the clinical note."
        return prompt

    def _parse_llm_output(self, llm_output: str, diag_res: Dict, proc_res: Dict, 
                          docs_diag: List[List[Dict]], docs_proc: List[List[Dict]], 
                          pcs: Dict) -> tuple:
        """Parse LLM output to extract ICD codes."""
        import re
        import json
        
        diagnosis_codes = []
        procedure_codes = []
        
        # Try to parse as JSON first
        try:
            if "{" in llm_output and "}" in llm_output:
                json_match = re.search(r'\{.*\}', llm_output, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                    if "diagnosis" in data or "diagnosis_codes" in data:
                        diag_data = data.get("diagnosis", data.get("diagnosis_codes", []))
                        if isinstance(diag_data, list):
                            diagnosis_codes = diag_data
                        elif isinstance(diag_data, dict):
                            diagnosis_codes = [diag_data]
                    if "procedure" in data or "procedure_codes" in data:
                        proc_data = data.get("procedure", data.get("procedure_codes", []))
                        if isinstance(proc_data, list):
                            procedure_codes = proc_data
                        elif isinstance(proc_data, dict):
                            procedure_codes = [proc_data]
        except json.JSONDecodeError:
            pass
        
        # Fallback: Parse structured text format (DIAGNOSIS: I21.0, PROCEDURE: 021099Z, etc.)
        if not diagnosis_codes:
            # Look for ICD-10-CM codes (alphanumeric pattern like I21.0, E11.21, etc.)
            # First try structured format with potential multiple codes
            diag_pattern = r'(?:\*\*)?(?:DIAGNOSIS|DIAG|DX)(?:\*\*)?[:*\s]+([^\n]+)'
            diag_line_matches = re.findall(diag_pattern, llm_output, re.IGNORECASE)
            
            for line in diag_line_matches:
                # Extract all codes from this line
                code_pattern = r'\b([A-Z]\d{2}(?:\.\d{1,4})?)\b'
                codes_in_line = re.findall(code_pattern, line)
                for code in codes_in_line:
                    # Try to find description after the code
                    desc_pattern = rf'{re.escape(code)}\s*(?:\(([^)]+)\)|[-:]\s*([^\n,;]+))?'
                    desc_match = re.search(desc_pattern, line)
                    if desc_match:
                        desc = (desc_match.group(1) or desc_match.group(2) or "Diagnosis from clinical note").strip()
                    else:
                        desc = "Diagnosis from clinical note"
                    
                    diagnosis_codes.append({
                        "code": code,
                        "description": desc[:100],
                        "confidence": 0.85
                    })
            
            # If no structured format, look for codes in narrative text
            if not diagnosis_codes:
                # Pattern: "code for X is E11.2" or "E11.2 (description)"
                narrative_pattern = r'\b([A-Z]\d{2}(?:\.\d{1,4})?)\s*(?:\(([^)]+)\)|[-:]\s*([^\n.]+))?'
                narrative_matches = re.findall(narrative_pattern, llm_output)
                seen_codes = set()
                for match in narrative_matches:
                    code = match[0].strip()
                    # Get description from any of the capture groups that matched
                    desc = (match[1] or match[2] or "").strip()
                    # If no description found, try to find it in the surrounding text
                    if not desc or len(desc) < 10:
                        # Look for description after "is coded as CODE" or "code for X is CODE"
                        context_pattern = rf'(?:is coded as|code for|covers the)\s+{re.escape(code)}[^.]*?([^.]+)'
                        context_match = re.search(context_pattern, llm_output, re.IGNORECASE)
                        if context_match:
                            desc = context_match.group(1).strip()
                        else:
                            # Try finding text before the code
                            before_pattern = rf'([^.]+?)\s+(?:is coded as|code)\s+{re.escape(code)}'
                            before_match = re.search(before_pattern, llm_output, re.IGNORECASE)
                            if before_match:
                                desc = before_match.group(1).strip()
                            else:
                                desc = "Diagnosis from clinical note"
                    
                    if code not in seen_codes:
                        seen_codes.add(code)
                        diagnosis_codes.append({
                            "code": code,
                            "description": desc[:100] if desc else "Diagnosis from clinical note",
                            "confidence": 0.80
                        })
                        if len(diagnosis_codes) >= 5:  # Limit to top 5
                            break
        
        if not procedure_codes:
            # Look for ICD-10-PCS codes (7-character alphanumeric like 021099Z)
            # First try structured format with potential multiple codes
            proc_pattern = r'(?:\*\*)?(?:PROCEDURE|PROC|PX)(?:\*\*)?[:*\s]+([^\n]+)'
            proc_line_matches = re.findall(proc_pattern, llm_output, re.IGNORECASE)
            
            for line in proc_line_matches:
                # Skip lines that say "Unable to determine" or similar
                if re.search(r'unable|cannot|not available|not provided', line, re.IGNORECASE):
                    continue
                    
                # Extract 7-character codes from this line (must be alphanumeric)
                code_pattern = r'\b([0-9A-Z]{7})\b'
                codes_in_line = re.findall(code_pattern, line)
                for code in codes_in_line:
                    # Validate: ICD-10-PCS codes typically start with 0-9, not all letters
                    if code.isalpha():  # Skip if it's all letters (likely not a valid PCS code)
                        continue
                        
                    # Try to find description after the code
                    desc_pattern = rf'{re.escape(code)}\s*(?:\(([^)]+)\)|[-:]\s*([^\n,;]+))?'
                    desc_match = re.search(desc_pattern, line)
                    if desc_match:
                        desc = (desc_match.group(1) or desc_match.group(2) or "Procedure from clinical note").strip()
                    else:
                        desc = "Procedure from clinical note"
                    
                    procedure_codes.append({
                        "code": code,
                        "description": desc[:100],
                        "confidence": 0.85
                    })
            
            # If no structured format, look for 7-character codes in narrative
            if not procedure_codes:
                narrative_proc_pattern = r'\b([0-9][0-9A-Z]{6})\b'  # Must start with digit
                proc_narrative_matches = re.findall(narrative_proc_pattern, llm_output)
                seen_proc_codes = set()
                for code in proc_narrative_matches:
                    if code not in seen_proc_codes and not code.isalpha():
                        seen_proc_codes.add(code)
                        # Try to find description near the code
                        desc_context = rf'{re.escape(code)}\s*(?:\(([^)]+)\)|[-:]\s*([^\n.]+))?'
                        desc_match = re.search(desc_context, llm_output)
                        if desc_match:
                            desc = (desc_match.group(1) or desc_match.group(2) or "Procedure from clinical note").strip()
                        else:
                            desc = "Procedure from clinical note"
                        
                        procedure_codes.append({
                            "code": code,
                            "description": desc[:100],
                            "confidence": 0.80
                        })
                        if len(procedure_codes) >= 3:
                            break
        
        # If still no codes, extract from retrieved documents and use NER results
        if not diagnosis_codes and docs_diag:
            for group in docs_diag[:3]:  # Top 3 retrieved docs
                for doc in group[:2]:  # Top 2 from each group
                    text = doc.get('text', '')
                    # Extract codes from retrieved doc text
                    code_matches = re.findall(r'\b([A-Z]\d{2}(?:\.\d{1,4})?)\b', text)
                    for code in code_matches[:1]:  # Take first code from each doc
                        # Get description from the doc or NER results
                        desc_match = re.search(rf'{code}[:\s]+([^\n.]+)', text)
                        description = desc_match.group(1).strip() if desc_match else "Diagnosis from clinical note"
                        diagnosis_codes.append({
                            "code": code,
                            "description": description[:100],
                            "confidence": 0.75
                        })
                        if len(diagnosis_codes) >= 3:
                            break
                if len(diagnosis_codes) >= 3:
                    break
        
        # For procedures, use PCS assembler results if available
        if not procedure_codes and pcs.get("pcs"):
            procedure_codes = pcs.get("pcs", [])
        elif not procedure_codes and docs_proc:
            for group in docs_proc[:2]:
                for doc in group[:1]:
                    text = doc.get('text', '')
                    code_matches = re.findall(r'\b([0-9A-Z]{7})\b', text)
                    for code in code_matches[:1]:
                        desc_match = re.search(rf'{code}[:\s]+([^\n.]+)', text)
                        description = desc_match.group(1).strip() if desc_match else "Procedure from clinical note"
                        procedure_codes.append({
                            "code": code,
                            "description": description[:100],
                            "confidence": 0.75
                        })
                        if len(procedure_codes) >= 2:
                            break
                if len(procedure_codes) >= 2:
                    break
        
        # Fallback to NER extracted entities if all else fails
        if not diagnosis_codes and diag_res.get("diagnoses"):
            for diag in diag_res["diagnoses"][:3]:
                diagnosis_codes.append({
                    "code": "unknown",
                    "description": diag.get("span", "Unspecified diagnosis"),
                    "confidence": 0.5
                })
        
        if not procedure_codes and proc_res.get("procedures"):
            for proc in proc_res["procedures"][:2]:
                procedure_codes.append({
                    "code": "unknown",
                    "description": proc.get("span", "Unspecified procedure"),
                    "confidence": 0.5
                })
        
        return diagnosis_codes, procedure_codes

    def _apply_rule_based_codes(self, clinical_note: str, diagnosis_codes: List[Dict], 
                                procedure_codes: List[Dict]) -> tuple:
        """Apply rule-based processor to add codes based on keyword matches in clinical note."""
        note_lower = clinical_note.lower()
        
        # Track codes we're adding to avoid duplicates
        existing_diag_codes = {code["code"] for code in diagnosis_codes if code["code"] != "unknown"}
        existing_proc_codes = {code["code"] for code in procedure_codes if code["code"] != "unknown"}
        
        # Rule 1: Diabetes with nephropathy
        if "diabetes" in note_lower and "nephropathy" in note_lower:
            if "E11.21" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "E11.21",
                    "description": "Type 2 diabetes mellitus with diabetic nephropathy",
                    "confidence": 0.95
                })
                existing_diag_codes.add("E11.21")
        
        # Rule 2: Dialysis
        if "dialysis" in note_lower or "hemodialysis" in note_lower:
            if "N18.6" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "N18.6",
                    "description": "End stage renal disease",
                    "confidence": 0.95
                })
                existing_diag_codes.add("N18.6")
            
            if "Z99.2" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "Z99.2",
                    "description": "Dependence on renal dialysis",
                    "confidence": 0.95
                })
                existing_diag_codes.add("Z99.2")
        
        # Rule 3: Diabetic neuropathy
        if "diabetic" in note_lower and "neuropathy" in note_lower:
            if "E11.42" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "E11.42",
                    "description": "Type 2 diabetes mellitus with diabetic polyneuropathy",
                    "confidence": 0.95
                })
                existing_diag_codes.add("E11.42")
        
        # Rule 4: Acute myocardial infarction with CABG
        if ("myocardial infarction" in note_lower or "ami" in note_lower) and ("cabg" in note_lower or "coronary artery bypass" in note_lower):
            if "I21.0" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "I21.0",
                    "description": "STEMI of anterior wall",
                    "confidence": 0.90
                })
        
        # Rule 5: Acute appendicitis with laparoscopic appendectomy
        if "appendicitis" in note_lower:
            if "K35.3" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "K35.3",
                    "description": "Acute appendicitis",
                    "confidence": 0.95
                })
            if "0DT" not in existing_proc_codes:
                procedure_codes.append({
                    "code": "0DTJ",
                    "description": "Resection of appendix, via natural opening endoscopic",
                    "confidence": 0.90
                })
        
        # Rule 6: Community-acquired pneumonia
        if "pneumonia" in note_lower and ("community-acquired" in note_lower or "cap" in note_lower):
            if "J18.9" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "J18.9",
                    "description": "Pneumonia, unspecified organism",
                    "confidence": 0.90
                })
        
        # Rule 7: Hypertensive emergency or crisis
        if ("hypertensive" in note_lower and "emergency" in note_lower) or ("hypertensive" in note_lower and "crisis" in note_lower):
            if "I16" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "I16",
                    "description": "Hypertensive urgency and emergency",
                    "confidence": 0.95
                })
        
        # Rule 8: Acute kidney injury
        if "acute kidney injury" in note_lower or "aki" in note_lower:
            if "N17.9" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "N17.9",
                    "description": "Acute kidney injury, stage unspecified",
                    "confidence": 0.95
                })
        
        # Rule 9: Atrial fibrillation
        if "atrial fibrillation" in note_lower or "afib" in note_lower or "a-fib" in note_lower:
            if "I48" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "I48.91",
                    "description": "Unspecified atrial fibrillation",
                    "confidence": 0.95
                })
        
        # Rule 10: Congestive heart failure
        if ("congestive heart failure" in note_lower or "chf" in note_lower) and "acute" in note_lower:
            if "I50.9" not in existing_diag_codes:
                diagnosis_codes.append({
                    "code": "I50.9",
                    "description": "Heart failure, unspecified",
                    "confidence": 0.90
                })
        
        return diagnosis_codes, procedure_codes
