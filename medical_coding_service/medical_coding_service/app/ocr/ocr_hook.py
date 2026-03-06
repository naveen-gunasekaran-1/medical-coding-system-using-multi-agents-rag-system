import logging
logger = logging.getLogger("medical_coding_service.ocr")


def ocr_from_image(path: str):
    """Placeholder OCR hook using pytesseract; requires Tesseract installed on host.
    Returns extracted text or empty string if not available.
    """
    try:
        from PIL import Image
        import pytesseract
    except Exception:
        logger.warning("PIL or pytesseract not available; OCR skipped")
        return ""

    try:
        img = Image.open(path)
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        logger.error("OCR failed: %s", str(e))
        return ""
