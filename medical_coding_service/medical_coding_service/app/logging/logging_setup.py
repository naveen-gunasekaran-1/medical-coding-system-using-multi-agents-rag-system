import logging
import sys
from loguru import logger as loguru_logger


def setup_logging():
    # Configure stdlib logging
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    # Keep a root logger reference
    logger = logging.getLogger("medical_coding_service")
    # Also configure loguru to propagate to stdlib (structured terminal logs)
    loguru_logger.remove()
    loguru_logger.add(sys.stdout, level="INFO", enqueue=True, backtrace=False, diagnose=False)
    return logger
