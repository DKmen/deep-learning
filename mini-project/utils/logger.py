import logging
from datetime import datetime

def setup_logger(name: str, log_file: str, level: int = logging.INFO):
    """Function to setup a logger"""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # File handler - writes to log file
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    # Console handler - writes to terminal
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger

# generate a file name based on timestamp and date for logging
log_file = f"logs/data_loader_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
logger = setup_logger('data_loader', log_file)
