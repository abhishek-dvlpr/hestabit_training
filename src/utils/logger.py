import logging
from pathlib import Path

FORMAT = "%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s"


def get_logger(name: str, log_file: Path, level=logging.INFO) -> logging.Logger:
    """Ek logger jo screen aur log file, dono par likhe."""
    logger = logging.getLogger(name)

    # Agar is logger ko pehle hi set kar chuke hain, dobara handlers mat jodo
    # (warna har line do-do baar chhapegi)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)   # logs/ folder na ho to bana do

    formatter = logging.Formatter(FORMAT)
    for handler in (logging.FileHandler(log_file), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False    # root logger ko line aage mat bhejo (duplicate se bachne ke liye)
    return logger