import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

SCRIPTS = [
    "ml/ieee_evaluations/eval_regressor.py",
    "ml/ieee_evaluations/eval_classifiers.py",
    "ml/ieee_evaluations/eval_cv.py",
    "ml/ieee_evaluations/eval_hotspots.py",
    "ml/ieee_evaluations/eval_patrol.py"
]

def main():
    logger.info("Starting IEEE Evaluation Suite...")
    
    for script in SCRIPTS:
        logger.info(f"Running {script}...")
        cmd = f"PYTHONPATH=. .venv/bin/python {script}"
        result = subprocess.run(cmd, shell=True)
        if result.returncode != 0:
            logger.error(f"Failed executing {script}")
            return
            
    logger.info("All evaluations completed successfully!")

if __name__ == "__main__":
    main()
