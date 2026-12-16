import sys
# Insert CWD at position 0 to force local imports
sys.path.insert(0, '.')
import traceback
import os
from apps.api.main import load_historical_predictions

try:
    load_historical_predictions()
except Exception as e:
    tb = traceback.extract_tb(sys.exc_info()[2])
    frames = [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in tb]
    print("LINE_TRACEBACK: " + " -> ".join(frames) + " | EXP: " + type(e).__name__ + ": " + str(e))
