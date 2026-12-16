import sys
sys.path.append('.')
import traceback
from apps.api.main import load_historical_predictions

try:
    load_historical_predictions()
    print("Success")
except Exception:
    traceback.print_exc()
