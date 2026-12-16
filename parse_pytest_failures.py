import re
import os

if os.path.exists("pytest_run.log"):
    with open("pytest_run.log", "r", encoding="utf-16") as f:
        content = f.read()
    
    print("=== PYTEST ERRORS AND FAILURES ===")
    lines = content.splitlines()
    capture = False
    captured_lines = []
    
    for i, line in enumerate(lines):
        if "FAILURES" in line or "ERRORS" in line:
            capture = True
        if capture:
            captured_lines.append(line)
        elif any(term in line for term in ["FAIL", "ERROR", "Failed", "Error"]):
            print(f"Line {i+1}: {line}")
            
    if captured_lines:
        print("\n=== CAPTURED FAILURES SECTION ===")
        # print first 100 lines of failures
        for line in captured_lines[:120]:
            print(line)
    else:
        print("No captured failures section found.")
else:
    print("pytest_run.log does not exist")
