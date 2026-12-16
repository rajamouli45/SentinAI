import os
import subprocess

# Run pytest using the virtual environment python
print("Running pytest within venv...")
subprocess.run([r"venv\Scripts\python.exe", "-m", "pytest", "-v"], stdout=open("pytest_run2.log", "wb"), stderr=subprocess.STDOUT)

if os.path.exists("pytest_run2.log"):
    try:
        with open("pytest_run2.log", "rb") as f:
            raw = f.read()
        print(f"Raw bytes: {len(raw)}")
        # Decode as utf-8 (since subprocess stdout is utf-8/ansi)
        content = raw.decode("utf-8", errors="replace")
        # Replace NUL and other control chars
        content = content.replace("\x00", "")
        # Print lines that actually have content
        lines = content.splitlines()
        print(f"Total clean lines: {len(lines)}")
        
        # Let's write the clean version to a new file pytest_clean2.log as UTF-8
        with open("pytest_clean2.log", "w", encoding="utf-8") as f_out:
            for line in lines:
                f_out.write(line + "\n")
        print("Wrote pytest_clean2.log in UTF-8")
        
        # Now let's print the lines that show ERROR or FAILED or traceback
        print("=== FAILURE DETAILS ===")
        in_failure = False
        failure_lines = 0
        for i, line in enumerate(lines):
            line_str = line.strip()
            if not line_str:
                continue
            # If line contains status
            if "FAIL" in line or "ERROR" in line or "ERRORS" in line or "FAILURES" in line or "Exception" in line or "Traceback" in line:
                print(f"Line {i+1}: {line_str}")
            if "== ERRORS ==" in line or "== FAILURES ==" in line:
                in_failure = True
            if in_failure:
                # print all lines in failure up to some limit
                if failure_lines < 100:
                    print(f"F{i+1}: {line_str}")
                    failure_lines += 1
    except Exception as e:
        print("Error processing file:", e)

else:
    print("pytest_run2.log not found")

