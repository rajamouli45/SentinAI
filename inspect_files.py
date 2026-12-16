import sys
import os

def print_log(filename):
    print(f"=== {filename} ===")
    if not os.path.exists(filename):
        print("File does not exist")
        return
    size = os.path.getsize(filename)
    print(f"Size: {size} bytes")
    # Try different encodings
    encodings = ['utf-8', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1']
    content = None
    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as f:
                content = f.read()
            print(f"Successfully read with encoding: {enc}")
            break
        except Exception:
            continue
    if content is None:
        print("Failed to read with any encoding")
        return
    lines = content.splitlines()
    print(f"Total lines: {len(lines)}")
    print("--- FIRST 20 LINES ---")
    for line in lines[:20]:
        print(line)
    print("--- LAST 30 LINES ---")
    for line in lines[-30:]:
        print(line)

print_log('agent_run.err')
print_log('test_agent_new.log')
print_log('test_agent_new2.log')
print_log('test_agent.log')
