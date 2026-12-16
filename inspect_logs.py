try:
    with open('agent_run.err', 'r', encoding='utf-16') as f:
        err = f.read()
    print("=== ERR ===")
    print(err)
except Exception as e:
    print("Err read failed", e)
try:
    with open('test_agent_new2.log', 'r', encoding='utf-16') as f:
        out = f.read()
    print("=== OUT ===")
    print(out)
except Exception as e:
    print("Out read failed", e)
