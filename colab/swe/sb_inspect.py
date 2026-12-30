import subprocess
def sh(c):
    p=subprocess.run(c,shell=True,capture_output=True,text=True);print((p.stdout+p.stderr)[-6000:])
sh('pip install -q uv; uv venv -q --allow-existing --python 3.12 /content/sb; uv pip install -q --python /content/sb/bin/python swebench==5.0.2 2>&1 | tail -3')
sh('cd /content/sb/lib/python3.12/site-packages/swebench/harness; grep -n "^def " grading.py; sed -n "/^def get_logs_eval/,/^def /p;/^def get_eval_report/,/^def /p" grading.py; grep -n "eval_script\\|test_output\\|get_eval_report" run_evaluation.py; grep -rn "def make_test_spec\\|def .*test_spec" --include=*.py .')
print(open('/content/equiv.log').read()[-2500:])
