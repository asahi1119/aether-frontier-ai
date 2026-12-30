from pathlib import Path
p = Path('/content/run_paper_p2.log')
if p.exists():
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    print('\n'.join(lines[-4:]))
else:
    print('NO_LOG_YET')
