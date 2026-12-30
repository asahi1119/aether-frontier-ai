import json,glob,os,inspect
from swebench.harness.grading import get_eval_report
from swebench.harness.utils import make_test_spec
from datasets import load_dataset
S=json.load(open('/content/equiv_specs.json')); ds={x['instance_id']:dict(x) for x in load_dataset('SWE-bench/SWE-bench_Verified',split='test')}
n=k=0
for i in S:
    f=f'/content/equiv/{i}.txt'
    if not os.path.exists(f): print(i,'(pending)'); continue
    r=get_eval_report(test_spec=make_test_spec(ds[i]),prediction={'instance_id':i,'model_patch':S[i]['gold'],'model_name_or_path':'gold'},test_log_path=f,include_tests_status=True)[i]
    ts=r.get('tests_status') or {}; n+=1; k+=r['resolved']
    print(i,'resolved' if r['resolved'] else 'NOT', {a:(len(b['success']),len(b['failure']),b['failure'][:4]) for a,b in ts.items() if a in('FAIL_TO_PASS','PASS_TO_PASS')})
print(f'{k}/{n}')
