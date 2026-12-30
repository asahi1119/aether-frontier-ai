import json,time,urllib.request,sys,glob
def ask(msgs,mt,tools=None,**k):
    b={'model':'qwen35b','messages':msgs,'max_tokens':mt,'temperature':1.0,'top_p':0.95,'top_k':20,'seed':1,**k}
    if tools:b['tools']=tools
    r=urllib.request.Request('http://127.0.0.1:8141/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
    t=time.time();j=json.load(urllib.request.urlopen(r,timeout=300));return j,time.time()-t
def show(n,j,s):
    t=j['timings'];m=j['choices'][0]['message']
    print(n,f"{s:.1f}s prompt={t['prompt_n']} {t['prompt_per_second']:.0f}t/s gen={t['predicted_n']} {t['predicted_per_second']:.1f}t/s",j['choices'][0]['finish_reason'],flush=True)
    return m
low={'chat_template_kwargs':{'enable_thinking':False}}
m=show('short',*ask([{'role':'user','content':'17*23+100 はいくつ? 数字だけ答えて。'}],600));print('  ->',repr(m['content'][:80]),'think',len(m.get('reasoning_content') or ''))
src=''.join(open(f,encoding='utf-8').read() for f in sorted(glob.glob('C:/Users/Karasu/.t3/projects/ai/src/mini_llm/frontier/*.py')))[:55000]
q=[{'role':'user','content':'SECRET_ID = 48213\n'+src+'\n\nWhat is SECRET_ID (first line)? Then write a python function that merges overlapping intervals.'}]
m=show('long',*ask(q,300,**low));print('  ->',repr(m['content'][:160]))
T=[{'type':'function','function':{'name':'bash','description':'Execute a bash command','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}]
m=show('tool',*ask([{'role':'user','content':'List python files in /testbed using the bash tool.'}],800,T));print('  ->',m.get('tool_calls'))
