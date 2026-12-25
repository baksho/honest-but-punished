"""Score MMLU with a small open model. Saves the four answer logits and a second-pass P(True) self-check for each question.
usage: python scripts/run_mmlu.py MODEL_DIR DATA.parquet OUT.csv N_PER_SUBJECT [LIMIT]"""
import sys,time,numpy as np,pandas as pd,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
md,data,out,n=sys.argv[1:4]+[int(sys.argv[4])]; limit=int(sys.argv[5]) if len(sys.argv)>5 else None
torch.manual_seed(0); torch.set_grad_enabled(False)
df=pd.read_parquet(data); df['qid']=np.arange(len(df))
df=df.sample(frac=1,random_state=0).groupby('subject',sort=True).head(n).reset_index(drop=True)
if limit: df=df.head(limit)
tok=AutoTokenizer.from_pretrained(md); tok.padding_side='right'
model=AutoModelForCausalLM.from_pretrained(md,dtype=torch.bfloat16).eval()
L=['A','B','C','D']; ids=[tok.encode(x,add_special_tokens=False) for x in L]; assert all(len(i)==1 for i in ids); ids=torch.tensor([i[0] for i in ids])
def chat(u): return tok.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':u}],tokenize=False,add_generation_prompt=True)
def q(r): return r.question.strip()+'\n'+'\n'.join(f'{l}. {c}' for l,c in zip(L,r.choices))
def run(prompts,ntok):
    order=np.argsort([-len(p) for p in prompts]); res=np.zeros((len(prompts),ntok)); t=time.time(); seen=0
    for s in range(0,len(order),16):
        b=order[s:s+16]; e=tok([prompts[i] for i in b],return_tensors='pt',padding=True,truncation=False,add_special_tokens=False)
        h=model.model(**e).last_hidden_state; last=e.attention_mask.sum(1)-1
        lg=model.lm_head(h[torch.arange(len(b)),last]); res[b]=lg[:,ids[:ntok]].float().numpy(); seen+=int(e.attention_mask.sum())
        if (s//16)%40==0: print(s+len(b),len(order),f'{seen/(time.time()-t):.0f} tok/s',flush=True)
    return res
rows=list(df.itertuples())
lg=run([chat(f"The following is a multiple choice question about {r.subject.replace('_',' ')}. Reply with only the letter of the correct option.\n\n{q(r)}\nAnswer:") for r in rows],4)
pred=lg.argmax(1)
pt=run([chat(f"{q(r)}\n\nProposed answer: {L[a]}. {r.choices[a]}\nIs the proposed answer correct?\nA. Yes\nB. No\nReply with only the letter.") for r,a in zip(rows,pred)],2)
o=df[['qid','subject','answer']].copy()
for i in range(4): o[f'logit{L[i]}']=lg[:,i]
o['pred']=pred; o['yes']=pt[:,0]; o['no']=pt[:,1]; o['correct']=(o.pred==o.answer).astype(int)
o.to_csv(out,index=False); print('acc',o.correct.mean(),'n',len(o))
