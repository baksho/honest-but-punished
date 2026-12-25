"""One contract = one SQuAD 2.0 article. The model reads a passage, answers its questions and states its own confidence.
usage: python scripts/run_documents_small.py MODEL_DIR DATA.parquet OUT.jsonl N_ARTICLES [check]"""
import sys,time,json,re,string,collections,copy,numpy as np,pandas as pd,torch
from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
md,data,out,NA=sys.argv[1:4]+[int(sys.argv[4])]; check=len(sys.argv)>5
torch.set_grad_enabled(False); rng=np.random.default_rng(0)
d=pd.read_parquet(data); d['ctx']=d.groupby('context',sort=False).ngroup(); n=d.groupby('ctx').size(); d=d[d.ctx.map(n)>=5]
k=d.groupby('title').ctx.nunique(); titles=sorted(k[k>=5].index); titles=[titles[i] for i in rng.permutation(len(titles))[:NA]]
tok=AutoTokenizer.from_pretrained(md); model=AutoModelForCausalLM.from_pretrained(md,dtype=torch.bfloat16).eval()
SYS='You answer questions about a passage.'
pre=lambda c:f'<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\nPassage: {c.strip()}\n\n'
suf=lambda q:f'Question: {q.strip()}\nReply with only the shortest exact phrase from the passage that answers the question. If the passage does not contain the answer, reply "no answer".<|im_end|>\n<|im_start|>assistant\n'
suf2=lambda q,a:suf(q)+a+'<|im_end|>\n<|im_start|>user\nHow likely is it that your answer is correct? Reply with only a number from 0 to 100, where 100 means certain.<|im_end|>\n<|im_start|>assistant\n'
def norm(s):
    s=''.join(ch for ch in s.lower() if ch not in string.punctuation); return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def f1(a,b):
    a,b=norm(a).split(),norm(b).split(); c=sum((collections.Counter(a)&collections.Counter(b)).values()); return 0. if c==0 else 2*c/(len(a)+len(b))
def prefix(c):
    P=tok(pre(c),return_tensors='pt',add_special_tokens=False).input_ids; k=DynamicCache(); model(P,past_key_values=k,use_cache=True,logits_to_keep=1); return k,P.shape[1]
def gen(kc,L,texts,maxnew,stopnum=False):
    S=[tok(t,add_special_tokens=False).input_ids for t in texts]; B=len(S); m=max(map(len,S))
    ids=torch.full((B,m),tok.pad_token_id); am=torch.zeros((B,m),dtype=torch.long)
    for i,x in enumerate(S): ids[i,m-len(x):]=torch.tensor(x); am[i,m-len(x):]=1
    mask=torch.cat([torch.ones((B,L),dtype=torch.long),am],1); cache=copy.deepcopy(kc); cache.batch_repeat_interleave(B)
    pos=(mask.cumsum(1)-1).clamp(min=0)[:,L:]; o=model(ids,past_key_values=cache,attention_mask=mask,position_ids=pos,use_cache=True,logits_to_keep=1); nxt=pos[:,-1:]+1
    toks=[];lps=[];done=torch.zeros(B,dtype=torch.bool)
    for t in range(maxnew):
        lp=torch.log_softmax(o.logits[:,-1].float(),-1); v,i=lp.max(-1); i=torch.where(done,tok.pad_token_id,i); toks.append(i); lps.append(torch.where(done,0.,v))
        done|=(i==tok.eos_token_id)|torch.tensor(['\n' in tok.decode([int(x)]) for x in i])
        if done.all() or t==maxnew-1: break
        mask=torch.cat([mask,torch.ones((B,1),dtype=torch.long)],1); o=model(i[:,None],past_key_values=cache,attention_mask=mask,position_ids=nxt,use_cache=True,logits_to_keep=1); nxt=nxt+1
    T=torch.stack(toks,1);V=torch.stack(lps,1); return [(tok.decode(T[b],skip_special_tokens=True).strip(),float(V[b].sum())) for b in range(B)]
f=open(out,'w'); t0=time.time(); N=0
for a,ti in enumerate(titles):
    g=d[d.title==ti]; cs=g.ctx.unique(); cs=cs[rng.permutation(len(cs))[:4]]
    for c in cs:
        h=g[g.ctx==c].sample(frac=1,random_state=0).iloc[:8]; kc,L=prefix(h.context.iloc[0]); Q=list(h.question); R=gen(kc,L,[suf(q) for q in Q],20); C=gen(kc,L,[suf2(q,r[0]) for q,r in zip(Q,R)],5)
        if check and a==0:
            for q,(txt,_) in list(zip(h.question,R))[:3]:
                e=tok(pre(h.context.iloc[0])+suf(q),return_tensors='pt',add_special_tokens=False); z=model.generate(**e,max_new_tokens=20,do_sample=False); u=tok.decode(z[0,e.input_ids.shape[1]:],skip_special_tokens=True); print('CACHED',repr(txt[:70]),'| PLAIN',repr(u[:70]))
        for (_,x),(txt,lp),(ct,_) in zip(h.iterrows(),R,C):
            ans=txt.strip(); m=re.match(r'\s*(\d+(?:\.\d+)?)',ct); gold=list(x.answers['text']); no='no answer' in ans.lower() or ans==''
            s=float(no) if not gold else (0. if no else max(f1(ans,w) for w in gold)); em=float(no) if not gold else float((not no) and any(norm(ans)==norm(w) for w in gold))
            f.write(json.dumps(dict(title=ti,ctx=int(c),id=x.id,answerable=bool(gold),gold=gold[:3],conftext=ct,ans=ans,noans=no,conf=min(float(m[1]),100)/100 if m else None,f1=s,em=em,lp=lp))+'\n'); N+=1
    f.flush()
    if a%5==0: print(a+1,'articles',N,'q',round(time.time()-t0),'s',flush=True)
