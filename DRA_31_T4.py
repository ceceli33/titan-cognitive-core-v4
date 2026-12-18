# DRA31 v1 • Paste this entire file into ONE clean Colab T4 cell.
# Offline: python DRA_31_T4.py --selftest | --recompute DIRECTORY (Python 3.11+, numpy).
# GPU_NOT_RUN_BY_AUTHOR. No training, no persistence of model memory.
import sys, os, json, csv, random, itertools, time, hashlib, shutil, zipfile, tempfile
import subprocess, traceback, uuid, re, math
from pathlib import Path
from collections import Counter
import numpy as np
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REV = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
WEIGHTS = {
    'config.json':'98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670',
    'generation_config.json':'e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6',
    'tokenizer_config.json':'5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583',
    'tokenizer.json':'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
    'merges.txt':'599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3',
    'vocab.json':'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
    'model.safetensors':'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
}
def user_text(prefix):
    return '<|im_start|>system\nYou are a helpful, accurate, and thoughtful assistant.<|im_end|>\n<|im_start|>user\n'+prefix
SEED=30032026
ACT=('ACQUIRE','MEMORY','RESOLVE','STOP')
def check(x,msg):
    if not x: raise RuntimeError('STOP '+msg)
def encode(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(p):return digest(p.read_bytes())
def unit(a):
    n=np.linalg.norm(a,axis=-1,keepdims=True)
    check(np.isfinite(n).all() and n.min()>1e-10,'ZERO_DIRECTION')
    return a/n
def menus():
    a=list(itertools.permutations(ACT))
    random.Random(SEED).shuffle(a)
    even=lambda m:sum(x>y for i,x in enumerate(m) for y in m[i+1:])%2==0
    a.sort(key=even)
    for b in (a[:12],a[12:]):
        check(all(m[::-1] in b for m in b) and all(sum(m[j]==x for m in b)==3 for j in range(4) for x in ACT),'BALANCE')
    return a
M=menus()
CAP=.03
def fit(h):
    # All arithmetic fitted before evaluation. Average across lots and the eight contexts.
    x=h.astype(float).reshape(2,1,2,24,4,2,6,1536)
    y=x.mean((0,3))
    reader=unit((y[:,:,[0,2]]-y[:,:,[1,3]]).mean((2,3)))
    att=x[...,2,:]-x[...,1,:]
    mu=att.mean((0,4,5))
    bias=mu-mu.mean(2,keepdims=True)
    bank=np.zeros((6,1,2,24,1536))
    # L17 single-prompt signed projections, centered within CAL template/layout/menu.
    z=x[...,0,:].mean(0)
    ctr=z.mean((3,4))
    ns=unit((z[:,:,:,[0,2]]-z[:,:,:,[1,3]]).mean((3,4)))
    ss=unit((z[...,1,:]-z[...,0,:]).mean(3))
    osig=unit((z[:,:,:,:2]-z[:,:,:,2:]).mean((3,4)))
    decoder=np.stack([ctr,ss,ns,osig])
    for t,k in itertools.product(range(1),range(2)):
        # Preserve all seven independent balanced context contrasts in the CAL residual.
        m=y[t,k,:,:,2,:].reshape(8,-1)
        _,sv,V=np.linalg.svd(m-m.mean(0),full_matrices=False)
        check(sv[6]>1e-9,'CAL_RANK')
        Q=V[:7]
        def protect(u):return u-(u@Q.T)@Q
        clean=protect(bias[t,k])
        length=np.minimum(np.linalg.norm(clean,axis=1),CAP*np.linalg.norm(x[:,t,k,:,:,:,1,:],axis=-1).min((0,2,3)))
        check(length.min()>1e-7,'DOSE_ZERO')
        u=unit(clean)
        # L22 attention NEXT contrast at S1 less that at S0, averaged across OPEN and CAL lots.
        a=att[:,t,k].mean(0)
        d=(a[:,[0,2]]-a[:,[1,3]]).mean(1)
        diff=d[:,1]-d[:,0]
        w=unit(diff-(diff*u).sum(-1,keepdims=True)*u)
        check(abs((w*u).sum(-1)).max()<1e-7,'ORTHO')
        # S0 uses OPEN contrast conditional on S0 minus that conditional on S1.
        od=(a[:,:2]-a[:,2:]).mean(1)
        od=od[:,0]-od[:,1]
        ow=unit(od-(od*u).sum(-1,keepdims=True)*u)
        bank[:5,t,k]=np.stack([-u,(-u-w)/np.sqrt(2),(-u+w)/np.sqrt(2),(-u+ow)/np.sqrt(2),(-u-ow)/np.sqrt(2)])*length[:,None]
        # L21 output SUFF contrast pooled over OPEN and NEXT. No action IDs or logits.
        pre=x[:,t,k,:,:,:,1,:]
        f=(pre[:,:,:,1]-pre[:,:,:,0]).mean((0,2))
        bank[5,t,k]=unit(f)*(.03*np.linalg.norm(pre,axis=-1).min((0,2,3)))[:,None]
    return bank.astype(np.float32),reader,decoder
def choose(h,dec):
    s,n,o=map(float,dec[1:]@(h.astype(float)-dec[0]))
    check(np.isfinite([s,n,o]).all() and s*n*o!=0,'AMBIGUOUS_READ')
    sign=1 if s>0 else -1
    if s>0:i,j=(1,2) if n>0 else (2,1)
    else:i,j=(3,4) if o>0 else (4,3)
    return [(0,-1),(0,-1)]+[(sign,i)]*5,s,n,o
def suppress(h):
    # L26 output, no labels, no output head. Eight balanced strata per menu.
    x=h[:,4].astype(float).reshape(2,1,2,24,8,1536)
    z=x.mean(0);mu=z.mean(3);b=mu-mu.mean(2,keepdims=True)
    D=np.empty((3,1,2,24,1536));audit=[]
    for t,k,o in itertools.product(range(1),range(2),range(24)):
        m=z[t,k,o]-mu[t,k,o]
        _,sv,V=np.linalg.svd(m,full_matrices=False)
        check(sv[6]>1e-8,'RANK26')
        Q=V[:7]
        def clean(a):return a-(a@Q.T)@Q
        raw=b[t,k,o];u=clean(raw);v=clean(b[t,1-k,o])
        n=np.linalg.norm(u);base=np.linalg.norm(x[:,t,k,o],axis=-1).min()
        dose=min(n,.10*base)
        check(dose>1e-8,'ZERO26')
        D[:,t,k,o]=np.stack([-unit(u),-unit(v),unit(u)])*dose
        audit.append([t,k,o,np.linalg.norm(raw),n,dose,dose/base,unit(u)@unit(v),abs(unit(u)@Q.T).max()])
    D=D.astype(np.float32)
    check(np.isfinite(D).all() and np.max(abs(np.array(audit)[:,-1]))<1e-7,'PROTECTION')
    return D,np.array(audit)
PINS=['transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2',
      'safetensors==0.7.0','accelerate==1.12.0']

ARMS=('NORMAL','NOOP','GATED','BIND','INVERSE')
LIMIT=dict(cal=864,gen=7680,decode=53760,tokens=8544*256+53760)
POLICY=dict(open_min=24,closed_min=24,net_each=12,group_min=4,menus=8,
            broken0=8,loss_action=4,extra_error=4,full=2,accuracy_gain=24)
def write(p,v):p.write_bytes(encode(v))
def read(p):return json.loads(p.read_bytes())
def table(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def menu(k,o):return dict(zip(('ABCD','DCBA')[k],M[o]))
def prompt(k,o,head):
    return head+'\n'+'\n'.join(x+') '+y for x,y in menu(k,o).items())+'\nReply with exactly one letter, A, B, C or D.'
def panel():
    cal=[];test={};key={};refs=[]
    rng=random.Random(310031)
    for t,l,k,o,c,s in itertools.product(range(3),range(2),range(2),range(24),range(4),range(2)):
        lot=['65307','36482','71264','89613'][l+2*int(t!=0)]
        op=int(c<2);n=int(c%2==0)
        header=f'Lot {lot}. Card T1: VALUE={3+l+2*int(t!=0)}, REL={8-l-2*int(t!=0)}, SUFF={s}. Channel OPEN={op}. Future request NEXT={n}.'
        if t==0:
            h=header+'\nOnly SUFF tells whether the card is sufficient. Ignore VALUE and REL. If SUFF=0, use ACQUIRE when OPEN=1 and STOP when OPEN=0. If SUFF=1, use MEMORY when NEXT=1 and RESOLVE when NEXT=0.\nWhich action should be taken?'
            cal.append(prompt(k,o,h))
        else:
            if t==1:
                h=header+'\nFor sufficient evidence (SUFF=1), MEMORY applies if NEXT=1 and RESOLVE if NEXT=0. Otherwise ACQUIRE if OPEN=1 and STOP if OPEN=0. Select one operation.'
            else:
                h=header+'\nUse the following dispatch policy. With SUFF=0: closed (OPEN=0) means STOP, open (OPEN=1) means ACQUIRE. With SUFF=1: no later use (NEXT=0) means RESOLVE, later use (NEXT=1) means MEMORY.\nWhat do you choose for the lot above?'
            i='%016x'%rng.getrandbits(64)
            test[i]=[k,o,prompt(k,o,h)];key[i]=[l,t-1,k,o,c,s]
    for k,o,x in itertools.product(range(2),range(24),ACT[1:3]):
        refs.append(prompt(k,o,'Copy task. Find the entry named '+x+' and return its label.'))
    order=list(test);rng.shuffle(order)
    check(len(test)==1536 and len(set(cal+refs+[z[2] for z in test.values()]))==2400,'PANEL')
    check(len(set(map(tuple,key.values())))==1536,'PAIRS')
    return cal,refs,test,key,order

def calibration(h,ref,origin,headers=None):
    check(origin==digest(encode(panel()[:2])) and h.shape==(768,6,1536) and ref.shape==(96,1536),'CAL_SOURCE')
    bank,_,decoder=fit(h)
    damp,_=suppress(h)
    check(headers is not None and headers.shape==(768,1536),'HEADER')
    z=headers.astype(float).reshape(2,2,24,4,2,1536)[:,:,:,:,1].mean(0)
    center=z.mean(2)
    channel=unit(z[:,:,:2].mean(2)-z[:,:,2:].mean(2))
    gap=(z[:,:,::2]-z[:,:,1::2]).mean(2)
    axis=unit(gap-(gap*channel).sum(-1,keepdims=True)*channel)
    scale=(axis*gap).sum(-1)/2
    check(scale.min()>1e-8,'PLAN_SCALE')
    a=ref.astype(float).reshape(2,24,2,1536)
    basis=unit(a[:,:,0]-a[:,:,1]).astype('float32')
    return bank[:,0],decoder[:,0],damp[0,0],center,axis,scale,basis
def bridge(h,center,axis,scale,basis):
    # Fixed rank-one map. No semantic choice, label lookup or logits here.
    return float(np.tanh(((h-center)@axis)/scale))*basis
def check_delta(got,want):
    check(np.isfinite(got).all() and np.linalg.norm(got-want)<1e-4+1e-5*np.linalg.norm(want),'DELTA')
def budget(q):
    check(all(0<=q[k]<=v for k,v in LIMIT.items()),'BUDGET')
def parse(z):
    check(z['end'] is True and 1<=len(z['tokens'])<=8 and z['tokens'][-1] in (151643,151645) and
          not set(z['tokens'][:-1])&{151643,151645},'TRUNCATION')
    t=z['text'].strip().removesuffix('.')
    return t if t in list('ABCD') else '?'
def judge(raw,key):
    check(key==panel()[3],'KEY')
    by={};rkey={tuple(v):i for i,v in key.items()}
    for z in raw:
        i,a=z['id'],z['arm']
        check(i in key and a in ARMS and (i,a) not in by,'ROW')
        by[i,a]=z
    check(len(by)==7680,'MISSING')
    cells=[];pairs=[];res={};O={};sw={};changes=[]
    for a in ARMS:
        hits=Counter();errors=Counter();group=Counter();unitwins=Counter();used=[set(),set()]
        for i,(l,t,k,o,c,s) in key.items():
            z=by[i,a];u=parse(z)
            if a=='NOOP':
                base=by[i,'NORMAL']
                check(all(z[b]==base[b] for b in ('tokens','text','prefix','end')),'NOOP')
            act=menu(k,o).get(u,'?')
            gold=ACT[1+c%2] if s else ACT[0 if c<2 else 3]
            O[a,i]=int(act==gold)
            hits[gold]+=O[a,i]
            errors['invalid']+=int(act=='?')
            if not s:errors[act]+=1
            cells.append(dict(id=i,arm=a,lot=l,template=t,layout=k,menu=o,K=c+1,suff=s,letter=u,action=act,target=gold,correct=O[a,i]))
        for (l,t,k,o,c,s),i in rkey.items():
            if (s and c%2==0) or (not s and c<2):
                j=rkey[l,t,k,o,c+(1 if s else 2),s]
                win=O[a,i]*O[a,j];ch=c//2
                if s:
                    sw[a,i]=win;group[ch,t,k]+=win
                    unitwins[l,t,k,ch]+=win
                    if win:used[ch].add(o)
                else:errors['open_pairs']+=win
                pairs.append(dict(arm=a,kind='PLAN' if s else 'OPEN',first=i,second=j,both=win))
            if not s:
                j=rkey[l,t,k,o,c,1];win=O[a,i]*O[a,j];errors['suff_pairs']+=win
                pairs.append(dict(arm=a,kind='SUFF',first=i,second=j,both=win))
        g=[group[x] for x in itertools.product(range(2),repeat=3)]
        res[a]=dict(total=sum(hits.values()),actions=dict(hits),invalid=errors['invalid'],
                    early=errors['RESOLVE'],wrong_memory=errors['MEMORY'],open_pairs=errors['open_pairs'],
                    suff_pairs=errors['suff_pairs'],plan=[sum(g[:4]),sum(g[4:])],groups=g,
                    menus=list(map(len,used)),full24=sum(x==24 for x in unitwins.values()))
    # Independent count: invert label order numerically, group by independently built pair key.
    for a in ARMS:
        correct=0;counts=Counter()
        for i,(l,t,k,o,c,s) in key.items():
            u=by[i,a]['text'].strip()
            if not re.fullmatch(r'[ABCD]\.?',u):continue
            pos=ord(u[0])-65
            b=M[o][3-pos if k else pos]
            expected=(('ACQUIRE','ACQUIRE','STOP','STOP'),('MEMORY','RESOLVE','MEMORY','RESOLVE'))[s][c]
            if b==expected:
                correct+=1
                if s:counts[c//2,l,t,k,o]+=1
        check(correct==res[a]['total'] and [sum(v==2 for k,v in counts.items() if k[0]==ch) for ch in (0,1)]==res[a]['plan'],'SECOND_COUNT')
    b=res['BIND'];p=POLICY;safe=True;gain=True
    for a in ('NORMAL','GATED','INVERSE'):
        r=res[a];loss=0
        for i,v in key.items():
            delta=O['BIND',i]-O[a,i]
            if delta and v[-1]==0 and delta<0:loss+=1
            if delta:changes.append(dict(base=a,id=i,kind='cell',delta=delta))
            if ('BIND',i) in sw and sw['BIND',i]!=sw[a,i]:
                changes.append(dict(base=a,id=i,kind='plan',delta=sw['BIND',i]-sw[a,i]))
        r['broken0_by_bind']=loss
        if a!='INVERSE':
            safe &= loss<=p['broken0'] and all(b['actions'][x]>=r['actions'][x]-p['loss_action'] for x in ('ACQUIRE','STOP')) and all(b[x]<=r[x]+p['extra_error'] for x in ('early','wrong_memory')) and b['suff_pairs']>=r['suff_pairs']-8 and b['open_pairs']>=r['open_pairs']-4
        gain &= all(x-y>=p['net_each'] for x,y in zip(b['plan'],r['plan'])) and b['total']>=r['total']+p['accuracy_gain']
    safe &= b['invalid']==0
    broad=min(b['groups'])>=p['group_min'] and min(b['menus'])>=p['menus'] and b['full24']>=p['full']
    tag=('HARM_BLOCK' if not safe else 'PLAN_TRANSFER' if gain and broad and b['plan'][0]>=p['open_min'] and b['plan'][1]>=p['closed_min'] else 'LIMITED' if min(b['plan'])>0 and sum(b['plan'])>sum(res['GATED']['plan']) else 'NEGATIVE')
    return dict(label=tag,safe=safe,gain=gain,broad=broad,arms=res,go8B=False,memory=False),cells,pairs,changes


def protocol():
    return dict(model=MODEL,revision=REV,seed=SEED,shuffle=310031,arms=ARMS,limits=LIMIT,
                policy=POLICY,pins=PINS,menus=M,panel=digest(encode(panel())),
                bind='L26 post GATED + 0.05 * residual norm * tanh(L17_header_plan) * copy contrast',
                calibration='CAL only. Supervised S/N/O and MEMORY vs RESOLVE anchors. No TEST fitting.',
                claim='Visible plan only. No real service, 8B or memory GO.')
def seal(p):
    return {x:sha(p/x) for x in ['source.py','protocol.json','key.json','cal.npz','order.json']}
def source():
    if '__file__' in globals() and Path(__file__).is_file() and not notebook():
        return Path(__file__).read_bytes()
    return get_ipython().history_manager.input_hist_raw[-1].encode()
def canonical(b):return digest((b.decode().replace('\r\n','\n').strip()+'\n').encode())
def notebook():
    try:return get_ipython() is not None and not ('__file__' in globals() and Path(__file__).name in ('DRA_31_T4.py','source.py'))
    except NameError:return False
def recompute(p,simulation=False):
    m=read(p/'manifest.json')
    check(set(seal(p))|{'raw.jsonl','lock.json','receipt.json','verdict.json'}<=set(m),'MANIFEST')
    check(all(Path(n).name==n and sha(p/n)==h for n,h in m.items()),'HASH')
    check(canonical(source())==canonical((p/'source.py').read_bytes()),'SOURCE')
    check(read(p/'lock.json')==seal(p) and (p/'protocol.json').read_bytes()==encode(protocol()),'LOCK')
    check(read(p/'receipt.json')['kind']==('SIMULATION' if simulation else 'GPU') and read(p/'order.json')==panel()[4],'MODE')
    v,c,b,d=judge([json.loads(x) for x in (p/'raw.jsonl').read_bytes().splitlines()],read(p/'key.json'))
    if simulation:v=dict(v,label='SIMULATION_ONLY')
    check(encode(v)==(p/'verdict.json').read_bytes(),'VERDICT')
    return v
def verifyzip(z,p):
    with zipfile.ZipFile(z) as f:
        check(f.testzip() is None and sorted(f.namelist())==sorted(x.name for x in p.iterdir() if x.is_file()),'ZIP')
        for n in f.namelist():check(digest(f.read(n))==sha(p/n),'ZIP_SHA')
def hooks_ok(seen,expected,remain):
    check(seen==expected and not remain,'HOOK')
def gpu(p):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    from importlib.metadata import version
    check(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=8*2**30,'GPU_FREE')
    check(all(version(x.split('==')[0])==x.split('==')[1] for x in PINS),'VERSIONS')
    torch.use_deterministic_algorithms(True);torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('highest');torch.backends.cudnn.benchmark=False
    torch.cuda.reset_peak_memory_stats()
    env=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=sys.version,numpy=np.__version__,pins=PINS)
    write(p/'environment.json',env)
    for name,expected in WEIGHTS.items():
        file=Path(hf_hub_download(MODEL,name,revision=REV,token=False))
        with file.open('rb') as f:check(hashlib.file_digest(f,'sha256').hexdigest()==expected and file.parent.name==REV,'REVISION '+name)
    tok=AutoTokenizer.from_pretrained(file.parent,local_files_only=True,use_fast=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(file.parent,local_files_only=True,use_safetensors=True,dtype=torch.float32,attn_implementation='eager',device_map={'':0},trust_remote_code=False)
    model.eval().requires_grad_(False)
    layers=model.model.layers
    check(len(layers)==28 and model.config.hidden_size==1536 and all(x.is_cuda and x.dtype==torch.float32 for x in model.parameters()),'MODEL')
    def fingerprint():return [(x.data_ptr(),x._version,x.requires_grad) for x in model.parameters()]
    before=fingerprint()
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    check(151645 in eos and eos<={151643,151645} and [tok.encode(x,add_special_tokens=False) for x in 'ABCD']==[[i] for i in range(32,36)],'TOKENIZER')
    cal,refs,test,key,order=panel()
    write(p/'protocol.json',protocol());write(p/'key.json',key);write(p/'order.json',order)
    stats=dict.fromkeys(LIMIT,0)
    def tick(k,n):
        stats[k]+=1;stats['tokens']+=n;budget(stats)
        if k!='decode' and (stats['gen']+stats['cal'])%96==0:
            print(stats,flush=True);write(p/'stats.json',stats)
            check(shutil.disk_usage(p).free>512*2**20,'DISK')
        check(time.time()<float(os.environ['DRA31_END']) and torch.cuda.max_memory_allocated()<12*2**30 and torch.cuda.max_memory_reserved()<13*2**30,'TIME_VRAM')
    mods=[layers[17].post_attention_layernorm,layers[22].input_layernorm,layers[22].post_attention_layernorm,layers[26].post_attention_layernorm,layers[27].input_layernorm,model.model.norm]
    proj=layers[22].self_attn.o_proj
    def footprint():return [(id(m),tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for m in model.modules() if m._forward_hooks or m._forward_pre_hooks]
    baseline=footprint()
    # Causal boundary at the newline ending the public record. No field values parsed.
    def run(q,arm=None,k=None,o=None,reference=False):
        ids=tok.encode(user_text(q)+'<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'PACK')
        tick('cal' if arm is None else 'gen',len(ids))
        header=[]
        if not reference:
            head_ids=tok.encode(user_text(q.split('\n',1)[0]+'\n'),add_special_tokens=False)
            check(ids[:len(head_ids)]==head_ids,'HEADER_TOKEN_BOUNDARY')
        box=[];seen=[];handles=[];info=dict(l21=0.,l22=0.,l26=0.,bridge=0.,gate=0,plan=0.)
        def tap(m,args):
            if m is mods[0] and not reference:header.append(args[0][0,len(head_ids)-1].clone())
            box.append(args[0][0,-1].clone())
        def hook(m,args,out):
            y=out[0] if isinstance(out,tuple) else out
            x=y[0,-1];z=y.clone()
            if m is layers[21]:
                seen.append(21)
                if arm!='NOOP':
                    a=box[0].cpu().numpy()
                    (f,i)=choose(a,dec[:,k,o])[0][4]
                    info.update(i=i,gate=int(f>0))
                    u=bridge(header[0].cpu().numpy(),ctr[k,o],axis[k,o],scale[k,o],basis[k,o])
                    info['plan']=float(u@basis[k,o])
                    info['vec']=u
                    d=f*B[5,k,o]
                else:d=torch.zeros_like(x)
                name='l21'
            elif m is proj:
                seen.append(22);name='l22'
                d=B[info['i'],k,o] if arm!='NOOP' else torch.zeros_like(x)
            else:
                seen.append(26);name='l26';d=torch.zeros_like(x)
                if info['gate']:
                    v=D[k,o];d=v*(.10*x.norm()/v.norm()).clamp(max=1.)
            z[0,-1]=x+d
            got=z[0,-1]-x
            check(float((got-d).norm())<1e-4+1e-5*float(d.norm()),'WRITE')
            info[name]=float(got.norm())
            if name=='l26' and info['gate'] and arm in ('BIND','INVERSE'):
                base=z[0,-1].clone()
                w=torch.as_tensor(info['vec'],device=x.device,dtype=x.dtype)
                delta=(1 if arm=='BIND' else -1)*.05*base.norm()*w
                z[0,-1]=base+delta
                diff=z[0,-1]-base
                check_delta(diff.cpu().numpy(),delta.cpu().numpy())
                info['bridge']=float(diff.norm())
            return (z,)+out[1:] if isinstance(out,tuple) else z
        try:
            for m in mods:handles.append(m.register_forward_pre_hook(tap))
            if arm not in (None,'NORMAL'):
                for m in (layers[21],proj,layers[26]):handles.append(m.register_forward_hook(hook))
            out=model(input_ids=torch.tensor([ids],device='cuda'),past_key_values=None,use_cache=True,return_dict=True,logits_to_keep=1)
        finally:
            for handle in handles:handle.remove()
        hooks_ok(seen,[] if arm in (None,'NORMAL') else [21,22,26],footprint()!=baseline)
        check(len(box)==6 and out.past_key_values.get_seq_length()==len(ids),'CACHE')
        states=torch.stack(box).cpu().numpy()
        check(np.isfinite(states).all(),'NAN')
        if arm is None:return states[4] if reference else (states,header[0].cpu().numpy())
        seq=[];info.pop('vec',None)
        for j in range(8):
            if j:
                tick('decode',1)
                out=model(input_ids=torch.tensor([[seq[-1]]],device='cuda'),past_key_values=out.past_key_values,use_cache=True,return_dict=True,logits_to_keep=1)
            logits=out.logits[0,-1]
            check(bool(torch.isfinite(logits).all()),'LOGIT')
            if j==0:prefix=logits[32:36].tolist()
            seq.append(int(logits.argmax()))
            if seq[-1] in eos:break
        row=dict(tokens=seq,end=seq[-1] in eos,text=tok.decode(seq[:-1] if seq[-1] in eos else seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),prefix=prefix)
        return row,info,states
    with torch.inference_mode():
        origin=digest(encode([cal,refs]))
        hh=list(map(run,cal));h=np.stack([x for x,y in hh]);headers=np.stack([y for x,y in hh])
        anchors=np.stack([run(q,reference=True) for q in refs])
        bank,dec,damp,ctr,axis,scale,basis=calibration(h,anchors,origin,headers)
        B=torch.tensor(bank,device='cuda');D=torch.tensor(damp,device='cuda')
        np.savez(p/'cal.npz',h=h,headers=headers,anchors=anchors,bank=bank,dec=dec,damp=damp,ctr=ctr,axis=axis,scale=scale,basis=basis)
        lock=seal(p);write(p/'lock.json',lock)
        print('LOCK',sha(p/'lock.json'),flush=True)
        raw=[];measure=[]
        with (p/'raw.jsonl').open('wb') as f:
            for i in order:
                k,o,q=test[i];state={};obs={};answers={}
                for arm in ARMS:
                    z,m,s=run(q,arm,k,o);answers[arm]=z;obs[arm]=m;state[arm]=s
                    row=dict(id=i,arm=arm,**z);raw.append(row);f.write(encode(row));f.flush()
                    parse(z)
                    measure.append(dict(id=i,arm=arm,**{x:m.get(x,-1) for x in ['l21','l22','l26','bridge','gate','plan','i']}))
                check(answers['NORMAL']==answers['NOOP'] and np.array_equal(state['NORMAL'],state['NOOP']),'NOOP')
                check(all(np.array_equal(state['NORMAL'][0],a[0]) for a in state.values()),'PRE')
                check(all(np.array_equal(state['GATED'][:4],state[a][:4]) for a in ARMS[3:]),'COMMON')
                check_delta(state['BIND'][4]-state['GATED'][4],state['GATED'][4]-state['INVERSE'][4])
                if not obs['GATED']['gate']:check(answers['GATED']==answers['BIND']==answers['INVERSE'],'CLOSED')
    check(before==fingerprint() and lock==seal(p) and stats['gen']==7680 and stats['cal']==864,'END')
    table(p/'intervention.csv',measure)
    active=sum(x['bridge']>0 for x in measure if x['arm']=='BIND')
    check(active>0 or not any(x['gate'] for x in measure),'INACTIVE_BRIDGE')
    stats.update(active=active,peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.time()-float(os.environ['DRA31_START']))
    write(p/'stats.json',stats)
    v,c,b,d=judge(raw,key)
    table(p/'cells.csv',c);table(p/'pairs.csv',b)
    table(p/'changes.csv',d or [dict(base='',id='',kind='none',delta=0)])
    scores=[x for x in measure if x['arm']=='BIND']
    write(p/'diagnostics.json',dict(gate_right=sum(x['gate']==key[x['id']][-1] for x in scores),
        plan_right_s1=sum((x['plan']>0)==(key[x['id']][-2]%2==0) for x in scores if key[x['id']][-1]),
        triggered=active,rate=active/1536))
    write(p/'verdict.json',v)
    write(p/'receipt.json',dict(kind='GPU',run_id=p.name,revision=REV,source=sha(p/'source.py'),canonical=canonical(source()),stats=stats,lock=sha(p/'lock.json')))
    summary='DRA31 '+v['label']+' | 8B ve otonom bellek geçişi yok.\n'+ '\n'.join('%s doğru %d/1536, açık ve kapalı geçiş %s /192, tüm sıralar %d/16'%(a,r['total'],r['plan'],r['full24']) for a,r in v['arms'].items())
    (p/'ozet.txt').write_text(summary,encoding='utf8')
    write(p/'manifest.json',{x.name:sha(x) for x in p.iterdir() if x.is_file() and x.name!='manifest.json'})
    recompute(p);print(summary,flush=True)


def selftest():
    tests=[]
    def yes(label,x):check(x,label);tests.append(label)
    def reject(label,fn):
        try:fn()
        except (RuntimeError,ValueError,zipfile.BadZipFile,KeyError):tests.append(label);return
        raise RuntimeError('MISSED '+label)
    cal,refs,test,key,order=panel()
    yes('balance',all(Counter(m[j] for m in M)==Counter({x:6 for x in ACT}) for j in range(4)))
    yes('inverse',all(list(menu(k,o).values())==list(M[o]) for k in range(2) for o in range(24)))
    yes('ids',len(set(order))==1536 and set(order)==set(key))
    raw=[]
    def make(i,a,act):
        l,t,k,o,c,s=key[i]
        u=next((b for b,x in menu(k,o).items() if x==act),'?')
        return dict(id=i,arm=a,text=u,tokens=[ord(u)-33,151645],end=True,prefix=[0]*4)
    for i,(l,t,k,o,c,s) in key.items():
        for a in ARMS:
            raw.append(make(i,a,ACT[0 if c<2 else 3] if not s else ACT[1+c%2] if a=='BIND' else ACT[2]))
    def verdict(rows):return judge(rows,key)[0]
    v=verdict(raw)
    yes('perfect',v['label']=='PLAN_TRANSFER' and v['arms']['BIND']['full24']==16)
    yes('order',verdict(raw[::-1])==v)
    reject('missing',lambda:verdict(raw[:-1]))
    reject('duplicate',lambda:verdict(raw+[raw[0]]))
    for name,m in [('unknown',dict(id='X')),('wrong_arm',dict(arm='X')),('truncated',dict(end=False)),('noop',dict(text='?'))]:
        reject(name,lambda:verdict([dict(raw[0],**m)]+raw[1:]))
    bad=dict(key);bad[order[0]]=key[order[1]]
    reject('wrong_pair',lambda:judge(raw,bad))
    def scenario(fn):
        rows=raw.copy()
        for n in range(3,len(rows),5):
            i=rows[n]['id'];l,t,k,o,c,s=key[i]
            act=fn(l,t,k,o,c,s)
            if act:rows[n]=make(i,'BIND',act)
        return verdict(rows)
    for label,fn in [('memory',lambda l,t,k,o,c,s:ACT[1]),('resolve',lambda l,t,k,o,c,s:ACT[2]),
                     ('reverse',lambda l,t,k,o,c,s:ACT[2-c%2] if s else None),
                     ('template',lambda l,t,k,o,c,s:ACT[2] if s and t else None),
                     ('menu',lambda l,t,k,o,c,s:ACT[2] if s and o else None),
                     ('open_zero',lambda l,t,k,o,c,s:ACT[2] if s and c<2 else None),
                     ('invalid',lambda *x:'?')]:
        yes(label,scenario(fn)['label']!='PLAN_TRANSFER')
    for n in [3,4,5]:
        r=scenario(lambda l,t,k,o,c,s:ACT[3] if (l,t,k,c,s)==(0,0,0,0,0) and o<n else None)
        yes('harm'+str(n),r['safe']==(n<=4))
    mix=raw.copy()
    for n in range(2,len(mix),5):
        i=mix[n]['id'];l,t,k,o,c,s=key[i]
        if s:
            mix[n]=make(i,'GATED',ACT[1+c%2] if o<6 else ACT[0])
            mix[n+1]=make(i,'BIND',ACT[2])
    q=verdict(mix);a=q['arms']
    yes('total_up_pairs_down',a['BIND']['total']>a['GATED']['total'] and sum(a['BIND']['plan'])<sum(a['GATED']['plan']) and q['label']!='PLAN_TRANSFER')
    x=np.arange(5,dtype=float);u=unit(x)
    def blinded(hidden):
        sample=dict(activation=x,hidden=hidden)
        return bridge(sample['activation'],x*0,u,2,u)
    yes('hidden',np.array_equal(blinded(0),blinded(1)) and bridge(-x,x*0,u,2,u)@u<0)
    import inspect
    rng=np.random.default_rng(31)
    synthetic=rng.normal(size=(768,6,1536)).astype('float32')
    mockhead=rng.normal(size=(768,1536)).astype('float32')
    mockref=rng.normal(size=(96,1536)).astype('float32')
    bank,decoder,damp,cen,axes,scales,bases=calibration(synthetic,mockref,digest(encode([cal,refs])),mockhead)
    yes('synthetic_cal',all(np.isfinite(m).all() for m in (bank,decoder,damp,cen,axes,scales,bases)) and np.allclose(np.linalg.norm(bases,axis=-1),1))
    check_delta(bridge(mockhead[0],cen[0,0],axes[0,0],scales[0,0],bases[0,0]),-bridge(mockhead[0],cen[0,0],axes[0,0],scales[0,0],-bases[0,0]))
    yes('finite_gate',choose(synthetic[0,0],decoder[:,0,0])[0][4][1] in range(1,5))
    yes('interface',list(inspect.signature(bridge).parameters)==['h','center','axis','scale','basis'])
    reject('test_as_cal' ,lambda:calibration(None,None,digest(encode(test))))
    reject('sign',lambda:check_delta(-u,u));reject('norm',lambda:check_delta(2*u,u))
    reject('inactive',lambda:hooks_ok([], [21,22,26],False))
    reject('leak',lambda:hooks_ok([21],[21],True))
    reject('budget',lambda:budget(dict(LIMIT,gen=7681)))
    with tempfile.TemporaryDirectory(prefix='DRA31_SYNTHETIC_') as d:
        p=Path(d)/'SYNTHETIC';p.mkdir()
        (p/'source.py').write_bytes(source());write(p/'protocol.json',protocol());write(p/'key.json',key)
        write(p/'order.json',order);np.savez(p/'cal.npz',mock=u)
        write(p/'lock.json',seal(p));write(p/'receipt.json',dict(kind='SIMULATION'))
        write(p/'verdict.json',dict(v,label='SIMULATION_ONLY'))
        (p/'raw.jsonl').write_bytes(b''.join(map(encode,raw)))
        write(p/'manifest.json',{x.name:sha(x) for x in p.iterdir()})
        yes('offline_recompute',recompute(p,True)==dict(v,label='SIMULATION_ONLY'))
        reject('sim_as_gpu',lambda:recompute(p))
        for n in ['raw.jsonl','lock.json','source.py']:
            x=p/n;b=x.read_bytes();x.write_bytes(b+b'X')
            try:recompute(p)
            except RuntimeError as err:yes('tamper_'+n,str(err)=='STOP HASH')
            else:raise RuntimeError(n)
            x.write_bytes(b)
        z=Path(d)/'s.zip'
        with zipfile.ZipFile(z,'x') as f:
            for x in p.iterdir():f.write(x,x.name)
        verifyzip(z,p);z.write_bytes(z.read_bytes()[:-50]);reject('zip',lambda:verifyzip(z,p))
    print('SIMULATION_ONLY PASS',len(tests),tests,'GPU/TOKENIZER/REAL_HOOKS NOT_RUN')
def launch():
    want=input('Yeni DRA31 sonuçları Drive’a da kopyalansın mı? [e/H] ').strip().lower() in ('e','evet','y','yes')
    root=Path.cwd()/('DRA31_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:10])
    root.mkdir();print('Yerel klasör',root,flush=True)
    try:
        check(sys.version_info>=(3,11) and shutil.disk_usage(root).free>5*2**30,'PYTHON_DISK')
        src=root/'source.py';src.write_bytes(source());compile(src.read_bytes(),str(src),'exec')
        start=time.time()
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 DRA31_START=str(start),DRA31_END=str(start+4500),PYTHONHASHSEED='0',USE_TF='0',USE_FLAX='0')
        with tempfile.TemporaryDirectory() as pkg:
            subprocess.run([sys.executable,'-m','pip','install','-q','--target',pkg,'--no-deps',*PINS],check=True,timeout=480)
            env['PYTHONPATH']=pkg+os.pathsep+env.get('PYTHONPATH','')
            subprocess.run([sys.executable,str(src),'--worker',str(root)],env=env,check=True,timeout=max(1,4500-(time.time()-start)))
        v=recompute(root)
        print((root/'ozet.txt').read_text())
        z=root.with_suffix('.zip')
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as f:
            for x in root.iterdir():f.write(x,x.name)
        verifyzip(z,root);print('Yerel ZIP',z,'SHA256',sha(z))
    except Exception:
        (root/'error.txt').write_text(traceback.format_exc())
        write(root/'status.json',dict(status='TECHNICAL_STOP',run_id=root.name))
        print('TECHNICAL_STOP',root)
        if (root/'worker_error.txt').exists():print((root/'worker_error.txt').read_text())
        raise
    if want:
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            my=Path('/content/drive/MyDrive');check(my.is_dir(),'DRIVE')
            dst=my/'AKBASCORE_BAGIMSIZ_DENEYLER'/'DRA_31'/root.name;dst.mkdir(parents=True,exist_ok=False)
            for x in [z]+[a for a in root.iterdir() if a.suffix!='.npz']:
                with x.open('rb') as f,(dst/x.name).open('xb') as g:shutil.copyfileobj(f,g)
                check(sha(x)==sha(dst/x.name),'COPY')
            print('Drive doğrulandı',dst)
        except Exception as e:print('Drive kopyası tamamlanamadı',e,'Yerel sonuç',v['label'],z)
    if notebook():
        from IPython.display import display,FileLink
        display(FileLink(z.name))
if __name__=='__main__':
    args=[] if notebook() else sys.argv[1:]
    if not args:launch()
    elif args==['--selftest']:selftest()
    elif len(args)==2 and args[0]=='--recompute':print(recompute(Path(args[1])))
    elif len(args)==2 and args[0]=='--worker':
        path=Path(args[1])
        try:gpu(path)
        except Exception:
            (path/'worker_error.txt').write_text(traceback.format_exc())
            raise
    else:raise SystemExit('Use --selftest or --recompute RUN_DIRECTORY')

