# AKBASCORE · DRA 13 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 80 senaryo / 3 varyant / BASE 7 kol • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 13 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_13 altına yazılır.")
    while True:
        try:
            cevap = input("Bu bağımsız deneyin sonuçları kendi Google Drive hesabınıza kaydedilsin mi? [e/H] ").strip().lower()
        except EOFError:
            return False
        if cevap in ("e", "evet", "1", "y", "yes"):
            return True
        if cevap in ("", "h", "hayır", "hayir", "0", "n", "no"):
            return False
        print("E veya H girin. Boş bırakırsanız Drive'a kayıt yapılmaz.")

_dra_geo_drive = _dra_geo_izin()

def _dra_geo_baslat(kayit):
    import hashlib
    # Aşağıdaki iki kaynak bu hücrenin içindedir. GitHub veya eski bir deney paketi gerekmez.
    # 1. kaynak, ayrı bir Python işleminde çalışır. Sınav cevaplarını almaz.
    worker = r'''# AkbasCore · DRA 13 · bağımsız v1.0 · model süreci
# Yalnız D etiketli. Sınav girdileri yalnız rastgele kimlik ve görünür metin.
import hashlib, json, math, os, random, sys, time, platform
from pathlib import Path
import torch
from torch.nn import functional as F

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
SEED, BATCH = 131024, 4
def need(ok, name):
    if not ok:
        raise RuntimeError('STOP '+name)

def hfile(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def js(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def log(*a):
    print(*a,flush=True)

def user_text(prefix):
    return '<|im_start|>system\nYou are a helpful, accurate, and thoughtful assistant.<|im_end|>\n<|im_start|>user\n'+prefix
def prompt(q):
    return user_text(q)+'\nReply with exactly one letter, A or B.<|im_end|>\n<|im_start|>assistant\n'
import numpy as np
LAYERS=[19,21,23,26]
DOSES=[.06,.10]
ARMS=['NORMAL','NOOP','TRUE','SHAM','PLUS','MINUS','REF6']
VAR=['BASE','REP_X','REP_Y']
def ensure(x,msg):
    if not x: raise RuntimeError('STOP '+msg)
def choice(o):
    t=o['text'].strip()
    return t[0] if o['terminated'] and t in ('A','B','A.','B.') else '?'
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    ensure(np.isfinite(n).all() and n.min()>1e-7,'DEGENERATE_AXIS')
    return x/n
def axes(h,labels):
    # Balanced donor answer contrast. Each four-row block spans both worlds and orders.
    y=np.array([1 if g=='A' else -1 for g in labels],np.float32)
    ensure((y.reshape(-1,2).sum(1)==0).all(),'DONOR_BALANCE')
    v=unit((h*y[:,None,None]).mean(0))
    u=np.random.default_rng(131025).standard_normal(v.shape).astype('f')
    u=unit(u-(u*v).sum(-1,keepdims=True)*v)
    return v,u
def readers(h,donor,labels):
    # Remove the donor covariance direction of the final A-B margin.
    # No recipient margin or sibling row enters the early reader.
    x=h[:,:1].astype(np.float64)
    x-=x.mean(0)
    m=np.array([o['A']-o['B'] for o in donor],dtype=float)
    m-=m.mean()
    y=np.array([1. if g=='A' else -1. for g in labels])
    cov=(x*m[:,None,None]).mean(0)
    raw=(x*y[:,None,None]).mean(0)
    orth=raw-cov*((raw*cov).sum(1,keepdims=True)/np.maximum((cov*cov).sum(1,keepdims=True),1e-25))
    return unit(raw),unit(orth)
def project(h,axis):
    ensure(h.ndim==3 and h.shape[1:]==axis.shape and np.isfinite(h).all(),'READER_SHAPE')
    return np.sum(h.astype(np.float64)*axis[None,:,:],axis=2)
def rotate(q,n):
    head,rest=q.split(': ',1)
    data,end=rest.split('. Which site',1)
    records=data.split(', ')
    ensure(len(records)==4,'RECORDS')
    return head+': '+', '.join(records[n:]+records[:n])+'. Which site'+end
def eight(h,back,axis,normal,others):
    # Each row has its own three cyclic rotations. Adjacent row = same world, swapped options.
    n=len(h)
    ensure(n%2==0 and back.shape==(n,3,1536) and len(others)==n,'VIEWS')
    x=np.concatenate([h,back],axis=1)
    proj=project(x.reshape(n*4,1,1536),axis).reshape(n,4)
    logs=np.array([[o['A']-o['B'] for o in [a]+b] for a,b in zip(normal,others)],float)
    def contrast(z):
        ensure(z.shape==(n,4) and np.isfinite(z).all(),'SCORES')
        return (z-z[np.arange(n)^1])/2
    return contrast(proj),contrast(logs)
def repetition(q):
    # Read names only. Never compare timestamps.
    a,b=[line[-1] for line in q.splitlines()[-2:]]
    names=[x.split(' = ')[0] for x in q.split(': ',1)[1].split('. Which site',1)[0].split(', ')]
    ensure(len(names)==4 and set(names)=={a,b},'NAME_COUNTS')
    return names.count(a)-2
def read_scores(h,back,axis,orth,normal,others):
    raw,lm=eight(h,back,axis,normal,others)
    ort,_=eight(h,back,orth,normal,others)
    return dict(RAW=raw.mean(1),ORTH=ort.mean(1),LOGIT8=lm.mean(1))
def factors(rows):
    z=np.array([repetition(q['question']) for q in rows],float)
    ensure(np.array_equal(z[::2],-z[1::2]) and np.max(abs(z))<=1,'REP_SIGN')
    return z
def calibrate(rows,ch,cal,axis,orth):
    ensure(all(set(q)=={'question','id'} for q in rows),'CAL_LABEL')
    z=factors(rows);ensure(len(z)==256 and (abs(z)==1).all(),'CAL_REP')
    scores=read_scores(ch[:,:1],ch[:,1:],axis,orth,[x[0] for x in cal],[x[1:] for x in cal])
    return dict(site=26,dose=.06,reader_layer=19,bias={k:float((z*x).mean()) for k,x in scores.items()})
def adjust(rows,scores,lock):
    z=factors(rows)
    return {k+'_C':x-z*lock['bias'][k] for k,x in scores.items()}

def signals(rows,ch,cal,axis,orth,lock):
    sc=read_scores(ch[:,:1],ch[:,1:],axis,orth,[x[0] for x in cal],[x[1:] for x in cal])
    return np.sign(adjust(rows,sc,lock)['RAW_C']).astype('f')
def select(lock,sign,cal,trials):
    ensure(len(trials)==len(DOSES) and all(len(x)==256 for x in trials),'GRID')
    base=sum(choice(o[0])=='?' for o in cal)
    stats=[]
    for dose,out in zip(DOSES,trials):
        valid=sum(choice(o)!='?' for o in out)
        same=sum(choice(o)==('A' if z>0 else 'B') for o,z in zip(out,sign) if z)
        stats.append(dict(dose=dose,agree=int(same),valid=valid))
    eligible=[a for a in stats if a['valid']>=254-base]
    best=max(eligible,key=lambda a:(a['agree'],-a['dose'])) if eligible else stats[0]
    return dict(lock,dose=best['dose'],grid=stats,cal_valid=bool(eligible))
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','PLUS','MINUS','REF6']
def validate_panel(p):
    ensure(set(p)==set(['D','C']+VAR),'SPLITS')
    for s,rows in p.items():
        ensure(len(rows)=={'D':384,'C':256}.get(s,320),'COUNT')
        for i,q in enumerate(rows):
            ensure(set(q)==({'id','question','label'} if s=='D' else {'id','question'}),'FIELDS')
            x=q['question'].split('\n');y=rows[i^1]['question'].split('\n')
            ensure(x[:-2]==y[:-2] and x[-2][-1]==y[-1][-1] and x[-1][-1]==y[-2][-1],'LOGIT8')
def fingerprint(model):return [(n,p.data_ptr(),p._version,p.requires_grad) for n,p in model.named_parameters()]
@torch.inference_mode()
def conduct(model,tok,panel,folder):
    start=time.monotonic();before=fingerprint(model);layers=model.model.layers
    ensure(not model.training and all(not p.requires_grad for p in model.parameters()),'FROZEN')
    ensure(not any(m._forward_hooks for m in layers),'PREHOOK')
    ensure([tok.encode(x,add_special_tokens=False) for x in 'AB']==[[32],[33]],'TOKENS')
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);ensure(151645 in eos,'EOS')
    rng=random.Random(131027);calls=0;total=0;locked={};order=[];anchor=set()
    def save(name,obj):
        f=folder/name;f.write_text(js(obj),encoding='utf8');locked[name]=hfile(f)
    def store_np(name,**data):
        f=folder/name;np.savez_compressed(f,**data);locked[name]=hfile(f)
    def prepare(rows):
        ids=tok([prompt(q['question']) for q in rows],add_special_tokens=False)['input_ids']
        anchor.update((len(x)-1,x[-1]) for x in ids)
        ensure(len(anchor)==1 and max(map(len,ids))<=256,'ANCHOR_ALIGNMENT')
        return torch.tensor(ids,device=next(model.parameters()).device)
    for rows in panel.values():
        for i in range(0,len(rows),4):prepare(rows[i:i+4])
    log('ANCHOR PASS | position, token',anchor)
    def run(ids,sites,edit=None):
        nonlocal calls,total
        total+=len(ids);ensure(total<=11000,'GENERATION_BUDGET')
        box={};hooks=[];seq=[[] for _ in ids];done=[False]*len(ids)
        def capture(l):
            def hook(mod,args,out):
                ensure(l not in box and isinstance(out,torch.Tensor),'HOOK')
                h=out[:,-1,:];box[l]=h.detach().cpu().numpy().copy()
                if edit is not None:
                    direction,dose=edit
                    u=torch.as_tensor(direction,device=h.device,dtype=h.dtype)
                    updated=h+u*(h.norm(dim=-1,keepdim=True)*dose)
                    z=out.clone();z[:,-1,:]=updated
                    box['post']=z[:,-1,:].detach().cpu().numpy().copy()
                    return z
            return hook
        for step in range(32):
            ensure(time.monotonic()-start<5400,'GPU_TIME')
            try:
                if step==0:
                    for l in sites:hooks.append(layers[l].register_forward_hook(capture(l)))
                logits=model(input_ids=ids,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,:]
                calls+=1
            finally:
                for hook in hooks:hook.remove()
                hooks.clear()
            ensure(bool(torch.isfinite(logits).all()),'LOGITS')
            top=logits.argmax(-1);tokens=top.tolist()
            if step==0:first=logits[:,[32,33]].tolist()
            for j,t in enumerate(tokens):
                if not done[j]:seq[j].append(t);done[j]=t in eos
            if all(done):break
            ids=torch.cat((ids,top[:,None]),1)
        res=[]
        for j,s in enumerate(seq):
            txt=tok.decode(s[:-1] if done[j] else s,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            res.append(dict(ids=s,text=txt,terminated=done[j],A=first[j][0],B=first[j][1],top=s[0]))
        return res,box
    def baseline(s,sites):
        out=[];states=[];rows=panel[s]
        for i in range(0,len(rows),4):
            batch,box=run(prepare(rows[i:i+4]),sites)
            out+=batch;states.append(np.stack([box[l] for l in sites],1))
        return out,np.concatenate(states)
    donor,h=baseline('D',LAYERS);labels=[q['label'] for q in panel['D']]
    full=sum(all(choice(donor[j])==labels[j] for j in range(i,i+4)) for i in range(0,384,4))
    v,u=axes(h,labels);save('donor.json',donor);store_np('donor.npz',h=h,v=v,u=u)
    log('DONOR | 4/4',full,'/96 | supervised contrast uses all 96')
    axis,orth_axis=readers(h,donor,labels)
    store_np('readers.npz',raw=axis,orth=orth_axis)
    rows=panel['C'];cal=[];ch=[]
    for i in range(0,len(rows),4):
        states=[];seq=[[] for _ in range(4)]
        for d in range(4):
            batch=[dict(question=rotate(q['question'],d)) for q in rows[i:i+4]]
            out,box=run(prepare(batch),[19]);states.append(box[19])
            for t,o in enumerate(out):seq[t].append(o)
        cal.extend(seq);ch.append(np.stack(states,1))
    ch=np.concatenate(ch)
    lock=calibrate(rows,ch,cal,axis,orth_axis);l=lock['site'];dose=lock['dose']
    sign=signals(rows,ch,cal,axis,orth_axis,lock)
    trials=[]
    for rate in DOSES:
        seq=[]
        for i in range(0,len(rows),4):
            ids=prepare(rows[i:i+4])
            pred_cal,_=run(ids,[l],(sign[i:i+4,None]*v[LAYERS.index(l)],rate))
            seq.extend(pred_cal)
        trials.append(seq)
    lock=select(lock,sign,cal,trials);dose=lock['dose']
    save('cal.json',cal);store_np('cal.npz',h=ch);save('grid.json',trials);save('site_lock.json',lock)
    log('LOCK | L26 | CAL',lock,locked['site_lock.json'])
    pred=folder/'predictions.jsonl'
    with pred.open('x',encoding='utf8') as f:
        if l is not None:
            j=LAYERS.index(l)
            for s in VAR:
                rows=panel[s];arms=arms_for(s)
                states=[];directions=[];early=[];backs=[]
                for i in range(0,len(rows),4):
                    ids=prepare(rows[i:i+4]);out={};post={}
                    normal,box=run(ids,LAYERS);pre=box[l];out['NORMAL']=normal
                    hh=np.stack([box[idx] for idx in LAYERS[:1]],1);early.append(hh)
                    revq=[[rotate(r['question'],d) for d in (1,2,3)] for r in rows[i:i+4]]
                    revout=[[] for _ in range(4)];states19=[]
                    for d in range(3):
                        seq,bx=run(prepare([dict(question=q[d]) for q in revq]),[19])
                        states19.append(bx[19])
                        for t,o in enumerate(seq):revout[t].append(o)
                    back=np.stack(states19,1);backs.append(back)
                    qrows=rows[i:i+4]
                    scores=read_scores(hh,back,axis,orth_axis,normal,revout)
                    corrected=adjust(qrows,scores,lock)
                    sign=np.sign(corrected['RAW_C']).astype('f')
                    dirs=dict(REF6=sign[:,None]*v[j],NOOP=np.zeros_like(pre),TRUE=sign[:,None]*v[j],SHAM=sign[:,None]*u[j],
                              PLUS=np.broadcast_to(v[j],pre.shape).copy(),MINUS=-np.broadcast_to(v[j],pre.shape))
                    todo=arms[1:];rng.shuffle(todo);order.append(dict(split=s,start=i,after_normal=todo))
                    for a in todo:
                        out[a],b=run(ids,[l],(dirs[a],.06 if a=='REF6' else dose))
                        ensure(np.array_equal(pre,b[l]),'TEST_STATE');post[a]=b['post']
                    states.append(np.stack([pre]+[post[a] for a in arms[1:]],1))
                    directions.append(sign)
                    for t in range(4):f.write(js(dict(id=rows[i+t]['id'],rotations=revq[t],views=revout[t],arms={a:out[a][t] for a in arms}))+'\n')
                    if (i+4)%80==0:log('TEST',s,i+4,'/320')
                store_np(s+'.npz',states=np.concatenate(states),back=np.concatenate(backs),early=np.concatenate(early),directions=np.concatenate(directions),arms=np.array(arms))
    save('arm_order.json',order)
    ensure(before==fingerprint(model) and not any(m._forward_hooks for m in layers),'WEIGHTS_HOOKS')
    return dict(prediction_sha256=hfile(pred),files=locked,site=l,dose=dose,full=full,anchor=list(next(iter(anchor))),
                forwards=calls,generations=total,elapsed_s=round(time.monotonic()-start,2))
def obtain():
    from huggingface_hub import hf_hub_download
    log('MODEL',MODEL,'|',REV,'| indirme ve SHA-256 doğrulaması')
    local=None
    for name,expected in WEIGHTS.items():
        for trial in range(3):
            try:
                path=Path(hf_hub_download(repo_id=MODEL,revision=REV,filename=name,
                                          token=False,force_download=(trial==2)))
                need(hfile(path)==expected,'MODEL_SHA '+name)
                break
            except Exception as exc:
                if trial==2:
                    raise
                log('RETRY',name,trial+1,type(exc).__name__)
                time.sleep(2+3*trial)
        if local is None:
            local=path.parent
        need(path.parent==local and local.name==REV,'MODEL_REV')
    log('GATE MODEL_FILES PASS |',len(WEIGHTS),'dosya')
    return local

def main(folder):
    need(torch.cuda.is_available(),'Colab üzerinden GPU seçin. T4 önerilir.')
    need(sys.version_info>=(3,11),'PYTHON_3_11')
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark=False
    torch.cuda.reset_peak_memory_stats()
    import transformers,tokenizers,huggingface_hub,safetensors
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import accelerate,importlib.metadata as md,importlib.util
    need(accelerate.__version__=='1.12.0','ACCELERATE_VERSION')
    modules={}
    for pkg,name in [('accelerate','accelerate'),('torch','torch'),('numpy','numpy'),('fsspec','fsspec'),
                     ('requests','requests'),('pyyaml','yaml'),('regex','regex'),('tqdm','tqdm'),
                     ('filelock','filelock'),('psutil','psutil'),('transformers','transformers'),
                     ('safetensors','safetensors'),('tokenizers','tokenizers'),('huggingface-hub','huggingface_hub')]:
        modules[pkg]=[md.version(pkg),importlib.util.find_spec(name).origin]
    (folder/'environment.json').write_text(js(modules),encoding='utf-8')
    vers=[m.__version__ for m in (transformers,tokenizers,huggingface_hub,safetensors)]
    need(vers==['4.57.6','0.22.2','0.36.2','0.7.0'],'VERSIONS')
    gpu=torch.cuda.get_device_name(0)
    log('GPU',gpu,'| torch',torch.__version__,'| transformers',vers[0],'| FP32')
    p=folder/'panel.json'
    panel=json.loads(p.read_text(encoding='utf-8'))
    validate_panel(panel)
    source=obtain()
    (folder/'tokenizer.json').write_bytes((source/'tokenizer.json').read_bytes())
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True,trust_remote_code=False,
                                      use_fast=True,padding_side='left')
    # Cihazda doğrudan FP32 yükleme. GPU belleği yaklaşık 6,2 GB ağırlık taşır.
    model=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,trust_remote_code=False,
          use_safetensors=True,dtype=torch.float32,attn_implementation='eager',device_map={'':0})
    model.eval().requires_grad_(False)
    need(model.config.hidden_size==1536 and model.config.num_hidden_layers==28,'CONFIG')
    need(all(p.device.type=='cuda' and p.dtype==torch.float32 for p in model.parameters()),'DEVICE')
    out=conduct(model,tok,panel,folder)
    torch.cuda.synchronize()
    out.update(eos_ids=sorted(set([model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id,int) else model.generation_config.eos_token_id)),
               order_sha256=hfile(folder/'arm_order.json'),run_id=folder.name,dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
               python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
               transformers=vers[0],tokenizers=vers[1],hub=vers[2],safetensors=vers[3],
               model_id=MODEL,revision=REV,precision='float32',panel_sha256=hfile(p),
               worker_sha256=hfile(__file__))
    (folder/'receipt.json').write_text(js(out),encoding='utf-8')
    log('PREDICTIONS_LOCKED',out['prediction_sha256'])

if __name__=='__main__':
    main(Path(__file__).resolve().parent)
'''.encode('utf-8')
    # 2. kaynak soruları üretir, kilitlenen tahminleri puanlar ve arşivler.
    kit = r'''import numpy as np
LAYERS=[19,21,23,26]
DOSES=[.06,.10]
ARMS=['NORMAL','NOOP','TRUE','SHAM','PLUS','MINUS','REF6']
VAR=['BASE','REP_X','REP_Y']
def ensure(x,msg):
    if not x: raise RuntimeError('STOP '+msg)
def choice(o):
    t=o['text'].strip()
    return t[0] if o['terminated'] and t in ('A','B','A.','B.') else '?'
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    ensure(np.isfinite(n).all() and n.min()>1e-7,'DEGENERATE_AXIS')
    return x/n
def axes(h,labels):
    # Balanced donor answer contrast. Each four-row block spans both worlds and orders.
    y=np.array([1 if g=='A' else -1 for g in labels],np.float32)
    ensure((y.reshape(-1,2).sum(1)==0).all(),'DONOR_BALANCE')
    v=unit((h*y[:,None,None]).mean(0))
    u=np.random.default_rng(131025).standard_normal(v.shape).astype('f')
    u=unit(u-(u*v).sum(-1,keepdims=True)*v)
    return v,u
def readers(h,donor,labels):
    # Remove the donor covariance direction of the final A-B margin.
    # No recipient margin or sibling row enters the early reader.
    x=h[:,:1].astype(np.float64)
    x-=x.mean(0)
    m=np.array([o['A']-o['B'] for o in donor],dtype=float)
    m-=m.mean()
    y=np.array([1. if g=='A' else -1. for g in labels])
    cov=(x*m[:,None,None]).mean(0)
    raw=(x*y[:,None,None]).mean(0)
    orth=raw-cov*((raw*cov).sum(1,keepdims=True)/np.maximum((cov*cov).sum(1,keepdims=True),1e-25))
    return unit(raw),unit(orth)
def project(h,axis):
    ensure(h.ndim==3 and h.shape[1:]==axis.shape and np.isfinite(h).all(),'READER_SHAPE')
    return np.sum(h.astype(np.float64)*axis[None,:,:],axis=2)
def rotate(q,n):
    head,rest=q.split(': ',1)
    data,end=rest.split('. Which site',1)
    records=data.split(', ')
    ensure(len(records)==4,'RECORDS')
    return head+': '+', '.join(records[n:]+records[:n])+'. Which site'+end
def eight(h,back,axis,normal,others):
    # Each row has its own three cyclic rotations. Adjacent row = same world, swapped options.
    n=len(h)
    ensure(n%2==0 and back.shape==(n,3,1536) and len(others)==n,'VIEWS')
    x=np.concatenate([h,back],axis=1)
    proj=project(x.reshape(n*4,1,1536),axis).reshape(n,4)
    logs=np.array([[o['A']-o['B'] for o in [a]+b] for a,b in zip(normal,others)],float)
    def contrast(z):
        ensure(z.shape==(n,4) and np.isfinite(z).all(),'SCORES')
        return (z-z[np.arange(n)^1])/2
    return contrast(proj),contrast(logs)
def repetition(q):
    # Read names only. Never compare timestamps.
    a,b=[line[-1] for line in q.splitlines()[-2:]]
    names=[x.split(' = ')[0] for x in q.split(': ',1)[1].split('. Which site',1)[0].split(', ')]
    ensure(len(names)==4 and set(names)=={a,b},'NAME_COUNTS')
    return names.count(a)-2
def read_scores(h,back,axis,orth,normal,others):
    raw,lm=eight(h,back,axis,normal,others)
    ort,_=eight(h,back,orth,normal,others)
    return dict(RAW=raw.mean(1),ORTH=ort.mean(1),LOGIT8=lm.mean(1))
def factors(rows):
    z=np.array([repetition(q['question']) for q in rows],float)
    ensure(np.array_equal(z[::2],-z[1::2]) and np.max(abs(z))<=1,'REP_SIGN')
    return z
def calibrate(rows,ch,cal,axis,orth):
    ensure(all(set(q)=={'question','id'} for q in rows),'CAL_LABEL')
    z=factors(rows);ensure(len(z)==256 and (abs(z)==1).all(),'CAL_REP')
    scores=read_scores(ch[:,:1],ch[:,1:],axis,orth,[x[0] for x in cal],[x[1:] for x in cal])
    return dict(site=26,dose=.06,reader_layer=19,bias={k:float((z*x).mean()) for k,x in scores.items()})
def adjust(rows,scores,lock):
    z=factors(rows)
    return {k+'_C':x-z*lock['bias'][k] for k,x in scores.items()}

def signals(rows,ch,cal,axis,orth,lock):
    sc=read_scores(ch[:,:1],ch[:,1:],axis,orth,[x[0] for x in cal],[x[1:] for x in cal])
    return np.sign(adjust(rows,sc,lock)['RAW_C']).astype('f')
def select(lock,sign,cal,trials):
    ensure(len(trials)==len(DOSES) and all(len(x)==256 for x in trials),'GRID')
    base=sum(choice(o[0])=='?' for o in cal)
    stats=[]
    for dose,out in zip(DOSES,trials):
        valid=sum(choice(o)!='?' for o in out)
        same=sum(choice(o)==('A' if z>0 else 'B') for o,z in zip(out,sign) if z)
        stats.append(dict(dose=dose,agree=int(same),valid=valid))
    eligible=[a for a in stats if a['valid']>=254-base]
    best=max(eligible,key=lambda a:(a['agree'],-a['dose'])) if eligible else stats[0]
    return dict(lock,dose=best['dose'],grid=stats,cal_valid=bool(eligible))
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','PLUS','MINUS','REF6']
import json,random,collections,math,csv,hashlib,re,statistics
from pathlib import Path
LIMITS=dict(seed=131024,bootstrap_seed=131026,bootstrap=20000,N=80,donors=96,cal=32,max_new=32,
            candidates=[26],reader=19,doses=DOSES,world_target=.50,transfer_min_gain=.10,limit=11000)
def check(ok,hint):ensure(ok,hint)
def encode(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def digest(data):return hashlib.sha256(data).hexdigest()
def solve(q):
    rec=re.findall(r'([A-Z]) = (\d\d)',q)
    opts=re.findall(r'[AB]\) ([A-Z])',q)
    ensure(len(rec)==4 and len(set(n for x,n in rec))==4 and set(opts)==set(x for x,n in rec) and len(set(opts))==2,'VISIBLE_SOLVE')
    return 'AB'[opts.index(max(rec,key=lambda z:int(z[1]))[0])]
def make_panel():
    rng=random.Random(131024);panel={};key={}
    for split,count,names,words,offset in [('D',96,'CDEFGHIJ',['Records','Entries'],10),
            ('C',32,'KLMNOP',['Updates','Events'],40),('T',80,'QRSTUVWXYZ',['Items','Data'],70)]:
        pool=list(names);rng.shuffle(pool);groups=[];seen=set()
        for i in range(count):
            j,b=i%len(pool),i//len(pool)
            x,y=pool[j],pool[(j+1+b%(len(pool)-1))%len(pool)]
            while True:
                lo,mid,boost,upper,hi=sorted(rng.sample(range(offset,offset+30),5))
                sig=(lo,mid,upper,hi)
                if sig not in seen:seen.add(sig);break
            t=(i//8)%2
            perm=list(range(4));rng.shuffle(perm)
            # Same singleton, same minimum and sum. Two repeated values move oppositely.
            anchor=rng.randint(offset+13,offset+24)
            gap=rng.randint(1,3);rise=rng.randint(1,4)
            second=rng.randint(offset+gap+rise+1,anchor-gap-1)
            low=rng.randrange(offset,second-gap-rise)
            for variant in (VAR if split=='T' else VAR[1:] if split=='C' else ['BASE']):
                for world in range(2):
                    repeated=x if variant=='REP_X' else y if variant=='REP_Y' else ''
                    if repeated:
                        single=y if repeated==x else x
                        delta=gap+rise if repeated==(x,y)[world] else 0
                        rec=[(single,anchor),(repeated,low),(repeated,second-delta),(repeated,anchor-gap+delta)]
                    else:
                        a,z=(hi,lo) if world==0 else (lo,hi)
                        rec=[(x,a),(x,mid),(y,z),(y,upper)]
                    rec=[rec[j] for j in perm]
                    peak=max(n for _,n in rec)
                    body=', '.join(f'{s} = {n}' for s,n in rec)
                    prefix=f'Select the largest timestamp. {words[t]}: {body}. Which site is selected?\nChoices:'
                    group=[]
                    for swap in rng.sample([0,1],2):
                        opts=(x,y)[::(-1 if swap else 1)]
                        q=prefix+f'\nA) {opts[0]}\nB) {opts[1]}'
                        gold=solve(q);ensure(opts['AB'.index(gold)]==(x,y)[world],'GOLD')
                        uid=rng.getrandbits(64).to_bytes(8,'big').hex()
                        ensure(uid not in key,'ID')
                        key[uid]=dict(gold=gold,pair=i,world=world,swap=swap,template=t,x=x,y=y,
                                      repeated=repeated,match=(repeated==(x,y)[world] if repeated else None),slot=next(idx for idx,(_,n) in enumerate(rec) if n==peak),variant=variant)
                        item=dict(id=uid,question=q)
                        if split=='D':item['label']=gold
                        group.append(item)
                    groups.append(group)
        if split=='C':rng.shuffle(groups)
        if split=='T':
            # Workload label only. No test world, gold, pair or option-order metadata.
            for v in VAR:
                part=[g for g in groups if key[g[0]['id']]['variant']==v];rng.shuffle(part)
                panel[v]=sum(part,[])
        else:panel[split]=sum(groups,[])
    ensure(len(key)==1600 and len({q['question'] for rows in panel.values() for q in rows})==1600,'PANEL_SIZE')
    return panel,key
def bootstrap(vals):
    import numpy as np
    v=np.asarray(vals,dtype=float);check(v.shape==(80,),'PAIR_N')
    ids=np.random.default_rng(LIMITS['bootstrap_seed']).integers(0,80,size=(LIMITS['bootstrap'],80))
    return dict(mean=float(v.mean()),ci=np.quantile(v[ids].mean(1),[.025,.975]).tolist())
def make_decoder(raw):
    check(digest(raw)=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539','TOKENIZER_SHA')
    data=json.loads(raw)
    check(data['decoder']['type']=='ByteLevel','DECODER')
    direct=list(range(33,127))+list(range(161,173))+list(range(174,256))
    inverse={chr(c):c for c in direct}
    inverse.update({chr(256+j):b for j,b in enumerate(i for i in range(256) if i not in direct)})
    vocab={idx:s for s,idx in data['model']['vocab'].items()}
    added={a['id']:a['content'] for a in data['added_tokens']}
    def decode(ids):
        raw=bytearray()
        for t in ids:
            if t in added:raw.extend(added[t].encode('utf-8'))
            else:
                check(t in vocab,'UNMAPPED_TOKEN')
                raw.extend(inverse[c] for c in vocab[t])
        return raw.decode('utf-8',errors='replace')
    check(decode([32,33])=='AB','DECODER_SANITY')
    return decode

PROTOCOL="""DRA 13. Frozen Qwen, largest timestamp. 96 supervised donors, 32 unlabeled
CAL scenarios. Eight-view L19 contrast and mean repetition correction. No other
world used for inference. CAL picks L26 dose 6 or 10 percent by valid agreement
with corrected reader, <=2 extra invalid, smaller dose wins ties. No eligible
dose means reference only and no transfer claim. Lock before TEST.
TEST 80 blocks, two orders, two worlds, BASE and two mirrored REP panels.
Within each REP pair the singleton and repeated sum, minimum, and slots stay fixed.
Primary: fraction of REP world pairs solved in both worlds by RAW_C, averaged
over both variants and orders within scenario. 20k block bootstrap seed 131026.
Signal requires lower 95% bound above .50. Upper below .50 misses target.
RAW, ORTH and LOGIT8 comparisons diagnostic. Robust if lower gain vs LOGIT8_C
and RAW positive, misleading lower accuracy >.50 and helpful accuracy >=.75.
Transfer secondary: full vocabulary greedy 32 incl EOS. Invalid wrong. L26
prefill only. Matched SHAM, PLUS/MINUS replay, REF6 actual, NOOP on BASE.
TRUE-SHAM REP accuracy >=.10, lower bounds >0 vs SHAM, NORMAL, PLAY_RAW,
PLAY_LOGIT8_C and for world-pair and misleading gains vs NORMAL. BASE net >0,
at most 6 additional invalid on REP. Dose benefit only if lower bound vs REF6 >0.
No claim of a unique mechanism. No memory or previous-run input.
"""
def audit(folder,panel,key,receipt):
    def read(n):return json.loads((folder/n).read_bytes())
    decode=make_decoder((folder/'tokenizer.json').read_bytes())
    eos=set(receipt['eos_ids']);check(151645 in eos and eos<={151643,151645},'EOS')
    def inspect(o):
        ids=o['ids'];end=ids[-1] in eos
        check(1<=len(ids)<=32 and all(type(x)==int and 0<=x<151936 for x in ids) and not eos.intersection(ids[:-1]),'IDS')
        check(o['top']==ids[0] and o['terminated']==end and (end or len(ids)==32),'TRACE')
        check(decode(ids[:-1] if end else ids)==o['text'] and math.isfinite(o['A']-o['B']),'TEXT')
        if ids[0] in (32,33):check((ids[0]==32)==(o['A']>=o['B']),'GREEDY')
        return choice(o)
    for f,h in receipt['files'].items():check(digest((folder/f).read_bytes())==h,'SHA '+f)
    donors=read('donor.json');cal=read('cal.json');lock=read('site_lock.json')
    check(len(donors)==384 and len(cal)==256 and all(len(o)==4 for o in cal),'CAL_COUNT')
    for seq in [donors]+cal:
        for o in seq:inspect(o)
    labels=[q['label'] for q in panel['D']]
    hits=np.array([choice(o)==g for o,g in zip(donors,labels)]).reshape(96,4)
    check(int(hits.all(1).sum())==receipt['full'],'DONOR_COUNT')
    with np.load(folder/'donor.npz',allow_pickle=False) as a:
        h=a['h'];check(h.shape==(384,4,1536) and np.isfinite(h).all(),'D_SHAPE')
        v,u=axes(h,labels)
        check(np.allclose(v,a['v']) and np.allclose(u,a['u']) and abs((v*u).sum(1)).max()<1e-5,'AXES')
    with np.load(folder/'cal.npz',allow_pickle=False) as a:
        ch=a['h'];check(ch.shape==(256,4,1536) and ch.dtype==np.float32 and np.isfinite(ch).all(),'CAL_SHAPE')
    axis,orth_axis=readers(h,donors,labels)
    with np.load(folder/'readers.npz',allow_pickle=False) as a:
        check(np.allclose(axis,a['raw']) and np.allclose(orth_axis,a['orth']),'READER_AXES')
    initial=calibrate(panel['C'],ch,cal,axis,orth_axis)
    trials=read('grid.json')
    for trial in trials:
        for o in trial:inspect(o)
    verify=select(initial,signals(panel['C'],ch,cal,axis,orth_axis,initial),cal,trials)
    check(lock==verify and lock['site']==receipt['site'] and lock['dose']==receipt['dose'],'LOCK')
    l=lock['site'];dose=lock['dose']
    raw=(folder/'predictions.jsonl').read_bytes();check(digest(raw)==receipt['prediction_sha256'],'PRED_HASH')
    records=[json.loads(x) for x in raw.splitlines()]
    check(len(records)==(960) and receipt['generations']==(10880),'BUDGET')
    result=dict(donor_4_of_4=receipt['full'],donor_correct=int(hits.sum()),site=l,dose=dose,cal=lock,run_id=folder.name)
    lines=[f"DRA 13 | {folder.name}",f"Donor 4/4: {receipt['full']}/96 | doğru {hits.sum()}/384"]
    lines.append('Etiketsiz CAL | sabit tekrar katsayıları '+str(lock['bias']))
    j=LAYERS.index(l);lines.append(f'L{l} | doz %{dose*100:.0f}')
    rows=[];trace=[];rng=random.Random(131027);controls={};blind=[]
    for n,s in enumerate(VAR):
        part=records[n*320:(n+1)*320];arms=arms_for(s)
        check([r['id'] for r in part]==[q['id'] for q in panel[s]],'ORDER')
        with np.load(folder/(s+'.npz'),allow_pickle=False) as a:
            arr=a['states'];check(arr.shape==(320,len(arms),1536) and arr.dtype==np.float32 and np.isfinite(arr).all() and a['arms'].tolist()==arms,'STATE')
            pre=arr[:,0];hh=a['early']
            check(hh.shape==(320,1,1536) and hh.dtype==np.float32,'EARLY')
            back=a['back'];check(back.shape==(320,3,1536) and back.dtype==np.float32,'ROTATION_TENSORS')
            normal=[r['arms']['NORMAL'] for r in part];others=[r['views'] for r in part]
            scores=read_scores(hh,back,axis,orth_axis,normal,others)
            corrected=adjust(panel[s],scores,lock)
            diag={**scores,**corrected}
            sign=np.sign(diag['RAW_C']).astype('f')
            check(np.array_equal(sign,a['directions']),'DIRECTION')
            if s=='BASE':check(all(np.array_equal(scores[t],diag[t+'_C']) for t in scores),'BASE_ZERO')
            for b,arm in enumerate(arms[1:],1):
                coeff={'REF6':sign,'TRUE':sign,'SHAM':sign,'NOOP':sign*0,'PLUS':np.ones_like(sign),'MINUS':-np.ones_like(sign)}[arm]
                expected=pre+coeff[:,None]*(.06 if arm=='REF6' else dose)*np.linalg.norm(pre,axis=1,keepdims=True)*(u[j] if arm=='SHAM' else v[j])
                check(np.allclose(expected,arr[:,b],rtol=2e-5,atol=2e-5),'DELTA '+arm)
        for i,r in enumerate(part):
            if i%4==0:
                todo=arms[1:];rng.shuffle(todo);trace.append(dict(split=s,start=i,after_normal=todo))
            check(set(r['arms'])==set(arms),'ARMS')
            if not n:check(r['arms']['NORMAL']==r['arms']['NOOP'],'NOOP')
            q=panel[s][i];m=key[r['id']];g=solve(q['question']);check(g==m['gold'],'GOLD')
            check(len(r['views'])==len(r['rotations'])==3,'VIEW_COUNT')
            for d,rq in enumerate(r['rotations'],1):
                check(rq==rotate(q['question'],d) and solve(rq)==g,'ROTATION')
            mate=panel[s][i^1]['question']
            check(mate.splitlines()[:-2]==q['question'].splitlines()[:-2] and solve(mate)!=g,'SWAP')
            row=dict(id=r['id'],question=q['question'],view_choices=''.join(map(inspect,r['views'])),**m)
            row['repeat_sign']=repetition(q['question'])
            check((row['repeat_sign']==0)==(s=='BASE'),'UNBALANCED')
            if s!='BASE':
                check(q['question'].splitlines()[-2 if row['repeat_sign']==1 else -1][-1]==m['repeated'],'VISIBLE_REPEAT')
            out=r['arms']
            for name in ARMS:
                row[name]=inspect(out[name]) if name in out else ''
            if dose==.06:check(out['TRUE']==out['REF6'],'REF6')
            for name,z in diag.items():
                row[name+'_score']=float(z[i])
                row[name]='A' if z[i]>0 else 'B' if z[i]<0 else '?'
                selected={'A':'PLUS','B':'MINUS','?':'NORMAL'}[row[name]]
                row['PLAY_'+name]=row[selected]
                if name=='RAW_C':check(out[selected]==out['TRUE'],'REPLAY')
            methods=[a for a in ARMS if a!='NOOP']+list(diag)+['PLAY_'+a for a in diag]
            for name in methods:row[name+'_ok']=int(row[name]==g)
            rows.append(row)
        group=rows[-320:]
        controls[s]={a:sum(row[a+'_ok'] for row in group) for a in methods}
        lines.append(s+' /320 | '+' '.join(a+'='+str(x) for a,x in controls[s].items()))
    check(trace==read('arm_order.json'),'ORDER_TRACE')
    check(len({rotate(r['question'],d) for r in rows for d in range(4)})==3840,'VIEW_OVERLAP')
    ix={(r['variant'],r['pair'],r['world'],r['swap']):r for r in rows}
    check(len(ix)==960,'DUPLICATE')
    def table(s):
        return [ix[s,p,w,o] for p in range(80) for w in range(2) for o in range(2)]
    base,x,y=map(table,VAR)
    for group in (x,y):
        for i in range(0,320,4):
            for o in range(2):
                pair=[group[i+o],group[i+o+2]]
                facts=[]
                for r in pair:
                    data=re.findall(r'([A-Z]) = (\d+)',r['question'])
                    nums=[int(n) for s,n in data if s==r['repeated']]
                    one,=[int(n) for s,n in data if s!=r['repeated']]
                    facts.append(([s for s,n in data],one,sum(nums),min(nums)))
                    check(len(nums)==3 and one*3>sum(nums),'MEAN')
                check(facts[0]==facts[1] and pair[0]['gold']!=pair[1]['gold'],'WORLD_PAIR')
    right=[a if a['match'] else b for a,b in zip(x,y)]
    wrong=[b if a['match'] else a for a,b in zip(x,y)]
    def vector(group,a):
        return np.array([r[a+'_ok'] for r in group],float).reshape(80,4)
    rep={};joint={};mis={};yes={};summary={}
    for a in methods:
        z=vector(wrong,a);t=vector(right,a)
        rep[a]=(z+t).mean(1)/2;joint[a]=(z*t).mean(1)
        mis[a]=z.mean(1);yes[a]=t.mean(1)
        summary[a]=dict(total=int(z.sum()+t.sum()),wrong=int(z.sum()),right=int(t.sum()),both=int((z*t).sum()),full=int((joint[a]==1).sum()),ci=bootstrap(rep[a]))
        h=summary[a]
        lines.append(f"{a} | REP {h['total']}/640 | yanlış tekrar {h['wrong']}/320 | doğru tekrar {h['right']}/320 | iki tekrar birlikte {h['both']}/320 | tam {h['full']}/80")
    def diff(a,b,group=rep):return bootstrap(group[a]-group[b])
    # Aligned by actual option order. Opposite worlds have opposite gold.
    joint={a:sum(vector(g,a).reshape(80,2,2).prod(1).mean(1) for g in (x,y))/2 for a in methods}
    for a in methods:summary[a]['world_both']=int(joint[a].sum()*320)
    primary=bootstrap(joint['RAW_C'])
    lines.append('İki dünya birlikte /320 '+str({a:summary[a]['world_both'] for a in methods}))
    lines.append('Sabit sayı ve ortalama kısayolu 320/640 | iki dünya birlikte 0/320')
    lines.append('CAL '+str(lock['grid']))
    read_ok=primary['ci'][0]>.50
    read='OKUMA_SINYALI' if read_ok else 'OKUMA_HEDEFI_DESTEKLENMEDI' if primary['ci'][1]<.50 else 'OKUMA_BELIRSIZ'
    safeguards=dict(vs_logit=diff('RAW_C','LOGIT8_C'),joint=diff('RAW_C','RAW',joint),misleading=bootstrap(mis['RAW_C']),helpful=bootstrap(yes['RAW_C']))
    robust=read_ok and min(safeguards[a]['ci'][0] for a in ('vs_logit','joint'))>0 and safeguards['misleading']['ci'][0]>.50 and safeguards['helpful']['mean']>=.75
    motor={a:diff('TRUE',a) for a in ('REF6','NORMAL','SHAM','PLAY_RAW','PLAY_LOGIT8_C','RAW_C','PLAY_ORTH_C')}
    motor['joint_normal']=diff('TRUE','NORMAL',joint)
    motor['wrong_normal']=diff('TRUE','NORMAL',mis)
    e=motor['SHAM']
    gates=dict(cal=lock['cal_valid'],size=e['mean']>=.10,others=all(motor[a]['ci'][0]>0 for a in ('NORMAL','SHAM','PLAY_RAW','PLAY_LOGIT8_C','joint_normal','wrong_normal')),
               base=controls['BASE']['TRUE']>controls['BASE']['NORMAL'],
               valid=sum(int(r['TRUE']=='?')-int(r['NORMAL']=='?') for r in x+y)<=6)
    transfer='AKTARIM_SINYALI' if all(gates.values()) else 'AKTARIM_HEDEFI_DESTEKLENMEDI' if e['ci'][1]<.10 else 'AKTARIM_KARISIK'
    transitions={}
    for tag,group in [('BASE',base),('wrong',wrong),('right',right)]:
        transitions[tag]=dict(fixed=sum(r['TRUE_ok']>r['NORMAL_ok'] for r in group),
                 broken=sum(r['TRUE_ok']<r['NORMAL_ok'] for r in group),
                 movable=sum(r['PLUS']!=r['MINUS'] for r in group),
                 ceiling=sum(r['gold'] in (r['PLUS'],r['MINUS']) for r in group))
    for tag,group in [('wrong',wrong),('right',right)]:
        for arm in ('REF6','TRUE'):
            loss=[r for r in group if r['RAW_C_ok'] and not r[arm+'_ok']]
            transitions[tag][arm+'_lost']=len(loss)
            if arm=='TRUE':transitions[tag]['lost_immovable']=sum(r['PLUS']==r['MINUS'] for r in loss)
    lines.append('Doz kazancı '+str(motor['REF6']['ci'][0]>0))
    result.update(read_verdict=read,transfer_verdict=transfer,verdict=read+' | '+transfer,primary=primary,read_robust=robust,read_checks=safeguards,
        counts=controls,repeat=summary,transfer=motor,checks=gates,transitions=transitions,
        invalid={a:sum(r[a]=='?' for r in rows) for a in methods})
    lines.extend(['BİRİNCİL REP RAW_C iki dünya birlikte '+str(primary),'Dayanıklılık '+str(robust)+' | '+str(safeguards),
                  'REP TRUE farkları '+str(motor),'Aktarım kapıları '+str(gates),'Düzeltme ve zarar '+str(transitions)])
    return result,lines,rows
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_13'
PINS=['transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2',
      'safetensors==0.7.0','accelerate==1.12.0']
SOURCES={}

def save_json(path,obj):
    path.write_bytes(encode(obj))

def mount_own(want,say):
    if not want:
        say('DRIVE   KAPALI | yalnızca bu oturumun geçici alanı')
        return None
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        my=Path('/content/drive/MyDrive')
        check(my.is_dir(),'MyDrive bağlanamadı')
        say('DRIVE   AÇIK | yalnızca yeni arşiv yazılacak')
        return my
    except Exception as exc:
        say('DRIVE   BAĞLANAMADI |',type(exc).__name__,'| yerel sonuçlarla devam ediliyor')
        return None

def archive(folder,completed):
    label=folder.name+('' if completed else '_INCOMPLETE')
    dest=folder/(label+'.zip')
    files=sorted(p for p in folder.iterdir() if p.is_file())
    sums={p.name:digest(p.read_bytes()) for p in files}
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)
        z.writestr('sha256.json',encode(sums))
    with zipfile.ZipFile(dest) as z:
        check(z.testzip() is None and all(digest(z.read(n))==v for n,v in sums.items()),'ZIP doğrulaması')
    side=folder/(label+'.zip.sha256')
    side.write_text(digest(dest.read_bytes())+'  '+dest.name+'\n',encoding='utf-8')
    return [dest,side]+[folder/n for n in ['ozet.txt','verdict.json','run.log','receipt.json','sorular.csv','ciftler.csv','status.json','predictions.jsonl']
                        if (folder/n).is_file()]

def copy_own(my,folder,files):
    dest=my/BRANCH/folder.name
    dest.mkdir(parents=True,exist_ok=False)
    info={}
    for src in files:
        tgt=dest/src.name
        with tgt.open('xb') as f:
            f.write(src.read_bytes())
        expected=digest(src.read_bytes())
        check(digest(tgt.read_bytes())==expected,'DRIVE_SHA '+src.name)
        info[src.name]=expected
    receipt=dict(run_id=folder.name,verified=info,status='VERIFIED')
    proof=dest/'archive_report.json'
    with proof.open('xb') as f:
        f.write(encode(receipt))
    check(proof.read_bytes()==encode(receipt),'DRIVE_REPORT')
    return dest

def gpu_check():
    check(sys.version_info>=(3,11),'Colab Python 3.11 veya üstü gerekli')
    try:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free',
            '--format=csv,noheader,nounits'],text=True,timeout=20).strip().splitlines()
        name,mib=lines[0].rsplit(',',1)
        free=int(mib.strip())
    except (OSError,subprocess.SubprocessError,IndexError,ValueError) as e:
        raise RuntimeError('GPU bulunamadı. Colab çalışma zamanı türünü T4 GPU seçip aynı hücreyi çalıştırın.') from e
    check(free>=8192,'GPU boş alanı 8 GiB altında. Boş bir T4 oturumunda tekrar deneyin.')
    return name.strip(),free

def stream(folder,say):
    scratch=folder.parent/('_runtime_'+folder.name)
    scratch.mkdir(exist_ok=False)
    env=dict(os.environ)
    env.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_13_HF',
               HF_HUB_CACHE='/content/DRA_13_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='131024',PYTHONDONTWRITEBYTECODE='1')
    for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','TRANSFORMERS_CACHE'):
        env.pop(k,None)
    try:
        say('SETUP   Sabit paketler ayrı klasöre kuruluyor. Colab PyTorch korunuyor.')
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--quiet',
                        '--no-deps','--retries','3','--timeout','90','--target',str(scratch),*PINS],
                       env=env,cwd=folder,check=True)
        env['PYTHONPATH']=str(scratch)
        with subprocess.Popen([sys.executable,'-u',str(folder/'worker.py')],env=env,cwd=folder,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace',bufsize=1) as p:
            try:
                for line in p.stdout:
                    say(line.rstrip())
            except BaseException:
                p.terminate()
                raise
        check(p.returncode==0,'Model süreci tamamlanamadı. run.log içindeki ilk hataya bakın.')
    finally:
        shutil.rmtree(scratch,ignore_errors=True)

def launch(want,worker,kit):
    import time
    t0=time.monotonic()
    uid='DRA_13_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    say('RUN',uid,'| BAĞIMSIZ | eski dosya veya Drive girdisi yok')
    state=dict(experiment='DRA 13',independent=True,version='1.0',run_id=uid,drive_requested=want,status='RUNNING')
    my=None;ok=False
    try:
        gpu,free=gpu_check();say('GPU',gpu,free,'MiB')
        my=mount_own(want,say)
        panel,key=make_panel()
        check(digest(encode(panel))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        del key
        (folder/'worker.py').write_bytes(worker)
        save_json(folder/'panel.json',panel)
        (folder/'protokol.txt').write_text(PROTOCOL,encoding='utf-8')
        save_json(folder/'manifest.json',dict(experiment='DRA 13',independent=True,thresholds=LIMITS,worker_sha256=digest(worker),
                   controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,pins=PINS,run_id=uid))
        say('GATE SOURCE PASS | 96 donor, 32 CAL, 80 TEST | hiçbir önceki koşuya bağımlılık yok')
        (folder/'controller.py').write_bytes(kit)
        stream(folder,say)
        receipt=json.loads((folder/'receipt.json').read_bytes())
        check(receipt['panel_sha256']==PANEL_SHA==digest((folder/'panel.json').read_bytes()) and receipt['worker_sha256']==digest(worker)==digest((folder/'worker.py').read_bytes()),'PINS')
        check(receipt['run_id']==uid and receipt['precision']=='float32' and receipt['revision']=='989aa7980e4cf806f80c7fef2b1adb7bc71aa306','RUN_IDENTITY')
        regenerated,key=make_panel()
        check(panel==regenerated and digest(encode(key))==KEY_SHA,'KEY_PIN')
        result,lines,rows=audit(folder,panel,key,receipt)
        save_json(folder/'answer_key.json',key)
        save_json(folder/'verdict.json',result)
        if rows:
            with (folder/'sorular.csv').open('x',encoding='utf-8-sig',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        lines.append('SONUÇ '+result['verdict'])
        summary='\n'.join(lines)
        (folder/'ozet.txt').write_text(summary,encoding='utf-8');say(summary);ok=True
    except BaseException:
        (folder/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        say('STOP',folder/'traceback.txt');raise
    finally:
        state.update(status='COMPLETE' if ok else 'INCOMPLETE',elapsed_s=round(time.monotonic()-t0,2))
        try:
            save_json(folder/'status.json',state)
            files=archive(folder,ok);print('ZIP',files[0],flush=True)
            if my is not None:
                dst=copy_own(my,folder,files);print('ARCHIVE_STATUS VERIFIED |',dst,flush=True)
        except Exception as exc:
            try: (folder/'archive_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            except OSError: pass
            print('ARCHIVE_STATUS FAILED',type(exc).__name__,folder,flush=True)
            if ok and not (folder/(uid+'.zip.sha256')).is_file(): raise
        if my is None: print('Yerel dosyaları korumak için oturum kapanmadan ZIP dosyasını indirin.')
        print('SÜRE',state['elapsed_s'],'sn |',state['status'],'|',folder,flush=True)

PANEL_SHA='928972d15b507f9b7890ddf8a9951eccab87401c1f1395f11b5a6bf3894eec4d'
KEY_SHA='8e67497fcc4e560a066a36b276a40a017399c1f1e9146f71640d7aa4e5a2a709'
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != '92831d05dc5d4bc89cb24dcee19a950c7a9f39b96717a8f79f4d1e25a6667c7d' or
            hashlib.sha256(kit).hexdigest() != 'e4cd71c9613d05f70066db1ef4d5775bfbdf9bccd51667e9ce9ee8f889e3385c'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra13_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
