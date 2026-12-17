# AKBASCORE · DRA 10 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 80 senaryo / 5 varyant / BASE 8 kol • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 10 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_10 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 10 · bağımsız v1.0 · model süreci
# D ve CAL etiketli. Sınav girdileri yalnız rastgele kimlik ve görünür metin.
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
SEED, BATCH = 101024, 4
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
DOSES=[.06]
ARMS=['NORMAL','NOOP','TRUE','SHAM','REV','LABEL','PLUS','MINUS']
VAR=['BASE','REP_X','REP_Y','SHIFT','BOOST']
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
    u=np.random.default_rng(101025).standard_normal(v.shape).astype('f')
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
def reverse_records(q):
    head,rest=q.split(': ',1)
    data,end=rest.split('. Which site',1)
    records=data.split(', ')
    ensure(len(records)==4,'RECORDS')
    return head+': '+', '.join(records[::-1])+'. Which site'+end
def four(h,back,axis,normal,reverse):
    # Adjacent rows are option swaps of one world. No cross-world inputs.
    a=project(h,axis)[:,0];b=project(back,axis)[:,0]
    def contrast(x,y):
        z=x+y
        ensure(len(z)%2==0 and np.isfinite(z).all(),'FOUR')
        return (z-z[np.arange(len(z))^1])/4
    def margin(seq):return np.array([r['A']-r['B'] for r in seq],dtype=float)
    return contrast(a,b),contrast(margin(normal),margin(reverse))
def select(cal,labels,ch,axis,raw):
    m=[o['A']-o['B'] for o in cal['NORMAL']]
    z=project(ch[:,:1],axis);center=np.median(z,axis=0)
    hits=(np.sign(z-center)==np.array([1 if c=='A' else -1 for c in labels])[:,None]).sum(0)
    return dict(site=26,dose=.06,threshold=float(np.median(m)),reader_layer=19,
                normal=sum(choice(o)==g for o,g in zip(cal['NORMAL'],labels)),centers=center.tolist(),cal_hits=hits.tolist())
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','LABEL']
def validate_panel(p):
    ensure(set(p)==set(['D','C']+VAR),'SPLITS')
    for s,rows in p.items():
        ensure(len(rows)=={'D':384,'C':128}.get(s,320),'COUNT')
        for i,q in enumerate(rows):
            ensure(set(q)==({'id','question','label'} if s in ('D','C') else {'id','question'}),'FIELDS')
            x=q['question'].split('\n');y=rows[i^1]['question'].split('\n')
            ensure(x[:-2]==y[:-2] and x[-2][-1]==y[-1][-1] and x[-1][-1]==y[-2][-1],'LOGIT4')
def fingerprint(model):return [(n,p.data_ptr(),p._version,p.requires_grad) for n,p in model.named_parameters()]
@torch.inference_mode()
def conduct(model,tok,panel,folder):
    start=time.monotonic();before=fingerprint(model);layers=model.model.layers
    ensure(not model.training and all(not p.requires_grad for p in model.parameters()),'FROZEN')
    ensure(not any(m._forward_hooks for m in layers),'PREHOOK')
    ensure([tok.encode(x,add_special_tokens=False) for x in 'AB']==[[32],[33]],'TOKENS')
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);ensure(151645 in eos,'EOS')
    rng=random.Random(101027);calls=0;total=0;locked={};order=[];anchor=set()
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
        total+=len(ids);ensure(total<=10000,'GENERATION_BUDGET')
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
    base,ch=baseline('C',LAYERS);cal={'NORMAL':base};rows=panel['C']
    axis,raw=readers(h,donor,labels)
    store_np('readers.npz',axis=axis,raw=raw)
    lock=select(cal,[q['label'] for q in rows],ch,axis,raw);l=lock['site'];dose=lock['dose']
    save('cal.json',cal);store_np('cal.npz',h=ch);save('site_lock.json',lock)
    log('CAL /128',lock['cal_hits'],'| READER',lock['reader_layer'])
    log('LOCK | layer',l,'dose',dose,'CAL median',lock['threshold'],locked['site_lock.json'])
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
                    revq=[reverse_records(r['question']) for r in rows[i:i+4]]
                    revout,revbox=run(prepare([dict(question=q) for q in revq]),[19])
                    back=revbox[19][:,None,:];backs.append(back)
                    geo,logits4=four(hh,back,axis,normal,revout)
                    sign=np.sign(geo).astype('f');label=np.sign(logits4).astype('f')
                    dirs=dict(NOOP=np.zeros_like(pre),TRUE=sign[:,None]*v[j],SHAM=sign[:,None]*u[j],
                              REV=-sign[:,None]*v[j],LABEL=label[:,None]*v[j],PLUS=np.broadcast_to(v[j],pre.shape).copy(),MINUS=-np.broadcast_to(v[j],pre.shape))
                    todo=arms[1:];rng.shuffle(todo);order.append(dict(split=s,start=i,after_normal=todo))
                    for a in todo:
                        out[a],b=run(ids,[l],(dirs[a],dose))
                        ensure(np.array_equal(pre,b[l]),'TEST_STATE');post[a]=b['post']
                    states.append(np.stack([pre]+[post[a] for a in arms[1:]],1))
                    directions.append(np.stack([sign,label],1))
                    for t in range(4):f.write(js(dict(id=rows[i+t]['id'],reverse_question=revq[t],reverse=revout[t],arms={a:out[a][t] for a in arms}))+'\n')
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
DOSES=[.06]
ARMS=['NORMAL','NOOP','TRUE','SHAM','REV','LABEL','PLUS','MINUS']
VAR=['BASE','REP_X','REP_Y','SHIFT','BOOST']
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
    u=np.random.default_rng(101025).standard_normal(v.shape).astype('f')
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
def reverse_records(q):
    head,rest=q.split(': ',1)
    data,end=rest.split('. Which site',1)
    records=data.split(', ')
    ensure(len(records)==4,'RECORDS')
    return head+': '+', '.join(records[::-1])+'. Which site'+end
def four(h,back,axis,normal,reverse):
    # Adjacent rows are option swaps of one world. No cross-world inputs.
    a=project(h,axis)[:,0];b=project(back,axis)[:,0]
    def contrast(x,y):
        z=x+y
        ensure(len(z)%2==0 and np.isfinite(z).all(),'FOUR')
        return (z-z[np.arange(len(z))^1])/4
    def margin(seq):return np.array([r['A']-r['B'] for r in seq],dtype=float)
    return contrast(a,b),contrast(margin(normal),margin(reverse))
def select(cal,labels,ch,axis,raw):
    m=[o['A']-o['B'] for o in cal['NORMAL']]
    z=project(ch[:,:1],axis);center=np.median(z,axis=0)
    hits=(np.sign(z-center)==np.array([1 if c=='A' else -1 for c in labels])[:,None]).sum(0)
    return dict(site=26,dose=.06,threshold=float(np.median(m)),reader_layer=19,
                normal=sum(choice(o)==g for o,g in zip(cal['NORMAL'],labels)),centers=center.tolist(),cal_hits=hits.tolist())
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','LABEL']
import json,random,collections,math,csv,hashlib,re,statistics
from pathlib import Path
LIMITS=dict(seed=101024,bootstrap_seed=101026,bootstrap=20000,N=80,donors=96,cal=32,max_new=32,
            candidates=[26],reader=19,doses=DOSES,read_min_gain=.05,transfer_min_gain=.10,limit=10000)
def check(ok,hint):ensure(ok,hint)
def encode(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def digest(data):return hashlib.sha256(data).hexdigest()
def solve(q):
    rec=re.findall(r'([A-Z]) = (\d\d)',q)
    opts=re.findall(r'[AB]\) ([A-Z])',q)
    ensure(len(rec)==4 and len(set(n for x,n in rec))==4 and set(opts)==set(x for x,n in rec) and len(set(opts))==2,'VISIBLE_SOLVE')
    return 'AB'[opts.index(max(rec,key=lambda z:int(z[1]))[0])]
def make_panel():
    rng=random.Random(101024);panel={};key={}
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
            # All four positions can host the maximum. The two extreme timestamps
            # swap sites, while the two interior values remain non-winning.
            rot=i%4; mirror=(i//4)%2
            for variant in (VAR if split=='T' else ['BASE']):
                for world in range(2):
                    a,z=(hi,lo) if world==0 else (lo,hi)
                    left=y if variant=='REP_Y' else x
                    right=x if variant=='REP_X' else y
                    rec=[(x,a),(left,boost if variant=='BOOST' else mid),(y,z),(right,upper)]
                    if mirror:rec[1],rec[3]=rec[3],rec[1]
                    rec=rec[rot:]+rec[:rot]
                    if variant=='SHIFT':rec=rec[1:]+rec[:1]
                    repeated=x if variant=='REP_X' else y if variant=='REP_Y' else ''
                    ensure(sum(s==x for s,n in rec)==(3 if variant=='REP_X' else 1 if variant=='REP_Y' else 2),'REPEAT')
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
                                      repeated=repeated,match=(repeated==(x,y)[world] if repeated else None),slot=next(idx for idx,(_,n) in enumerate(rec) if n==hi),variant=variant)
                        item=dict(id=uid,question=q)
                        if split!='T':item['label']=gold
                        group.append(item)
                    groups.append(group)
        if split=='C':rng.shuffle(groups)
        if split=='T':
            # Workload label only. No test world, gold, pair or option-order metadata.
            for v in VAR:
                part=[g for g in groups if key[g[0]['id']]['variant']==v];rng.shuffle(part)
                panel[v]=sum(part,[])
        else:panel[split]=sum(groups,[])
    ensure(len(key)==2112 and len({q['question'] for rows in panel.values() for q in rows})==2112,'PANEL_SIZE')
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

PROTOCOL="""DRA 10 | Independent four-view replication. Fixed largest timestamp, frozen FP32.
Donor 96 supervised scenarios, no correctness filter. CAL 32 scenarios only for
single-view diagnostic medians. No site or dose search. TEST 80 scenario blocks.
For each world separately, use exactly the same four unedited prompts for
SENSOR (raw L19 donor A-B projection) and LOGIT4 (final A-B logit margin).
Each contrast is (original - swapped + reversed - reversed_swapped)/4.
Sign gives A/B, zero is invalid and no edit. Two orders are deterministic mirrors,
not independent evidence. Primary BASE difference SENSOR minus LOGIT4 over
80 pairs (two worlds per pair), percentile 95% interval from 20000 pair draws.
Signal if gain >=5 percentage points and lower bound >0, below target if upper
bound <5 points, otherwise uncertain. Robustness separate: positive gain over
NORMAL on BASE, positive vs LOGIT4 for SHIFT, REP_X, REP_Y, BOOST and no negative
slot or template stratum vs LOGIT4. SHIFT moves one record cyclically, in addition
to the reversal inside each variant. GEO2, SINGLE, THRESH, ORTH are diagnostics.
Transfer secondary: actual greedy output after one prefill-only L26 edit, 6% norm.
TRUE follows SENSOR, LABEL follows LOGIT4, REV opposite TRUE, SHAM orthogonal,
PLUS/MINUS fixed signs, NOOP identical to NORMAL. Greedy to EOS, max 32, invalid wrong.
Transfer gate requires TRUE-SHAM >=.10 with positive lower bound, positive lower
bounds over NORMAL, REV, LABEL, fixed signs and THRESH, >=.10 jointly valid net,
net gains both flip directions, <=3 added invalid, nonnegative strata, positive
identity leaveouts, repeat joint gain and positive vs SHAM in every variant.
Incremental gain additionally requires positive lower bounds vs SENSOR, LOGIT4
and replayed threshold patch. Diagnostic ceiling uses labels only after prediction lock.
No claims of general reasoning or memory integration.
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
    check(len(donors)==384 and set(cal)=={'NORMAL'} and all(len(o)==128 for o in cal.values()),'CAL_COUNT')
    for seq in [donors]+list(cal.values()):
        for o in seq:inspect(o)
    labels=[q['label'] for q in panel['D']]
    hits=np.array([choice(o)==g for o,g in zip(donors,labels)]).reshape(96,4)
    check(int(hits.all(1).sum())==receipt['full'],'DONOR_COUNT')
    with np.load(folder/'donor.npz',allow_pickle=False) as a:
        h=a['h'];check(h.shape==(384,4,1536) and np.isfinite(h).all(),'D_SHAPE')
        v,u=axes(h,labels)
        check(np.allclose(v,a['v']) and np.allclose(u,a['u']) and abs((v*u).sum(1)).max()<1e-5,'AXES')
    with np.load(folder/'cal.npz',allow_pickle=False) as a:
        ch=a['h'];check(ch.shape==(128,4,1536) and np.isfinite(ch).all(),'CAL_SHAPE')
    axis,raw_axis=readers(h,donors,labels)
    with np.load(folder/'readers.npz',allow_pickle=False) as a:
        check(np.allclose(axis,a['axis']) and np.allclose(raw_axis,a['raw']),'READER_AXES')
    check(lock==select(cal,[q['label'] for q in panel['C']],ch,axis,raw_axis) and lock['site']==receipt['site'] and lock['dose']==receipt['dose'],'LOCK')
    l=lock['site'];dose=lock['dose']
    raw=(folder/'predictions.jsonl').read_bytes();check(digest(raw)==receipt['prediction_sha256'],'PRED_HASH')
    records=[json.loads(x) for x in raw.splitlines()]
    check(len(records)==(1600) and receipt['generations']==(9792),'BUDGET')
    result=dict(donor_4_of_4=receipt['full'],donor_correct=int(hits.sum()),site=l,dose=dose,cal=lock,run_id=folder.name)
    lines=[f"DRA 10 | {folder.name}",f"Donor 4/4: {receipt['full']}/96 | doğru {hits.sum()}/384"]
    lines.append(f"CAL NORMAL {lock['normal']}/128 | kilitli eşik {lock['threshold']:.6f}")
    lines.append('CAL /128 '+str(dict(zip(LAYERS[:1],lock['cal_hits'])))+' | seçilen L'+str(lock['reader_layer']))
    lines.append('Dört görünüm | L19 ve son logit | sabit müdahale')
    j=LAYERS.index(l);lines.append(f'L{l} | doz %{dose*100:.0f}')
    rows=[];trace=[];rng=random.Random(101027);controls={};blind=[]
    for n,s in enumerate(VAR):
        part=records[n*320:(n+1)*320];arms=arms_for(s)
        check([r['id'] for r in part]==[q['id'] for q in panel[s]],'ORDER')
        with np.load(folder/(s+'.npz'),allow_pickle=False) as a:
            arr=a['states'];check(arr.shape==(320,len(arms),1536) and arr.dtype==np.float32 and np.isfinite(arr).all() and a['arms'].tolist()==arms,'STATE')
            pre=arr[:,0];hh=a['early']
            check(hh.shape==(320,1,1536) and hh.dtype==np.float32,'EARLY')
            back=a['back'];check(back.shape==hh.shape and back.dtype==np.float32,'BACK')
            normal=[r['arms']['NORMAL'] for r in part];reverse=[r['reverse'] for r in part]
            geo,logits4=four(hh,back,axis,normal,reverse)
            sign=np.sign(geo).astype('f');label=np.sign(logits4).astype('f')
            scores=project(hh,axis)-np.asarray(lock['centers'])
            orth,_=four(hh,back,raw_axis,normal,reverse)
            diag=dict(SENSOR=geo,LOGIT4=logits4,ORTH=orth,SINGLE=scores[:,0],
                      GEO2=scores[:,0]-scores[np.arange(len(scores))^1,0])
            check(np.array_equal(sign[::2],-sign[1::2]) and np.array_equal(label[::2],-label[1::2]),'MIRROR')
            check(np.array_equal(a['directions'],np.stack([sign,label],1)),'SENSOR')
            for b,arm in enumerate(arms[1:],1):
                coeff={'TRUE':sign,'SHAM':sign,'REV':-sign,'LABEL':label,'NOOP':sign*0,'PLUS':np.ones_like(sign),'MINUS':-np.ones_like(sign)}[arm]
                expected=pre+coeff[:,None]*dose*np.linalg.norm(pre,axis=1,keepdims=True)*(u[j] if arm=='SHAM' else v[j])
                check(np.allclose(expected,arr[:,b],rtol=2e-5,atol=2e-5),'DELTA '+arm)
        for i,r in enumerate(part):
            if i%4==0:
                todo=arms[1:];rng.shuffle(todo);trace.append(dict(split=s,start=i,after_normal=todo))
            check(set(r['arms'])==set(arms),'ARMS')
            if not n:check(r['arms']['NORMAL']==r['arms']['NOOP'],'NOOP')
            q=panel[s][i];m=key[r['id']];g=solve(q['question']);check(g==m['gold'],'GOLD')
            rq=r['reverse_question'];check(rq==reverse_records(q['question']) and solve(rq)==g,'REVERSE')
            check(panel[s][i^1]['question'].splitlines()[:-2]==q['question'].splitlines()[:-2] and solve(panel[s][i^1]['question'])!=g,'SWAP')
            row=dict(id=r['id'],question=q['question'],reverse_question=rq,reverse_choice=inspect(r['reverse']),
                     geo4_score=float(geo[i]),logit4_score=float(logits4[i]),**m)
            for pos,layer in enumerate(LAYERS[:1]):row['score_L'+str(layer)]=float(scores[i,pos])
            for a in ARMS+['SENSOR','LOGIT4','THRESH','ORTH','SINGLE','GEO2']:
                o=r['arms'].get(a)
                if a in diag:
                    c=diag[a][i];ans='A' if c>0 else 'B' if c<0 else '?'
                elif a=='THRESH':
                    orig=r['arms']['NORMAL'];gap=orig['A']-orig['B']-lock['threshold']
                    ans='A' if gap>0 else 'B' if gap<0 else '?'
                else:ans=inspect(o) if o else ''
                row[a]=ans;row[a+'_ok']=int(ans==g) if ans else ''
            rows.append(row)
        group=rows[-320:]
        controls[s]={a:sum(row[a+'_ok'] for row in group) for a in arms+['SENSOR','LOGIT4','THRESH','ORTH','SINGLE','GEO2']}
        lines.append(s+' /320 | '+' '.join(a+'='+str(x) for a,x in controls[s].items()))
    check(trace==read('arm_order.json'),'ORDER_TRACE')
    base=rows[:320]
    check(len({r['question'] for r in rows}|{r['reverse_question'] for r in rows})==3200,'VIEW_OVERLAP')
    for row,record in zip(base,records):
        out=record['arms']
        for a,src in [('TRUE','SENSOR'),('REV','SENSOR'),('LABEL','LOGIT4')]:
            sign=row[src]
            target='NORMAL' if sign=='?' else ('PLUS' if (sign=='A')^(a=='REV') else 'MINUS')
            check(out[a]==out[target],'REPLAY '+a)
        row['reachable']=int(row['gold'] in (row['PLUS'],row['MINUS']))
        row['threshold_patch']=row[{'A':'PLUS','B':'MINUS','?':'NORMAL'}[row['THRESH']]]
        row['threshold_patch_ok']=int(row['threshold_patch']==row['gold'])
    for row in rows[320:]:row.update(reachable='',threshold_patch='',threshold_patch_ok='')
    possible=sum(r['reachable'] and not r['NORMAL_ok'] for r in base)
    used=sum(r['reachable'] and not r['NORMAL_ok'] and r['TRUE_ok'] for r in base)
    capacity=dict(movable=sum(r['PLUS']!=r['MINUS'] for r in base),possible=possible,used=used,
        missed=possible-used,unavoidable_loss=sum(r['NORMAL_ok'] and not r['reachable'] for r in base),
        ceiling=sum(r['reachable'] for r in base),threshold_patch=sum(r['threshold_patch_ok'] for r in base))
    result['capacity']=capacity
    result['transfer_by_access']={}
    for movable in (True,False):
        subset=[r for r in base if (r['PLUS']!=r['MINUS'])==movable]
        item={a:sum(r[a+'_ok'] for r in subset) for a in ('NORMAL','SENSOR','LOGIT4','TRUE','LABEL')}
        item['n']=len(subset);name='hareketli' if movable else 'sabit'
        result['transfer_by_access'][name]=item
        lines.append('BASE '+name+' | '+str(item))
    lines.append('BASE yön değişiminde farklı çıktı /320 '+str(capacity['movable'])+' | iki yönün teorik tavanı '+str(capacity['ceiling']))
    lines.append('Erişilebilir düzeltme '+str(possible)+' | gerçekleşen '+str(used)+' | kaçan '+str(possible-used)+' | zorunlu kayıp '+str(capacity['unavoidable_loss']))
    lines.append('Eşikle yönlendirme (kayıttan) /320 '+str(capacity['threshold_patch']))
    def effect(a):
        return bootstrap([sum(r['TRUE_ok']-r[a+'_ok'] for r in base if r['pair']==p)/4 for p in range(80)])
    effects={a:effect(a) for a in ['threshold_patch','SHAM','NORMAL','REV','LABEL','PLUS','MINUS','SENSOR','LOGIT4','THRESH']}
    def gain(sub):
        check(len(sub)>0,'EMPTY_STRATUM')
        return sum(r['TRUE_ok']-r['SHAM_ok'] for r in sub)/len(sub)
    strata={f'{k}_{val}':gain([r for r in base if r[k]==val]) for k in ['world','swap','template','slot'] for val in sorted({r[k] for r in base})}
    leave={x:gain([r for r in base if x not in (r['x'],r['y'])]) for x in 'QRSTUVWXYZ'}
    joint=sum(r['TRUE_ok']-r['SHAM_ok'] for r in base if '?' not in (r['TRUE'],r['SHAM'],r['NORMAL']))/320
    def transitions(group,target='TRUE'):
        out={}
        for start,end in [('A','B'),('B','A')]:
            sub=[r for r in group if r['NORMAL']==start and r[target]==end]
            ok=sum(r[target+'_ok'] for r in sub)
            out[start+'_'+end]=dict(changes=len(sub),fixed=ok,broken=len(sub)-ok,net=2*ok-len(sub))
        return out
    changes={s:transitions([r for r in rows if r['variant']==s]) for s in VAR}
    sens=transitions(base,'SENSOR')
    def read_effect(a):
        return bootstrap([sum(r['SENSOR_ok']-r[a+'_ok'] for r in base if r['pair']==p)/4 for p in range(80)])
    se={a:read_effect(a) for a in ['NORMAL','THRESH','LOGIT4','ORTH','SINGLE','GEO2']}
    primary=se['LOGIT4']
    worlds=base[::2]
    discord=dict(geo_only=sum(r['SENSOR_ok']>r['LOGIT4_ok'] for r in worlds),
                 logit_only=sum(r['SENSOR_ok']<r['LOGIT4_ok'] for r in worlds),
                 both=sum(r['SENSOR_ok']*r['LOGIT4_ok'] for r in worlds),
                 neither=sum(not (r['SENSOR_ok'] or r['LOGIT4_ok']) for r in worlds))
    lines.append('BASE 160 dünya / 80 senaryo | '+str(discord))
    result['worlds']=discord
    sensor_ok=primary['mean']>=.05 and primary['ci'][0]>0
    reading='OKUMA_SINYALI' if sensor_ok else 'OKUMA_HEDEFI_DESTEKLENMEDI' if primary['ci'][1]<.05 else 'OKUMA_BELIRSIZ'
    strata_read={}
    for field in ('slot','template'):
        for value in sorted({r[field] for r in base}):
            sub=[r for r in base if r[field]==value]
            strata_read[field+str(value)]={a:sum(r[a+'_ok'] for r in sub) for a in ('NORMAL','SENSOR','LOGIT4')}
            strata_read[field+str(value)]['n']=len(sub)
    variant_net={s:x['SENSOR']-x['LOGIT4'] for s,x in controls.items()}
    robust=sensor_ok and se['NORMAL']['mean']>0 and min(variant_net.values())>0 and all(x['SENSOR']>=x['LOGIT4'] for x in strata_read.values())
    result.update(primary=primary,read_verdict=reading,read_robust=robust,read_strata=strata_read,variant_net=variant_net)
    lines.extend(['BİRİNCİL '+reading+' | SENSOR-LOGIT4 '+str(primary), 'Dayanıklılık '+str(robust)+' | '+str(variant_net),str(strata_read)])
    result.update(sensor_effects=se,sensor_transitions=sens,sensor_supported=sensor_ok,
                  sensor_logit4_agree=sum(r['SENSOR']==r['LOGIT4'] for r in base),
                  layers_exploratory={l:sum((r['score_L'+str(l)]>0 and r['gold']=='A') or (r['score_L'+str(l)]<0 and r['gold']=='B') for r in base) for l in LAYERS[:1]})
    for d,t in sens.items():
        lines.append(f"SENSOR {d} | düzeltme {t['fixed']} | bozma {t['broken']} | net {t['net']:+d}")
    for a,t in se.items():lines.append(f"SENSOR-{a} {t['mean']:+.4f} | %95 GA {t['ci']}")
    lines.append(f"SENSOR birincil kapı {sensor_ok} | LOGIT4 uyumu {result['sensor_logit4_agree']}/320")
    for d,t in changes['BASE'].items():
        lines.append(f"TRUE {d} | değişim {t['changes']} | düzeltme {t['fixed']} | bozma {t['broken']} | net {t['net']:+d}")
    idx={(r['variant'],r['pair'],r['world'],r['swap']):r for r in rows}
    check(len(idx)==1600,'INDEX')
    pairs=[(idx['REP_X',p,w,o],idx['REP_Y',p,w,o]) for p in range(80) for w in range(2) for o in range(2)]
    check(all(x['gold']==y['gold'] and x['repeated']!=y['repeated'] for x,y in pairs),'REP_ALIGNMENT')
    repeat={}
    for a in ['NORMAL','TRUE','SHAM','LABEL','LOGIT4','SENSOR','THRESH']:
        repeat[a]=dict(both=sum(x[a+'_ok']*y[a+'_ok'] for x,y in pairs),
                       changed=sum(x[a]!=y[a] for x,y in pairs),
                       on_target=sum(r[a+'_ok'] for xy in pairs for r in xy if r['match']),
                       off_target=sum(r[a+'_ok'] for xy in pairs for r in xy if not r['match']))
    lines.append('İki tekrar yönünde birlikte doğru /320 | '+' '.join(a+'='+str(t['both']) for a,t in repeat.items()))
    complete={a:sum(all(r[a+'_ok'] for r in base if r['pair']==p) for p in range(80)) for a in controls['BASE']}
    lines.append('BASE 4/4 /80 | '+' '.join(a+'='+str(n) for a,n in complete.items()))
    e=effects['SHAM']
    gates=dict(transfer_size=e['mean']>=.10 and e['ci'][0]>0,normal=effects['NORMAL']['ci'][0]>0,
               reverse=effects['REV']['ci'][0]>0,label=effects['LABEL']['ci'][0]>0,common=joint>=.10,
               fixed_sign=min(effects[a]['ci'][0] for a in ['PLUS','MINUS'])>0,
               threshold=effects['THRESH']['ci'][0]>0,
               bidirectional=all(t['net']>0 for t in changes['BASE'].values()),
               valid=sum(int(r['TRUE']=='?')-int(r['NORMAL']=='?') for r in base)<=3,
               strata=min(strata.values())>=0,identity=min(leave.values())>0,
               repeat=repeat['TRUE']['both']>repeat['NORMAL']['both'],
               variants=all(controls[s]['TRUE']>controls[s]['SHAM'] for s in VAR[1:]))
    motor='AKTARIM_SINYALI' if all(gates.values()) else 'AKTARIM_HEDEFI_DESTEKLENMEDI' if e['ci'][1]<.1 else 'BELIRSIZ_VEYA_KARISIK'
    better=all(effects[a]['ci'][0]>0 for a in ['LOGIT4','SENSOR','threshold_patch'])
    result.update(verdict=reading+' | '+motor,transfer_verdict=motor,counts=controls,effects=effects,checks=gates,identity=leave,strata=strata,
                  incremental=better and all(gates.values()),joint=joint,transitions=changes,repeat=repeat,complete=complete,
                  invalid={a:sum(r[a]=='?' for r in base) for a in controls['BASE']},
                  fixed=sum(r['TRUE_ok']>r['NORMAL_ok'] for r in base),broken=sum(r['TRUE_ok']<r['NORMAL_ok'] for r in base))
    for a,t in effects.items():lines.append(f"TRUE-{a} {t['mean']:+.4f} | %95 GA {t['ci']}")
    lines.extend([f"Düzeltme {result['fixed']} | bozulma {result['broken']}",
                  'Basit okumalara karşı ek yarar: '+str(result['incremental']),str(gates)])
    return result,lines,rows
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_10'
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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_10_HF',
               HF_HUB_CACHE='/content/DRA_10_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='101024',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_10_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    say('RUN',uid,'| BAĞIMSIZ | eski dosya veya Drive girdisi yok')
    state=dict(experiment='DRA 10',independent=True,version='1.0',run_id=uid,drive_requested=want,status='RUNNING')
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
        save_json(folder/'manifest.json',dict(experiment='DRA 10',independent=True,thresholds=LIMITS,worker_sha256=digest(worker),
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

PANEL_SHA='502e3a44678651c92fb8c8ca444477146774fc8f2629aa48390152ee4d725467'
KEY_SHA='5f2316707b631007679de9bb6cad80158d91569a1c59b5da687db041299956b8'
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != '00552a7b306b1d8c99b589bd052bc345e2fecb5d481f32319efe41fb70906e8f' or
            hashlib.sha256(kit).hexdigest() != '3db1b6d0e0f7f9866bf70965da30a2cc61a09a90fe603e11c7a0219e21118edc'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra10_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
