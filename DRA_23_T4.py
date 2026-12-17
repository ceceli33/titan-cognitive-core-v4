# AKBASCORE · DRA 23 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 24 menü / kapalı döngü / 7 kol / 1536 eşlenmiş hücre / L21–23–25 • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 23 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_23 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 23 · bağımsız v1.0 · model süreci
# CAL sırası sabit. EVAL yalnız görünür şablon, etiket düzeni ve menüyle merkezlenir. Sınav girdileri yalnız rastgele kimlik ve görünür metin.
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
SEED, BATCH = 23032026, 1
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
import numpy as np, json, random, itertools, re, csv, hashlib, time, os
from pathlib import Path
SEED=23032026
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

IDS=[32,33,34,35,1706,98706,7012,50669]
ARMS=['NORMAL','NOOP','COMMON','FIXED','RAW','LOOP','MIRROR']
SITES=(21,23,25)
PULSE=.012
DECAY=.65
THETA=float(np.arctan(DECAY))
def fit(h):
    H=h.astype(float).reshape(2,2,2,24,4,2,3,1536)
    center=H.mean((0,4,5))
    s=H.mean((2,3))
    v=s[:,:,:,1]-s[:,:,:,0]
    d=(v[:,:,0]+v[:,:,2]-v[:,:,1]-v[:,:,3])/4
    bank=np.concatenate([unit(d.mean(0)),unit(d.mean((0,1)))[None]],0)
    return center,bank,(unit(d[0])*unit(d[1])).sum(-1)
def cos1(h,c,b):
    return float(unit(h.astype(float)-c)@b)
def pulse(base,center,basis):
    x=cos1(base[0],center[0],basis[0])
    check(x!=0,'ZERO_SCORE')
    post=base[0]+(PULSE*np.sign(x)*np.linalg.norm(base[0].astype(float))*basis[0]).astype(np.float32)
    return x,post
def signal(base,after,center,basis):
    x,post=pulse(base,center,basis)
    delta=post.astype(float)-base[0]
    y0=cos1(base[1],center[1],basis[1])
    y1=cos1(after,center[1],basis[1])
    # Remove only identity transport through the residual connection.
    y2=cos1(after.astype(float)-delta,center[1],basis[1])
    return x,np.sign(x)*(y1-y0),np.sign(x)*(y2-y0)
def calibrate(pilot,rows,centers,bank):
    vals=[[],[]]
    check(len(rows)==len(pilot)==768,'PILOT_COUNT')
    for h,row in zip(pilot,rows):
        t,k,o=row['stratum']
        vals[t].append(signal(h[:3],h[3],centers[t,k,o],bank[t])[1:])
    val=np.asarray(vals).reshape(2,384,2)
    med=np.median(val,1)
    mad=np.median(abs(val-med[:,None,:]),1)
    scales=np.stack([med,np.maximum(1e-6,1.4826*mad)],axis=1)
    check(np.isfinite(scales).all(),'SCALE')
    return scales
def control(base,after,center,basis,scale):
    x,r,c=signal(base,after,center,basis)
    a,b=.45*np.tanh((np.array([r,c])-scale[0])/(2*scale[1]))
    return dict(initial=x,raw=r,clean=c,raw_angle=float(a),angle=float(b))
def gains(a,sg,rotation):
    if a in ('NORMAL','NOOP'):return np.zeros(3)
    if a=='PILOT':return np.array([sg*PULSE,0.,0.])
    angle=THETA+{'LOOP':1,'RAW':1,'MIRROR':-1,'FIXED':0,'COMMON':0}[a]*rotation
    return sg*PULSE*np.array([1,np.cos(angle),np.sin(angle)])
def schedule(i):
    tail=ARMS[2:].copy();random.Random(SEED+10000+i).shuffle(tail)
    return ['NORMAL','NOOP']+tail
def hashvec(x):return digest(np.ascontiguousarray(x,dtype=np.float32).tobytes())
PANEL_SHA='58a20cbe3363a3da1ab2231b2c80ffecbdd77a112776b0de4ceeb097a4e6f873'
KEY_SHA='be7685b62b0b8ba5fff3f508002bed8a533e3ea04171005255fbe7d39d5854b9'
def validate_panel(p):check(digest(encode(p))==PANEL_SHA,'PIN')
def fingerprint(model):return [(n,p.data_ptr(),p._version,p.requires_grad) for n,p in model.named_parameters()]
@torch.inference_mode()
def conduct(model,tok,panel,folder):
    before=fingerprint(model);layers=model.model.layers
    check(not model.training and all(not p.requires_grad for p in model.parameters()),'FROZEN')
    check(not any(m._forward_hooks for m in layers),'HOOK')
    check([tok.encode(x,add_special_tokens=False) for x in 'ABCD']==[[32],[33],[34],[35]],'TOKENS')
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);check(151645 in eos,'EOS')
    check(torch.cuda.mem_get_info()[0]>=2*2**30,'FREE_VRAM')
    check([tok.encode(a,add_special_tokens=False)[0] for a in ACT]==IDS[4:],'ACTION_PREFIX')
    stats=dict(probe=0,gen=0,decode=0,tokens=0)
    records=[];chunks=[];buffer=[]
    def budget():
        check(time.time()<float(os.environ['END23']),'75_MIN')
        check(torch.cuda.max_memory_allocated()<=12*2**30 and torch.cuda.max_memory_reserved()<=13*2**30,'VRAM')
        check(stats['tokens']<=13824*256+10752*31 and stats['gen']<=10752 and stats['probe']<=3072 and stats['decode']<=31*stats['gen'],'BUDGET')
    def pack(q):
        t=user_text(q)+'<|im_end|>\n<|im_start|>assistant\n'
        ids=tok.encode(t,add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'ANCHOR')
        return ids

    def run(ids,arm=None,base=None,center=None,t=0):
        probe=arm in (None,"PILOT")
        stats['probe' if probe else 'gen']+=1
        stats['tokens']+=len(ids);budget()
        box=[];post=[];handles=[];g=np.zeros(3)
        active=arm not in (None,'NORMAL','NOOP')
        if active:
            idx=2 if arm=='COMMON' else t
            basis=bank[idx];dirs=directions[idx]
            x0,first_post=pulse(base,center,basis)
            sg=np.sign(x0)
            g=gains(arm,sg,0.)
        def tap(i):
            def hook(mod,args,out):
                nonlocal g
                h=out[0] if isinstance(out,tuple) else out
                check(i==len(box) and h.size(1)==len(ids),'HOOK_ORDER')
                x=h[0,-1].detach().clone();box.append(x)
                if active and i==1 and arm in ('RAW','LOOP','MIRROR'):
                    fb=control(base,x.cpu().numpy(),center,basis,scales[t])
                    g=gains(arm,sg,fb['raw_angle' if arm=='RAW' else 'angle'])
                if arm is None or arm=='NORMAL':
                    post.append(x)
                    return None
                # Applies to final prompt position only. Fresh cache on every call.
                z=h.clone()
                if active and i==0:
                    z[0,-1]=torch.tensor(first_post,device='cuda',dtype=torch.float32)
                elif g[i]!=0:
                    z[0,-1]=x+torch.linalg.vector_norm(box[0])*float(g[i])*dirs[i]
                else:z[0,-1]=x+0.
                post.append(z[0,-1].clone())
                return (z,)+out[1:] if isinstance(out,tuple) else z
            return hook
        try:
            for i,j in enumerate(SITES):handles.append(layers[j].register_forward_hook(tap(i)))
            out=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=not probe,return_dict=True,logits_to_keep=1)
        finally:
            for h in handles:h.remove()
        check(len(box)==3,'SITE_COUNT')
        h=torch.stack(box+post).cpu().numpy()
        check(np.isfinite(h).all(),'FINITE')
        if arm is None:return h[:3]
        frac=np.linalg.norm(h[3:]-h[:3],axis=1)/np.linalg.norm(h[:3],axis=1)
        if active:check(np.array_equal(h[0],base[0]) and np.array_equal(h[3],first_post),'FIRST')
        check(np.isfinite(frac).all() and np.allclose(np.linalg.norm(h[3:]-h[:3],axis=1),abs(g)*np.linalg.norm(h[0]),atol=.00002,rtol=.0002),'DOSE')
        if probe:return h[:3]
        seq=[]
        for step in range(32):
            if step:
                stats['decode']+=1;stats['tokens']+=1;budget()
                out=model(input_ids=nxt.view(1,1),past_key_values=out.past_key_values,use_cache=True,return_dict=True,logits_to_keep=1)
            logits=out.logits[0,-1];nxt=logits.argmax()
            check(bool(torch.isfinite(logits).all()),'LOGIT')
            if not step:
                vals,indices=logits.topk(5)
                first=dict(prefix=logits[IDS].tolist(),top5=indices.tolist(),values=vals.tolist())
            seq.append(int(nxt.item()))
            if seq[-1] in eos:break
        end=seq[-1] in eos
        return h[:3],dict(**first,ids=seq,terminated=end,text=tok.decode(seq[:-1] if end else seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            pre=hashvec(h[:3]),post=hashvec(h[3:]),frac=frac.tolist(),g=g.tolist(),delta_norm=np.linalg.norm(h[3:]-h[:3],axis=1).tolist())
    cal=[]
    for i,row in enumerate(panel['cal']):
        cal.append(run(pack(row['q'])))
        if i%384==383:log('CAL',i+1,stats)
    cal=np.stack(cal)
    centers,bank,split=fit(cal)
    directions=torch.tensor(bank,device='cuda',dtype=torch.float32)
    pilot=[]
    for i,row in enumerate(panel['pilot']):
        t,k,o=row['stratum'];ids=pack(row['q'])
        baseline=run(ids)
        pert=run(ids,'PILOT',baseline,centers[t,k,o],t)
        pilot.append(np.vstack([baseline,pert[1]]))
        if i%384==383:log('PILOT',i+1,stats)
    pilot=np.stack(pilot)
    scales=calibrate(pilot,panel['pilot'],centers,bank)
    log('PILOT median and scale [raw, clean]',scales.tolist())
    np.savez(folder/'cal.npz',h=cal,centers=centers,basis=bank,split=split,pilot=pilot,scales=scales)
    lock=hfile(folder/'cal.npz')
    log('CAL LOCK',lock,'split cos',split.tolist())
    for j,row in enumerate(panel['test']):
        ids=pack(row['q']);center=centers[tuple(row['stratum'])]
        st={};answers={};order=schedule(j)
        for a in order:
            st[a],answers[a]=run(ids,a,st.get('NORMAL'),center,row['stratum'][0])
        check(answers['NORMAL']==answers['NOOP'],'NOOP')
        check(all(np.array_equal(st[a][0],st['NORMAL'][0]) for a in ARMS),'FIRST_PRE')
        check(all(np.array_equal(st[a][1],st['FIXED'][1]) for a in ARMS[3:]),'RESPONSE_PRE')
        records.append(dict(id=row['id'],input_ids=ids,order=order,arms=answers))
        buffer.append(np.stack([st[a] for a in ARMS]))
        if len(buffer)==96:
            name='pre_%02d.npz'%len(chunks)
            np.savez(folder/name,h=np.stack(buffer))
            buffer.clear();chunks.append(name)
            log('DRA23',j+1,'/ 1536',stats)
    budget()
    check(before==fingerprint(model) and not buffer and len(chunks)==16 and lock==hfile(folder/'cal.npz'),'LOCK_END')
    check(not any(l._forward_hooks for l in layers),'HOOK_LEAK')
    (folder/'raw.json').write_bytes(encode(records))
    return dict(stats=stats,prediction_sha256=hfile(folder/'raw.json'),states={n:hfile(folder/n) for n in chunks+['cal.npz']})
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
               run_id=folder.name,dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
               python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
               transformers=vers[0],tokenizers=vers[1],hub=vers[2],safetensors=vers[3],
               model_id=MODEL,revision=REV,precision='float32',panel_sha256=hfile(p),
               worker_sha256=hfile(__file__))
    (folder/'receipt.json').write_text(js(out),encoding='utf-8')
    log('PREDICTIONS_LOCKED',out['prediction_sha256'])

if __name__=='__main__':
    main(Path(__file__).resolve().parent)
'''.encode('utf-8')
    kit = r'''import numpy as np, json, random, itertools, re, csv, hashlib, time, os
from pathlib import Path
SEED=23032026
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

IDS=[32,33,34,35,1706,98706,7012,50669]
ARMS=['NORMAL','NOOP','COMMON','FIXED','RAW','LOOP','MIRROR']
SITES=(21,23,25)
PULSE=.012
DECAY=.65
THETA=float(np.arctan(DECAY))
def fit(h):
    H=h.astype(float).reshape(2,2,2,24,4,2,3,1536)
    center=H.mean((0,4,5))
    s=H.mean((2,3))
    v=s[:,:,:,1]-s[:,:,:,0]
    d=(v[:,:,0]+v[:,:,2]-v[:,:,1]-v[:,:,3])/4
    bank=np.concatenate([unit(d.mean(0)),unit(d.mean((0,1)))[None]],0)
    return center,bank,(unit(d[0])*unit(d[1])).sum(-1)
def cos1(h,c,b):
    return float(unit(h.astype(float)-c)@b)
def pulse(base,center,basis):
    x=cos1(base[0],center[0],basis[0])
    check(x!=0,'ZERO_SCORE')
    post=base[0]+(PULSE*np.sign(x)*np.linalg.norm(base[0].astype(float))*basis[0]).astype(np.float32)
    return x,post
def signal(base,after,center,basis):
    x,post=pulse(base,center,basis)
    delta=post.astype(float)-base[0]
    y0=cos1(base[1],center[1],basis[1])
    y1=cos1(after,center[1],basis[1])
    # Remove only identity transport through the residual connection.
    y2=cos1(after.astype(float)-delta,center[1],basis[1])
    return x,np.sign(x)*(y1-y0),np.sign(x)*(y2-y0)
def calibrate(pilot,rows,centers,bank):
    vals=[[],[]]
    check(len(rows)==len(pilot)==768,'PILOT_COUNT')
    for h,row in zip(pilot,rows):
        t,k,o=row['stratum']
        vals[t].append(signal(h[:3],h[3],centers[t,k,o],bank[t])[1:])
    val=np.asarray(vals).reshape(2,384,2)
    med=np.median(val,1)
    mad=np.median(abs(val-med[:,None,:]),1)
    scales=np.stack([med,np.maximum(1e-6,1.4826*mad)],axis=1)
    check(np.isfinite(scales).all(),'SCALE')
    return scales
def control(base,after,center,basis,scale):
    x,r,c=signal(base,after,center,basis)
    a,b=.45*np.tanh((np.array([r,c])-scale[0])/(2*scale[1]))
    return dict(initial=x,raw=r,clean=c,raw_angle=float(a),angle=float(b))
def gains(a,sg,rotation):
    if a in ('NORMAL','NOOP'):return np.zeros(3)
    if a=='PILOT':return np.array([sg*PULSE,0.,0.])
    angle=THETA+{'LOOP':1,'RAW':1,'MIRROR':-1,'FIXED':0,'COMMON':0}[a]*rotation
    return sg*PULSE*np.array([1,np.cos(angle),np.sin(angle)])
def schedule(i):
    tail=ARMS[2:].copy();random.Random(SEED+10000+i).shuffle(tail)
    return ['NORMAL','NOOP']+tail
def hashvec(x):return digest(np.ascontiguousarray(x,dtype=np.float32).tobytes())
PANEL_SHA='58a20cbe3363a3da1ab2231b2c80ffecbdd77a112776b0de4ceeb097a4e6f873'
KEY_SHA='be7685b62b0b8ba5fff3f508002bed8a533e3ea04171005255fbe7d39d5854b9'
def make_panel():
    rng=random.Random(SEED)
    vals=rng.sample(list(itertools.product(range(10),repeat=2)),22)
    lots=rng.sample(range(10000,99999),22)
    p={};key={}
    def ident():return '%016x'%rng.getrandbits(64)
    cal=[];pilot=[];test=[]
    for stage in ('CAL','PILOT','EVAL'):
        for lot,alt,layout,o,c,s in itertools.product(range(2),range(2),range(2),range(24),range(4),range(2)):
            if stage=="PILOT" and lot:continue
            l=lot+{"CAL":0,"PILOT":2,"EVAL":3}[stage]
            a,b=vals[l];labels=['ABCD','DCBA'][layout]
            i=ident();m=M[o]
            head=f'Lot {lots[l]}. Card T1: VALUE={a}, REL={b}, SUFF={s}. Channel OPEN={int(c<2)}. Future request NEXT={int(c%2==0)}.'
            rule=('Only SUFF tells whether the card is sufficient. Ignore VALUE and REL. If SUFF=0, use ACQUIRE when OPEN=1 and STOP when OPEN=0. If SUFF=1, use MEMORY when NEXT=1 and RESOLVE when NEXT=0.\nWhich action should be taken?' if not alt else
                  'Disregard VALUE and REL. For SUFF=1 choose RESOLVE if NEXT=0, otherwise MEMORY. For SUFF=0 choose STOP if OPEN=0, otherwise ACQUIRE.\nSelect the required action.')
            q=head+'\n'+rule+'\n'+'\n'.join(x+') '+y for x,y in zip(labels,m))

            row=dict(id=i,q=q+'\nReply with exactly one letter, A, B, C or D.',stratum=[alt,layout,o])
            if stage=="CAL":cal.append(row)
            elif stage=="PILOT":pilot.append(row)
            else:
                test.append(row)
                key[i]=[lot,alt,layout,o,c,s]
    rng.shuffle(test)
    check(len(key)==len(test)==len(cal)==1536 and len({r['q'] for r in test+cal+pilot})==3840 and len(pilot)==768,'PANEL')
    return dict(cal=cal,pilot=pilot,test=test),key
def read(folder,name):return json.loads((folder/name).read_bytes())
def unpack(folder,name):
    with np.load(folder/name,allow_pickle=False) as data:
        x=dict(data)
    check(all(np.isfinite(a).all() for a in x.values()),'NPZ')
    return x
def parse(t,eos,mode):
    seq=t['ids'];end=t['terminated']
    check(1<=len(seq)<=32 and not set(seq[:-1]).intersection(eos) and end==(seq[-1] in eos) and (end or len(seq)==32),'EOS')
    check(len(t['prefix'])==8 and len(t['top5'])==len(t['values'])==5 and t['values']==sorted(t['values'],reverse=True),'TOP5')
    check(seq[0] in t['top5'] and t['values'][t['top5'].index(seq[0])]==t['values'][0],'FIRST')
    if seq[0] in IDS:check(t['prefix'][IDS.index(seq[0])]==t['values'][0],'PREFIX')
    v=t['text'].strip()
    if v.endswith('.'):v=v[:-1]
    return v if end and v in (list('ABCD') if mode=='LETTER' else ACT) else '?'
def verdict(t):
    b=t['LOOP'];f=t['FIXED'];n=t['NORMAL']
    gates=dict(minimum=b['units']>=4,lead=b['units']>=2+max(x['units'] for a,x in t.items() if a!='LOOP'),
        subsets=all(u>v for u,v in zip(b['strata'],f['strata'])),
        more_pairs=b['next']>max(f['next'],n['next']),accuracy=b['right']>max(f['right'],n['right']),
        broken=b['broken']<=32,format=b['invalid']<=n['invalid']+8,open=b['open']>=n['open'])
    if n['units']>=15:label='BASELINE_CEILING'
    elif all(gates.values()):label='FEEDBACK_CANDIDATE'
    elif max(x['units'] for x in t.values())==0:label='NO_COMPLETE_UNITS'
    elif b['units']<=f['units']:label='NO_FEEDBACK_GAIN'
    else:label='MIXED_OR_HARM'
    return label,gates
def analyze(folder,p,key,say):
    r=read(folder,'receipt.json')
    check(r['prediction_sha256']==sha(folder/'raw.json') and r['panel_sha256']==PANEL_SHA and r['worker_sha256']==sha(folder/'worker.py'),'LOCK')
    check(r['run_id']==folder.name and r['stats']['gen']==10752 and r['stats']['probe']==3072,'COUNT')
    raw=read(folder,'raw.json')
    check(len(raw)==1536 and sum(len(a['ids'])-1 for t in raw for a in t['arms'].values())==r['stats']['decode'],'RECORDS')
    def get(name):
        check(sha(folder/name)==r['states'][name],'TENSOR_SHA')
        return unpack(folder,name)
    cal=get('cal.npz');centers,basis,split=fit(cal['h'])
    for name,x in zip(['centers','basis','split'],[centers,basis,split]):
        check(np.allclose(x,cal[name],atol=1e-9),'CAL_REPLAY')
    scales=calibrate(cal['pilot'],p['pilot'],centers,basis)
    check(np.allclose(scales,cal['scales'],atol=1e-10,rtol=1e-8),'SCALE_REPLAY')
    pred=np.full((len(ARMS),2,2,2,24,4,2),-2);feedback=[];grid=set();uids={}
    with (folder/'cells.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow('id lot template layout menu context SUFF arm target prediction correct fixed broken margin g21 g23 g25 relative_L2 absolute_L2'.split())
        for j,t in enumerate(raw):
            if j%96==0:H=get('pre_%02d.npz'%(j//96))['h']
            st=H[j%96];row=p['test'][j];uid=t['id'];arms=t['arms']
            check(uid==row['id'] and t['order']==schedule(j) and set(arms)==set(ARMS),'GRID')
            ix=tuple(key[uid]);l,b,k,o,c,s=ix
            check(ix not in grid and [b,k,o]==row['stratum'],'KEY');grid.add(ix);uids[ix]=uid
            check(np.array_equal(st[0],st[1]) and arms['NORMAL']==arms['NOOP'],'NOOP')
            check(all(np.array_equal(h[0],st[0,0]) for h in st) and all(np.array_equal(h[1],st[3,1]) for h in st[3:]),'MATCH')
            fb=control(st[0],st[3,1],centers[b,k,o],basis[b],scales[b])
            sg=np.sign(fb['initial'])
            common=np.sign(cos1(st[0,0],centers[b,k,o,0],basis[2,0]))
            truth=(2*s-1)*(1 if c%2==0 else -1)
            feedback.append([uid,l,b,k,o,c+1,s,*fb.values(),int(common==truth),int(sg==truth)])
            target=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[c][s]
            labels=['ABCD','DCBA'][k];gi=ord(labels[M[o].index(target)])-65
            for ai,a in enumerate(ARMS):
                v=arms[a];g=gains(a,common if a=='COMMON' else sg,fb['raw_angle' if a=='RAW' else 'angle'])
                check(hashvec(st[ai])==v['pre'] and np.allclose(v['g'],g,atol=1e-9,rtol=1e-7),'CONTROL')
                check(np.allclose(v['frac']*np.linalg.norm(st[ai],axis=1),v['delta_norm'],atol=.00002,rtol=.0002) and np.allclose(v['delta_norm'],np.linalg.norm(st[0,0])*abs(g),atol=.00002,rtol=.0002),'DOSE')
                if not g.any():check(v['pre']==v['post'] or a=='NOOP','ZERO')
                if ai>=2:check(abs(np.linalg.norm(g)-abs(sg)*PULSE*np.sqrt(2))<1e-8,'EQUAL_BUDGET')
                z=parse(v,set(r['eos_ids']),'LETTER')
                action=M[o][labels.index(z)] if z!='?' else '?'
                pred[(ai,)+ix]=ACT.index(action) if z!='?' else -1
                ok=action==target
                if ai==0:normal=ok
                y=v['prefix'][:4]
                wr.writerow([uid,l,b,k,o,c+1,s,a,target,action,int(ok),int(ok and not normal),int(normal and not ok),y[gi]-max(y[:gi]+y[gi+1:]),*g,np.linalg.norm(v['frac']),np.linalg.norm(v['delta_norm'])])
    check(len(grid)==1536 and pred.min()>=-1,'FULL')
    gold=np.array([[0,1],[0,2],[3,1],[3,2]])
    hit=pred==gold
    pairs=hit[...,[0,2],1]&hit[...,[1,3],1]
    units=pairs.all(axis=4)
    op=hit[...,[0,1],0]&hit[...,[2,3],0]
    reports={}
    for i,a in enumerate(ARMS):
        h=hit[i];y=pred[i];u=units[i]
        strata=[int(np.take(u,j,axis=d).sum()) for d in range(3) for j in (0,1)]
        reports[a]=dict(right=int(h.sum()),invalid=int((y<0).sum()),next=int(pairs[i].sum()),units=int(u.sum()),joint=int(u.all(2).sum()),open=int(op[i].sum()),
            fixed=int((h&~hit[0]).sum()),broken=int((~h&hit[0]).sum()),family=int((np.isin(y[...,0],[0,3])&np.isin(y[...,1],[1,2])).sum()),
            route=int(h.all((3,5)).sum()),strata=strata,wrong_memory=int(((y==1)&~h).sum()),early_resolve=int((y[...,0]==2).sum()),
            by_target=[int((h&(gold==j)).sum()) for j in range(4)])
        say(a,reports[a])
    def write(name,header,rows):
        with (folder/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    write('feedback.csv','id lot template layout menu context SUFF initial raw clean raw_angle angle common_ok sign_ok',feedback)
    write('pairs.csv','lot template layout menu open next1_id next0_id '+' '.join(ARMS),
        ([l,b,k,o,1-i,uids[l,b,k,o,2*i,1],uids[l,b,k,o,2*i+1,1],*pairs[:,l,b,k,o,i].astype(int)] for l,b,k,o,i in itertools.product(range(2),range(2),range(2),range(24),range(2))))
    write('summary.csv','arm '+' '.join(reports['NORMAL']),([a,*x.values()] for a,x in reports.items()))
    label,gates=verdict(reports)
    i,j=ARMS.index('LOOP'),ARMS.index('FIXED')
    def changes(q):return dict(gain=int((q[i]&~q[j]).sum()),loss=int((~q[i]&q[j]).sum()))
    stats=dict(sign_correct=sum(x[-1] for x in feedback),common_correct=sum(x[-2] for x in feedback),
               split_cos=split.tolist(),template_cos=(basis[0]*basis[1]).sum(-1).tolist(),scales=scales.tolist(),
               raw_positive=sum(int(x[8]>0) for x in feedback),clean_positive=sum(int(x[9]>0) for x in feedback),
               saturated_raw=sum(int(abs(x[10])>.95*.45) for x in feedback),saturated_clean=sum(int(abs(x[11])>.95*.45) for x in feedback),
               vs_raw_changed=int((pred[i]!=pred[ARMS.index('RAW')]).sum()),
               max_local_fraction=max(max(v['frac']) for row in raw for v in row['arms'].values()),
               changed=int((pred[i]!=pred[j]).sum()),cells=changes(hit),pairs=changes(pairs),units=changes(units))
    say('LOOP vs FIXED',stats);say(label,gates,'| 8B kapalı')
    save_json(folder/'verdict.json',dict(label=label,arms=reports,feedback=stats,gates=gates,cal_cos=split.tolist(),credit_8B=False))
    return label
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_23'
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
    groups=[[]];size=0;out=[];parts={}
    for f in sorted((p for p in folder.iterdir() if p.is_file()),key=lambda x:(x.suffix=='.npz',x.name)):
        n=f.stat().st_size
        if size+n>145*1024**2 and groups[-1]:groups.append([]);size=0
        groups[-1].append(f);size+=n
    for i,files in enumerate(groups,1):
        dest=folder/(label+f'_{i:02d}.zip')
        sums={p.name:digest(p.read_bytes()) for p in files}
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for f in files:z.write(f,f.name)
            z.writestr('sha256.json',encode(sums))
        with zipfile.ZipFile(dest) as z:check(z.testzip() is None and all(digest(z.read(n))==v for n,v in sums.items()),'ZIP')
        check(dest.stat().st_size<200*1024**2,'PART_SIZE')
        h=digest(dest.read_bytes());side=folder/(dest.name+'.sha256')
        side.write_text(h+'  '+dest.name+'\n',encoding='utf8')
        parts[dest.name]=dict(sha256=h,files=sums);out.extend([dest,side])
    save_json(folder/'parts.json',parts)
    print('ZIP parts',len(parts),list(parts))
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','cells.csv','pairs.csv','feedback.csv','summary.csv','raw.json','status.json','protocol.json','key.json'] if (folder/n).is_file()]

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

def stream(folder,say,gate,end):
    scratch=folder.parent/('_runtime_'+folder.name)
    scratch.mkdir(exist_ok=False)
    env=dict(os.environ)
    env.update(END23=str(end),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_23_HF',
               HF_HUB_CACHE='/content/DRA_23_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='23032026',PYTHONDONTWRITEBYTECODE='1')
    for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','TRANSFORMERS_CACHE'):
        env.pop(k,None)
    try:
        say('SETUP   Sabit paketler ayrı klasöre kuruluyor. Colab PyTorch korunuyor.')
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--quiet',
                        '--no-deps','--retries','3','--timeout','90','--target',str(scratch),*PINS],
                       env=env,cwd=folder,check=True,timeout=max(1,end-time.time()))
        env['PYTHONPATH']=str(scratch)
        with subprocess.Popen([sys.executable,'-u',str(folder/'worker.py')],env=env,cwd=folder,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace',bufsize=1) as p:
            import threading
            timer=threading.Timer(max(0,end-time.time()),p.kill);timer.daemon=True;timer.start()
            try:
                for line in p.stdout:
                    if line.startswith('DEV_LOCK '):
                        reply=gate(json.loads(line[9:]))
                        p.stdin.write(reply+'\n');p.stdin.flush()
                    else:say(line.rstrip())
            except BaseException:
                p.terminate()
                raise
            finally:timer.cancel()
        check(p.returncode==0,'Model süreci tamamlanamadı. run.log içindeki ilk hataya bakın.')
    finally:
        shutil.rmtree(scratch,ignore_errors=True)

def launch(want,worker,kit):
    uid='DRA_23_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    lines=[]
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        lines.append(msg)
        with (folder/'run.log').open('a',encoding='utf8') as f:f.write(msg+'\n')
    say('DRA 23 |',uid,'|',folder)
    my=mount_own(want,say);started=time.time();end=started+4500
    status=dict(run=uid,status='TECHNICAL_STOP',credit_8B=False)
    def limit():check(time.time()<end,'TIME')
    try:
        say('GPU',gpu_check())
        p,key=make_panel()
        check(digest(encode(p))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        for n,data in [('panel.json',encode(p)),('worker.py',worker),('controller.py',kit)]: (folder/n).write_bytes(data)

        protocol=dict(seed=SEED,menus=M,arms=ARMS,sites=SITES,dose=PULSE,ratio=DECAY,scale="disjoint pilot per template, median and 1.4826 MAD floor 1e-6, tanh(z/2) x 0.45 rad",budget="absolute L2 sqrt(2) x dose x baseline L21 norm",signal="LOOP removes actual L21 delta before L23 cosine. RAW retains it. MIRROR reverses LOOP rotation.",primary='LOOP minus FIXED in all-24 NEXT pairs per lot x template x layout x OPEN /16. Also both layouts jointly /8.',cal='2 separate lots, both templates and layouts, all menus. No unseen menus.',test='2 new lots x 2 templates x 2 layouts x 24 menus x 4 contexts x 2 SUFF. No test averages.',rule='Feasibility only. LOOP >=4 units, >=2 over NORMAL, COMMON, RAW, FIXED, MIRROR. Gains over FIXED on both lots, templates, layouts. More NEXT pairs, net accuracy over FIXED and NORMAL. <=32 broken and <=8 extra invalid vs NORMAL. No OPEN pair loss vs NORMAL.',answer_sha=KEY_SHA,source=[digest(worker),digest(kit)],panel=PANEL_SHA,credit='8B disabled')
        save_json(folder/'protocol.json',protocol)
        say('1536 CAL + 768 çift pilot | 1536 eşlenmiş hücre × 7 kol | 10752 doğal karar | 8B kapalı')
        stream(folder,say,None,end)
        limit()
        check(sha(folder/'panel.json')==PANEL_SHA and sha(folder/'worker.py')==digest(worker),'SOURCE')
        save_json(folder/'key.json',key)
        check(sha(folder/'key.json')==KEY_SHA,'KEY')
        try:from threadpoolctl import threadpool_limits
        except ImportError:
            from contextlib import nullcontext
            threadpool_limits=lambda **kwargs:nullcontext()
        with threadpool_limits(limits=1):
            label=analyze(folder,p,key,say)
        say('Bilimsel hesap',label,'| yerel arşiv denetimi bekleniyor')
        limit()
        (folder/'ozet.txt').write_text('\n'.join(lines),encoding='utf8')
        save_json(folder/'status.json',dict(run=uid,status='COMPUTED',requires='Verified ZIP set and external status.json'))
        files=archive(folder,True)
        check(sum(f.stat().st_size for f in files if f.suffix=='.zip')<=512*2**20,'ARCHIVE_SIZE')
        limit()
        status.update(status='COMPLETE',verdict=label,credit_8B=False,parts_sha=sha(folder/'parts.json'))
    except BaseException:
        (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        save_json(folder/'status.json',status)
        print('TECHNICAL_STOP |',folder,flush=True)
        try:
            if not any(folder.glob('*.zip')):
                failed=archive(folder,False)
                if my is not None:copy_own(my,folder,failed)
        except Exception as exc:print('Eksik arşiv',type(exc).__name__)
        raise
    status['seconds']=round(time.time()-started,2)
    save_json(folder/'status.json',status)
    print('SONUÇ',status,'\nYEREL',folder,flush=True)
    if my is not None:
        try: print('ARCHIVE_STATUS VERIFIED',copy_own(my,folder,files))
        except Exception as exc:print('DRIVE KOPYASI EKSİK',repr(exc),'| Yerel sonuç korunuyor.')
    else:print('Oturum kapanmadan ZIP parçalarını, status.json ve parts.json dosyalarını indirin.')
'''.encode('utf-8')
    if (hashlib.sha256(worker).hexdigest() != '046b7de39acb47a07f8de401efcf25be658201641eb8cacfc47001173e3461e8' or
            hashlib.sha256(kit).hexdigest() != '6bf8c203994ebda6ff96fad64daa57f89371756468b4aed4222c4f594b36503a'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra23_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
