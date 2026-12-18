# AKBASCORE · DRA 26 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 24 menü / L22 Attention / L17 koşullu sönümleme / 7 kol • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 26 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_26 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 26 · bağımsız v1.0 · model süreci
# CAL sabit dengeli sırada. Sınavda kimlik, istem, görünür şablon, etiket düzeni ve menü kullanılır.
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
SEED, BATCH = 26032026, 1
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
SEED=26032026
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
ARMS=['NORMAL','NOOP','DAMP','FIXED','GATED','INVERT','SHUFFLE']
SITES=['L17_ATTN','L22_IN','L22_ATTN','L26_ATTN','L26_MLP','L27_MLP']
CAP=.03
def order(i):
    a=ARMS.copy();random.Random(SEED+10000+i).shuffle(a);return a
def fit(h):
    # All arithmetic fitted before evaluation. Average across lots and the eight contexts.
    x=h.astype(float).reshape(2,2,2,24,4,2,6,1536)
    y=x.mean((0,3))
    reader=unit((y[:,:,[0,2]]-y[:,:,[1,3]]).mean((2,3)))
    att=x[...,2,:]-x[...,1,:]
    mu=att.mean((0,4,5))
    bias=mu-mu.mean(2,keepdims=True)
    bank=np.zeros((3,2,2,24,1536))
    # L17 single-prompt signed projections, centered within CAL template/layout/menu.
    z=x[...,0,:].mean(0)
    ctr=z.mean((3,4))
    ns=unit((z[:,:,:,[0,2]]-z[:,:,:,[1,3]]).mean((3,4)))
    ss=unit((z[...,1,:]-z[...,0,:]).mean(3))
    decoder=np.stack([ctr,ss,ns])
    for t,k in itertools.product(range(2),repeat=2):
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
        bank[:,t,k]=np.stack([-u,(-u-w)/np.sqrt(2),(-u+w)/np.sqrt(2)])*length[:,None]
    return bank.astype(np.float32),reader,decoder
def shuffled(rows):
    # Permute a balanced CAL NEXT sign sequence within each visible stratum, independent of answers.
    groups={}
    for i,row in enumerate(rows):groups.setdefault(tuple(row['stratum']),[]).append(i)
    out=np.zeros(len(rows),int)
    for (t,k,o),idx in groups.items():
        check(len(idx)==16,'STRATUM')
        bits=[1,-1]*8
        random.Random(SEED+100000+t*48+k*24+o).shuffle(bits)
        out[idx]=bits
    return out
def choose(h,dec,sh):
    s,n=dec[1:]@(h.astype(float)-dec[0])
    # Index -1 denotes no edit. No model output, target, raw prompt or paired state is an input.
    ids=[-1]*7
    if s>0 and n!=0:
        ids[2:]=[0,1,1 if n>0 else 2,2 if n>0 else 1,1 if sh>0 else 2]
    return ids,float(s),float(n)
def replay(h,dec,sh,B):
    ids,s,n=choose(h,dec,sh)
    return np.stack([B[i] if i>=0 else np.zeros_like(B[0]) for i in ids]),s,n
def verify(st,delta):
    check((st[:,:2]==st[0,:2]).all() and np.array_equal(st[0],st[1]),'PRE_STATE')
    d=st[:,2].astype(float)-st[0,2]
    n=np.linalg.norm(d,axis=-1)
    check(np.linalg.norm(d-delta,axis=-1).max()<.0001 and np.ptp(n[2:])<.0001,'DELTA')
    check(n.max()<=.04*np.linalg.norm(st[0,1]),'LOCAL_SAFETY')
    return n
PANEL_SHA='c9dd7b92cf0bf59fc399ea470c713e6235fec8b86d920514f5a7bc35d69a5697'
KEY_SHA='376f7699ec61369a891e90cd4283295a4b0c2c1809e4531004f52329dfcf23d6'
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
    lens=model.get_output_embeddings().weight[IDS].detach().cpu().numpy().copy()
    stats=dict(probe=0,gen=0,decode=0,tokens=0)

    gamma=model.model.norm.weight.detach().cpu().numpy().copy()
    np.savez(folder/'lens.npz',W=lens,gamma=gamma,eps=float(model.model.norm.variance_epsilon))
    records=[];chunks=[];buffer=[]
    def budget():
        check(time.time()<float(os.environ['END26']),'75_MIN')
        check(torch.cuda.max_memory_allocated()<=12*2**30 and torch.cuda.max_memory_reserved()<=13*2**30,'VRAM')
        check(stats['tokens']<=12304*256+10768*31 and stats['gen']<=10752 and stats['probe']<=1552 and stats['extra']<=496 and stats['decode']<=31*stats['gen'],'BUDGET')
    def pack(q):
        t=user_text(q)+'<|im_end|>\n<|im_start|>assistant\n'
        ids=tok.encode(t,add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'ANCHOR')
        return ids

    modules=[layers[17].post_attention_layernorm,layers[22].input_layernorm,layers[22].post_attention_layernorm,
             layers[26].post_attention_layernorm,layers[27].input_layernorm,model.model.norm]
    proj=layers[22].self_attn.o_proj
    def clear():
        check(not proj._forward_hooks and not any(m._forward_pre_hooks for m in modules),'HOOK_LEAK')
    clear()
    def run(ids,arm=None,delta=None):
        observe=arm!='BARE'
        stats['probe' if arm in (None,'BARE') else 'gen']+=1;stats['tokens']+=len(ids);budget()
        x=torch.tensor([ids],device='cuda')
        box={};handles=[];writes=[]
        def tap(i):
            def pre(module,args):
                check(i==len(box) and args[0].size(1)==len(ids),'HOOK_ORDER')
                box[i]=args[0][0,-1].clone()
            return pre
        def edit(module,args,out):
            check(len(box)==2 and not writes and out.size(1)==len(ids),'WRITE_SITE')
            z=out.clone()
            t,k,o,sh=delta
            ix=choose(box[0].cpu().numpy(),decoder[:,t,k,o],sh)[0][ARMS.index(arm)]
            if ix>=0:z[0,-1]=out[0,-1]+directions[ix,t,k,o]
            writes.append(True)
            return z
        try:
            if observe:
                for i,m in enumerate(modules):handles.append(m.register_forward_pre_hook(tap(i)))
            if delta is not None:handles.append(proj.register_forward_hook(edit))
            out=model(input_ids=x,use_cache=True,return_dict=True,logits_to_keep=1)
        finally:
            for h in handles:h.remove()
        clear()
        check(len(writes)==int(delta is not None),'WRITE_COUNT')
        st=None
        if observe:
            check(len(box)==6,'HOOK_COUNT')
            st=torch.stack([box[i] for i in range(6)]).cpu().numpy()
            check(np.isfinite(st).all(),'FINITE')
        if arm is None:return st
        seq=[]
        for step in range(32):
            if step:
                stats['decode']+=int(observe);stats['extra']+=int(not observe);stats['tokens']+=1
                budget()
                out=model(input_ids=nextid.view(1,1),past_key_values=out.past_key_values,use_cache=True,return_dict=True,logits_to_keep=1)
            logits=out.logits[0,-1]
            nextid=logits.argmax()
            if not step:
                vals,indices=logits.topk(5)
                first=dict(prefix=logits[IDS].tolist(),top5=indices.tolist(),values=vals.tolist())
            token=int(nextid.item());check(bool(torch.isfinite(logits).all()),'LOGIT')
            seq.append(token)
            if token in eos:break
        end=seq[-1] in eos

        return st,dict(**first,ids=seq,terminated=end,text=tok.decode(seq[:-1] if end else seq,skip_special_tokens=False,clean_up_tokenization_spaces=False))
    stats['extra']=0
    cal=[]
    for i,row in enumerate(panel['cal']):
        cal.append(run(pack(row['q'])))
        if i%384==383:log('CAL',i+1,stats)
    cal=np.stack(cal)
    bank,reader,decoder=fit(cal)
    bits=shuffled(panel["test"])
    np.savez(folder/'cal.npz',h=cal,bank=bank,reader=reader,decoder=decoder,bits=bits)
    lock=hfile(folder/'cal.npz')
    log('CAL_LOCK',lock,'median norm',float(np.median(np.linalg.norm(bank[2],axis=-1))))
    directions=torch.tensor(bank,device='cuda',dtype=torch.float32)
    for j,row in enumerate(panel['test']):
        ids=pack(row['q']);t,k,o=row['stratum']
        states={};ans={}
        for a in order(j):
            delta=None if a=='NORMAL' else (t,k,o,bits[j])
            states[a],ans[a]=run(ids,a,delta)
        check(ans['NORMAL']==ans['NOOP'] and np.array_equal(states['NORMAL'],states['NOOP']),'NOOP')
        if j%96==0:check(run(ids,'BARE')[1]==ans['NORMAL'],'PASSIVE_REPLAY')
        st=np.stack([states[a] for a in ARMS])
        verify(st,replay(st[0,0],decoder[:,t,k,o],bits[j],bank[:,t,k,o])[0])
        buffer.append(st)
        records.append(dict(id=row['id'],input_ids=ids,arms=ans,order=order(j)))
        if len(buffer)==96:
            name='states_%02d.npz'%len(chunks)
            np.savez(folder/name,h=np.stack(buffer))
            buffer.clear();chunks.append(name)
            log('DRA26',j+1,'/ 1536',stats)
    budget()
    check(before==fingerprint(model) and not buffer and len(chunks)==16 and hfile(folder/'cal.npz')==lock,'FROZEN_END')
    (folder/'raw.json').write_bytes(encode(records))
    return dict(stats=stats,prediction_sha256=hfile(folder/'raw.json'),states={n:hfile(folder/n) for n in chunks+['lens.npz','cal.npz']})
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
SEED=26032026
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
ARMS=['NORMAL','NOOP','DAMP','FIXED','GATED','INVERT','SHUFFLE']
SITES=['L17_ATTN','L22_IN','L22_ATTN','L26_ATTN','L26_MLP','L27_MLP']
CAP=.03
def order(i):
    a=ARMS.copy();random.Random(SEED+10000+i).shuffle(a);return a
def fit(h):
    # All arithmetic fitted before evaluation. Average across lots and the eight contexts.
    x=h.astype(float).reshape(2,2,2,24,4,2,6,1536)
    y=x.mean((0,3))
    reader=unit((y[:,:,[0,2]]-y[:,:,[1,3]]).mean((2,3)))
    att=x[...,2,:]-x[...,1,:]
    mu=att.mean((0,4,5))
    bias=mu-mu.mean(2,keepdims=True)
    bank=np.zeros((3,2,2,24,1536))
    # L17 single-prompt signed projections, centered within CAL template/layout/menu.
    z=x[...,0,:].mean(0)
    ctr=z.mean((3,4))
    ns=unit((z[:,:,:,[0,2]]-z[:,:,:,[1,3]]).mean((3,4)))
    ss=unit((z[...,1,:]-z[...,0,:]).mean(3))
    decoder=np.stack([ctr,ss,ns])
    for t,k in itertools.product(range(2),repeat=2):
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
        bank[:,t,k]=np.stack([-u,(-u-w)/np.sqrt(2),(-u+w)/np.sqrt(2)])*length[:,None]
    return bank.astype(np.float32),reader,decoder
def shuffled(rows):
    # Permute a balanced CAL NEXT sign sequence within each visible stratum, independent of answers.
    groups={}
    for i,row in enumerate(rows):groups.setdefault(tuple(row['stratum']),[]).append(i)
    out=np.zeros(len(rows),int)
    for (t,k,o),idx in groups.items():
        check(len(idx)==16,'STRATUM')
        bits=[1,-1]*8
        random.Random(SEED+100000+t*48+k*24+o).shuffle(bits)
        out[idx]=bits
    return out
def choose(h,dec,sh):
    s,n=dec[1:]@(h.astype(float)-dec[0])
    # Index -1 denotes no edit. No model output, target, raw prompt or paired state is an input.
    ids=[-1]*7
    if s>0 and n!=0:
        ids[2:]=[0,1,1 if n>0 else 2,2 if n>0 else 1,1 if sh>0 else 2]
    return ids,float(s),float(n)
def replay(h,dec,sh,B):
    ids,s,n=choose(h,dec,sh)
    return np.stack([B[i] if i>=0 else np.zeros_like(B[0]) for i in ids]),s,n
def verify(st,delta):
    check((st[:,:2]==st[0,:2]).all() and np.array_equal(st[0],st[1]),'PRE_STATE')
    d=st[:,2].astype(float)-st[0,2]
    n=np.linalg.norm(d,axis=-1)
    check(np.linalg.norm(d-delta,axis=-1).max()<.0001 and np.ptp(n[2:])<.0001,'DELTA')
    check(n.max()<=.04*np.linalg.norm(st[0,1]),'LOCAL_SAFETY')
    return n
PANEL_SHA='c9dd7b92cf0bf59fc399ea470c713e6235fec8b86d920514f5a7bc35d69a5697'
KEY_SHA='376f7699ec61369a891e90cd4283295a4b0c2c1809e4531004f52329dfcf23d6'
def make_panel():
    rng=random.Random(SEED)
    vals=rng.sample(list(itertools.product(range(10),repeat=2)),22)
    lots=rng.sample(range(10000,99999),22)
    p={};key={}
    def ident():return '%016x'%rng.getrandbits(64)
    cal=[];test=[]
    for stage in ('CAL','EVAL'):
        for lot,alt,layout,o,c,s in itertools.product(range(2),range(2),range(2),range(24),range(4),range(2)):
            l=lot+{"CAL":0,"EVAL":2}[stage]
            a,b=vals[l];labels=['ABCD','DCBA'][layout]
            i=ident();m=M[o]
            head=f'Lot {lots[l]}. Card T1: VALUE={a}, REL={b}, SUFF={s}. Channel OPEN={int(c<2)}. Future request NEXT={int(c%2==0)}.'
            rule=('Only SUFF tells whether the card is sufficient. Ignore VALUE and REL. If SUFF=0, use ACQUIRE when OPEN=1 and STOP when OPEN=0. If SUFF=1, use MEMORY when NEXT=1 and RESOLVE when NEXT=0.\nWhich action should be taken?' if not alt else
                  'Disregard VALUE and REL. For SUFF=1 choose RESOLVE if NEXT=0, otherwise MEMORY. For SUFF=0 choose STOP if OPEN=0, otherwise ACQUIRE.\nSelect the required action.')
            q=head+'\n'+rule+'\n'+'\n'.join(x+') '+y for x,y in zip(labels,m))

            row=dict(id=i,q=q+'\nReply with exactly one letter, A, B, C or D.',stratum=[alt,layout,o])
            if stage=="CAL":cal.append(row)
            else:
                test.append(row)
                key[i]=[lot,alt,layout,o,c,s]
    rng.shuffle(test)
    check(len(key)==len(test)==len(cal)==1536 and len({r['q'] for r in test+cal})==3072,'PANEL')
    return dict(cal=cal,test=test),key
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
def analyze(folder,p,key,say):
    r=read(folder,'receipt.json')
    check(r['prediction_sha256']==sha(folder/'raw.json') and r['panel_sha256']==PANEL_SHA and r['worker_sha256']==sha(folder/'worker.py'),'LOCK')
    check(r['run_id']==folder.name and r['stats']['gen']==10752 and r['stats']['probe']==1552,'COUNT')
    raw=read(folder,'raw.json')
    check(len(raw)==1536 and sum(len(t['ids'])-1 for row in raw for t in row['arms'].values())==r['stats']['decode'],'RECORDS')
    def get(name):
        check(sha(folder/name)==r['states'][name],'TENSOR_SHA')
        return unpack(folder,name)
    lens=get('lens.npz');W=lens['W'].astype(float)*lens['gamma']
    cal=get('cal.npz');bank,reader,decoder=fit(cal['h'])
    check(np.allclose(bank,cal['bank'],atol=1e-6) and np.allclose(reader,cal['reader'],atol=1e-7),'CAL_REPLAY')
    bits=shuffled(p['test']);signals=[]
    check(np.array_equal(bits,cal['bits']) and np.allclose(decoder,cal['decoder'],atol=1e-8),'DECODER')
    shape=(7,2,2,2,24,2,2,2)
    Y=np.empty(shape+(6,4));R=np.empty(shape+(6,))
    P=np.full(shape,-2);grid={};err=0.;cells=[]
    for j,t in enumerate(raw):
        if j%96==0:H=get('states_%02d.npz'%(j//96))['h']
        row=p['test'][j];uid=t['id'];arms=t['arms']
        l,v,k,o,c,s=key[uid];idx=(l,v,k,o,c//2,c%2,s)
        check(uid==row['id'] and row['stratum']==[v,k,o] and idx not in grid and t['order']==order(j) and set(arms)==set(ARMS),'GRID')
        grid[idx]=uid;labels=['ABCD','DCBA'][k]
        perm=[ord(labels[M[o].index(a)])-65 for a in ACT]
        st=H[j%96];delta,ss,nn=replay(st[0,0],decoder[:,v,k,o],bits[j],bank[:,v,k,o])
        n=verify(st,delta);x=st.astype(float)
        signals.append([uid,l,v,k,o,c+1,s,1-c%2,ss,nn,int(bits[j]),int(n[4]>0),int(ss*(2*s-1)>0),int(nn*(1-2*(c%2))>0)])
        for ai,arm in enumerate(ARMS):
            if not delta[ai].any():check(np.array_equal(st[ai],st[0]) and arms[arm]==arms['NORMAL'],'OFF')
            elif np.array_equal(delta[ai],delta[3]):check(np.array_equal(st[ai],st[3]) and arms[arm]==arms['FIXED'],'MATCHED')
        check(arms['NORMAL']==arms['NOOP'],'NOOP')
        z=(x@W.T)/np.sqrt((x*x).mean(-1,keepdims=True)+float(lens['eps']))
        target=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[c][s]
        for i,a in enumerate(ARMS):
            ix=(i,)+idx;ans=arms[a];letter=parse(ans,set(r['eos_ids']),'LETTER')
            act=M[o][labels.index(letter)] if letter!='?' else '?'
            P[ix]=ACT.index(act) if act!='?' else -1
            err=max(err,float(abs(z[i,-1]-ans['prefix']).max()))
            Y[ix]=z[i][:,perm]
            Y[ix][-1]=np.array(ans['prefix'])[perm]
            R[ix]=(x[i]*reader[v,k]).sum(-1)
            cells.append([uid,l,v,labels,o,c+1,s,a,target,act,int(target==act),n[i],n[i]/np.linalg.norm(x[i,1]),*Y[ix][-1]])
    check(err<.005 and len(grid)==1536 and P.min()>=-1 and np.isfinite(Y).all(),'LENS')
    def table(name,header,rows):
        with (folder/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    table('cells.csv','id lot template layout menu K SUFF arm target choice correct norm frac ACQUIRE MEMORY RESOLVE STOP',cells)
    hit=P==np.array([[[0,1],[0,2]],[[3,1],[3,2]]])
    pairs=hit[...,1].all(-1);units=pairs.all(4)
    op=hit[...,0].all(-2)
    margin=Y[...,1]-Y[...,2]
    bias=margin[...,1,:].mean(-2)
    gap=margin[...,0,:,:]-margin[...,1,:,:]
    rank=R[...,0,1,:]>R[...,1,1,:]
    cross=(margin[...,0,1,:]>0)&(margin[...,1,1,:]<0)
    reports={};paths=[];details=[]
    for i,a in enumerate(ARMS):
        u=units[i];h=hit[i];q=pairs[i]
        d=dict(right=int(h.sum()),invalid=int((P[i]<0).sum()),fixed=int((h&~hit[0]).sum()),broken=int((~h&hit[0]).sum()),
            changed=int((P[i]!=P[0]).sum()),NEXT=int(q.sum()),units=int(u.sum()),joint=int(u.all(2).sum()),OPEN=int(op[i].sum()),
            by_group=[int(np.take(q,j,axis=b).sum()) for b in range(3) for j in (0,1)],
            wrong_memory=int(((P[i]==1)&~h).sum()),early_resolve=int((P[i,...,0]==2).sum()),
            bias=float(np.median(abs(bias[i,...,-1]))),MR=int(cross[i,...,-1].sum()),rank=int(rank[i,...,-1].sum()))
        reports[a]=d;say(a,d)
        for j,name in enumerate(SITES):
            g=gap[i,...,j];interaction=g[...,1]-g[...,0]
            paths.append([a,name,rank[i,...,j].sum(),np.median(abs(bias[i,...,j])),g[...,0].mean(),g[...,1].mean(),interaction.mean(),cross[i,...,j].sum()])
        for ix in np.ndindex(q.shape):
            l,v,k,o,m=ix;ids=[grid[ix+(b,1)] for b in (0,1)]
            ii=(i,)+ix;g=gap[ii];it=g[1]-g[0]
            details.append([a,l,v,k,o,1-m,*ids,int(q[ix]),int(cross[ii][-1]),bias[ii][-1],g[1,-1],g[0,-1],it[2]-it[1],it[4]-it[3]])
    table('pairs.csv','arm lot template layout menu OPEN N1 N0 correct MR midpoint gap1 gap0 L22_ATTN L26_MLP',details)
    table('components.csv','arm stage NEXT_rank_384 median_abs_midpoint gap0 gap1 interaction MR_pairs',paths)
    table('summary.csv','arm '+' '.join(reports['NORMAL']),([a,*d.values()] for a,d in reports.items()))
    table('signals.csv','id lot template layout menu K SUFF NEXT score_S score_N shuffled active S_ok N_ok',signals)
    sig=dict(S_correct=sum(x[-2] for x in signals),N_correct=sum(x[-1] for x in signals),active=sum(x[-3] for x in signals),
             N_correct_S1=sum(x[-1] for x in signals if x[6]),false_on=sum(x[-3] for x in signals if not x[6]))
    say('L17',sig)
    decomposition=[]
    for i,a0 in enumerate(ARMS[2:],2):
        for ref in [0,2]:
            delta=margin[i,...,1,:]-margin[ref,...,1,:]
            common=delta.mean(-2);diff=(delta[...,0,:]-delta[...,1,:])/2
            for j,site in enumerate(SITES):
                x=common[...,j];y=diff[...,j];power=(x*x+y*y).sum()
                share=float((y*y).sum()/power) if power>1e-16 else None
                decomposition.append([a0,ARMS[ref],site,share,abs(x).mean(),abs(y).mean(),y.mean(),int((y>0).sum())])
                if j==5:say('NEXT S1',a0,ARMS[ref],'differential share',share,'signed shift',float(y.mean()))
    table('response.csv','arm reference site differential_fraction mean_abs_common mean_abs_diff mean_signed_diff positive_diff_384',decomposition)
    a=reports['GATED'];n=reports['NORMAL'];others=[x for k,x in reports.items() if k!='GATED']
    gates=dict(units=a['units']>=4 and a['units']>=max(x['units'] for x in others)+2,
        pairs=a['NEXT']>max(x['NEXT'] for x in others),groups=all(i>j for i,j in zip(a['by_group'],n['by_group'])),
        accuracy=a['right']>n['right'],direction=bool(gap[4,...,1,-1].mean()>max(gap[i,...,1,-1].mean() for i in (0,2,3,5,6))),retained=a['rank']>=n['rank']-4,
        open=a['OPEN']>=n['OPEN'],harm=a['broken']<=32 and a['invalid']<=n['invalid']+8 and a['early_resolve']<=n['early_resolve']+8 and a['wrong_memory']<=n['wrong_memory']+8)
    if all(gates.values()):label='GATED_CANDIDATE'
    elif not gates['harm'] or not gates['open']:label='HARM_BLOCKED'
    elif a['NEXT']<=n['NEXT'] and a['units']<=n['units']:label='NO_NEXT_GAIN'
    else:label='MIXED'
    say('GATED',label,gates,'| 8B kapalı')
    say('L17, L22, L26 ve son çıkış | kol, aşama, NEXT sıralama, mutlak orta nokta medyanı, S0, S1, etkileşim, MR çift')
    for row in paths:
        if row[0] in ('NORMAL','GATED'):say(*row)
    save_json(folder/'verdict.json',dict(label=label,signals=sig,gates=gates,arms=reports,lens_error=err,credit_8B=False))
    return label
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_26'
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
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','cells.csv','pairs.csv','signals.csv','response.csv','components.csv','summary.csv','raw.json','status.json','protocol.json','key.json'] if (folder/n).is_file()]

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
    env.update(END26=str(end),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_26_HF',
               HF_HUB_CACHE='/content/DRA_26_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='26032026',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_26_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    lines=[]
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        lines.append(msg)
        with (folder/'run.log').open('a',encoding='utf8') as f:f.write(msg+'\n')
    say('DRA 26 |',uid,'|',folder)
    my=mount_own(want,say);started=time.time();end=started+4500
    status=dict(run=uid,status='TECHNICAL_STOP',credit_8B=False)
    def limit():check(time.time()<end,'TIME')
    try:
        say('GPU',gpu_check())
        p,key=make_panel()
        check(digest(encode(p))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        for n,data in [('panel.json',encode(p)),('worker.py',worker),('controller.py',kit)]: (folder/n).write_bytes(data)

        protocol=dict(seed=SEED,menus=M,sites=SITES,arms=ARMS,panel=PANEL_SHA,answer_sha=KEY_SHA,source=[digest(worker),digest(kit)],
            design='L17 after attention. CAL per template/layout/menu signed SUFF and NEXT projections, S<=0 or N=0 disables all active arms. L22 o_proj final prompt only. DAMP negative menu deviation orthogonal to CAL context contrasts. FIXED rotates DAMP 45 degrees toward negative NEXT x SUFF attention interaction orthogonalized against DAMP. GATED selects this for N>0 and opposite rotation for N<0. INVERT swaps signs. SHUFFLE uses balanced permuted CAL signs independently per stratum. Equal norm, cap 3 percent minimum CAL L22 input norm, safety stop above 4 percent EVAL. All 24 menus known. Two new lots per split.',
            primary='Both NEXT settings correct at SUFF=1 across all 24 menus per lot/template/layout/OPEN, 16 units. GATED >=4 and >=2 above every other arm. Also lead all in NEXT pairs and mean S1 signed MR gap, improve pairs over NORMAL in both lots/templates/layouts, improve accuracy, preserve OPEN pairs, final NEXT ranking loss <=4. Broken <=32 and invalid, early RESOLVE, wrong MEMORY each <= NORMAL+8. Full greedy only. No 8B.',credit='8B disabled')
        save_json(folder/'protocol.json',protocol)
        say('1536 CAL | 1536 × 7 doğal karar | 16 kancasız kontrol | 8B kapalı')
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
        check(sum(f.stat().st_size for f in files if f.suffix=='.zip')<=640*2**20,'ARCHIVE_SIZE')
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
    if (hashlib.sha256(worker).hexdigest() != '7d0e1f143e87d532cfc14613cad7801ce776d0884194c0644d4882db493e81ea' or
            hashlib.sha256(kit).hexdigest() != '4f011f94ebb422eaad3927fc3f4d4460f7b9af24b4fac885bd8421724ed18bed'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra26_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
