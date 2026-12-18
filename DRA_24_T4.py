# AKBASCORE · DRA 24 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 24 menü / 1536 istem / pasif X-Ray L0–27 / Attention ve MLP • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 24 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_24 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 24 · bağımsız v1.0 · model süreci
# Etiket veya sınıf anahtarı yok. Sınav girdileri yalnız rastgele kimlik ve görünür metin.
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
SITES=list(range(57))
PANEL_SHA='edaefc804d2110195778cabfc924bd649173efacd573c38074f7e65046a59608'
KEY_SHA='be7685b62b0b8ba5fff3f508002bed8a533e3ea04171005255fbe7d39d5854b9'
NORMAL23='2020f135656064115d894c0e10073930eb67fc20a868f934141a72a4a267b8cb'
INPUT23='0387c9fa8b6d338fcf74643d1aa1daa3fdcbd611a608548d98cce62a089b3a83'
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
        check(time.time()<float(os.environ['END24']),'75_MIN')
        check(torch.cuda.max_memory_allocated()<=12*2**30 and torch.cuda.max_memory_reserved()<=13*2**30,'VRAM')
        check(stats['tokens']<=1552*287 and stats['gen']<=1536 and stats['probe']<=16 and stats['decode']<=31*stats['gen'],'BUDGET')
    def pack(q):
        t=user_text(q)+'<|im_end|>\n<|im_start|>assistant\n'
        ids=tok.encode(t,add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'ANCHOR')
        return ids

    def run(ids,observe):
        stats['gen' if observe else 'probe']+=1;stats['tokens']+=len(ids);budget()
        x=torch.tensor([ids],device='cuda')
        box={};handles=[]
        def tap(i):
            def pre(module,args):
                check(i not in box,'HOOK_DUP')
                box[i]=args[0][0,-1].clone()
            return pre
        try:
            if observe:
                for j,layer in enumerate(layers):
                    handles.append(layer.input_layernorm.register_forward_pre_hook(tap(2*j)))
                    handles.append(layer.post_attention_layernorm.register_forward_pre_hook(tap(2*j+1)))
                handles.append(model.model.norm.register_forward_pre_hook(tap(56)))
            out=model(input_ids=x,use_cache=True,return_dict=True,logits_to_keep=1)
        finally:
            for h in handles:h.remove()
        if observe:
            check(len(box)==57,'HOOK_COUNT')
            st=torch.stack([box[i] for i in SITES]).cpu().numpy()
            check(np.isfinite(st).all(),'FINITE')
        else:st=None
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
    for j,row in enumerate(panel):
        ids=pack(row['q'])
        st,r=run(ids,True)
        if j%96==0:check(run(ids,False)[1]==r,'PASSIVE_REPLAY')
        buffer.append(st)
        records.append(dict(id=row['id'],input_ids=ids,**r))
        if len(buffer)==96:
            name='states_%02d.npz'%len(chunks)
            np.savez(folder/name,h=np.stack(buffer))
            buffer.clear();chunks.append(name)
            log('X-RAY',j+1,'/ 1536',stats)
    budget()
    check(before==fingerprint(model) and not buffer and len(chunks)==16,'FROZEN_END')
    check(not any(m._forward_pre_hooks for m in [model.model.norm]+[z for l in layers for z in (l.input_layernorm,l.post_attention_layernorm)]),'HOOK_LEAK')
    (folder/'raw.json').write_bytes(encode(records))
    return dict(stats=stats,prediction_sha256=hfile(folder/'raw.json'),states={n:hfile(folder/n) for n in chunks+['lens.npz']})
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
SITES=list(range(57))
PANEL_SHA='edaefc804d2110195778cabfc924bd649173efacd573c38074f7e65046a59608'
KEY_SHA='be7685b62b0b8ba5fff3f508002bed8a533e3ea04171005255fbe7d39d5854b9'
NORMAL23='2020f135656064115d894c0e10073930eb67fc20a868f934141a72a4a267b8cb'
INPUT23='0387c9fa8b6d338fcf74643d1aa1daa3fdcbd611a608548d98cce62a089b3a83'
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
    return [dict(id=row['id'],q=row['q']) for row in test],key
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
    check(r['run_id']==folder.name and r['stats']['gen']==1536 and r['stats']['probe']==16,'COUNT')
    raw=read(folder,'raw.json')
    check(len(raw)==1536 and sum(len(t['ids'])-1 for t in raw)==r['stats']['decode'],'RECORDS')
    def get(name):
        check(sha(folder/name)==r['states'][name],'TENSOR_SHA')
        return unpack(folder,name)
    lens=get('lens.npz');W=lens['W'].astype(float)*lens['gamma']
    check(digest(encode([[x['id'],x['input_ids']] for x in raw]))==INPUT23,'TOKEN_REPLAY')
    match=digest(encode([[x['id'],x['ids']] for x in raw]))==NORMAL23
    shape=(2,2,2,24,4,2)
    H=np.empty(shape+(57,1536),np.float32)
    Y=np.empty(shape+(57,4));D=np.zeros_like(Y)
    pred=np.full(shape,-2);grid={};err=0.;cells=[]
    for b in range(16):
        block=get('states_%02d.npz'%b)['h'].astype(float)
        check(block.shape==(96,57,1536),'STATE')
        scale=1/np.sqrt((block*block).mean(-1)+float(lens['eps']))
        U=block@W.T;Z=U*scale[...,None]
        direct=np.diff(U,axis=1)*(scale[:,1:]+scale[:,:-1])[...,None]/2
        for j in range(96):
            i=b*96+j;t=raw[i];uid=t['id'];ix=tuple(key[uid])
            check(uid==p[i]['id'] and ix not in grid,'ORDER')
            l,v,k,o,c,s=ix;labels=['ABCD','DCBA'][k]
            grid[ix]=uid;H[ix]=block[j]
            z=parse(t,set(r['eos_ids']),'LETTER')
            a=M[o][labels.index(z)] if z!='?' else '?'
            pred[ix]=ACT.index(a) if z!='?' else -1
            order=[ord(labels[M[o].index(x)])-65 for x in ACT]
            err=max(err,float(abs(Z[j,-1]-t['prefix']).max()))
            Y[ix]=Z[j][:,order];D[ix][1:]=direct[j][:,order]
            g=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[c][s]
            cells.append([uid,l,v,labels,o,c+1,s,g,a,int(a==g),*np.array(t['prefix'])[order]])
    check(err<.005 and len(grid)==1536 and np.isfinite(Y).all(),'LENS')
    def table(name,header,rows):
        with (folder/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    table('cells.csv','id lot template labels menu K SUFF target predicted correct ACQUIRE MEMORY RESOLVE STOP',cells)
    # Paired ranking. Fit the NEXT contrast on the other lot only, never on the scored pair.
    diff=H[...,::2,:,:,:]-H[...,1::2,:,:,:]
    del H
    axis=diff.mean((2,3,4,5),dtype=float)[::-1]
    denom=np.linalg.norm(axis,axis=-1,keepdims=True)
    axis=axis/np.maximum(denom,1e-12)
    readout=np.einsum('ltkomsjh,ltjh->ltkomsj',diff,axis)
    del diff
    def paired(m):return m[...,::2,:,:]-m[...,1::2,:,:]
    mr=Y[...,1]-Y[...,2]
    gap=paired(mr)
    def interaction(x):return x[...,1,:]-x[...,0,:]
    def increments(x):return np.diff(x,axis=-1,prepend=x[...,:1])
    signal=interaction(gap);step=increments(signal)
    direct_step=interaction(paired(D[...,1]-D[...,2]))
    norm_step=step-direct_step
    check(np.max(abs(step.sum(-1)-(signal[...,-1]-signal[...,0])))<1e-8,'TELESCOPE')
    # At both NEXT settings require the correct side of the MEMORY vs RESOLVE boundary.
    crossed=(mr[...,::2,1,:]>0)&(mr[...,1::2,1,:]<0)
    def wins(y,j):return y[...,j]>np.delete(y,j,axis=-1).max(-1)
    four=wins(Y[...,::2,1,:,:],1)&wins(Y[...,1::2,1,:,:],2)
    hit=pred==np.array([[0,1],[0,2],[3,1],[3,2]])
    both=hit[...,::2,1]&hit[...,1::2,1]
    def name(i):return 'INPUT' if i==0 else 'L%02d_%s'%((i-1)//2,'ATTN' if i%2 else 'MLP')
    rows=[];parts=[];means=step.mean((3,4))
    for i in SITES:
        for l in range(2):
            for v in range(2):
                for k in range(2):
                    idx=(l,v,k)
                    parts.append([name(i),l,v,k,means[idx][i],direct_step[idx][...,i].mean(),norm_step[idx][...,i].mean(),signal[idx][...,i].mean(),crossed[idx][...,i].sum(),four[idx][...,i].sum()])
        prev=max(0,i-1)
        rows.append([i,name(i),*[int((readout[...,s,i]>1e-8).sum()) for s in (0,1)],
            *[gap[...,s,i].mean() for s in (0,1)],signal[...,i].mean(),step[...,i].mean(),direct_step[...,i].mean(),norm_step[...,i].mean(),
            crossed[...,i].sum(),four[...,i].sum(),(crossed[...,i]&~crossed[...,prev]).sum(),(~crossed[...,i]&crossed[...,prev]).sum()])
    table('summary.csv','site stage NEXT_read_S0_384 NEXT_read_S1_384 MR_gap_S0 MR_gap_S1 interaction change direct RMS_change MR_pairs_384 four_pairs_384 gained_MR lost_MR',rows)
    table('components.csv','stage lot template layout change direct RMS_change interaction MR_pairs_48 four_pairs_48',parts)
    pairs=[];paths=[]
    for ix in np.ndindex(both.shape):
        l,v,k,o,m=ix;prefix=ix[:-1];c=m*2
        ids=[grid[prefix+(j,s)] for s in (0,1) for j in (c,c+1)]
        pairs.append([l,v,k,o,1-m,*ids,int(both[ix]),int(crossed[ix][-1]),int(four[ix][-1]),int(crossed[ix].any()),int(four[ix].any())])
        for i in SITES:
            paths.append([ids[2],name(i),*readout[ix][:,i],*gap[ix][:,i],signal[ix][i],step[ix][i],direct_step[ix][i],norm_step[ix][i],int(crossed[ix][i]),int(four[ix][i])])
    table('pairs.csv','lot template layout menu OPEN S0_N1 S0_N0 S1_N1 S1_N0 natural MR_final four_final MR_ever four_ever',pairs)
    table('paths.csv','S1_N1 stage read_S0 read_S1 gap_S0 gap_S1 interaction change direct RMS_change MR four',paths)
    def locate(sign):
        a=means[0].mean((0,1))*sign
        j=1+int(np.argmax(a[1:]))
        if a[j]<=1e-8:return None
        b=means[1,:,:,j]
        return dict(stage=name(j),lot0=float(a[j]*sign),lot1=float(b.mean()),same_sign_all_four=bool(np.all(sign*b>1e-8)),lot1_detail=b.tolist())
    report=dict(mode='PASSIVE_XRAY_ONLY',normal23_exact=match,credit_8B=False,lens_error=err,
        right=int(hit.sum()),invalid=int((pred<0).sum()),NEXT_pairs=int(both.sum()),units=int(both.all(3).sum()),
        MR_final=int(crossed[...,-1].sum()),MR_ever=int(crossed.any(-1).sum()),four_final=int(four[...,-1].sum()),four_ever=int(four.any(-1).sum()),
        positive=locate(1),negative=locate(-1),attention=float(step[...,1::2].sum(-1).mean()),mlp=float(step[...,2::2].sum(-1).mean()))
    say('DRA23 NORMAL tam token eşleşmesi',match,'| NEXT çift',report['NEXT_pairs'],'/384')
    say('Katman | NEXT sıralama S1 /384 | M/R çift /384 | dört seçenek çift /384 | etkileşim değişimi')
    for row in rows:say(row[1],row[3],row[10],row[11],round(row[7],6))
    say('X-RAY',report)
    say('Ara katmanlar son norm ve çıkış matrisiyle okunur. Gözlemsel tanı, nedensel müdahale yok. 8B kapalı.')
    save_json(folder/'verdict.json',report)
    return report['mode']
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_24'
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
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','cells.csv','pairs.csv','components.csv','summary.csv','paths.csv','raw.json','status.json','protocol.json','key.json'] if (folder/n).is_file()]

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
    env.update(END24=str(end),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_24_HF',
               HF_HUB_CACHE='/content/DRA_24_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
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
    uid='DRA_24_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    lines=[]
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        lines.append(msg)
        with (folder/'run.log').open('a',encoding='utf8') as f:f.write(msg+'\n')
    say('DRA 24 |',uid,'|',folder)
    my=mount_own(want,say);started=time.time();end=started+4500
    status=dict(run=uid,status='TECHNICAL_STOP',credit_8B=False)
    def limit():check(time.time()<end,'TIME')
    try:
        say('GPU',gpu_check())
        p,key=make_panel()
        check(digest(encode(p))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        for n,data in [('panel.json',encode(p)),('worker.py',worker),('controller.py',kit)]: (folder/n).write_bytes(data)

        protocol=dict(seed=SEED,menus=M,sites=SITES,primary="Passive localization. For each OPEN and menu compare MEMORY minus RESOLVE across NEXT=1 vs 0, subtract same contrast under SUFF=0. Select strongest positive and negative step on lot 0 only. Check sign on lot 1 across both templates and layouts. No intervention or causal verdict.",panel=PANEL_SHA,answer_sha=KEY_SHA,source=[digest(worker),digest(kit)],design="Exact DRA23 EVAL replay. Both lots previously observed. L0..27 zero based, site 0 input, 2j+1 after attention, 2j+2 after MLP. Final norm lens. NEXT reader = paired ranking on other lot, per template. No scoring feedback to model.",normal_reference=NORMAL23,inputs=INPUT23,credit='8B disabled')
        save_json(folder/'protocol.json',protocol)
        say('1536 doğal karar ve 16 kancasız tekrar | modelde müdahale yok')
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
    if (hashlib.sha256(worker).hexdigest() != '0bd356d4171e89ac05bcd830973ea77459dc3696c7bd6d4605c1d4d040530012' or
            hashlib.sha256(kit).hexdigest() != '9c016728626459436366127bf95ad27ed4e4c7547c8d68a1edccf27992122cd2'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra24_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
