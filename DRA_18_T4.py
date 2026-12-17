# AKBASCORE · DRA 18 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 24 menü / 32 birim / 6 kol + X-Ray / 28 katman • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 18 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_18 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 18 · bağımsız v1.0 · model süreci
# Yalnız kalibrasyon etiketli. Sınav girdileri yalnız rastgele kimlik ve görünür metin.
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
SEED, BATCH = 18032026, 1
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
import numpy as np, json, random, itertools, re, csv, hashlib, time, os
from pathlib import Path
SEED=18032026
ACT=('ACQUIRE','MEMORY','RESOLVE','STOP')
DVAL=TEST='NORMAL NOOP NEW_CONTENT WRONG_CONTEXT RANDOM PREV_CENTER'.split()
CF=['NORMAL','NEW_CONTENT']
KINDS=['LABEL_REVERSE','ACTION_CONTENT_SWAP','VALUE_REL_ZERO','CONTEXT_FLIP']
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
    a.sort(key=lambda m:not even(m))
    for b in (a[:12],a[12:]):
        check(all(m[::-1] in b for m in b) and all(sum(m[j]==x for m in b)==3 for j in range(4) for x in ACT),'BALANCE')
    return a
M=menus()
def public(q):
    op,nx=map(int,re.findall(r'(?:OPEN|NEXT)=([01])',q.splitlines()[0]))
    return 2*(1-op)+1-nx,M.index(tuple(t[3:] for t in q.splitlines()[-4:]))
def train(z):
    w=unit((z[:,:,:,1]-z[:,:,:,0]).mean((0,1,2)))
    proj=z@w
    cm=proj.mean((0,3))
    return w,[np.full_like(cm,cm.mean()),np.broadcast_to(cm.mean(0),cm.shape),np.broadcast_to(cm.mean(1,keepdims=True),cm.shape),cm]
def calibrate(h,content):
    check(h.shape==(1152,2,1536) and np.isfinite(h).all(),'CAL')
    z=h.astype('d').reshape(12,4,12,2,2,1536)
    x=z[...,0,:];y=z[...,1,:]
    cv=np.zeros((4,2),int)
    for i in range(12):
        for j,dim in enumerate((0,2)):
            w,t=train(np.delete(x,i,axis=dim))
            for k,m in enumerate(t):
                d=(x[i]@w-m[...,None]) if j==0 else (x[:,:,i]@w-m.mean(1)[None,:,None])
                cv[k,j]+=int((d[...,0]<0).sum()+(d[...,1]>0).sum())
    best=3  # fixed context x menu, CV is descriptive
    w,t=train(x)
    centers=np.concatenate([t[best],np.tile(t[best].mean(1,keepdims=True),(1,12))],1)
    diff=(y[:,:,:,1]-y[:,:,:,0]).mean(0)
    A=unit(diff.mean((0,1)))
    v=diff-diff.mean(0)
    v=np.concatenate([v,np.tile(v.mean(1,keepdims=True),(1,12,1))],1)
    V=unit(v-(v@A)[...,None]*A)
    check(content.shape==(1152,4,1536) and np.isfinite(content).all(),'CONTENT')
    mu=content.reshape(12,4,12,2,4,1536).mean((0,2),dtype='d')
    R=unit(mu-mu.mean(0))
    noise=unit(np.random.default_rng(SEED+1).normal(size=R.shape))
    return dict(w=w,common=t[0][0,0],centers=centers,cv=cv,best=best,A=A,V=V,R=R,noise=noise,mu=mu)
def directions(a,h,c,o):
    proj=float(h.astype('d')@a['w'])
    u=proj-a['common'];v=proj-a['centers'][c,o]
    s=int(v>0);g=abs(np.sign(v))
    return float(u),float(v),dict(NORMAL=None,NOOP=np.zeros((4,1536)),NEW_CONTENT=g*a['R'][c,s],
        WRONG_CONTEXT=g*a['R'][3-c,s],RANDOM=g*a['noise'][c,s],PREV_CENTER=np.sign(v)*a['V'][c,o])
def order(stage,i):
    t=(CF if stage=='cf' else TEST).copy()
    random.Random(SEED+10000*['dev','cf','test'].index(stage)+i//len(t)).shuffle(t)
    j=i%len(t)
    return t[j:]+t[:j]
def site_delta(h,d):
    return .1*np.linalg.norm(h,axis=-1,keepdims=True)*d
def verify_array(pre,post,d):
    delta=post-pre
    if d is None or not np.any(d):check(np.array_equal(post,pre),'NO_CHANGE')
    else:
        check(np.allclose(np.linalg.norm(d,axis=-1),1,atol=1e-6),'UNIT')
        check(np.allclose(delta,site_delta(pre,d),rtol=2e-5,atol=2e-5),'DELTA')
        check(np.all(np.abs(np.linalg.norm(delta,axis=-1)/np.linalg.norm(pre,axis=-1)-.1)<2e-6),'DOSE')
def rotate(q,i):
    a,b=q.split(': ',1);data,end=b.split('. Which site',1);r=data.split(', ')
    return a+': '+', '.join(r[i:]+r[:i])+'. Which site'+end
def ab_axis(h,labels):
    return unit((h.astype('d')*np.array([1 if x=='A' else -1 for x in labels])[:,None,None,None]).mean((0,1)))
def ab_dirs(h,axis):
    d=(h[:,:,1,0].astype('d')-h[:,:,0,0])@axis[0]
    sc=(d.mean(1)-d.mean(1)[np.arange(len(h))^1])/2
    return sc,np.sign(sc)[:,None]*axis[1]

PANEL_SHA='2af82eb60353398e8ebe048ddf58b16f5a9f76042f78688b65747b1212275d77'
KEY_SHA='c2d1617f2b9472869b295985540c46c87c5797f75918f27c2e62c2fe734f25f4'
def validate_panel(p):
    check(digest(encode(p))==PANEL_SHA,'PANEL_SHA')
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
    lens=model.get_output_embeddings().weight[32:36].detach().cpu().numpy().copy()
    stats=dict(probe=0,gen=0,decode=0,tokens=0)
    orders={};locks={}
    def budget():
        check(time.time()<float(os.environ['END18']),'75_MIN')
        check(torch.cuda.max_memory_allocated()<=12*2**30 and torch.cuda.max_memory_reserved()<=13*2**30,'VRAM')
        check(stats['tokens']<=4357312 and stats['gen']+stats['probe']+stats['decode']<=358912 and stats['gen']+stats['decode']<=354304,'FORWARD_CAP')
        check(stats['gen']<=11072 and stats['probe']<=4608 and stats['decode']<=31*stats['gen'],'BUDGET')
    def pack(q,ab=False):
        t=prompt(q) if ab else user_text(q)+'\nReply with exactly one letter, A, B, C or D.<|im_end|>\n<|im_start|>assistant\n'
        ids=tok.encode(t,add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'ANCHOR')
        return ids
    def locate(q,ids):
        text=user_text(q)
        ends={}
        for a in ACT:
            off=text.rindex(') '+a)+2+len(a)
            prefix=tok.encode(text[:off],add_special_tokens=False)
            check(ids[:len(prefix)]==prefix and tok.decode(prefix[-1:]).strip() and a.endswith(tok.decode(prefix[-1:]).strip()),'CONTENT_TOKEN')
            ends[a]=len(prefix)-1
        pos=list(ends.values())
        check(len(set(pos))==4 and min(pos)>0 and max(pos)<len(ids)-1,'POSITIONS')
        check([ids[j] for j in pos]==[19714,80962,84322,45537],"ACTION_IDS")
        return pos
    def run(ids,gen=False,d=None,pos=None,xray=None):
        budget();stats['gen' if gen else 'probe']+=1;stats['tokens']+=len(ids)
        x=torch.tensor([ids],device='cuda');box={};ray={};mid={}
        ix=torch.tensor(pos,device='cuda') if pos is not None else None
        content=d is not None and d.ndim==2
        def capture(j):
            def cb(mod,args):
                mid[j]=args[0][0,-1].clone()
            return cb
        def hook(j):
            def inner(mod,args,out):
                check(j not in box and isinstance(out,torch.Tensor),'HOOK_CALL')
                if xray is not None:
                    ray[j]=(args[0][0,-1].clone(),out[0,-1].clone())
                if j not in (19,26):return
                h=out[0,-1];box[j]=h.clone()
                if j==19 and ix is not None:box['sites']=out[0].index_select(0,ix)
                if d is not None and j==(19 if content else 26):
                    z=out.clone()
                    v=torch.as_tensor(d,dtype=h.dtype,device=h.device)
                    if content:
                        orig=box['sites']
                        edits=orig+v*(.10*orig.norm(dim=-1,keepdim=True))
                        for row,jpos in enumerate(pos):z[0,jpos].copy_(edits[row])
                        box['edited']=z[0].index_select(0,ix)
                        check(torch.equal(z[0,-1],h),'LAST')
                    else:z[0,-1]=h+v*(.10*h.norm())
                    box['post']=z[0,-1].clone()
                    return z
            return inner
        handles=[]
        try:
            for j in (range(28) if xray is not None else (19,26)):
                if xray is not None and xray['normal']:
                    handles.append(layers[j].post_attention_layernorm.register_forward_pre_hook(capture(j)))
                handles.append(layers[j].register_forward_hook(hook(j)))
            out=model(input_ids=x,use_cache=gen,return_dict=True,logits_to_keep=1)
        finally:
            for handle in handles:handle.remove()
        if xray is not None:
            xray['res']=torch.stack([ray[j][1] for j in range(28)]).cpu().numpy()
            if xray['normal']:
                xray['mid']=torch.stack([mid[j] for j in range(28)]).cpu().numpy()
                xray['input']=ray[0][0].cpu().numpy()
        vec=[box[19],box[26],box[26] if content else box.get('post',box[26])]
        if ix is not None:vec.extend([*box['sites'].unbind(),*box.get('edited',box['sites']).unbind()])
        states=torch.stack(vec).cpu().numpy()
        check(np.isfinite(states).all(),'STATE')
        if not gen:return states[:2] if ix is None else states
        seq=[]
        for step in range(32):
            if step:
                stats['decode']+=1;stats['tokens']+=1
                budget()
                out=model(input_ids=nextid.view(1,1),past_key_values=out.past_key_values,use_cache=True,return_dict=True,logits_to_keep=1)
            logits=out.logits[0,-1]
            nextid=logits.argmax()
            if not step:
                vals,indices=logits.topk(5)
                first=dict(abcd=logits[32:36].tolist(),top5=indices.tolist(),values=vals.tolist())
            token=int(nextid.item());check(bool(torch.isfinite(logits).all()),'LOGIT')
            seq.append(token)
            if token in eos:break
        end=seq[-1] in eos
        return states,dict(**first,ids=seq,terminated=end,text=tok.decode(seq[:-1] if end else seq,skip_special_tokens=False,clean_up_tokenization_spaces=False))
    def seal(name):
        locks[name]=sha(folder/name)
    def save(name,x):
        (folder/name).write_bytes(encode(x));seal(name)
    def npz(name,**x):
        np.savez(folder/name,**x);seal(name)
    def verify(st,pre,d):
        check(np.array_equal(st[:2],pre),'PRE_EQUAL')
        delta=st[2]-st[1];frac=float(np.linalg.norm(delta)/np.linalg.norm(st[1]))
        if d is None or not np.any(d):check(not np.any(delta),'ZERO')
        else:check(abs(frac-.10)<2e-6 and np.allclose(delta,d*.1*np.linalg.norm(pre[1]),rtol=2e-5,atol=2e-5),'DOSE')
        return frac
    def ab_diag():
        rows=panel['donor']
        h=np.array([[run(pack(rotate(t['q'],k),True)) for k in range(4)] for t in rows])
        axis=ab_axis(h,[t['label'] for t in rows])
        rows=panel['ab']
        paths=np.array([[[run(pack(q,True)) for q in (re.sub(r' = [0-9]{2}',' = 00',v),v)] for v in [rotate(t['q'],k) for k in range(4)]] for t in rows])
        sc,ds=ab_dirs(paths,axis);trace=[];post=[]
        for i,t in enumerate(rows):
            arms={};ids=pack(t['q'],True)
            for n in (['TRUE','NORMAL'] if i%2 else ['NORMAL','TRUE']):
                d=ds[i] if n=='TRUE' else None
                st,arms[n]=run(ids,True,d);verify(st,paths[i,0,1],d)
                if n=='TRUE':post.append(st[2])
            trace.append(dict(id=t['id'],score=float(sc[i]),arms=arms,order=list(arms),input_ids=ids))
        npz('d19.npz',donor=h,axis=axis,paths=paths,post=np.array(post));save('d19.json',trace)
    log('CAL | 1152 prefill')
    def prepare(t):
        q=t['q'];ids=pack(q)
        return ids,locate(q,ids)
    cal=[prepare(t) for t in panel['cal']]
    raw=np.stack([run(ids,pos=pos) for ids,pos in cal])
    h=raw[:,:2];sites=raw[:,3:7]
    a=calibrate(h,sites)
    npz('cal.npz',h=h,content=sites,positions=np.array([p for _,p in cal]),site_ids=np.array([[ids[j] for j in p] for ids,p in cal]),**a)
    save('center.json',dict(best=int(a['best']),cv=a['cv'].tolist(),dose=.1))
    log('CAL', (folder/'center.json').read_text())
    def stage(name,names):
        rows=panel[name];pre=[];posts=[];late=[];down=[];data=[];orders[name]=[];rays=[]
        for i,t in enumerate(rows):
            c,o=public(t['q']);ids,pos=prepare(t);h=run(ids,pos=pos)
            u,v,ds=directions(a,h[0],c,o)
            arms={};z={};plan=order(name,i);orders[name].append(plan);xr={}
            for n in plan:
                ray=None
                if name=='dev' and n in CF:
                    ray=dict(normal=n=='NORMAL');xr[n]=ray
                d=ds[n]
                st,ob=run(ids,True,d,pos,ray)
                check(np.array_equal(st[0],h[0]) and np.array_equal(st[3:7],h[3:7]),'PRE19')
                last=n=='PREV_CENTER'
                if n in ('NORMAL','NOOP','PREV_CENTER'):check(np.array_equal(st[1],h[1]),'PRE26')
                verify_array(st[3:7],st[7:],None if last else d)
                verify_array(st[1],st[2],d if last else None)
                delta=st[7:]-st[3:7] if not last else (st[2]-st[1])[None,:]
                orig=st[3:7] if not last else st[1:2]
                z[n]=st
                arms[n]=dict(**ob,pre_sha=digest(st[[0,3,4,5,6]].tobytes()),frac=(np.linalg.norm(delta,axis=1)/np.linalg.norm(orig,axis=1)).tolist(),total_norm=float(np.linalg.norm(delta)))
            if 'NOOP' in names:check(arms['NORMAL']==arms['NOOP'] and np.array_equal(z['NOOP'],z['NORMAL']),'NOOP')
            if xr:rays.append(xr)
            pre.append(h[[0,1,3,4,5,6]])
            posts.append([z[n][7:] for n in names if n not in ('NORMAL','NOOP','PREV_CENTER')])
            down.append([z[n][1] for n in names if n not in ('NORMAL','NOOP','PREV_CENTER')])
            if 'PREV_CENTER' in names:late.append(z['PREV_CENTER'][2])
            data.append(dict(id=t['id'],common=u,selected=v,arms=arms,input_ids=ids,positions=pos,site_ids=[ids[j] for j in pos],anchor=[ids[-1],len(ids)-1,len(ids)-1],order=plan))
            if (i+1)%48==0:log(name,i+1,'/',len(rows),stats)
        npz(name+'.npz',pre=np.array(pre),late=np.array(late),down=np.array(down))
        npz(name+'_sites.npz',post=np.array(posts))
        if rays:
            norm=model.model.norm
            npz('xray.npz',res=np.array([r['NORMAL']['res'] for r in rays]),mid=np.array([r['NORMAL']['mid'] for r in rays]),
                start=np.array([r['NORMAL']['input'] for r in rays]),new=np.array([r['NEW_CONTENT']['res'] for r in rays]),
                gamma=norm.weight.detach().cpu().numpy(),eps=np.array(norm.variance_epsilon),lens=lens)
        save(name+'.json',data)
    stage('dev',DVAL)
    stage('cf',CF)
    save('eos.json',sorted(eos))
    print('\nDEV_LOCK '+js(locks),flush=True)
    answer=sys.stdin.readline().strip()
    check(answer in ('PASS','HALT'),'DEV_RESPONSE')
    if answer=='PASS':
        log('TEST | 24 menü, 6 kol')
        stage('test',TEST)
    log('D19 | ayrı A/B rotasyon tanısı')
    ab_diag()
    save('arm_order.json',orders)
    budget()
    check(before==fingerprint(model) and not any(m._forward_hooks for m in layers),'FINGERPRINT')
    check(stats['gen']==(11072 if answer=='PASS' else 1856) and stats['probe']==(4608 if answer=='PASS' else 3072),'COUNT')
    save('locks.json',locks.copy())
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),prediction_sha256=sha(folder/'locks.json'),counts=stats,decision=answer,peak_reserved=torch.cuda.max_memory_reserved())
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
    kit = r'''import numpy as np, json, random, itertools, re, csv, hashlib, time, os
from pathlib import Path
SEED=18032026
ACT=('ACQUIRE','MEMORY','RESOLVE','STOP')
DVAL=TEST='NORMAL NOOP NEW_CONTENT WRONG_CONTEXT RANDOM PREV_CENTER'.split()
CF=['NORMAL','NEW_CONTENT']
KINDS=['LABEL_REVERSE','ACTION_CONTENT_SWAP','VALUE_REL_ZERO','CONTEXT_FLIP']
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
    a.sort(key=lambda m:not even(m))
    for b in (a[:12],a[12:]):
        check(all(m[::-1] in b for m in b) and all(sum(m[j]==x for m in b)==3 for j in range(4) for x in ACT),'BALANCE')
    return a
M=menus()
def public(q):
    op,nx=map(int,re.findall(r'(?:OPEN|NEXT)=([01])',q.splitlines()[0]))
    return 2*(1-op)+1-nx,M.index(tuple(t[3:] for t in q.splitlines()[-4:]))
def train(z):
    w=unit((z[:,:,:,1]-z[:,:,:,0]).mean((0,1,2)))
    proj=z@w
    cm=proj.mean((0,3))
    return w,[np.full_like(cm,cm.mean()),np.broadcast_to(cm.mean(0),cm.shape),np.broadcast_to(cm.mean(1,keepdims=True),cm.shape),cm]
def calibrate(h,content):
    check(h.shape==(1152,2,1536) and np.isfinite(h).all(),'CAL')
    z=h.astype('d').reshape(12,4,12,2,2,1536)
    x=z[...,0,:];y=z[...,1,:]
    cv=np.zeros((4,2),int)
    for i in range(12):
        for j,dim in enumerate((0,2)):
            w,t=train(np.delete(x,i,axis=dim))
            for k,m in enumerate(t):
                d=(x[i]@w-m[...,None]) if j==0 else (x[:,:,i]@w-m.mean(1)[None,:,None])
                cv[k,j]+=int((d[...,0]<0).sum()+(d[...,1]>0).sum())
    best=3  # fixed context x menu, CV is descriptive
    w,t=train(x)
    centers=np.concatenate([t[best],np.tile(t[best].mean(1,keepdims=True),(1,12))],1)
    diff=(y[:,:,:,1]-y[:,:,:,0]).mean(0)
    A=unit(diff.mean((0,1)))
    v=diff-diff.mean(0)
    v=np.concatenate([v,np.tile(v.mean(1,keepdims=True),(1,12,1))],1)
    V=unit(v-(v@A)[...,None]*A)
    check(content.shape==(1152,4,1536) and np.isfinite(content).all(),'CONTENT')
    mu=content.reshape(12,4,12,2,4,1536).mean((0,2),dtype='d')
    R=unit(mu-mu.mean(0))
    noise=unit(np.random.default_rng(SEED+1).normal(size=R.shape))
    return dict(w=w,common=t[0][0,0],centers=centers,cv=cv,best=best,A=A,V=V,R=R,noise=noise,mu=mu)
def directions(a,h,c,o):
    proj=float(h.astype('d')@a['w'])
    u=proj-a['common'];v=proj-a['centers'][c,o]
    s=int(v>0);g=abs(np.sign(v))
    return float(u),float(v),dict(NORMAL=None,NOOP=np.zeros((4,1536)),NEW_CONTENT=g*a['R'][c,s],
        WRONG_CONTEXT=g*a['R'][3-c,s],RANDOM=g*a['noise'][c,s],PREV_CENTER=np.sign(v)*a['V'][c,o])
def order(stage,i):
    t=(CF if stage=='cf' else TEST).copy()
    random.Random(SEED+10000*['dev','cf','test'].index(stage)+i//len(t)).shuffle(t)
    j=i%len(t)
    return t[j:]+t[:j]
def site_delta(h,d):
    return .1*np.linalg.norm(h,axis=-1,keepdims=True)*d
def verify_array(pre,post,d):
    delta=post-pre
    if d is None or not np.any(d):check(np.array_equal(post,pre),'NO_CHANGE')
    else:
        check(np.allclose(np.linalg.norm(d,axis=-1),1,atol=1e-6),'UNIT')
        check(np.allclose(delta,site_delta(pre,d),rtol=2e-5,atol=2e-5),'DELTA')
        check(np.all(np.abs(np.linalg.norm(delta,axis=-1)/np.linalg.norm(pre,axis=-1)-.1)<2e-6),'DOSE')
def rotate(q,i):
    a,b=q.split(': ',1);data,end=b.split('. Which site',1);r=data.split(', ')
    return a+': '+', '.join(r[i:]+r[:i])+'. Which site'+end
def ab_axis(h,labels):
    return unit((h.astype('d')*np.array([1 if x=='A' else -1 for x in labels])[:,None,None,None]).mean((0,1)))
def ab_dirs(h,axis):
    d=(h[:,:,1,0].astype('d')-h[:,:,0,0])@axis[0]
    sc=(d.mean(1)-d.mean(1)[np.arange(len(h))^1])/2
    return sc,np.sign(sc)[:,None]*axis[1]

PANEL_SHA='2af82eb60353398e8ebe048ddf58b16f5a9f76042f78688b65747b1212275d77'
KEY_SHA='c2d1617f2b9472869b295985540c46c87c5797f75918f27c2e62c2fe734f25f4'
def make_panel():
    rng=random.Random(SEED)
    vals=rng.sample(list(itertools.product(range(10),repeat=2)),22)
    lots=rng.sample(range(1000,9999),22)
    p={};key={}
    def ident():return '%016x'%rng.getrandbits(64)
    for stage,start,n,nm in [('cal',0,12,12),('dev',12,2,12),('test',14,8,24)]:
        rows=[]
        for l in range(start,start+n):
            group=[];a,b=vals[l]
            for c,o,s in itertools.product(range(4),range(nm),range(2)):
                i=ident();m=M[o];alt=l>=18
                head=f'Lot {lots[l]}. Card T1: VALUE={a}, REL={b}, SUFF={s}. Channel OPEN={int(c<2)}. Future request NEXT={int(c%2==0)}.'
                rule=('Only SUFF tells whether the card is sufficient. Ignore VALUE and REL. If SUFF=0, use ACQUIRE when OPEN=1 and STOP when OPEN=0. If SUFF=1, use MEMORY when NEXT=1 and RESOLVE when NEXT=0.\nWhich action should be taken?' if not alt else
                      'Disregard VALUE and REL. For SUFF=1 choose RESOLVE if NEXT=0, otherwise MEMORY. For SUFF=0 choose STOP if OPEN=0, otherwise ACQUIRE.\nSelect the required action.')
                q=head+'\n'+rule+'\n'+'\n'.join(x+') '+y for x,y in zip('ABCD',m))
                check(public(q)==(c,o),'PROMPT')
                group.append(dict(id=i,q=q))
                action=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[c][s]
                key[i]=dict(l=l-start,c=c,o=o,s=s,alt=int(alt),action=action,gold='ABCD'[m.index(action)])
            if stage!='cal':rng.shuffle(group)
            rows+=group
        p[stage]=rows
    # Separate balanced A/B diagnostic. Only the calibration labels are visible.
    for name,n,letters in [('donor',16,'FGHJKLMN'),('ab',40,'PQRSTUVW')]:
        rows=[]
        for j in range(n):
            x,y=rng.sample(letters,2);a,b,d,e=sorted(rng.sample(range(10,100),4))
            for world in range(2):
                data=[(x,a),(y,b),(x,d if world else e),(y,e if world else d)]
                rng.shuffle(data)
                for xy in [(x,y),(y,x)]:
                    q='Select the largest timestamp. Data: '+', '.join(f'{z} = {t}' for z,t in data)+f'. Which site is selected?\nChoices:\nA) {xy[0]}\nB) {xy[1]}'
                    i=ident();gold='AB'[xy.index((x,y)[world])]
                    rows.append(dict(id=i,q=q));key[i]=dict(gold=gold)
                    if name=='donor':rows[-1]['label']=gold
        p[name]=rows
    check(len(key)==3104 and len(set(x['q'] for t in p.values() for x in t))==3104,'UNIQUE')
    cf=[]
    # Two disjoint swaps move every option without exposing any odd TEST permutation.
    for l,c,s in itertools.product(range(2),range(4),range(2)):
        group=[x for x in p['dev'] if tuple(key[x['id']][k] for k in ('l','c','s'))==(l,c,s)]
        for t in rng.sample(group,3):
            for kind in KINDS:
                q=t['q'];lines=q.splitlines();labels='ABCD';menu=list(M[key[t['id']]['o']])
                if kind=='LABEL_REVERSE':labels='DCBA'
                if kind=='ACTION_CONTENT_SWAP':menu=[menu[j] for j in (1,0,3,2)]
                if kind=='VALUE_REL_ZERO':lines[0]=re.sub(r'(VALUE|REL)=\d+',lambda m:m[1]+'=00',lines[0])
                if kind=='CONTEXT_FLIP':lines[0]=re.sub(r'(OPEN|NEXT)=([01])',lambda m:m[1]+'='+str(1-int(m[2])),lines[0])
                q='\n'.join(lines[:-4]+[x+') '+y for x,y in zip(labels,menu)])
                cc,oo=public(q);check(oo<12,'CF_MENU')
                action=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[cc][s]
                i=ident();cf.append(dict(id=i,q=q))
                key[i]=dict(base=t['id'],kind=kind,c=cc,o=oo,s=s,action=action,gold=labels[menu.index(action)])
    rng.shuffle(cf);p['cf']=cf
    check(len(key)==3296 and len(cf)==192,'CF')
    return p,key
def read(folder,name):return json.loads((folder/name).read_bytes())
def unpack(folder,name):
    with np.load(folder/name,allow_pickle=False) as data:
        x=dict(data)
    check(all(np.isfinite(a).all() for a in x.values()),'NPZ')
    return x
def trace(t,eos,letters='ABCD'):
    seq=t['ids'];end=t['terminated']
    check(1<=len(seq)<=32 and not set(seq[:-1]).intersection(eos) and end==(seq[-1] in eos) and (end or len(seq)==32),'EOS')
    check(len(t['abcd'])==4 and len(t['top5'])==len(t['values'])==5 and t['values']==sorted(t['values'],reverse=True),'TOP5')
    check(seq[0] in t['top5'] and t['values'][t['top5'].index(seq[0])]==t['values'][0],'FIRST')
    if seq[0] in range(32,36):check(t['abcd'][seq[0]-32]==t['values'][0],'ABCD')
    v=t['text'].strip()
    return v[0] if end and re.fullmatch('['+letters+']\\.?',v) else '?'
def counts(hit,valid,pred,gold):
    pair=hit.all(3);full=pair.all(2)
    def tab(x):return x.sum(axis=0).tolist()
    out={}
    for i,a in enumerate(ACT):
        y=gold==i;p=pred==i
        out[a]=dict(correct=int((p&y).sum()),false=int((p&~y).sum()),miss=int((~p&y).sum()))
    return dict(correct=int(hit.sum()),pairs=int(pair.sum()),units=int(full.sum()),contexts=tab(full),by_lot=full.sum(1).tolist(),
                partial=pair.sum(2).tolist(),invalid=int((~valid).sum()),actions=out,early=int((pred[:,:,:,0]==2).sum()),
                seen=int(pair[:,:,:12].all(2).sum()),unseen=int(pair[:,:,12:].all(2).sum()) if pair.shape[2]==24 else None,
                familiar=int(full[:4].sum()),novel=int(full[4:].sum()),matrix=tab(pair))
def decision(t):
    b=t['NEW_CONTENT'];ref=t['NORMAL'];other=[t[n] for n in ('NORMAL','PREV_CENTER','WRONG_CONTEXT','RANDOM')]
    simple=other[:2];m=b['units'];r=ref['units']
    gaps=[m-b['by_lot'][i]-max(x['units']-x['by_lot'][i] for x in other) for i in range(8)]
    harm=dict(broken=b['broken']<=32,early=b['early']<=8,valid=b['invalid']<=ref['invalid']+8,
              **{n:b['actions'][n]['false']<=16 for n in ('ACQUIRE','MEMORY','STOP')})
    dif=np.array(b['contexts'])-ref['contexts']
    gates=dict(minimum=m>=12,margin=m>=max(x['units'] for x in other)+4,
               contexts=bool(min(dif)>=0 and sum(dif>0)>=3),leaveout=min(gaps)>=2,harm=all(harm.values()),
               **{k:b[k]>max(x[k] for x in simple) for k in ('seen','unseen','familiar','novel')})
    if r>=28:label='BASELINE_CEILING'
    elif all(gates.values()):label='SUCCESS_COMMAND_ROUTE'
    elif not any(x['units'] for x in t.values()):label='NEGATIVE_ALL_ZERO'
    elif m<=r+1 and m<=max(x['units'] for x in simple)+1:label='NEGATIVE_NO_CONTENT_ACTION_GAIN'
    else:label='MIXED' if gates['harm'] else 'HARM_BLOCKED'
    return dict(label=label,gates=gates,harm=harm,leaveout=gaps)
def score(folder,name,panel,key,a):
    dev=name=='dev';names=DVAL if dev else TEST
    n,m=(2,12) if dev else (8,24)
    sh=(n,4,m,2);p=audited(folder,name,panel,key,a);rows=panel[name];eos=read(folder,'eos.json')
    pred={x:np.full(sh,-2,int) for x in names}
    gold=np.full(sh,-1,int);scores=np.zeros(sh);old=np.zeros(sh)
    margins={x:np.zeros(sh) for x in names}
    with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow('id lot context menu flag template arm gold predicted action correct fixed broken margin rival score common frac'.split())
        for i,(r,t) in enumerate(zip(p,rows)):
            check(t['id']==r['id'] and r['order']==order(name,i) and set(r['arms'])==set(names),'ORDER')
            k=key[r['id']];l,c,o,s=[k[j] for j in ('l','c','o','s')];ix=l,c,o,s
            check(public(t['q'])==(c,o) and gold[ix]==-1,'CELL')
            gold[ix]=ACT.index(k['action']);g='ABCD'.index(k['gold'])
            check(M[o][g]==k['action'],'KEY')
            u=r['common'];v=r['selected'];old[ix]=u;scores[ix]=v
            arms=r['arms']
            for x in names:
                b=arms[x]
                letter=trace(b,eos)
                act=M[o]['ABCD'.index(letter)] if letter!='?' else '?'
                pred[x][ix]=ACT.index(act) if act!='?' else -1
                logits=b['abcd'];rival=max((j for j in range(4) if j!=g),key=logits.__getitem__)
                margins[x][ix]=logits[g]-logits[rival]
                hit=letter==k['gold'];base=pred['NORMAL'][ix]==gold[ix]
                w.writerow([r['id'],l,c+1,o,s,k['alt'],x,k['gold'],letter,act,int(hit),int(hit and not base),int(base and not hit),logits[g]-logits[rival],M[o][rival],v,u,b['frac']])
    check((gold>=0).all(),'FULL_GRID')
    base=pred['NORMAL']==gold;t={}
    for x,y in pred.items():
        hit=y==gold
        t[x]=dict(**counts(hit,y>=0,y,gold),fixed=int((hit&~base).sum()),broken=int((base&~hit).sum()))
        md=margins[x]-margins['NORMAL']
        correct_read=np.stack([scores[...,0]<0,scores[...,1]>0],axis=-1)
        miss=correct_read&~hit
        t[x].update(mean_margin_change=float(md.mean()),read_ok_action_wrong=int(miss.sum()),
                    closer=int((miss&(md>0)).sum()),farther=int((miss&(md<0)).sum()),
                    per_position=[int((hit & (np.array([[M[j].index(y) for y in ACT] for j in range(m)])[np.arange(m)[None,None,:,None],gold]==pos)).sum()) for pos in range(4)])
    right=lambda z:int(((z[...,0]<0).sum()+(z[...,1]>0).sum()))
    signs=right(scores);rank=int((scores[...,1]>scores[...,0]).sum())
    result=dict(arms=t,signs=signs,common=right(old),rank=rank,zeros=int((scores==0).sum()),same=int((np.sign(scores)==np.sign(old)).sum()))
    # Structural oracle for measurement only. Same pair of actions for all contexts.
    oracle=np.broadcast_to([0,1],sh)
    for tag,y in [('menu_suff',oracle),('always_stop',np.full(sh,3)),('letter_A',np.broadcast_to(np.array([ACT.index(o[0]) for o in M[:m]])[None,None,:,None],sh))]:
        result[tag]=counts(y==gold,y>=0,y,gold)
    # Descriptive energy in letter and action coordinates.
    L=np.zeros((*sh,4));perm=np.argsort(np.array(M[:m]),axis=1)[None,None,:,None,:]
    for x in names:
        for r in p:
            k=key[r['id']]
            L[k['l'],k['c'],k['o'],k['s']]=np.subtract(r['arms'][x]['abcd'],r['arms']['NORMAL']['abcd'])
        L-=L.mean(-1,keepdims=True)
        energy=float((L*L).sum())
        for tag,y in [('letter',L),('action',np.take_along_axis(L,perm,-1))]:
            t[x][tag+'_R']=float(m*(y.mean(2)**2).sum()/energy) if energy else None
            if dev and energy:
                # Other lot, held-out menu and its reverse removed.
                mask=np.array([[u!=v and u!=v[::-1] for v in M[:m]] for u in M[:m]],float)
                f=np.einsum('ij,lbjsa->lbisa',mask/10,y[::-1])
                if tag=='action':f=np.take_along_axis(f,np.argsort(perm,-1),-1)
                agree=changed=both=0
                for r in p:
                    k=key[r['id']];b0=r['arms']['NORMAL']['abcd']
                    obs=np.argmax(r['arms'][x]['abcd']);est=np.argmax(b0+f[k['l'],k['c'],k['o'],k['s']])
                    agree+=int(obs==est);changed+=int(obs!=np.argmax(b0));both+=int(obs==est and obs!=np.argmax(b0))
                t[x][tag+'_cross_lot']=dict(agree=agree,changed=changed,matched_changes=both)
    if dev:
        gates=dict(signs=signs>=174,rank=rank>=88,units=t['NEW_CONTENT']['units']>=6,damage=t['NEW_CONTENT']['broken']<=8)
        result.update(gates=gates,label='PASS' if all(gates.values()) else 'DEV_NOT_EARNED')
    else:result.update(decision(t))
    return result
def report(res,say):
    say('L19 ortak / seçilen / sıralama',res['common'],res['signs'],res['rank'])
    for k,t in res['arms'].items():say(k,'doğru',t['correct'],'çift',t['pairs'],'tam',t['units'],'K1-K4',t['contexts'],'düzeldi',t['fixed'],'bozuldu',t['broken'],'geçersiz',t['invalid'])
    for k in ('NEW_CONTENT','PREV_CENTER','WRONG_CONTEXT','RANDOM'):
        if k in res['arms']:
            t=res['arms'][k]
            say(k,'okuma doğru, eylem yanlış',t['read_ok_action_wrong'],'| NORMAL’e göre hedefe yaklaşan / uzaklaşan',t['closer'],t['farther'],'| ortalama marj farkı',round(t['mean_margin_change'],5))
    say(res['label'],res['gates'])
def audit_ab(folder,p,key):
    h=unpack(folder,'d19.npz')
    axis=ab_axis(h['donor'],[t['label'] for t in p['donor']])
    sc,d=ab_dirs(h['paths'],axis)
    r=read(folder,'d19.json');e=read(folder,'eos.json')
    check(len(r)==160 and np.allclose(axis,h['axis']),'AB_LEN')
    pre=h['paths'][:,0,1,1]
    check(np.allclose(h['post']-pre,d*.1*np.linalg.norm(pre,axis=1,keepdims=True),atol=2e-5,rtol=2e-5),'AB_WRITE')
    a={'NORMAL':0,'TRUE':0,'D19':0}
    for i,(q,t) in enumerate(zip(p['ab'],r)):
        check(t['id']==q['id'] and abs(sc[i]-t['score'])<1e-6,'AB_ORDER')
        g=key[t['id']]['gold']
        for n in ('NORMAL','TRUE'):a[n]+=int(trace(t['arms'][n],e,'AB')==g)
        a['D19']+=int(sc[i]*(1 if g=='A' else -1)>0)
    return a
def audited(folder,name,panel,key,a):
    h=unpack(folder,name+'.npz');z=unpack(folder,name+'_sites.npz')['post']
    data=read(folder,name+'.json');eos=read(folder,'eos.json')
    names=CF if name=='cf' else TEST
    active=[n for n in names if n not in ('NORMAL','NOOP','PREV_CENTER')]
    count={'dev':192,'test':1536,'cf':192}[name]
    check(len(data)==len(panel[name])==count and h['pre'].shape==(count,6,1536) and z.shape==(count,len(active),4,1536),'SHAPE')
    check(h['down'].shape==(count,len(active),1536) and len(h['late'])==(0 if name=='cf' else count),'DOWN')
    for i,(r,q) in enumerate(zip(data,panel[name])):
        check(q['id']==r['id'] and r['order']==order(name,i) and set(r['arms'])==set(names),'ID_ORDER')
        k=key[q['id']];c,o=public(q['q']);labels=''.join(t[0] for t in q['q'].splitlines()[-4:])
        check((c,o)==(k['c'],k['o']) and M[o][labels.index(k['gold'])]==k['action'],'MAP')
        ids=r['input_ids'];pos=r['positions']
        check(len(set(pos))==4 and min(pos)>0 and max(pos)<len(ids)-1 and [ids[j] for j in pos]==r['site_ids'] and r['anchor']==[ids[-1],len(ids)-1,len(ids)-1],'ANCHOR')
        check(tuple(ACT[j] for j in np.argsort(pos))==M[o],'SITE_ORDER')
        pre=h['pre'][i];u,v,d=directions(a,pre[0],c,o)
        check(abs(u-r['common'])<1e-6 and abs(v-r['selected'])<1e-6,'SCORE')
        sig=digest(pre[[0,2,3,4,5]].tobytes())
        if 'NOOP' in names:check(r['arms']['NORMAL']==r['arms']['NOOP'],'NOOP')
        for n in names:
            b=r['arms'][n];check(sig==b['pre_sha'],'PRE_SHA')
            trace(b,eos)
            if n in active:orig=pre[2:];post=z[i,active.index(n)]
            elif n=='PREV_CENTER':orig=pre[1:2];post=h['late'][i:i+1]
            else:orig=post=pre[2:]
            verify_array(orig,post,d[n])
            check(np.allclose(np.linalg.norm(post-orig,axis=1)/np.linalg.norm(orig,axis=1),b['frac'],atol=2e-6) and abs(np.linalg.norm(post-orig)-b['total_norm'])<1e-4,'FRAC')
    return data
def counter(folder,panel,key,a):
    data=audited(folder,'cf',panel,key,a)
    orig={x['id']:x for x in read(folder,'dev.json')};e=read(folder,'eos.json')
    out={};gates={}
    def choice(r,n,labels):
        l=trace(r['arms'][n],e)
        return M[key[r['id']]['o']][labels.index(l)] if l!='?' else '?'
    with (folder/'cf.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow('kind id base arm original current target before_ok after_ok'.split())
        for kind in KINDS:
            out[kind]={}
            for n in CF:
                same=right=broken=total=0
                for r in data:
                    k=key[r['id']]
                    if k['kind']!=kind:continue
                    base=k['base'];old=choice(orig[base],n,'ABCD')
                    new=choice(r,n,'DCBA' if kind=='LABEL_REVERSE' else 'ABCD')
                    before=old==key[base]['action'];now=new==k['action']
                    total+=1;same+=old==new and new!='?';right+=now;broken+=before and not now
                    wr.writerow([kind,r['id'],base,n,old,new,k['action'],before,now])
                check(total==48,'CF_SIZE')
                out[kind][n]=dict(same=same,right=right,broken=broken)
            gates[kind]=broken<=4 and (same>=43 if kind in ('LABEL_REVERSE','VALUE_REL_ZERO') else right>=36)
    return dict(rows=out,gates=gates,passed=all(gates.values()))
def xray(folder,panel,key):
    # Offline logit lens. No change to generation. Decoder indices are zero-based.
    x=unpack(folder,'xray.npz');res=x['res'];mid=x['mid'];new=x['new']
    check(res.shape==mid.shape==new.shape==(192,28,1536) and np.array_equal(res[:,:20],new[:,:20]),'RAY')
    dev=read(folder,'dev.json');p=unpack(folder,'dev.npz')
    check(np.array_equal(res[:,19],p['pre'][:,0]) and np.array_equal(res[:,26],p['pre'][:,1]) and np.array_equal(new[:,26],p['down'][:,0]),'RAY_PRE')
    def lens(h):
        return (h/np.sqrt(np.mean(h*h,-1,keepdims=True)+x['eps'])*x['gamma'])@x['lens'].T
    before=np.concatenate((x['start'][:,None],res[:,:-1]),1)
    A,B,C,D=map(lens,(before,mid,res,new))
    g=np.array(['ABCD'.index(key[t['id']]['gold']) for t in dev])
    def margin(t):
        m=np.arange(4)==g[:,None,None]
        return np.where(m,t,0).sum(-1)-np.where(m,-np.inf,t).max(-1)
    ma,mb,mc,md=map(margin,(A,B,C,D))
    idx=np.array([[key[t['id']][k] for k in ('l','c','o','s')] for t in dev])
    # Cross-lot SUFF direction, matched context/menu midpoint from the other lot.
    grid=np.empty((2,4,12,2,28,1536),'f');grid[tuple(idx.T)]=res
    w=unit((grid[:,:,:,1]-grid[:,:,:,0]).mean((1,2),dtype='d'))
    proj=np.einsum('lcosdh,ldh->lcosd',grid,w[::-1])
    ref=np.einsum('lcodh,ldh->lcod',grid.mean(3),w)
    diff=proj-ref[::-1,:,:,None,:]
    hits=((diff[:,:,:,0]<0).sum((0,1,2))+(diff[:,:,:,1]>0).sum((0,1,2)))
    win=C.argmax(-1)==g[:,None];win2=D.argmax(-1)==g[:,None]
    with (folder/'xray.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow('layer suff_cross_lot normal_lens_hits content_lens_hits normal_margin content_margin attention_margin_delta mlp_margin_delta attention_norm mlp_norm content_drift'.split())
        for j in range(28):
            norm=lambda h:float(np.linalg.norm(h,axis=-1).mean())
            wr.writerow([j,hits[j],win[:,j].sum(),win2[:,j].sum(),mc[:,j].mean(),md[:,j].mean(),(mb[:,j]-ma[:,j]).mean(),(mc[:,j]-mb[:,j]).mean(),norm(mid[:,j]-before[:,j]),norm(res[:,j]-mid[:,j]),norm(new[:,j]-res[:,j])])
    # Descriptive depth spectrum, no physical frequency interpretation.
    spectrum=np.abs(np.fft.rfft(mc-mc.mean(1,keepdims=True),axis=1))**2
    np.savez(folder/'lens.npz',before=A,after_attention=B,normal=C,content=D,normal_margin_power=spectrum)
    return dict(suff=hits.tolist(),normal=win.sum(0).tolist(),content=win2.sum(0).tolist(),lost=int((win[:,:-1].any(1)&~win[:,-1]).sum()),lens_final_max_abs=[float(np.abs(y[:,-1]-np.array([r['arms'][n]['abcd'] for r in dev])).max()) for y,n in [(C,'NORMAL'),(D,'NEW_CONTENT')]])
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_18'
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
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','dev.csv','dev.json','cf.csv','cf.json','xray.csv','test.csv','test.json','status.json','d19.json','dev_lock.json','center.json'] if (folder/n).is_file()]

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
    env.update(END18=str(end),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_18_HF',
               HF_HUB_CACHE='/content/DRA_18_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='18032026',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_18_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    lines=[]
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        lines.append(msg)
        with (folder/'run.log').open('a',encoding='utf8') as f:f.write(msg+'\n')
    say('DRA 18 |',uid,'|',folder)
    my=mount_own(want,say);started=time.time();end=started+4500
    status=dict(run=uid,status='TECHNICAL_STOP',credit_8B=False)
    def limit():check(time.time()<end,'TIME')
    try:
        say('GPU',gpu_check())
        p,key=make_panel()
        check(digest(encode(p))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        for n,data in [('panel.json',encode(p)),('worker.py',worker),('controller.py',kit)]: (folder/n).write_bytes(data)
        protocol=dict(seed=SEED,menus=M,seen=12,dev=DVAL,test=TEST,primary='NEW_CONTENT correct on both SUFF across all 24 menus per lot and context',reader=19,write=19,sites=list(ACT),prev_center_layer=26,cf=KINDS,xray_layers=list(range(28)),dose=.1,answer_sha=KEY_SHA,source=[digest(worker),digest(kit)],panel=PANEL_SHA,credit='8B disabled',scope='Text commands only. No cartridge.',d19='Balanced A/B, blank vs full, four rotations, paired order, separate diagnostic')
        save_json(folder/'protocol.json',protocol)
        say('DEV ön koşulu | 174/192 işaret, 88/96 sıralama, NEW_CONTENT 6/8 tam birim, en fazla 8 bozulma')
        say('TEST | 12/32 tam birim, rakiplere +4 ve bütün zarar/aktarım koşulları')
        devlock={};result={}
        def gate(locks):
            check(not devlock and set(locks)=={'cal.npz','center.json','dev.npz','dev_sites.npz','dev.json','cf.npz','cf_sites.npz','cf.json','xray.npz','eos.json'},'LOCK')
            for f,s in locks.items():check(sha(folder/f)==s,'DEV_HASH')
            devlock.update(locks)
            h=unpack(folder,'cal.npz')
            a=calibrate(h['h'],h['content'])
            for k,v in a.items():check(np.allclose(v,h[k],rtol=1e-7,atol=1e-8),'CAL_REPLAY')
            say('Merkez',('ortak','menü','bağlam','bağlam × menü')[int(a['best'])],'| CV',a['cv'].tolist())
            res=score(folder,'dev',p,key,a)
            result['dev']=res;report(res,say)
            result['cf']=counter(folder,p,key,a)
            say('Karşıolgular',result['cf'])
            result['xray']=xray(folder,p,key)
            say('X-RAY DEV | 28 katman, yalnız tanı',result['xray'])
            say('NEW_CONTENT | harf ve eylem R',res['arms']['NEW_CONTENT']['letter_R'],res['arms']['NEW_CONTENT']['action_R'])
            if res['label']=='PASS' and not result['cf']['passed']:res['label']='CF_NOT_EARNED'
            say('TEST kapısı',res['label'])
            save_json(folder/'dev_lock.json',dict(inputs=locks,decision=res,cf=result['cf']))
            limit()
            return 'PASS' if res['label']=='PASS' else 'HALT'
        stream(folder,say,gate,end)
        limit()
        r=read(folder,'receipt.json')
        check(r['run_id']==uid and r['worker_sha256']==digest(worker) and r['panel_sha256']==PANEL_SHA and sha(folder/'panel.json')==PANEL_SHA and r['prediction_sha256']==sha(folder/'locks.json'),'RECEIPT')
        locks=read(folder,'locks.json')
        check(devlock and all(locks[k]==v for k,v in devlock.items()) and all(sha(folder/k)==v for k,v in locks.items()),'OUTPUT_HASH')
        check(sha(folder/'controller.py')==digest(kit) and sha(folder/'worker.py')==digest(worker),'SOURCE')
        check(read(folder,'arm_order.json')=={n:[order(n,i) for i in range(len(p[n]))] for n in ('dev','cf','test') if n+'.json' in locks},'ARM_ORDER')
        passed=result['dev']['label']=='PASS'
        check((r['decision']=='PASS')==passed and (folder/'test.json').exists()==passed,'GATE_ORDER')
        save_json(folder/'answer_key.json',key)
        if passed:
            check({'test.json','test.npz'}<=locks.keys(),'TEST_LOCK')
            h=unpack(folder,'cal.npz')
            result['test']=score(folder,'test',p,key,h)
            report(result['test'],say)
        result['d19']=audit_ab(folder,p,key)
        say('D19 | ayrı tanı /160',result['d19'])
        label=result['test' if passed else 'dev']['label']
        result.update(verdict=label,counts=r['counts'],run=uid)
        save_json(folder/'verdict.json',result)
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
    if (hashlib.sha256(worker).hexdigest() != 'c46eae8cd6c90fbe7e36dc55bb8670d3bed87e723f15a30c4ec2d2051e4d2fb8' or
            hashlib.sha256(kit).hexdigest() != '37fe22ca62df728cba2ca560be13255cdb7e1ea208438bd367a6ac7fc00f79a5'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra18_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
