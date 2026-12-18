# AKBASCORE · DRA 30 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 24 menü / L17 koşullu L26 sönümleme + L27 NEXT koruma / 7 kol / X-Ray • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 30 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_30 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 30 · bağımsız v1.0 · model süreci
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
SEED, BATCH = 30032026, 1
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

IDS=[32,33,34,35,1706,98706,7012,50669]
ARMS=['NORMAL','NOOP','BOTH','COMBO','GATED','HOLD','REVERSE']
SITES=['INPUT']+['L%d_%s'%(j,m) for j in range(28) for m in ['ATTN','MLP']]
KEEP=[35,44,45,53,54,56]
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
    bank=np.zeros((6,2,2,24,1536))
    # L17 single-prompt signed projections, centered within CAL template/layout/menu.
    z=x[...,0,:].mean(0)
    ctr=z.mean((3,4))
    ns=unit((z[:,:,:,[0,2]]-z[:,:,:,[1,3]]).mean((3,4)))
    ss=unit((z[...,1,:]-z[...,0,:]).mean(3))
    osig=unit((z[:,:,:,:2]-z[:,:,:,2:]).mean((3,4)))
    decoder=np.stack([ctr,ss,ns,osig])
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
    x=h[:,4].astype(float).reshape(2,2,2,24,8,1536)
    z=x.mean(0);mu=z.mean(3);b=mu-mu.mean(2,keepdims=True)
    D=np.empty((3,2,2,24,1536));audit=[]
    for t,k,o in itertools.product(range(2),range(2),range(24)):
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
def hold_fit(h):
    # One CAL axis per visible template/layout/menu. Project out SUFF and OPEN main effects.
    x=h.astype(float).reshape(2,2,2,24,4,2,6,1536).mean(0)
    z=x[...,4,:];last=x[...,5,:]
    n=(z[:,:,:,[0,2],1]-z[:,:,:,[1,3],1]).mean(3)
    s=(z[...,1,:]-z[...,0,:]).mean(3)
    o=(z[:,:,:,:2]-z[:,:,:,2:]).mean((3,4))
    q=unit(s);u=unit(o-(o*q).sum(-1,keepdims=True)*q)
    a=unit(n-(n*q).sum(-1,keepdims=True)*q-(n*u).sum(-1,keepdims=True)*u)
    check(max(abs((a*q).sum(-1)).max(),abs((a*u).sum(-1)).max())<1e-7,'PROTECT27')
    return np.stack([a,z.mean((3,4)),last.mean((3,4))]).astype(np.float32)
def verify(h,dec,B,D,U):
    check(h.shape==(7,6,1536) and np.array_equal(h[0],h[1]) and (h[:,0]==h[0,0]).all(),'REPLAY')
    plans,s,n,o=choose(h[0,0],dec)
    f,i=plans[2]
    check(np.linalg.norm(h[2,1].astype(float)-h[0,1]-f*B[5])<1e-4,'L21')
    check((h[3:,:4]==h[2,:4]).all(),'PRE26')
    pre=h[2,4].astype(float);d=D[0].astype(float)
    frac=np.linalg.norm(d)/np.linalg.norm(pre)
    delta=h[3,4].astype(float)-pre
    check(np.linalg.norm(delta-d*min(1.,.1/frac))<2e-4,'DELTA26')
    frac=np.linalg.norm(delta)/np.linalg.norm(pre)
    ref=3 if s>0 else 2
    check(np.array_equal(h[4],h[ref]) and (h[5:,:5]==h[4,:5]).all(),'GATE_STATE')
    a,m0,m1=U.astype(float)
    x,y=h[4,4:].astype(float)
    cap=.03*np.linalg.norm(y)
    diff=float((x-m0)@a-(y-m1)@a)
    corr=np.clip(diff,-cap,cap)*a if s>0 else np.zeros_like(a)
    for j,sign in [(5,1),(6,-1)]:
        check(np.linalg.norm(h[j,5].astype(float)-y-sign*corr)<.0003,'DELTA27')
    return s,n,o,[frac]+[frac if s>0 else 0.]*3
def project(x,axis,W,eps):
    a=x.astype(float)
    rms=np.sqrt((a*a).mean(-1)+eps)
    pred=(a@W.T)/rms[...,None]
    score=(a*axis).sum(-1)
    cosine=score/np.maximum(np.linalg.norm(a,axis=-1),1e-15)
    return np.concatenate([pred,score[...,None],cosine[...,None],rms[...,None]],-1)
PANEL_SHA='3fbdccc37d31b4cd3ecaaeba0467ec1e9a85e9be5f88eaf4a5297f4eb92e9048'
KEY_SHA='cc0680a595bb441c56ebee0cade77b79449f797607afb60d1deecb378f9e4547'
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
        check(time.time()<float(os.environ['END30']),'75_MIN')
        check(torch.cuda.max_memory_allocated()<=12*2**30 and torch.cuda.max_memory_reserved()<=13*2**30,'VRAM')
        check(stats['tokens']<=12304*256+10768*31 and stats['gen']<=10752 and stats['probe']<=1552 and stats['extra']<=496 and stats['decode']<=31*stats['gen'],'BUDGET')
    def pack(q):
        t=user_text(q)+'<|im_end|>\n<|im_start|>assistant\n'
        ids=tok.encode(t,add_special_tokens=False)
        check(0<len(ids)<=256 and ids[-1]==tok.encode('\n',add_special_tokens=False)[0],'ANCHOR')
        return ids

    modules=[m for layer in layers for m in (layer.input_layernorm,layer.post_attention_layernorm)]+[model.model.norm]
    proj=layers[22].self_attn.o_proj
    def clear():
        check(not layers[21]._forward_hooks and not layers[26]._forward_hooks and not layers[27]._forward_hooks and not proj._forward_hooks and not any(m._forward_pre_hooks for m in modules),'HOOK_LEAK')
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
        def family(module,args,out):
            check(len(box)==44 and not writes,'FAMILY_SITE')
            t,k,o=delta
            f,i=choose(box[35].cpu().numpy(),decoder[:,t,k,o])[0][ARMS.index(arm)]
            writes.append(i)
            if not f:return None
            h=out[0] if isinstance(out,tuple) else out
            check(h.size(1)==len(ids),'ANCHOR21')
            z=h.clone();z[0,-1]=h[0,-1]+f*directions[5,t,k,o]
            return (z,)+out[1:] if isinstance(out,tuple) else z
        def edit(module,args,out):
            check(len(box)==45 and len(writes)==1 and out.size(1)==len(ids),'WRITE_SITE')
            t,k,o=delta;i=writes[0]
            if i<0:
                writes.append(None);return None
            z=out.clone();d=directions[i,t,k,o]
            z[0,-1]=out[0,-1]+d
            writes.append(z[0,-1]-out[0,-1]-d)
            return z
        def damp(module,args,out):
            check(len(box)==54 and len(writes)==2,'SITE26')
            writes.append(arm)
            h=out[0] if isinstance(out,tuple) else out
            check(h.size(1)==len(ids),'ANCHOR26')
            if arm=='NOOP':
                z=h.clone();z[0,-1]=h[0,-1]+0.
            elif arm=='BOTH' or (arm!='COMBO' and writes[0] not in (1,2)):return None
            else:
                t,k,o=delta;d=menuvec[0,t,k,o]
                factor=(.10*h[0,-1].norm()/d.norm()).clamp(max=1.)
                z=h.clone();z[0,-1]=h[0,-1]+factor*d
            return (z,)+out[1:] if isinstance(out,tuple) else z
        def hold(module,args,out):
            check(len(box)==56 and len(writes)==3,'SITE27')
            writes.append(arm)
            if arm not in ('HOLD','REVERSE') or writes[0] not in (1,2):return None
            h=out[0] if isinstance(out,tuple) else out
            check(h.size(1)==len(ids),'ANCHOR27')
            t,k,o=delta;a,m0,m1=holdvec[:,t,k,o]
            y=h[0,-1];cap=.03*y.norm()
            diff=((box[54]-m0)*a).sum()-((y-m1)*a).sum()
            corr=diff.clamp(min=-cap,max=cap)*a
            z=h.clone();z[0,-1]=y+corr if arm=='HOLD' else y-corr
            return (z,)+out[1:] if isinstance(out,tuple) else z
        try:
            if observe:
                for i,m in enumerate(modules):handles.append(m.register_forward_pre_hook(tap(i)))
            if delta is not None:
                handles.append(layers[21].register_forward_hook(family))
                handles.append(proj.register_forward_hook(edit))
                handles.append(layers[26].register_forward_hook(damp))
                handles.append(layers[27].register_forward_hook(hold))
            out=model(input_ids=x,use_cache=True,return_dict=True,logits_to_keep=1)
        finally:
            for h in handles:h.remove()
        clear()
        check(len(writes)==4*int(delta is not None),'WRITE_COUNT')
        if writes and writes[1] is not None:
            check(np.linalg.norm(writes[1].cpu().numpy())<.0001,'O_PROJ_DELTA')
        st=None
        if observe:
            check(len(box)==57,'HOOK_COUNT')
            st=torch.stack([box[i] for i in range(57)]).cpu().numpy()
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
    cal=[];pool=np.zeros((2,2,57,1536))
    for j,row in enumerate(panel['cal']):
        h=run(pack(row['q']))
        cal.append(h[KEEP])
        t,k,o=row['stratum']
        if j%2:pool[t,k]+=(1 if j%4==1 else -1)*h
        if j%384==383:log('CAL',j+1,stats)
    axis=pool/96.
    strength=np.linalg.norm(axis,axis=-1)
    axis/=np.maximum(strength[...,None],1e-12)
    check(np.isfinite(axis).all() and strength[:,:,35].min()>1e-8,'NEXT_AXIS')
    cal=np.stack(cal)
    bank,reader,decoder=fit(cal)
    D,audit=suppress(cal)
    U=hold_fit(cal);holdvec=torch.tensor(U,device="cuda")
    menuvec=torch.tensor(D,device='cuda')
    log('L26 CAL median fraction',float(np.median(audit[:,6])))
    np.savez(folder/'cal.npz',U=U,D=D,audit=audit,h=cal,bank=bank,reader=reader,decoder=decoder,axis=axis,strength=strength)
    lock=hfile(folder/'cal.npz');log('CAL_LOCK',lock)
    directions=torch.tensor(bank,device='cuda',dtype=torch.float32)
    trace=[];W=lens.astype(float)*gamma
    for j,row in enumerate(panel['test']):
        ids=pack(row['q']);t,k,o=row['stratum']
        states={};ans={}
        for a in order(j):
            states[a],ans[a]=run(ids,a,None if a=='NORMAL' else (t,k,o))
        if j%96==0:check(run(ids,'BARE')[1]==ans['NORMAL'],'PASSIVE_REPLAY')
        st=np.stack([states[a] for a in ARMS])
        check(ans['NORMAL']==ans['NOOP'] and np.array_equal(st[0],st[1]),'NOOP')
        check((st[:,:44]==st[0,:44]).all() and (st[3:,:54]==st[2,:54]).all() and (st[5:,:56]==st[4,:56]).all(),'PRE')
        ss=verify(st[:,KEEP],decoder[:,t,k,o],bank[:,t,k,o],D[:,t,k,o],U[:,t,k,o])[0]
        ref='COMBO' if ss>0 else 'BOTH'
        check(ans['GATED']==ans[ref] and np.array_equal(st[4],st[ARMS.index(ref)]),'GATE')
        if ss<0:check(ans['HOLD']==ans['REVERSE']==ans['BOTH'] and (st[5:]==st[2]).all(),'CLOSED')
        trace.append(project(st,axis[t,k],W,float(model.model.norm.variance_epsilon)))
        buffer.append(st[:,KEEP])
        records.append(dict(id=row['id'],input_ids=ids,arms=ans,order=order(j)))
        if len(buffer)==96:
            name='states_%02d.npz'%len(chunks)
            np.savez(folder/name,h=np.stack(buffer),sample=st)
            buffer.clear();chunks.append(name)
            log('DRA30',j+1,'/1536',stats)
    budget()
    check(before==fingerprint(model) and not buffer and len(chunks)==16 and hfile(folder/'cal.npz')==lock,'FROZEN_END')
    np.savez(folder/'trace.npz',data=np.stack(trace))
    (folder/'raw.json').write_bytes(encode(records))
    return dict(stats=stats,prediction_sha256=hfile(folder/'raw.json'),states={n:hfile(folder/n) for n in chunks+['lens.npz','cal.npz','trace.npz']})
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

IDS=[32,33,34,35,1706,98706,7012,50669]
ARMS=['NORMAL','NOOP','BOTH','COMBO','GATED','HOLD','REVERSE']
SITES=['INPUT']+['L%d_%s'%(j,m) for j in range(28) for m in ['ATTN','MLP']]
KEEP=[35,44,45,53,54,56]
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
    bank=np.zeros((6,2,2,24,1536))
    # L17 single-prompt signed projections, centered within CAL template/layout/menu.
    z=x[...,0,:].mean(0)
    ctr=z.mean((3,4))
    ns=unit((z[:,:,:,[0,2]]-z[:,:,:,[1,3]]).mean((3,4)))
    ss=unit((z[...,1,:]-z[...,0,:]).mean(3))
    osig=unit((z[:,:,:,:2]-z[:,:,:,2:]).mean((3,4)))
    decoder=np.stack([ctr,ss,ns,osig])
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
    x=h[:,4].astype(float).reshape(2,2,2,24,8,1536)
    z=x.mean(0);mu=z.mean(3);b=mu-mu.mean(2,keepdims=True)
    D=np.empty((3,2,2,24,1536));audit=[]
    for t,k,o in itertools.product(range(2),range(2),range(24)):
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
def hold_fit(h):
    # One CAL axis per visible template/layout/menu. Project out SUFF and OPEN main effects.
    x=h.astype(float).reshape(2,2,2,24,4,2,6,1536).mean(0)
    z=x[...,4,:];last=x[...,5,:]
    n=(z[:,:,:,[0,2],1]-z[:,:,:,[1,3],1]).mean(3)
    s=(z[...,1,:]-z[...,0,:]).mean(3)
    o=(z[:,:,:,:2]-z[:,:,:,2:]).mean((3,4))
    q=unit(s);u=unit(o-(o*q).sum(-1,keepdims=True)*q)
    a=unit(n-(n*q).sum(-1,keepdims=True)*q-(n*u).sum(-1,keepdims=True)*u)
    check(max(abs((a*q).sum(-1)).max(),abs((a*u).sum(-1)).max())<1e-7,'PROTECT27')
    return np.stack([a,z.mean((3,4)),last.mean((3,4))]).astype(np.float32)
def verify(h,dec,B,D,U):
    check(h.shape==(7,6,1536) and np.array_equal(h[0],h[1]) and (h[:,0]==h[0,0]).all(),'REPLAY')
    plans,s,n,o=choose(h[0,0],dec)
    f,i=plans[2]
    check(np.linalg.norm(h[2,1].astype(float)-h[0,1]-f*B[5])<1e-4,'L21')
    check((h[3:,:4]==h[2,:4]).all(),'PRE26')
    pre=h[2,4].astype(float);d=D[0].astype(float)
    frac=np.linalg.norm(d)/np.linalg.norm(pre)
    delta=h[3,4].astype(float)-pre
    check(np.linalg.norm(delta-d*min(1.,.1/frac))<2e-4,'DELTA26')
    frac=np.linalg.norm(delta)/np.linalg.norm(pre)
    ref=3 if s>0 else 2
    check(np.array_equal(h[4],h[ref]) and (h[5:,:5]==h[4,:5]).all(),'GATE_STATE')
    a,m0,m1=U.astype(float)
    x,y=h[4,4:].astype(float)
    cap=.03*np.linalg.norm(y)
    diff=float((x-m0)@a-(y-m1)@a)
    corr=np.clip(diff,-cap,cap)*a if s>0 else np.zeros_like(a)
    for j,sign in [(5,1),(6,-1)]:
        check(np.linalg.norm(h[j,5].astype(float)-y-sign*corr)<.0003,'DELTA27')
    return s,n,o,[frac]+[frac if s>0 else 0.]*3
def project(x,axis,W,eps):
    a=x.astype(float)
    rms=np.sqrt((a*a).mean(-1)+eps)
    pred=(a@W.T)/rms[...,None]
    score=(a*axis).sum(-1)
    cosine=score/np.maximum(np.linalg.norm(a,axis=-1),1e-15)
    return np.concatenate([pred,score[...,None],cosine[...,None],rms[...,None]],-1)
PANEL_SHA='3fbdccc37d31b4cd3ecaaeba0467ec1e9a85e9be5f88eaf4a5297f4eb92e9048'
KEY_SHA='cc0680a595bb441c56ebee0cade77b79449f797607afb60d1deecb378f9e4547'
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
    r=read(folder,'receipt.json');raw=read(folder,'raw.json')
    check(r['prediction_sha256']==sha(folder/'raw.json') and r['panel_sha256']==PANEL_SHA and r['worker_sha256']==sha(folder/'worker.py'),'LOCK')
    check(r['run_id']==folder.name and r['stats']['gen']==10752 and r['stats']['probe']==1552,'COUNT')
    check(len(raw)==1536 and sum(len(t['ids'])-1 for row in raw for t in row['arms'].values())==r['stats']['decode'],'RECORDS')
    def get(name):
        check(sha(folder/name)==r['states'][name],'SHA')
        return unpack(folder,name)
    def table(name,header,rows):
        with (folder/name).open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    lens=get('lens.npz');W=lens['W'].astype(float)*lens['gamma'];eps=float(lens['eps'])
    cal=get('cal.npz');bank,reader,decoder=fit(cal['h']);axis=cal['axis']
    for n,v in [('bank',bank),('reader',reader),('decoder',decoder)]:check(np.allclose(cal[n],v,atol=1e-7),'CAL')
    c=cal['h'].reshape(2,2,2,24,4,2,6,1536).astype(float)
    d=(c[:,:,:,:,[0,2],1]-c[:,:,:,:,[1,3],1]).mean((0,3,4))
    check(np.allclose(d,axis[:,:,KEEP]*cal['strength'][:,:,KEEP,None],atol=1e-7),'AXIS')
    U=hold_fit(cal['h']);hold_rows=[]
    check(np.allclose(U,cal['U'],atol=1e-6),'HOLD_REPLAY')
    D,audit=suppress(cal['h'])
    check(np.allclose(D,cal['D'],atol=1e-6),'D_REPLAY')
    table('geometry.csv','template layout menu raw protected dose fraction cos_wrong max_overlap',audit)
    T=get('trace.npz')['data']
    check(T.shape==(1536,7,57,11) and np.array_equal(T[:,0],T[:,1]),'TRACE')
    shape=(7,2,2,2,24,2,2,2)
    Y=np.empty(shape+(57,4));R=np.empty(shape+(57,3));P=np.full(shape,-2)
    grid={};cells=[];signals=[];err=0.
    for j,t in enumerate(raw):
        if j%96==0:data=get('states_%02d.npz'%(j//96))
        u=t['id'];l,v,k,o,c,s=key[u];ix=(l,v,k,o,c//2,c%2,s)
        row=p['test'][j];arms=t['arms']
        check(u==row['id'] and row['stratum']==[v,k,o] and ix not in grid and t['order']==order(j) and set(arms)==set(ARMS),'GRID')
        grid[ix]=u;lab=['ABCD','DCBA'][k];perm=[ord(lab[M[o].index(a)])-65 for a in ACT]
        h=data['h'][j%96];ss,nn,oo,doses=verify(h,decoder[:,v,k,o],bank[:,v,k,o],D[:,v,k,o],U[:,v,k,o])
        axis27,m0,m1=U[:,v,k,o].astype(float)
        check(arms['GATED']==arms['COMBO' if ss>0 else 'BOTH'],'GATE_REPLAY')
        if ss<0:check(arms['HOLD']==arms['REVERSE']==arms['BOTH'],'CLOSED_REPLAY')
        hold_rows.append([u,int(ss>0),(h[4,4]-m0)@axis27,*((h[4:,5]-m1)@axis27),np.linalg.norm(h[5,5]-h[4,5])/np.linalg.norm(h[4,5])])
        check(np.allclose(project(h,axis[v,k,KEEP],W,eps),T[j][:,KEEP],atol=1e-7),'TRACE_6')
        if j%96==95:check(np.allclose(project(data['sample'],axis[v,k],W,eps),T[j],atol=1e-7),'TRACE_57')
        check(arms['NORMAL']==arms['NOOP'],'NOOP')
        signals.append([u,l,v,lab,o,c+1,s,ss,nn,oo,int((ss>0)==bool(s)),int((nn>0)==(c%2==0)),int((oo>0)==(c<2))])
        target=(('ACQUIRE','MEMORY'),('ACQUIRE','RESOLVE'),('STOP','MEMORY'),('STOP','RESOLVE'))[c][s]
        for i,a in enumerate(ARMS):
            z=(i,)+ix;ans=arms[a];letter=parse(ans,set(r['eos_ids']),'LETTER')
            act=M[o][lab.index(letter)] if letter!='?' else '?'
            P[z]=ACT.index(act) if act!='?' else -1
            err=max(err,float(abs(T[j,i,-1,:8]-ans['prefix']).max()))
            Y[z]=T[j,i,:,:4][:,perm];R[z]=T[j,i,:,8:]
            cells.append([u,l,v,lab,o,c+1,s,a,target,act,int(target==act),([0.]*3+doses)[i],*np.array(ans['prefix'])[perm]])
    check(err<.005 and len(grid)==1536 and P.min()>=-1,'LENS')
    table('cells.csv','id lot template layout menu K SUFF arm target choice correct fraction26 ACQUIRE MEMORY RESOLVE STOP',cells)
    table('signals.csv','id lot template layout menu K SUFF score_S score_N score_O S_ok N_ok O_ok',signals)
    hit=P==np.array([[[0,1],[0,2]],[[3,1],[3,2]]])
    m=Y[...,1]-Y[...,2]
    def gap(x):return x[...,0,:,:]-x[...,1,:,:]
    def step(x):return np.diff(x,axis=-1,prepend=x[...,:1])
    g=gap(m);inc=step(g)
    rms=R[...,2];direct=gap(step(m*rms)/rms)
    readgap=gap(R[...,0]);cosgap=gap(R[...,1])
    pair=hit[...,1].all(-1);op=hit[...,0].all(-2)
    cross=(m[...,0,1,:]>0)&(m[...,1,1,:]<0)
    fam=np.isin(P[...,1],[1,2]).all(-1)
    fixed=(P[...,0,1]==P[...,1,1])&(P[...,0,1]>=0)
    reports={};paths=[];loc=[];pairs=[];drops={}
    for i,a in enumerate(ARMS):
        q=pair[i];h=hit[i]
        reports[a]=dict(right=int(h.sum()),NEXT=int(q.sum()),units=int(q.all(3).sum()),OPEN=int(op[i].sum()),
            same=int(fixed[i].sum()),family_pairs=int(fam[i].sum()),family_same=int((fixed[i]&fam[i]).sum()),
            fixed=int((h&~hit[0]).sum()),broken=int((~h&hit[0]).sum()),invalid=int((P[i]<0).sum()),
            early_resolve=int((P[i,...,0]==2).sum()),wrong_memory=int(((P[i]==1)&~h).sum()))
        d=reports[a]
        # Spread across all four displayed letters of the mean scores over 8 conditions.
        def spread(j):
            mean=Y[i,...,j,:].mean(axis=(4,5,6))
            return float(np.sqrt(np.mean((mean-mean.mean(-1,keepdims=True))**2)))
        d.update(bias26=spread(54),bias_final=spread(56),
            full192=int(h.all((3,4,5,6)).sum()),right0=int(h[...,0].sum()),right1=int(h[...,1].sum()),
            by_group=[int(np.take(q,v,axis=k).sum()) for k in range(3) for v in (0,1)],
            per_action=[int(h[:,:, :, :, :,:,s][:,:,:,:,m0,:].sum()) if s==0 else int(h[...,s][...,m0].sum()) for s,m0 in [(0,0),(1,0),(1,1),(0,1)]])
        check(sum(d['per_action'])==d['right'],'ACTION_COUNTS')
        say(a,d)

        z=g[i,...,1,:];delta=inc[i,...,1,:];rawstep=direct[i,...,1,:]
        strata=delta.mean((3,4));lots=strata.mean((1,2))
        b=36+int(lots[0,36:].argmin())
        stable=bool((strata[...,b]<0).all())
        drops[a]=dict(site=SITES[b],lot0=float(lots[0,b]),lot1=float(lots[1,b]),consistent=stable)
        say('XRAY',a,drops[a])
        for j,name in enumerate(SITES):
            x=z[...,j];pr=z[...,max(0,j-1)]
            paths.append([a,name,x.mean(),delta[...,j].mean(),rawstep[...,j].mean(),(delta[...,j]-rawstep[...,j]).mean(),
                g[i,...,0,j].mean(),(x-g[i,...,0,j]).mean(),(readgap[i,...,1,j]>0).sum(),cosgap[i,...,1,j].mean(),
                (x>0).sum(),((pr>0)&(x<=0)).sum(),((pr<=0)&(x>0)).sum(),cross[i,...,j].sum(),
                np.median(abs(m[i,...,1,j].mean(-1)))])
            loc.append([a,name,int(j==b),*lots[:,j],*strata[...,j].flatten()])
        for ix in np.ndindex(q.shape):
            ids=[grid[ix+(n,1)] for n in (0,1)]
            pairs.append([a,*ids,int(q[ix]),int(fam[i][ix]),int(fixed[i][ix]),SITES[b],delta[ix][b],z[ix][-1],int(cross[i][ix][-1])])
    table('pairs.csv','arm N1 N0 correct family same site delta final_gap lens_cross',pairs)
    table('summary.csv','arm '+' '.join(reports['NORMAL']),([a,*d.values()] for a,d in reports.items()))
    table('xray.csv','arm site gap1 delta direct rms_effect gap0 interaction read_rank_384 cosine_gap positive_384 lost gained lens_cross_384 median_abs_midpoint',paths)
    table('localization.csv','arm site selected lot0 lot1 L0T0K0 L0T0K1 L0T1K0 L0T1K1 L1T0K0 L1T0K1 L1T1K0 L1T1K1',loc)
    n,b,c,d,a=[reports[x] for x in ['NORMAL','BOTH','COMBO','GATED','HOLD']]
    others=[r for name,r in reports.items() if name!='HOLD']
    def safe(r):
        return r['broken']<=32 and all(r[k]<=n[k]+8 for k in ('invalid','early_resolve','wrong_memory'))
    gate_effect=dict(right=d['right']>c['right'],broken=d['broken']<c['broken'],next_retained=d['NEXT']>=c['NEXT'],safe=safe(d))
    gates=dict(units=a['units']>=4 and a['units']>=max(r['units'] for r in others)+2,
        pairs=a['NEXT']>max(r['NEXT'] for r in others),
        accuracy=a['right']>max(r['right'] for r in others),
        groups=all(x>max(y,z) for x,y,z in zip(a['by_group'],n['by_group'],d['by_group'])),
        open_pairs=a['OPEN']>=max(n['OPEN'],b['OPEN']) and a['right0']>=n['right0'],harm=safe(a))
    if all(gates.values()):label='HOLD_ROUTE_CANDIDATE'
    elif not gates['harm'] or not gates['open_pairs']:label='HARM_BLOCKED'
    elif not gates['pairs']:label='NO_PAIR_ADVANTAGE'
    else:label='MIXED'
    say('GATED vs COMBO',gate_effect)
    say('HOLD',label,gates,'| 8B kapalı')
    table('hold.csv','id gate centered26 gated27 hold27 reverse27 frac27',hold_rows)
    save_json(folder/'verdict.json',dict(label=label,gates=gates,gate_effect=gate_effect,drops=drops,arms=reports,lens_error=err,credit_8B=False,
        interpretation='Known menu set. GATED comparison is diagnostic. HOLD alone is primary. L26_MLP and L27_MLP traces include edits. Per-action order ACQUIRE MEMORY RESOLVE STOP.',
        trace='raw.json order x protocol arms x sites x [A B C D ACQUIRE MEMORY RESOLVE STOP (first-token lens), NEXT dot, cosine, RMS].'))
    return label
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_30'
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
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','cells.csv','pairs.csv','hold.csv','geometry.csv','xray.csv','trace.npz','localization.csv','signals.csv','summary.csv','raw.json','status.json','protocol.json','key.json'] if (folder/n).is_file()]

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
    env.update(END30=str(end),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_XET='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DOWNLOAD_TIMEOUT='120',
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_30_HF',
               HF_HUB_CACHE='/content/DRA_30_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='30032026',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_30_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    lines=[]
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        lines.append(msg)
        with (folder/'run.log').open('a',encoding='utf8') as f:f.write(msg+'\n')
    say('DRA 30 |',uid,'|',folder)
    my=mount_own(want,say);started=time.time();end=started+4500
    status=dict(run=uid,status='TECHNICAL_STOP',credit_8B=False)
    def limit():check(time.time()<end,'TIME')
    try:
        say('GPU',gpu_check())
        p,key=make_panel()
        check(digest(encode(p))==PANEL_SHA and digest(encode(key))==KEY_SHA,'PANEL_PIN')
        for n,data in [('panel.json',encode(p)),('worker.py',worker),('controller.py',kit)]: (folder/n).write_bytes(data)

        protocol=dict(seed=SEED,menus=M,sites=SITES,arms=ARMS,panel=PANEL_SHA,answer_sha=KEY_SHA,source=[digest(worker),digest(kit)],
            design='Two CAL and two EVAL lots. Visible templates/layouts/menus shared. BOTH and COMBO refit DRA29. GATED uses COMBO only on positive L17 score, BOTH otherwise. HOLD restores L26 centered projection along CAL S1 NEXT contrast orthogonal to OPEN and SUFF main effects after L27, 3 percent cap, only when gate open. REVERSE same norm opposite sign. No logits or gold used in edits.',
            primary='HOLD NEXT all 24 menus, 16 units. >=4 and >=2 over every rival. Pair, accuracy, group, OPEN and safety gates required. GATED vs COMBO secondary.',credit='8B disabled')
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
    if (hashlib.sha256(worker).hexdigest() != '5f3e7e7a33dbf61b88a717033d1306053b56a58ea14ad9496e26c7f8a8abba95' or
            hashlib.sha256(kit).hexdigest() != 'a71964f588f764d19fde4e471a852aa49ebf7bf34caff7cedfdac61de3653c7e'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra30_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
