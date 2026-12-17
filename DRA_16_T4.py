# AKBASCORE · DRA 16 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 80 senaryo / 3 varyant / BASE 8 kol + ROUTE • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 16 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_16 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 16 · bağımsız v1.0 · model süreci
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
SEED, BATCH = 161024, 4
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
DOSES=[.10]
ARMS=['NORMAL','NOOP','TRUE','SHAM','PLUS','MINUS','PRIOR','SELECT']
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
    u=np.random.default_rng(161025).standard_normal(v.shape).astype('f')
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
    return dict(site=26,dose=.10,reader_layer=19,bias={k:float((z*x).mean()) for k,x in scores.items()})
def adjust(rows,scores,lock):
    z=factors(rows)
    return {k+'_C':x-z*lock['bias'][k] for k,x in scores.items()}


def neutral(q):
    import re
    rec=re.findall(r'([A-Z]) = (\d\d)',q)
    names=[s for s,n in rec]
    one,=[n for s,n in rec if names.count(s)==1]
    return re.sub(r' = \d\d',' = '+one,q)
def reference_scores(h,ab,axis):
    n=len(h)
    ensure(h.shape==(n,4,1536) and ab.shape==(n,4,2) and np.isfinite(ab).all(),'REFERENCE')
    mat=project(h.reshape(n*4,1,1536),axis).reshape(n,4)
    def paired(z):return ((z-z[np.arange(n)^1])/2).mean(1)
    return dict(RAW=paired(mat),LOGIT8=paired(ab[:,:,0]-ab[:,:,1]))
def centers(rows,score,ref,lock):
    z=factors(rows)
    return {name:score[m]-ref[m]-z*lock['residual'][m] for m,name in [('RAW','CENTER'),('LOGIT8','LM_CENTER')]}
def lock_center(rows,ch,cal,axis,orth,rh,ab):
    lock=calibrate(rows,ch,cal,axis,orth)
    ref=reference_scores(rh,ab,axis)
    lock['residual']={m:lock['bias'][m]-float((factors(rows)*v).mean()) for m,v in ref.items()}
    return lock

def blank(q):
    import re
    t,n=re.subn(r' = [0-9]{2}(?![0-9])',' = 00',q)
    ensure(n==4 and repetition(q)==repetition(t),'BLANK')
    return t
def project_path(states,v):
    ensure(states.dtype==np.float32 and states.shape[1:]==(4,4,1536) and np.isfinite(states).all(),'PATH')
    # Per view and layer. Each pair consists only of swapped options for one question.
    z=np.einsum('bvlh,lh->bvl',states,v,dtype=np.float64,optimize=False)
    return ((z-z[np.arange(len(z))^1])/2).mean(axis=1)
def path_inputs(before,after,ab,v,logs):
    ensure(before.shape==after.shape and ab.shape==(len(logs),4,2) and len(before)==len(logs) and np.isfinite(ab).all(),'PATH_ALIGNMENT')
    p=project_path(before,v);q=project_path(after,v)
    m=(ab[:,:,0]-ab[:,:,1]).mean(1)
    return q-p,q,logs-(m-m[np.arange(len(m))^1])/2
def calibrate_path(rows,parts):
    z=factors(rows)[:,None];delta,post,lm=parts
    db=(delta*z).mean(0);pb=(post*z).mean(0)
    scale=np.sqrt(np.mean((delta-z*db)**2,axis=0))
    ensure(np.isfinite(scale).all() and min(scale)>1.e-7,'PATH_SCALE')
    return dict(layers=LAYERS,scale=scale.tolist(),delta=db.tolist(),post=pb.tolist(),lm=float((lm*z[:,0]).mean()))
def movement(rows,parts,lock):
    z=factors(rows)[:,None];delta,post,lm=parts;c=lock['motion']
    d=(delta-z*c['delta'])/c['scale']
    p=(post-z*c['post'])/c['scale']
    scores=dict(MOVE=d.mean(1),STATIC=p.mean(1),LM_MOVE=lm-z[:,0]*c['lm'])
    for i,l in enumerate(LAYERS):scores['D'+str(l)]=d[:,i]
    ensure(all(np.isfinite(a).all() for a in scores.values()),'PATH_FINITE')
    return scores
def decide19(before,after,v,rows,lock,d19,normal):
    # Four rotations, both presentation orders, one world only.
    d=after[:,:,0].astype(float)-before[:,:,0].astype(float)
    x=(d*v[0]).sum(2)
    votes=(x-x[np.arange(len(x))^1])/2-factors(rows)[:,None]*lock['motion']['delta'][0]
    sign=np.sign(d19).astype('f')
    ensure(np.allclose(votes.mean(1)/lock['motion']['scale'][0],d19,atol=1e-8),'L19_VIEW_CHECK')
    natural=np.array([{'A':1,'B':-1}.get(choice(o),0) for o in normal])
    fire=(natural*sign<0)&((np.sign(votes)==sign[:,None]).sum(1)>=3)
    return sign,sign*fire,votes
ROUTE=['NORMAL','NOOP','AMP','BIND','WRONG','CTRL']
ACTIONS=('ACQUIRE','MEMORY','RESOLVE','STOP')
MENUS=((0,1,2,3),(3,2,1,0),(1,0,3,2),(2,3,0,1))
def route_axes(h,y):
    # DEV sorted by nuisance, context, menu, flag. No correct action in DEV data.
    ensure(h.shape==(128,2,1536) and np.isfinite(h).all(),'DEV_SHAPE')
    y=np.array(y).reshape(4,4,4,2)
    ensure(np.array_equal(y,np.broadcast_to([0,1],y.shape)),'DEV_BALANCE')
    u=h.astype(float).reshape(4,4,4,2,2,1536)
    r=u[:,:,:,:,0,:]
    def read(z):
        return unit((z[:,:,:,1]-z[:,:,:,0]).mean((0,1,2))),z.mean((0,1,2,3))
    held=0
    for i in range(4):
        w,m=read(np.delete(r,i,axis=0))
        held+=int((((r[i]-m)@w>0)==y[i]).sum())
    w,m=read(r)
    dif=(u[:,:,:,1,1]-u[:,:,:,0,1]).mean(0)
    amp=unit(dif.mean((0,1)))
    # Remove menu-specific common sufficiency component, then project off AMP.
    v=dif-dif.mean(0,keepdims=True)
    v=unit(v-(v@amp)[:,:,None]*amp)
    ctrl=np.random.default_rng(161188).normal(size=v.shape)
    ctrl-= (ctrl@amp)[:,:,None]*amp
    ctrl=unit(ctrl-(ctrl*v).sum(2,keepdims=True)*v)
    return w,m,amp,v,ctrl,held
def route_plan(z,rows):
    # Read only the two public context fields and displayed menu, never the SUFF digit.
    cs=[];ms=[]
    for r in rows:
        q=r['question'];suffix=q.split('Channel OPEN=')[1].splitlines()[0]
        cs.append(('1. Future request NEXT=1.','1. Future request NEXT=0.','0. Future request NEXT=1.','0. Future request NEXT=0.').index(suffix))
        ms.append(MENUS.index(tuple(ACTIONS.index(x[3:]) for x in q.splitlines()[-4:])))
    return cs,ms
def route_dirs(z,rows,axes):
    w,m,amp,v,ctrl,held=axes
    c,o=route_plan(z,rows)
    scores=((z.astype(float)-m)*w).sum(1)
    sign=np.sign(scores)[:,None]
    return scores,{n:(sign*a).astype('f') for n,a in [('NOOP',amp*0),('AMP',amp),('BIND',v[c,o]),('WRONG',v[[3-i for i in c],o]),('CTRL',ctrl[c,o])]}
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','PLUS','MINUS','PRIOR','SELECT']
def validate_panel(p):
    ensure(set(p)==set(['D','C','RD','RT']+VAR),'SPLITS')
    for s,rows in p.items():
        if s in ('RD','RT'):
            ensure(len(rows)==(128 if s=='RD' else 512) and all(set(q)==({'question','id','flag'} if s=='RD' else {'question','id'}) for q in rows),'ROUTE_FIELDS')
            continue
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
    ensure([tok.encode(x,add_special_tokens=False) for x in 'ABCD']==[[32],[33],[34],[35]],'TOKENS')
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);ensure(151645 in eos,'EOS')
    rng=random.Random(161027);calls=0;total=0;locked={};order=[];anchor=set()
    def save(name,obj):
        f=folder/name;f.write_text(js(obj),encoding='utf8');locked[name]=hfile(f)
    def store_np(name,**data):
        f=folder/name;np.savez_compressed(f,**data);locked[name]=hfile(f)
    def prepare(rows):
        ids=tok([prompt(q['question']) for q in rows],add_special_tokens=False)['input_ids']
        anchor.update((len(x)-1,x[-1]) for x in ids)
        ensure(len(anchor)==1 and max(map(len,ids))<=256,'ANCHOR_ALIGNMENT')
        return torch.tensor(ids,device=next(model.parameters()).device)
    for rows in [panel[n] for n in ['D','C']+VAR]:
        for i in range(0,len(rows),4):prepare(rows[i:i+4])
    log('ANCHOR PASS | position, token',anchor)
    masked=0
    def run(ids,sites,edit=None,probe=False):
        nonlocal calls,total,masked
        if probe:masked+=len(ids)
        else:total+=len(ids)
        ensure(total<=14400 and masked<=4992,'GENERATION_BUDGET')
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
            ensure(time.monotonic()-start<7200,'GPU_TIME')
            try:
                if step==0:
                    for l in sites:hooks.append(layers[l].register_forward_hook(capture(l)))
                logits=model(input_ids=ids,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,:]
                calls+=1
            finally:
                for hook in hooks:hook.remove()
                hooks.clear()
            ensure(bool(torch.isfinite(logits).all()),'LOGITS')
            if probe:return logits[:,[32,33]].double().cpu().numpy(),box
            top=logits.argmax(-1);tokens=top.tolist()
            if step==0:first=logits[:,[32,33,34,35]].tolist()
            for j,t in enumerate(tokens):
                if not done[j]:seq[j].append(t);done[j]=t in eos
            if all(done):break
            ids=torch.cat((ids,top[:,None]),1)
        res=[]
        for j,s in enumerate(seq):
            txt=tok.decode(s[:-1] if done[j] else s,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            res.append(dict(ids=s,text=txt,terminated=done[j],A=first[j][0],B=first[j][1],C=first[j][2],D=first[j][3],top=s[0]))
        return res,box
    refs=0
    def reference(rows):
        nonlocal calls,refs
        hs=[];ab=[]
        for d in range(4):
            ids=prepare([dict(question=rotate(neutral(q['question']),d)) for q in rows])
            buf=[]
            def grab(mod,args,out):buf.append(out[:,-1,:].detach().cpu().numpy().copy())
            handle=layers[19].register_forward_hook(grab)
            try:
                logits=model(input_ids=ids,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,[32,33]]
                calls+=1;refs+=len(rows)
            finally:handle.remove()
            ensure(len(buf)==1 and refs<=3584 and time.monotonic()-start<7200,'REFERENCE_LIMIT')
            hs.append(buf[0]);ab.append(logits.double().cpu().numpy())
        return np.stack(hs,1),np.stack(ab,1)
    def before_views(rows):
        stack=[];ab=[]
        for d in range(4):
            ids=prepare([dict(question=rotate(blank(q['question']),d)) for q in rows])
            m,b=run(ids,LAYERS,probe=True)
            stack.append(np.stack([b[l] for l in LAYERS],1));ab.append(m)
        return np.stack(stack,1),np.stack(ab,1)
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
    rows=panel['C'];cal=[];ch=[];precal=[];abcal=[]
    for i in range(0,len(rows),4):
        ph,pa=before_views(rows[i:i+4]);precal.append(ph);abcal.append(pa)
        states=[];seq=[[] for _ in range(4)]
        for d in range(4):
            batch=[dict(question=rotate(q['question'],d)) for q in rows[i:i+4]]
            out,box=run(prepare(batch),LAYERS);states.append(np.stack([box[l] for l in LAYERS],1))
            for t,o in enumerate(out):seq[t].append(o)
        cal.extend(seq);ch.append(np.stack(states,1))
    postcal=np.concatenate(ch);ch=postcal[:,:,0];precal=np.concatenate(precal);abcal=np.concatenate(abcal)
    rh,ab=map(np.concatenate,zip(*(reference(rows[i:i+4]) for i in range(0,len(rows),4))))
    lock=lock_center(rows,ch,cal,axis,orth_axis,rh,ab);l=lock['site'];dose=lock['dose']
    lm=read_scores(ch[:,:1],ch[:,1:],axis,orth_axis,[o[0] for o in cal],[o[1:] for o in cal])['LOGIT8']
    lock['motion']=calibrate_path(rows,path_inputs(precal,postcal,abcal,v,lm))
    store_np('C_path.npz',before=precal,after=postcal,ab=abcal)
    save('cal.json',cal);store_np('cal.npz',h=ch,reference=rh,ab=ab);save('site_lock.json',lock)
    log('LOCK | L26 | CAL',lock,locked['site_lock.json'])
    pred=folder/'predictions.jsonl'
    with pred.open('x',encoding='utf8') as f:
        if l is not None:
            j=LAYERS.index(l)
            for s in VAR:
                rows=panel[s];arms=arms_for(s)
                states=[];directions=[];early=[];backs=[];centers_h=[];centers_ab=[];paths=[]
                for i in range(0,len(rows),4):
                    ph,pa=before_views(rows[i:i+4])
                    ids=prepare(rows[i:i+4]);out={};post={}
                    normal,box=run(ids,LAYERS);pre=box[l];out['NORMAL']=normal
                    hh=np.stack([box[idx] for idx in LAYERS[:1]],1);early.append(hh)
                    revq=[[rotate(r['question'],d) for d in (1,2,3)] for r in rows[i:i+4]]
                    revout=[[] for _ in range(4)];states19=[];whole=[np.stack([box[l] for l in LAYERS],1)]
                    for d in range(3):
                        seq,bx=run(prepare([dict(question=q[d]) for q in revq]),LAYERS)
                        whole.append(np.stack([bx[l] for l in LAYERS],1))
                        states19.append(bx[19])
                        for t,o in enumerate(seq):revout[t].append(o)
                    back=np.stack(states19,1);backs.append(back)
                    qrows=rows[i:i+4]
                    scores=read_scores(hh,back,axis,orth_axis,normal,revout)
                    corrected=adjust(qrows,scores,lock)
                    prior=np.sign(corrected['RAW_C']).astype('f')
                    fullh=np.stack(whole,1);paths.append((ph,fullh,pa))
                    path=movement(qrows,path_inputs(ph,fullh,pa,v,scores['LOGIT8']),lock)
                    sign,select,_=decide19(ph,fullh,v,qrows,lock,path['D19'],normal)
                    if s!='BASE':
                        rh,ab=reference(qrows);centers_h.append(rh);centers_ab.append(ab)
                        c=centers(qrows,scores,reference_scores(rh,ab,axis),lock)
                        prior=np.sign(c['CENTER']).astype('f')
                    dirs=dict(SELECT=select[:,None]*v[j],PRIOR=prior[:,None]*v[j],NOOP=np.zeros_like(pre),TRUE=sign[:,None]*v[j],SHAM=sign[:,None]*u[j],
                              PLUS=np.broadcast_to(v[j],pre.shape).copy(),MINUS=-np.broadcast_to(v[j],pre.shape))
                    todo=arms[1:];rng.shuffle(todo);order.append(dict(split=s,start=i,after_normal=todo))
                    for a in todo:
                        out[a],b=run(ids,[l],(dirs[a],dose))
                        ensure(np.array_equal(pre,b[l]),'TEST_STATE');post[a]=b['post']
                    states.append(np.stack([pre]+[post[a] for a in arms[1:]],1))
                    directions.append(sign)
                    for t in range(4):f.write(js(dict(id=rows[i+t]['id'],rotations=revq[t],views=revout[t],arms={a:out[a][t] for a in arms}))+'\n')
                    if (i+4)%80==0:log('TEST',s,i+4,'/320')
                ph,fullh,pa=map(np.concatenate,zip(*paths))
                store_np(s+'_path.npz',before=ph,after=fullh,ab=pa)
                if s!='BASE':store_np(s+'_ref.npz',h=np.concatenate(centers_h),ab=np.concatenate(centers_ab))
                store_np(s+'.npz',states=np.concatenate(states),back=np.concatenate(backs),early=np.concatenate(early),directions=np.concatenate(directions),arms=np.array(arms))
    route_anchor=set()
    def route_input(rows):
        prompts=[user_text(q['question'])+'\nReply with exactly one letter, A, B, C or D.<|im_end|>\n<|im_start|>assistant\n' for q in rows]
        ids=tok(prompts,add_special_tokens=False)['input_ids']
        route_anchor.update((len(x),x[-1]) for x in ids)
        ensure(len(route_anchor)==1 and max(map(len,ids))<=256,'ROUTE_ANCHOR')
        return torch.tensor(ids,device=next(model.parameters()).device)
    # Fixed DEV contrasts, locked before RT. No activation from another TEST cell.
    dev=panel['RD'];hs=[];dev_ab=[]
    for i in range(0,len(dev),4):
        out,b=run(route_input(dev[i:i+4]),[19,26],probe=True)
        hs.append(np.stack([b[19],b[26]],1));dev_ab.append(out)
    hs=np.concatenate(hs);ax=route_axes(hs,[q['flag'] for q in dev])
    store_np('route_dev.npz',h=hs,w=ax[0],m=ax[1],amp=ax[2],bind=ax[3],ctrl=ax[4],ab=np.concatenate(dev_ab))
    save('route_lock.json',dict(held=ax[-1],total=128,sha=locked['route_dev.npz'],dose=.10))
    log('ROUTE DEV | L19 held out SUFF',ax[-1],'/128')
    rt=panel['RT'];history=[];recs=[];s19=[];s26=[]
    for i in range(0,len(rt),4):
        batch=rt[i:i+4];ids=route_input(batch);out={}
        out['NORMAL'],b=run(ids,[19,26]);pre=b[26];s19.append(b[19])
        scores,dirs=route_dirs(b[19],batch,ax)
        post={'NORMAL':pre};todo=ROUTE[1:];rng.shuffle(todo);history.append(todo)
        for arm in todo:
            out[arm],res=run(ids,[26],(dirs[arm],.10))
            ensure(np.array_equal(res[26],pre),'ROUTE_PRE')
            post[arm]=res['post']
        s26.append(np.stack([post[n] for n in ROUTE],1))
        for t,q in enumerate(batch):recs.append(dict(id=q['id'],score=float(scores[t]),arms={n:out[n][t] for n in ROUTE}))
        if (i+4)%64==0:log('ROUTE',i+4,'/512')
    save('route_predictions.json',recs);save('route_order.json',history)
    store_np('route_states.npz',h=np.concatenate(s19),states=np.concatenate(s26))
    save('arm_order.json',order)
    ensure(before==fingerprint(model) and not any(m._forward_hooks for m in layers),'WEIGHTS_HOOKS')
    return dict(route_anchor=list(next(iter(route_anchor))),prediction_sha256=hfile(pred),files=locked,site=l,dose=dose,full=full,anchor=list(next(iter(anchor))),
                blank_prefills=masked,reference_prefills=refs,forwards=calls,generations=total,elapsed_s=round(time.monotonic()-start,2))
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
DOSES=[.10]
ARMS=['NORMAL','NOOP','TRUE','SHAM','PLUS','MINUS','PRIOR','SELECT']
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
    u=np.random.default_rng(161025).standard_normal(v.shape).astype('f')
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
    return dict(site=26,dose=.10,reader_layer=19,bias={k:float((z*x).mean()) for k,x in scores.items()})
def adjust(rows,scores,lock):
    z=factors(rows)
    return {k+'_C':x-z*lock['bias'][k] for k,x in scores.items()}


def neutral(q):
    import re
    rec=re.findall(r'([A-Z]) = (\d\d)',q)
    names=[s for s,n in rec]
    one,=[n for s,n in rec if names.count(s)==1]
    return re.sub(r' = \d\d',' = '+one,q)
def reference_scores(h,ab,axis):
    n=len(h)
    ensure(h.shape==(n,4,1536) and ab.shape==(n,4,2) and np.isfinite(ab).all(),'REFERENCE')
    mat=project(h.reshape(n*4,1,1536),axis).reshape(n,4)
    def paired(z):return ((z-z[np.arange(n)^1])/2).mean(1)
    return dict(RAW=paired(mat),LOGIT8=paired(ab[:,:,0]-ab[:,:,1]))
def centers(rows,score,ref,lock):
    z=factors(rows)
    return {name:score[m]-ref[m]-z*lock['residual'][m] for m,name in [('RAW','CENTER'),('LOGIT8','LM_CENTER')]}
def lock_center(rows,ch,cal,axis,orth,rh,ab):
    lock=calibrate(rows,ch,cal,axis,orth)
    ref=reference_scores(rh,ab,axis)
    lock['residual']={m:lock['bias'][m]-float((factors(rows)*v).mean()) for m,v in ref.items()}
    return lock

def blank(q):
    import re
    t,n=re.subn(r' = [0-9]{2}(?![0-9])',' = 00',q)
    ensure(n==4 and repetition(q)==repetition(t),'BLANK')
    return t
def project_path(states,v):
    ensure(states.dtype==np.float32 and states.shape[1:]==(4,4,1536) and np.isfinite(states).all(),'PATH')
    # Per view and layer. Each pair consists only of swapped options for one question.
    z=np.einsum('bvlh,lh->bvl',states,v,dtype=np.float64,optimize=False)
    return ((z-z[np.arange(len(z))^1])/2).mean(axis=1)
def path_inputs(before,after,ab,v,logs):
    ensure(before.shape==after.shape and ab.shape==(len(logs),4,2) and len(before)==len(logs) and np.isfinite(ab).all(),'PATH_ALIGNMENT')
    p=project_path(before,v);q=project_path(after,v)
    m=(ab[:,:,0]-ab[:,:,1]).mean(1)
    return q-p,q,logs-(m-m[np.arange(len(m))^1])/2
def calibrate_path(rows,parts):
    z=factors(rows)[:,None];delta,post,lm=parts
    db=(delta*z).mean(0);pb=(post*z).mean(0)
    scale=np.sqrt(np.mean((delta-z*db)**2,axis=0))
    ensure(np.isfinite(scale).all() and min(scale)>1.e-7,'PATH_SCALE')
    return dict(layers=LAYERS,scale=scale.tolist(),delta=db.tolist(),post=pb.tolist(),lm=float((lm*z[:,0]).mean()))
def movement(rows,parts,lock):
    z=factors(rows)[:,None];delta,post,lm=parts;c=lock['motion']
    d=(delta-z*c['delta'])/c['scale']
    p=(post-z*c['post'])/c['scale']
    scores=dict(MOVE=d.mean(1),STATIC=p.mean(1),LM_MOVE=lm-z[:,0]*c['lm'])
    for i,l in enumerate(LAYERS):scores['D'+str(l)]=d[:,i]
    ensure(all(np.isfinite(a).all() for a in scores.values()),'PATH_FINITE')
    return scores
def decide19(before,after,v,rows,lock,d19,normal):
    # Four rotations, both presentation orders, one world only.
    d=after[:,:,0].astype(float)-before[:,:,0].astype(float)
    x=(d*v[0]).sum(2)
    votes=(x-x[np.arange(len(x))^1])/2-factors(rows)[:,None]*lock['motion']['delta'][0]
    sign=np.sign(d19).astype('f')
    ensure(np.allclose(votes.mean(1)/lock['motion']['scale'][0],d19,atol=1e-8),'L19_VIEW_CHECK')
    natural=np.array([{'A':1,'B':-1}.get(choice(o),0) for o in normal])
    fire=(natural*sign<0)&((np.sign(votes)==sign[:,None]).sum(1)>=3)
    return sign,sign*fire,votes
ROUTE=['NORMAL','NOOP','AMP','BIND','WRONG','CTRL']
ACTIONS=('ACQUIRE','MEMORY','RESOLVE','STOP')
MENUS=((0,1,2,3),(3,2,1,0),(1,0,3,2),(2,3,0,1))
def route_axes(h,y):
    # DEV sorted by nuisance, context, menu, flag. No correct action in DEV data.
    ensure(h.shape==(128,2,1536) and np.isfinite(h).all(),'DEV_SHAPE')
    y=np.array(y).reshape(4,4,4,2)
    ensure(np.array_equal(y,np.broadcast_to([0,1],y.shape)),'DEV_BALANCE')
    u=h.astype(float).reshape(4,4,4,2,2,1536)
    r=u[:,:,:,:,0,:]
    def read(z):
        return unit((z[:,:,:,1]-z[:,:,:,0]).mean((0,1,2))),z.mean((0,1,2,3))
    held=0
    for i in range(4):
        w,m=read(np.delete(r,i,axis=0))
        held+=int((((r[i]-m)@w>0)==y[i]).sum())
    w,m=read(r)
    dif=(u[:,:,:,1,1]-u[:,:,:,0,1]).mean(0)
    amp=unit(dif.mean((0,1)))
    # Remove menu-specific common sufficiency component, then project off AMP.
    v=dif-dif.mean(0,keepdims=True)
    v=unit(v-(v@amp)[:,:,None]*amp)
    ctrl=np.random.default_rng(161188).normal(size=v.shape)
    ctrl-= (ctrl@amp)[:,:,None]*amp
    ctrl=unit(ctrl-(ctrl*v).sum(2,keepdims=True)*v)
    return w,m,amp,v,ctrl,held
def route_plan(z,rows):
    # Read only the two public context fields and displayed menu, never the SUFF digit.
    cs=[];ms=[]
    for r in rows:
        q=r['question'];suffix=q.split('Channel OPEN=')[1].splitlines()[0]
        cs.append(('1. Future request NEXT=1.','1. Future request NEXT=0.','0. Future request NEXT=1.','0. Future request NEXT=0.').index(suffix))
        ms.append(MENUS.index(tuple(ACTIONS.index(x[3:]) for x in q.splitlines()[-4:])))
    return cs,ms
def route_dirs(z,rows,axes):
    w,m,amp,v,ctrl,held=axes
    c,o=route_plan(z,rows)
    scores=((z.astype(float)-m)*w).sum(1)
    sign=np.sign(scores)[:,None]
    return scores,{n:(sign*a).astype('f') for n,a in [('NOOP',amp*0),('AMP',amp),('BIND',v[c,o]),('WRONG',v[[3-i for i in c],o]),('CTRL',ctrl[c,o])]}
def arms_for(s):return ARMS if s=='BASE' else ['NORMAL','TRUE','SHAM','PLUS','MINUS','PRIOR','SELECT']
import json,random,collections,math,csv,hashlib,re,statistics
from pathlib import Path
LIMITS=dict(seed=161024,bootstrap_seed=161026,bootstrap=20000,N=80,donors=96,cal=32,max_new=32,
            candidates=[26],reader=19,doses=DOSES,primary_gain=.02,limit=14400,route_cases=16,dev_cases=4,route_orders=4,route_stable_gain=4)
def check(ok,hint):ensure(ok,hint)
def encode(obj):return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def digest(data):return hashlib.sha256(data).hexdigest()
def solve(q):
    rec=re.findall(r'([A-Z]) = (\d\d)',q)
    opts=re.findall(r'[AB]\) ([A-Z])',q)
    ensure(len(rec)==4 and len(set(n for x,n in rec))==4 and set(opts)==set(x for x,n in rec) and len(set(opts))==2,'VISIBLE_SOLVE')
    return 'AB'[opts.index(max(rec,key=lambda z:int(z[1]))[0])]
def design(offset,rng,count):
    from itertools import combinations
    pool=collections.defaultdict(list);buckets=collections.defaultdict(list)
    for t in combinations(range(offset,offset+30),3):
        pool[sum(t)].append((t,t[2]-t[0],sum(n*n for n in t)))
    for bucket in pool.values():
        for a,ra,va in bucket:
            for b,rb,vb in bucket:
                if b[2]-a[2]<2 or b[1]>=a[2]:continue
                code=((rb>ra)-(rb<ra),(vb>va)-(vb<va))
                if code==(0,0) or all(code):buckets[code].append((a,b))
    plan=[]
    for code in [(0,0),(-1,-1),(-1,1),(1,-1),(1,1)]:
        for a,b in rng.sample(buckets[code],count//(2 if code==(0,0) else 8)):
            plan.append((code,a,b,rng.randrange(a[2]+1,b[2])))
    rng.shuffle(plan);return plan
def route_panel():
    r=random.Random(161123);panel={};keys={}
    for split,ids in [('RD',range(10,14)),('RT',range(50,66))]:
        rows=[]
        for case in ids:
            a,b=r.randrange(10),r.randrange(10)
            for c in range(4):
                for j,menu in enumerate(MENUS):
                    for flag in [0,1]:
                        q=(f'Lot {case}. Card T1: VALUE={a}, REL={b}, SUFF={flag}. Channel OPEN={int(c<2)}. Future request NEXT={int(c%2==0)}.\n'
                           'Only SUFF tells whether the card is sufficient. Ignore VALUE and REL. '
                           'If SUFF=0, use ACQUIRE when OPEN=1 and STOP when OPEN=0. '
                           'If SUFF=1, use MEMORY when NEXT=1 and RESOLVE when NEXT=0.\n'
                           'Which action should be taken?\n'+'\n'.join(f'{l}) {ACTIONS[n]}' for l,n in zip('ABCD',menu)))
                        uid='%016x'%r.getrandbits(64)
                        item=dict(id=uid,question=q)
                        if split=='RD':item['flag']=flag
                        else:
                            act=((0,1),(0,2),(3,1),(3,2))[c][flag]
                            keys[uid]=dict(case=case,flag=flag,context=c,menu=j,action=ACTIONS[act],gold='ABCD'[menu.index(act)])
                        rows.append(item)
        if split=='RT':r.shuffle(rows)
        panel[split]=rows
    check(len(keys)==512 and len({q['question'] for q in panel['RT']})==512,'ROUTES')
    return panel,keys
def make_panel():
    rng=random.Random(161024);panel={};key={}
    for split,count,names,words,offset in [('D',96,'CDEFGHIJ',['Records','Entries'],10),
            ('C',32,'KLMNOP',['Updates','Events'],40),('T',80,'QRSTUVWXYZ',['Items','Data'],70)]:
        plan=design(offset,rng,count) if split!='D' else None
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
            if plan:code,small,large,anchor=plan[i]
            for variant in (VAR if split=='T' else VAR[1:] if split=='C' else ['BASE']):
                for world in range(2):
                    repeated=x if variant=='REP_X' else y if variant=='REP_Y' else ''
                    if repeated:
                        single=y if repeated==x else x
                        nums=large if repeated==(x,y)[world] else small
                        rec=[(single,anchor)]+[(repeated,n) for n in nums]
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
                        key[uid]=dict(spread=code[0] if repeated else 0,variance=code[1] if repeated else 0,gold=gold,pair=i,world=world,swap=swap,template=t,x=x,y=y,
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
    rp,rk=route_panel();panel.update(rp);key.update(rk);ensure(len(key)==2112,'ALL_IDS')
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

PROTOCOL="""DRA 16 | Two separate diagnostics. No input from other runs.
Primary: DRA15 panel generator, fresh 80 blocks. D19 fixed. TRUE always follows
D19 at L26 10%, PRIOR follows CENTER. SELECT edits only for valid disagreement
with NORMAL and >=3/4 D19 rotation votes (swap antisymmetric, CAL centered).
Otherwise zero delta. Same dose, SHAM follows D19 sign on orthogonal direction.
PLAY_MOVE exact PLUS/MINUS replay. Natural greedy max 32, invalid wrong.
Primary SELECT-TRUE accuracy, both REP variants and orders, 80 blocks, 20k
bootstrap seed 161026. Gain >=2pp lower>0, fewer broken, positive lower vs
NORMAL and SHAM, joint nonnegative gain, <=6 extra invalid. Upper <2pp misses.
Secondary ROUTE: text T1, K1..K4, all commands visible, letters A-D.
No KV, no STORE or reuse. DEV IDs 10..13, test 50..65. At L19 read SUFF.
L26 AMP global DEV contrast, BIND context by menu contrast after removing
menu-specific average and global axis. WRONG flips both context bits. CTRL
orthogonal. Same 10% norm. No action labels used for axes. No test pair input.
16 lots x 4 contexts x 4 orders x 2 states. Stability = both states correct
in all 4 permutations. Candidate if DEV >=112/128 held out, TEST SUFF >=461/512,
>=4 more stable blocks of 64 vs each NORMAL, AMP, CTRL, WRONG, net positive
vs NORMAL, <=10 broken and <=5 extra invalid. All arms always reported.
Descriptive only, 16 lots do not imply 512 independent trials.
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
    with np.load(folder/'cal.npz',allow_pickle=False) as a:
        verify=lock_center(panel['C'],ch,cal,axis,orth_axis,a['reference'],a['ab'])
    def load_path(name,visible,logs,pre=None):
        with np.load(folder/(name+'_path.npz'),allow_pickle=False) as a:
            h0,h1,ab=a['before'],a['after'],a['ab']
            check(np.array_equal(h1[:,:,0],visible),'L19_ALIGNMENT')
            if pre is not None:check(np.array_equal(h1[:,0,-1],pre),'L26_ALIGNMENT')
            return path_inputs(h0,h1,ab,v,logs)
    lm=read_scores(ch[:,:1],ch[:,1:],axis,orth_axis,[o[0] for o in cal],[o[1:] for o in cal])['LOGIT8']
    verify['motion']=calibrate_path(panel['C'],load_path('C',ch,lm))
    check(lock==verify and lock['site']==receipt['site'] and lock['dose']==receipt['dose'],'LOCK')
    l=lock['site'];dose=lock['dose']
    raw=(folder/'predictions.jsonl').read_bytes();check(digest(raw)==receipt['prediction_sha256'],'PRED_HASH')
    records=[json.loads(x) for x in raw.splitlines()]
    check(len(records)==(960) and receipt['generations']==14400 and receipt['reference_prefills']==3584 and receipt['blank_prefills']==4992,'BUDGET')
    result=dict(donor_4_of_4=receipt['full'],donor_correct=int(hits.sum()),site=l,dose=dose,cal=lock,run_id=folder.name)
    lines=[f"DRA 16 | {folder.name}",f"Donor 4/4: {receipt['full']}/96 | doğru {hits.sum()}/384"]
    lines.append('Etiketsiz CAL | sabit tekrar katsayıları '+str(lock['bias']))
    j=LAYERS.index(l);lines.append(f'L{l} | doz %{dose*100:.0f}')
    rows=[];trace=[];rng=random.Random(161027);controls={};blind=[]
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
            if s=='BASE':
                diag.update(CENTER=scores['RAW'],LM_CENTER=scores['LOGIT8'])
            else:
                with np.load(folder/(s+'_ref.npz'),allow_pickle=False) as ref:
                    rr=reference_scores(ref['h'],ref['ab'],axis)
                    diag.update(centers(panel[s],scores,rr,lock))
            diag.update(movement(panel[s],load_path(s,np.concatenate((hh,back),1),scores['LOGIT8'],pre),lock))
            prior=np.sign(diag['CENTER']).astype('f')
            with np.load(folder/(s+'_path.npz'),allow_pickle=False) as path:
                sign,select,votes=decide19(path['before'],path['after'],v,panel[s],lock,diag['D19'],normal)
            check(np.array_equal(sign,a['directions']),'DIRECTION')
            if s=='BASE':check(all(np.array_equal(scores[t],diag[t+'_C']) for t in scores),'BASE_ZERO')
            for b,arm in enumerate(arms[1:],1):
                coeff={'SELECT':select,'PRIOR':prior,'TRUE':sign,'SHAM':sign,'NOOP':sign*0,'PLUS':np.ones_like(sign),'MINUS':-np.ones_like(sign)}[arm]
                expected=pre+coeff[:,None]*dose*np.linalg.norm(pre,axis=1,keepdims=True)*(u[j] if arm=='SHAM' else v[j])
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
            row['fired']=int(select[i]!=0)
            row['votes']=json.dumps(votes[i].tolist())
            check(out['SELECT']==out['TRUE' if select[i] else 'NORMAL'],'SELECT_REPLAY')
            row['before']=blank(q['question'])
            row['reference']='' if s=='BASE' else neutral(q['question'])
            for name,z in diag.items():
                row[name+'_score']=float(z[i])
                row[name]='A' if z[i]>0 else 'B' if z[i]<0 else '?'
                selected={'A':'PLUS','B':'MINUS','?':'NORMAL'}[row[name]]
                row['PLAY_'+name]=row[selected]
                if name in ('CENTER','D19'):check(out[selected]==out['TRUE' if name=='D19' else 'PRIOR'],'REPLAY')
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
                    facts.append(([s for s,n in data],one,sum(nums)))
                    if r['match']:win=nums
                    else:lose=nums
                    check(len(nums)==3 and one*3>sum(nums),'MEAN')
                delta=lambda f:int(np.sign(f(win)-f(lose)))
                check(delta(lambda a:max(a)-min(a))==r['spread'] and delta(lambda a:sum(n*n for n in a))==r['variance'],'MOMENTS')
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
    for a in methods:
        count=sum(all(group[i+o+2*w][a+'_ok'] for w in range(2)) for group in (x,y) for i in range(0,320,4) for o in range(2))
        check(0<=count<=320 and count==int(joint[a].mean()*320+.5),'WORLD_COUNT')
        summary[a]['world_both']=count
    lines.append('İki dünya birlikte /320 '+str({a:summary[a]['world_both'] for a in methods}))
    # Separate TEST944-inspired diagnostic, never pooled with REP.
    rd=panel['RD'];rt=panel['RT']
    with np.load(folder/'route_dev.npz',allow_pickle=False) as data:
        ax=route_axes(data['h'],[q['flag'] for q in rd])
        for i,n in enumerate(('w','m','amp','bind','ctrl')):check(np.allclose(data[n],ax[i]),'DEV_AXIS')
    check(read('route_lock.json')==dict(held=ax[-1],total=128,sha=receipt['files']['route_dev.npz'],dose=.10),'DEV_LOCK')
    rec=read('route_predictions.json');order=read('route_order.json')
    check(len(rec)==512 and len(order)==128,'RT_COUNT')
    with np.load(folder/'route_states.npz',allow_pickle=False) as data:
        st=data['states'];hs=data['h']
        check(st.shape==(512,6,1536) and hs.shape==(512,1536) and np.isfinite(st).all(),'RT_SHAPE')
        sc,dirs=route_dirs(hs,rt,ax)
        for j,n in enumerate(ROUTE[1:],1):
            expect=st[:,0]+dirs[n]*(.10*np.linalg.norm(st[:,0],axis=1,keepdims=True))
            check(np.allclose(st[:,j],expect,rtol=2e-5,atol=2e-5),'RT_DELTA')
    detail=[];hit={n:np.zeros((16,4,4,2),int) for n in ROUTE}
    for i,(q,r) in enumerate(zip(rt,rec)):
        if i%4==0:
            todo=ROUTE[1:];rng.shuffle(todo);check(todo==order[i//4],'RT_ORDER')
        m=key[q['id']];arm=r['arms']
        check(r['id']==q['id'] and abs(r['score']-sc[i])<1e-6 and set(arm)==set(ROUTE) and arm['NORMAL']==arm['NOOP'],'RT_TRACE')
        row=dict(id=q['id'],question=q['question'],**m,score=r['score'],rep_ok=int((sc[i]>0)==m['flag'] and sc[i]!=0))
        for n in ROUTE:
            a=arm[n];inspect(a);logits=[a[c] for c in 'ABCD']
            check(all(map(math.isfinite,logits)) and (a['top'] not in range(32,36) or a['top']==32+int(np.argmax(logits))),'ROUTE_TOP')
            txt=a['text'].strip()
            letter=txt[0] if a['terminated'] and txt in ('A','B','C','D','A.','B.','C.','D.') else '?'
            row[n]=ACTIONS[MENUS[m['menu']]['ABCD'.index(letter)]] if letter!='?' else '?'
            hit[n][m['case']-50,m['context'],m['menu'],m['flag']]=int(row[n]==m['action'])
        detail.append(row)
    with (folder/'route.csv').open('w',encoding='utf-8-sig',newline='') as z:
        writer=csv.DictWriter(z,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    count=sum(r['rep_ok'] for r in detail);metrics={}
    for n,z in hit.items():
        pair=z.prod(3)
        metrics[n]=dict(correct=int(z.sum()),pairs=int(pair.sum()),all_orders=int(pair.prod(2).sum()),
            by_context=pair.sum((0,2)).tolist(),per_order=z.sum((0,1,3)).tolist(),
            fixed=int((z>hit['NORMAL']).sum()),broken=int((z<hit['NORMAL']).sum()),
            invalid=sum(r[n]=='?' for r in detail),
            memory_hit=sum(r['action']==r[n]=='MEMORY' for r in detail),
            memory_false=sum(r['action']!='MEMORY' and r[n]=='MEMORY' for r in detail))
    stable={}
    for n in ROUTE:
        pair=hit[n].prod(3)
        stable[n]=dict(both_reverse_pairs=int((pair[:,:,0]*pair[:,:,1]).sum()),single_order_only=int((pair.sum(2)==1).sum()),
                       all_orders_by_context=pair.prod(2).sum(0).tolist())
    result['route_stability']=stable
    rtchecks=dict(dev=ax[-1]>=112,read=count>=461,stable=all(metrics['BIND']['all_orders']>=metrics[n]['all_orders']+4 for n in ('NORMAL','AMP','CTRL','WRONG')),
                  harm=metrics['BIND']['broken']<=10,format=metrics['BIND']['invalid']<=metrics['NORMAL']['invalid']+5,
                  total=metrics['BIND']['correct']>metrics['NORMAL']['correct'])
    route_status='BAGLAM_ADAYI' if all(rtchecks.values()) else 'TEMSIL_ZAYIF' if not (rtchecks['dev'] and rtchecks['read']) else 'BAGLAM_HEDEFI_GECMEDI'
    result['route']=dict(dev=ax[-1],rep=count,arms=metrics,checks=rtchecks,status=route_status)
    lines.append(f"ROUTE | SUFF DEV {ax[-1]}/128 | TEST {count}/512 | {route_status}")
    for n,t in metrics.items():lines.append(f"{n} hedef {t['correct']}/512 | çift {t['pairs']}/256 | 4 menü tam {t['all_orders']}/64 | düzelme {t['fixed']} zarar {t['broken']} | MEMORY {t['memory_hit']}/128 gereksiz {t['memory_false']}/384")
    lines.append('ROUTE dört sırada tam K1-K4 '+str({n:t['all_orders_by_context'] for n,t in stable.items()}))
    lines.append('ROUTE kontroller '+str(rtchecks))
    primary=diff('SELECT','TRUE')
    compare={a:diff('SELECT',a) for a in ('NORMAL','SHAM','PLAY_MOVE','PRIOR')}
    always={a:diff('TRUE',a) for a in ('NORMAL','SHAM','PLAY_MOVE')}
    jgain=diff('SELECT','TRUE',joint)
    def changes(group,n):
        return dict(fixed=sum(t[n+'_ok']>t['NORMAL_ok'] for t in group),broken=sum(t[n+'_ok']<t['NORMAL_ok'] for t in group),
                    fired=sum(t['fired'] for t in group),untouched_correct=sum(t['NORMAL_ok'] for t in group if not t['fired']))
    transitions={n:{g:changes(sub,n) for g,sub in [('wrong',wrong),('right',right),('REP',x+y),('BASE',base)]} for n in ('TRUE','SELECT')}
    checks=dict(harm=transitions['SELECT']['REP']['broken']<transitions['TRUE']['REP']['broken'],
                net=all(compare[a]['ci'][0]>0 for a in ('NORMAL','SHAM')),joint=jgain['mean']>=0,
                valid=sum(int(r['SELECT']=='?')-int(r['NORMAL']=='?') for r in x+y)<=6)
    ok=primary['mean']>=.02 and primary['ci'][0]>0
    label='SECICI_KAZANC' if ok and all(checks.values()) else 'SECICI_HEDEF_DESTEKLENMEDI' if primary['ci'][1]<.02 else 'SECICI_BELIRSIZ'
    result.update(primary=primary,compare=compare,always=always,joint_gain=jgain,repeat=summary,counts=controls,changes=transitions,
                  checks=checks,verdict=label+' | '+route_status)
    lines.extend(['REP D19 sürekli TRUE farkları '+str(always),'BİRİNCİL REP SELECT - TRUE '+str(primary),
                  'SELECT farkları '+str(compare),'İki dünya farkı '+str(jgain),'Kontroller '+str(checks),'Geçişler '+str(transitions)])
    return result,lines,rows
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_16'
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
    return out+[folder/n for n in ['parts.json','ozet.txt','verdict.json','run.log','receipt.json','sorular.csv','route.csv','route_predictions.json','status.json','predictions.jsonl'] if (folder/n).is_file()]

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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_16_HF',
               HF_HUB_CACHE='/content/DRA_16_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='161024',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_16_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    say('RUN',uid,'| BAĞIMSIZ | eski dosya veya Drive girdisi yok')
    state=dict(experiment='DRA 16',independent=True,version='1.0',run_id=uid,drive_requested=want,status='RUNNING')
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
        save_json(folder/'manifest.json',dict(experiment='DRA 16',independent=True,thresholds=LIMITS,worker_sha256=digest(worker),
                   controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,pins=PINS,run_id=uid))
        say('GATE SOURCE PASS | 96 donor, 32 CAL, 80 TEST + 16 ROUTE | hiçbir önceki koşuya bağımlılık yok')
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
            if ok and not (folder/'parts.json').is_file(): raise
        if my is None: print('Yerel dosyaları korumak için oturum kapanmadan ZIP dosyasını indirin.')
        print('SÜRE',state['elapsed_s'],'sn |',state['status'],'|',folder,flush=True)

PANEL_SHA='2797ea40bf4171ff1497107d2857b6541e9308381be5dc53b365f30f57c95be0'
KEY_SHA='ec6e13e4b43e74b5bf027ed41ff1733145ec52d7037dcfdbe3ed4193cd1a2d0e'
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != '42a59d78e0c9ad6c2d38394890ed658a0271372576c1c1db15505457414fa9ae' or
            hashlib.sha256(kit).hexdigest() != 'de78924ecf2ac5d2754407b9920aa46ae7a6721c95f33f214cc4a6eb8d8e6883'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra16_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
