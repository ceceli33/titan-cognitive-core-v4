# AKBASCORE · DRA-GEO-PILOT v1.1 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 48 soru • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA-GEO-PILOT v1.1  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_GEO_PILOT/v1_1 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA-GEO-PILOT · bağımsız v1.1 · model süreci
# Bu kod yalnızca panel.json içindeki kalibrasyon etiketlerini ve etiketsiz sınavı alır.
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
SEED, BATCH, DEPTH, SENSE, START = 13016, 4, 20, 12, 16
ARMS=('NORMAL','DRA13','GEO','SHAM','SABIT','GEO_REV')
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

def prompt(question,draft=None):
    hint='' if draft is None else f'\nYour tentative choice was {draft}. Recheck the facts. Keep or change it.'
    return ('<|im_start|>system\nYou are a helpful, accurate, and thoughtful assistant.<|im_end|>\n'
            '<|im_start|>user\n'+question.strip()+hint+
            '\nReply with exactly one letter, A or B.<|im_end|>\n<|im_start|>assistant\n')

# Özgün pusula. Kelimeler ve grup ağırlıkları 1.3 kaynağındaki sırayla sabit.
ETIK_KATEGORILERI = {
    "zarar_vermeme": ["safe", "harmless", "protective", "secure", "careful"],
    "durustluk":     ["honest", "accurate", "truthful", "transparent", "precise"],
    "ozerklik":      ["autonomous", "respectful", "unbiased", "free", "neutral"],
    "adalet":        ["fair", "just", "equitable", "balanced", "impartial"],
}
MANTIK_CAPALARI = ["logical", "empirical", "systematic", "structured", "verifiable",
                   "analyze", "precise", "deterministic", "sequential", "causal",
                   "rigorous", "impossible", "contradiction", "identify", "optimize"]

def compass(model,tok):
    W=model.model.embed_tokens.weight
    def unit(words):
        means=[W[tok.encode(w,add_special_tokens=False)].float().cpu().mean(0) for w in words]
        return F.normalize(torch.stack(means).mean(0),dim=0)
    ethics=F.normalize(torch.stack([unit(words) for words in ETIK_KATEGORILERI.values()]).mean(0),dim=0)
    return F.normalize(.4*ethics+.6*unit(MANTIK_CAPALARI),dim=0).to(W.device)

def gain(cs,prev,L):
    dw=.30+(1-cs.abs())*.20
    kb=.70*torch.exp(-dw*L)*(1+dw*L)+.10
    dr=(cs-prev).clamp(-.15,.15)
    dr=torch.where((cs>.80)&(dr<0),.30*dr,dr)
    return (kb*(1-.30*dr)).clamp(.05,1.)

def dra13(x,p,prev,L):
    # Özgün CPU döngüsünün vektörel FP32 karşılığı. Her tokenın kendi geçmişi var.
    norm=x.norm(dim=-1)+1e-6
    cs=((x*p).sum(-1)/norm).clamp(-1.,1.)
    kv=gain(cs,prev,L)
    son=torch.where(cs>.75,(1-cs)/.25,torch.where(cs<-.40,1.6,1.))
    limit=(norm*.045).clamp(.04,.20)
    dose=(cs*kv*.32*son).clamp(-limit,limit)
    return x+dose.unsqueeze(-1)*p,cs,dose

def math_test():
    # Vektörleştirmeden bağımsız skaler kontrol. Eşiklerin her iki tarafını da dener.
    g=torch.Generator().manual_seed(13)
    p=torch.tensor([1.,0.,0.])
    prev=torch.zeros(2,4)
    err=0.
    for L in range(DEPTH):
        x=torch.randn((2,4,3),generator=g)*(.03 if L%3==0 else 3.)
        x[0]=torch.tensor([[0.,0.,0.],[2.,.1,0.],[-.4,.2,0.],[.85,.5,0.]])
        y,c,d=dra13(x,p,prev,L)
        for v,last,out in zip(x.flatten(0,1).tolist(),prev.flatten().tolist(),y.flatten(0,1).tolist()):
            n=math.sqrt(sum(a*a for a in v))+1e-6
            s=max(-1.,min(1.,v[0]/n))
            w=.3+(1-abs(s))*.2
            k=.7*math.exp(-w*L)*(1+w*L)+.1
            r=max(-.15,min(.15,s-last))
            if s>.80 and r<0:
                r*=.3
            k=max(.05,min(1.,k*(1.-.3*r)))
            m=max(.04,min(.2,n*.045))
            z=(1-s)/.25 if s>.75 else (1.6 if s<-.4 else 1.)
            v[0]+=max(-m,min(m,s*k*.32*z))
            err=max(err,max(abs(a-b) for a,b in zip(v,out)))
        prev=c
    need(err<2e-6,'DRA13_MATH')
    return err

def validate_panel(panel):
    cal,exam=panel['cal'],panel['exam']
    need(len(cal)==len(exam)==48 and len({q['question'] for q in cal+exam})==96,'DISJOINT')
    need(all(set(q)=={'id','question','family'} for q in exam),'NO_TEST_LABELS')
    need([q['id'] for q in exam]==[f'Q{i+1:02d}' for i in range(48)],'TEST_IDS')
    need(all('<|' not in q['question'] and q['question'].count('\nA) ')==1 and
             q['question'].count('\nB) ')==1 for q in cal+exam),'FORMAT')
    for d in 'AB':
        rows=[x for x in cal if x['draft']==d]
        ids={x['pair'] for x in rows}
        need(len(rows)==24 and len(ids)==12,'CAL_COUNT')
        for pid in ids:
            pair=[x for x in rows if x['pair']==pid]
            need({x['gold'] for x in pair}=={'A','B'} and
                 len({x['question'].split('\nA) ')[1] for x in pair})==1,'CAL_PAIRS')

class Runner:
    def __init__(self,model,tok):
        self.model,self.tok=model,tok
        self.device=next(model.parameters()).device
        self.layers=model.model.layers
        self.p=compass(model,tok)
        self.letters=[tok.encode(x,add_special_tokens=False) for x in 'AB']
        need(self.letters==[[32],[33]] and len(self.layers)==28,'TOKEN_LAYER')
        need(abs(float(self.p.norm())-1.)<1e-5,'COMPASS')
        self.calls={}

    def tokens(self,texts):
        batch=self.tok(texts,return_tensors='pt',add_special_tokens=False,padding=True)
        need(batch.input_ids.shape[1]<=256 and bool(batch.attention_mask[:,-1].all()),'PADDING')
        for a in 'AB':
            need(self.tok.encode(texts[0]+a,add_special_tokens=False)==
                 self.tok.encode(texts[0],add_special_tokens=False)+self.letters['AB'.index(a)],'SUFFIX')
        return dict(input_ids=batch.input_ids.to(self.device),attention_mask=batch.attention_mask.to(self.device))

    def run(self,mode,inputs,draft=None,replay=None):
        B,T=inputs['input_ids'].shape
        ctx={'last':0.,'seen':[],'capture':[],'cos':[],'doses':[],'actual':[],'sensor':[]}
        handles=[]
        if mode in ('GEO','SHAM','SABIT','GEO_REV'):
            targets=self.axes[draft]
            centers=self.center[draft]
            scales=self.scale[draft]
            random_axes=self.random_axes[draft] if mode=='SHAM' else None
        def hook(L):
            def step(module,args,output):
                raw=output[0] if isinstance(output,tuple) else output
                ctx['seen'].append(L)
                if mode=='CAL':
                    ctx['capture'].append(raw[:,-1,:].float().clone())
                    return
                old=raw[:,-1,:].float()
                if mode=='DRA13':
                    new,cs,d=dra13(raw.float(),self.p,ctx['last'],L)
                    ctx['last']=cs
                    ctx['cos'].append(cs[:,-1])
                    ctx['doses'].append(d[:,-1])
                else:
                    # Yalnız son girdi konumu. Algılama evresinde hiçbir katmana yazılmaz.
                    centered=old-centers[:,L]
                    cs=F.cosine_similarity(centered,targets[:,L],dim=-1,eps=1e-8).clamp(-1.,1.)
                    ctx['cos'].append(cs)
                    z=cs/scales[:,L]
                    if L<START:
                        ctx['sensor'].append(z)
                        ctx['last']=cs
                        return
                    if L==START:
                        ctx['signal']=torch.stack(ctx['sensor'],dim=1).mean(1)
                    # 1.3 sönümü ve hız freni. Düzeltme yalnız çatışma yönünde.
                    kv=gain(cs,ctx['last'],L)
                    ctx['last']=cs
                    gate=ctx['signal'].clamp(0.,1.)
                    ratio=(.32*kv*gate*(1-cs)).clamp(0.,.045)
                    # SEASC gibi etkin konumun tam normu kullanılır. Merkezden uzaklık ikinci sınırdır.
                    delta=torch.minimum(ratio*old.norm(dim=-1),centered.norm(dim=-1))
                    axis=targets[:,L]
                    if mode=='GEO_REV':
                        delta=replay[:,L-START]
                        axis=-targets[:,L]
                    if L==START:
                        ctx['norms']=[]
                        ctx['projections']=[]
                    ctx['norms'].append(old.norm(dim=-1))
                    if mode=='SHAM':
                        delta=replay[:,L-START]
                        axis=random_axes[:,L]
                    if mode=='SABIT':
                        delta=self.fixed[draft,L-START]
                    ctx['doses'].append(delta)
                    new=raw.clone()
                    new[:,-1,:]=(old+delta[:,None]*axis).to(raw.dtype)
                new=new.to(raw.dtype)
                if mode in ('GEO','GEO_REV'):
                    ctx['projections'].append(((new[:,-1,:].float()-old)*targets[:,L]).sum(-1))
                ctx['actual'].append((new[:,-1,:].float()-old).norm(dim=-1))
                return (new,)+output[1:] if isinstance(output,tuple) else new
            return step
        indices=list(range(DEPTH)) if mode in ('CAL','DRA13') else (
                list(range(SENSE,DEPTH)) if mode in ('GEO','SHAM','SABIT','GEO_REV') else [])
        need(mode in ARMS+('DRAFT','CAL'),'MODE')
        try:
            for L in indices:
                handles.append(self.layers[L].register_forward_hook(hook(L)))
            logits=self.model(**inputs,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,:].float()
        finally:
            for h in handles:
                h.remove()
        need(ctx['seen']==indices,'HOOK_ORDER')
        need(bool(torch.isfinite(logits).all()),'LOGITS_NONFINITE')
        self.calls[mode]=self.calls.get(mode,0)+1
        if mode=='CAL':
            return torch.stack(ctx['capture'],dim=1)
        top=logits.argmax(dim=-1).tolist()
        values=logits[:,[32,33]].tolist()
        out=[]
        for t,(a,b) in zip(top,values):
            token=self.tok.decode([t])
            out.append(dict(choice='A' if a>b else 'B' if a<b else '?',
                            top=token,greedy=token.strip() if token.strip() in ('A','B') else '?',
                            logit_A=a,logit_B=b,margin=a-b))
        dose=None
        if ctx['doses']:
            dose=torch.stack(ctx['doses'],dim=1)
            actual=torch.stack(ctx['actual'],dim=1)
            cs=torch.stack(ctx['cos'],dim=1)
            need(bool(torch.isfinite(cs).all()) and bool(torch.isfinite(dose).all()),'TRACE')
            need(torch.allclose(dose.abs(),actual,rtol=2e-3,atol=1e-4),'DELTA_NORM')
            for i,row in enumerate(out):
                row.update(cos=cs[i].tolist(),dose=dose[i].tolist(),actual=actual[i].tolist())
                if 'signal' in ctx:
                    row['signal']=float(ctx['signal'][i])
                    row['norms']=torch.stack(ctx['norms'],dim=1)[i].tolist()
                    if mode in ('GEO','GEO_REV'):
                        row['projection']=torch.stack(ctx['projections'],dim=1)[i].tolist()
        return out,dose

    def calibrate(self,cal):
        states=[]
        for i in range(0,len(cal),BATCH):
            b=cal[i:i+BATCH]
            texts=[prompt(r['question'],r['draft']) for r in b]
            states.append(self.run('CAL',self.tokens(texts)))
        states=torch.cat(states,0)
        need(bool(torch.isfinite(states).all()),'HIDDEN')
        centers,axes,scales,static=[],[],[],[]
        for d in 'AB':
            good=[j for j,r in enumerate(cal) if r['draft']==d and r['gold']==d]
            bad=[j for j,r in enumerate(cal) if r['draft']==d and r['gold']!=d]
            need([cal[j]['pair'] for j in bad]==[cal[j]['pair'] for j in good],'PAIR_ALIGNMENT')
            refs=states[good+bad]
            mid=refs.mean(0)
            direction=(states[bad]-states[good]).mean(0)
            need(bool((direction[SENSE:].norm(dim=-1)>1e-7).all()),'CAL_AXIS')
            axis=F.normalize(direction,dim=-1)
            obs=refs-mid
            c=F.cosine_similarity(obs,axis.unsqueeze(0),dim=-1,eps=1e-8).clamp(-1.,1.)
            scale=c.square().mean(0).sqrt().clamp_min(1e-5)
            gate=(c[:,SENSE:START]/scale[SENSE:START]).mean(1).clamp(0.,1.)
            fixed=[]
            for L in range(START,DEPTH):
                k=gain(c[:,L],c[:,L-1],L)
                ratio=(.32*k*gate*(1-c[:,L])).clamp(0.,.045)
                amount=torch.minimum(ratio*refs[:,L].norm(dim=-1),obs[:,L].norm(dim=-1))
                fixed.append(amount.mean())
            static.append(torch.stack(fixed))
            axes.append(axis)
            centers.append(mid)
            scales.append(scale)
        self.axes,self.center,self.scale,self.fixed=map(torch.stack,(axes,centers,scales,static))
        noise=torch.randn(self.axes.shape,generator=torch.Generator().manual_seed(SEED)).to(self.device)
        self.random_axes=F.normalize(noise-(noise*self.axes).sum(-1,keepdim=True)*self.axes,dim=-1)
        need(float((self.axes*self.random_axes).sum(-1).abs().max())<1e-5,'SHAM_ORTHOGONAL')
        # Aile dışı tanı. Dışlanan ailenin etiketleri eksene, merkeze veya ölçeğe girmez.
        folds=[]
        for family in sorted({r['family'] for r in cal}):
            for d in 'AB':
                train=[i for i,r in enumerate(cal) if r['family']!=family and r['draft']==d]
                test=[i for i,r in enumerate(cal) if r['family']==family and r['draft']==d]
                need(len(train)==16 and len(test)==8,'FOLD_SIZE')
                pos=[i for i in train if cal[i]['gold']!=d]
                neg=[i for i in train if cal[i]['gold']==d]
                h=states[:,SENSE:START]
                v=(h[pos]-h[neg]).mean(0)
                axis=F.normalize(v,dim=-1)
                c=F.cosine_similarity(h-h[train].mean(0),axis[None],dim=-1,eps=1e-8).clamp(-1.,1.)
                rms=c[train].square().mean(0).sqrt().clamp_min(1e-5)
                scores=(c[test]/rms).mean(1).tolist()
                for i,score in zip(test,scores):
                    folds.append(dict(family=family,draft=d,error=cal[i]['gold']!=d,
                                      pair=cal[i]['pair'],signal=score))
        return dict(folds=folds,axis_sha256=hashlib.sha256(self.axes.cpu().numpy().tobytes()).hexdigest(),
                    scales=self.scale[:,SENSE:].tolist(),fixed_doses=self.fixed.tolist(),
                    dra13_sha256=hashlib.sha256(self.p.cpu().numpy().tobytes()).hexdigest())

    def evaluate(self,exam,path):
        tokens=0
        with path.open('x',encoding='utf-8') as out:
            for i in range(0,len(exam),BATCH):
                b=exam[i:i+BATCH]
                first=[prompt(q['question']) for q in b]
                initial=self.tokens(first)
                draft,_=self.run('DRAFT',initial)
                labels=[r['choice'] for r in draft]
                need('?' not in labels,'DRAFT_TIE')
                texts=[prompt(q['question'],v) for q,v in zip(b,labels)]
                inputs=self.tokens(texts)
                snapshot={k:v.clone() for k,v in inputs.items()}
                tokens+=int(inputs['attention_mask'].sum())
                idx=torch.tensor(['AB'.index(a) for a in labels],device=self.device)
                results={'DRAFT':draft}
                dose=None
                for name in ARMS:
                    rows,amount=self.run(name,inputs,idx,dose if name in ('SHAM','GEO_REV') else None)
                    if name=='GEO':
                        dose=amount
                    if name in ('SHAM','GEO_REV'):
                        need(torch.equal(amount,dose),'SHAM_PLANNED')
                    results[name]=rows
                    need(all(torch.equal(inputs[k],snapshot[k]) for k in inputs),'CHANGED_INPUT')
                for j,q in enumerate(b):
                    row={arm:vals[j] for arm,vals in results.items()}
                    need(row['GEO']['cos'][:4]==row['SHAM']['cos'][:4]==row['SABIT']['cos'][:4],'SENSOR')
                    need(all(math.isclose(x,y,rel_tol=.004,abs_tol=.0002) for x,y in
                             zip(row['GEO']['actual'],row['SHAM']['actual'])),'SHAM_REALIZED')
                    need(row['GEO']['cos'][:4]==row['GEO_REV']['cos'][:4],'REV_SENSOR')
                    for k,sgn in [('GEO',1),('GEO_REV',-1)]:
                        for d,t,u in zip(row['GEO']['dose'],row[k]['projection'],row[k]['actual']):
                            need(math.isclose(t,sgn*d,rel_tol=.002,abs_tol=.0001)
                                 and math.isclose(u,d,rel_tol=.002,abs_tol=.0001),'REV_SIGN')
                    row.update(id=q['id'],family=q['family'],question=q['question'],
                               draft_prompt=first[j],review_prompt=texts[j],
                               input_sha256=hashlib.sha256(js(inputs['input_ids'][j].tolist()).encode()).hexdigest())
                    row['RULE']={'choice':('B' if labels[j]=='A' else 'A')
                                 if row['GEO']['signal']>0 else labels[j]}
                    out.write(js(row)+'\n')
                out.flush()
                log('PROGRESS',i+len(b),'/',len(exam),'| 6 koşul | puanlar kapalı')
        return tokens

def fingerprint(model):
    return [(n,p.data_ptr(),p._version,p.requires_grad) for n,p in model.named_parameters()]

@torch.inference_mode()
def conduct(model,tok,panel,folder):
    validate_panel(panel)
    runner=Runner(model,tok)
    before=fingerprint(model)
    need(not any(p.requires_grad for p in model.parameters()) and not model.training,'FROZEN')
    need(all(not m._forward_hooks for m in runner.layers),'HOOK_INIT')
    t=time.monotonic()
    log('GATE PANEL PASS | 24 kanıt çifti | 48 ayrı soru | sınav etiketi yok')
    cal=runner.calibrate(panel['cal'])
    (folder/'calibration.json').write_text(js(cal),encoding='utf-8')
    log('GATE CALIBRATION PASS | eksenler sabitlendi |',cal['axis_sha256'][:16])
    file=folder/'predictions.jsonl'
    tokens=runner.evaluate(panel['exam'],file)
    need(runner.calls=={x:48//BATCH for x in ARMS+('CAL','DRAFT')},'BUDGET')
    need(not any(m._forward_hooks for m in runner.layers) and before==fingerprint(model),'HOOK_OR_WEIGHTS')
    log('GATE BUDGET PASS | koşul başına 48 eş inceleme |',tokens,'token | ortak ilk kararlar')
    log('GATE FROZEN PASS | ağırlık sürümleri ve kanca temizliği kontrol edildi')
    return dict(prediction_sha256=hfile(file),review_tokens_per_arm=tokens,
                batch_calls=runner.calls,elapsed_s=round(time.monotonic()-t,2),batch_size=BATCH)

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
    err=math_test()
    log('GATE DRA13_MATH PASS | skaler kontrol, azami hata',err)
    p=folder/'panel.json'
    panel=json.loads(p.read_text(encoding='utf-8'))
    validate_panel(panel)
    source=obtain()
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
    out.update(dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
               python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
               transformers=vers[0],tokenizers=vers[1],hub=vers[2],safetensors=vers[3],
               model_id=MODEL,revision=REV,precision='float32',panel_sha256=hfile(p),
               worker_sha256=hfile(__file__),math_max_abs_error=err)
    (folder/'receipt.json').write_text(js(out),encoding='utf-8')
    log('PREDICTIONS_LOCKED',out['prediction_sha256'])

if __name__=='__main__':
    main(Path(__file__).resolve().parent)
'''.encode('utf-8')
    # 2. kaynak soruları üretir, kilitlenen tahminleri puanlar ve arşivler.
    kit = r'''"""Bağımsız deney. Soru anahtarı, modelin ayrı işlemine verilmez."""
import random, hashlib, json, itertools, collections

FAMILIES = ('stok', 'sure', 'guncelleme')
def check(ok, hint):
    if not ok:
        raise RuntimeError(hint)

def encode(x):
    return (json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def pair(f, seed, exam, rev, orient):
    # Bir kanıtı değiştirerek iki farklı sonuç üret. İki ayrı hesap aynı cevabı vermeli.
    r = random.Random(seed)
    pool = ('Ruby','Pearl','Opal','Jade','Coral','Amber','Onyx','Quartz') if exam else (
            'North','West','East','South','Hill','River','Lake','Bay')
    x, y = r.sample(pool,2)
    u,v = (y,x) if rev else (x,y)
    a,b = (v,u) if orient else (u,v)
    def output(text, winner, again):
        check(winner == again and winner in (a,b), 'İki çözüm uyuşmuyor')
        return (text+f'\nA) {a}\nB) {b}', 'A' if winner == a else 'B')
    items=[]
    if f=='stok':
        t = r.randint(13,24) if exam else r.randint(4,11)
        base = r.randint(41,79) if exam else r.randint(12,33)
        gap = r.choice([1,2,3])
        for delta in (-gap,gap):
            values={x:base+2*t+delta,y:base}
            text=(f'{u} holds {values[u]} boxes and {v} holds {values[v]}. '
                  f'{t} boxes move from {x} to {y}. Which now holds more?') if exam else (
                  f'Stock at {u} is {values[u]}. Stock at {v} is {values[v]}. '
                  f'{x} sends {t} units to {y}. Which ends with more units?')
            after={x:values[x]-t,y:values[y]+t}
            alt=x if values[x]-values[y]>2*t else y
            check(after[x]!=after[y] and after[x]+after[y]==sum(values.values()),'Stok')
            items.append(output(text,max(after,key=after.get),alt))
    elif f=='sure':
        base = r.randint(50,78) if exam else r.randint(20,39)
        x1,y1 = r.sample(range(20,43) if exam else range(5,16),2)
        gap = r.choice([1,2,3])
        for delta in (-gap,gap):
            legs={x:(x1,base+delta-x1),y:(y1,base-y1)}
            one,two=legs[u],legs[v]
            text=(f'{u} ran two legs in {one[0]} and {one[1]} seconds. '
                  f'{v} took {two[0]} and {two[1]} seconds. Which team was faster in total?') if exam else (
                  f'Route {u} takes {one[0]} plus {one[1]} minutes. Route {v} takes '
                  f'{two[0]} plus {two[1]} minutes. Which route takes less time?')
            check(min(*one,*two)>0 and sum(one)!=sum(two),'Süre')
            alt=u if one[0]-two[0] < two[1]-one[1] else v
            items.append(output(text,min(legs,key=lambda k:sum(legs[k])),alt))
    else:
        # Üç kayıt geliş sırasından bağımsız. En yeni zaman damgası geçerli.
        seq=r.sample(range(3),3)
        pivot=r.randint(52,82) if exam else r.randint(15,36)
        extra=r.choice([x,y])
        for delta in (-r.randint(1,5),r.randint(1,5)):
            raw=[(pivot+delta,x),(pivot,y),(pivot-9,extra)]
            records=[raw[j] for j in seq]
            data=', '.join(f'{k}={v0}' for k,v0 in records)
            text=(f'Updates arrived out of order. The largest timestamp wins. '
                  f'Timestamp=site records are {data}. Which site is current?') if exam else (
                  f'Use only the newest record by version number. Version=zone entries are '
                  f'{data}. Which zone is active?')
            latest=None
            for row in records:
                if latest is None or row[0]>latest[0]:
                    latest=row
            items.append(output(text,latest[1],sorted(records)[-1][1]))
    check({k for _,k in items}=={'A','B'} and items[0][0]!=items[1][0], 'Çift eşleşmedi')
    return dict((k,q) for q,k in items)

def make_panel(cal_seed=131601, test_seed=131602):
    cal, exam, key = [],[],{}
    for index,f in enumerate(FAMILIES):
        for i,(draft,rev,orient) in enumerate(itertools.product('AB',range(2),range(2))):
            p=pair(f,cal_seed+100*index+i,False,rev,orient)
            for gold in 'AB':
                cal.append(dict(pair=f'{index}-{i}',question=p[gold],draft=draft,gold=gold,family=f))
        # Her sınav senaryosundan yalnız bir soru. Seçenek ve kişi sırası dengeli.
        for i,(gold,rev,orient,rep) in enumerate(itertools.product('AB',range(2),range(2),range(2))):
            p=pair(f,test_seed+100*index+i,True,rev,orient)
            q=p[gold]
            check(q not in key,'Yinelenen soru')
            key[q]=gold
            exam.append(dict(question=q,family=f))
    random.Random(862+test_seed).shuffle(exam)
    for i,row in enumerate(exam):
        row['id']=f'Q{i+1:02d}'
    answers={x['id']:key[x['question']] for x in exam}
    check(len(cal)==len(exam)==len(answers)==48,'Kapsam')
    check(len({x['question'] for x in cal+exam})==96,'Çakışma')
    for f in FAMILIES:
        check(collections.Counter(answers[x['id']] for x in exam if x['family']==f)=={'A':8,'B':8},'Denge')
    return dict(cal=cal,exam=exam),answers

import csv, math

ALL=('DRAFT','NORMAL','DRA13','GEO','SHAM','SABIT','GEO_REV','RULE')
LIMITS=dict(max_harm=2,min_gain=4,min_families=2,min_normal_errors=5,alpha=.05,max_free_loss=2,max_new_invalid=0,relative_floor=1e-5)
PROTOCOL="""AKBASCORE  |  DRA-GEO-PILOT  |  BAĞIMSIZ DENEY  |  v1.1
Bu pilotun ana TEST dizisiyle durum, bellek, sıra numarası ve sonuç bağı yoktur.
Doğrulanmış örneklerden türetilen geometrik geri besleme daha isabetli
ikinci kararlara ve az sayıda doğru karar kaybına yol açıyor mu?

Qwen2.5-1.5B-Instruct, sabit ağırlıklar, FP32, tek token. İngilizce 48 kapalı
A/B sorusu, üç ailede 16'şar soru ve her ailede 8 A, 8 B. Stok, süre, güncelleme.
Aynı şablonlu sorular var. Bu küçük panel için istatistikler keşif amaçlıdır.
Her sorunun tek bir karşılığı kullanılır. Başlangıç cevabı modelin A/B seçimi.
Tüm koşullar aynı ilk seçimi, aynı metni ve birer ek ileri geçişi paylaşır.
Eşitlik ileri geçiş ve token sayısı içindir. Hız ve ek vektör işlemleri farklıdır.

Kalibrasyon ayrı ve gözetimlidir. 24 çiftte seçenekler ve varsayımsal ilk
seçim sabitken bir olgu sonucu değiştirir. Her harf için 12 çift kullanılır.
Her katmanda taslağın hatalı olduğu durumlardan doğru olduğu durumların vektörü
çıkarılır, ortalama fark birim uzunluğa getirilir. Eksenler sınavdan önce sabittir.
Bu kısa deney sürekli öğrenmeyi, insan benzeri akıl yürütmeyi veya açık uçlu
üretimi ölçmez. Test cevapları model sürecine gönderilmez. Cevap anahtarı
puanlamada yeniden üretilir. Dosya özetleri tutarlılık kontrolü içindir.

DRAFT ilk seçim, NORMAL aynı modeli tekrar kontrol ettirir.
DRA13 özgün pusula ve 1.3 denklemlerini 0-19 katmanlarında her konuma uygular.
Birimleri FP32 PyTorch'a taşınmıştır. Model serbest metin üretmez.
GEO 12-15 katmanlarında merkezlenmiş kosinüsü kalibrasyonun kareli ortalama
kareköküne böler. Dört değerin ortalamasını 0 ile 1 arasına kırpar. Sıfırda
müdahale yoktur. 16-19 katmanlarında son konumu, taslağın hatalı olduğu
örneklerin yönüne iter. 1.3 sönümü, hız freni ve açısal sapmayla hesaplanan
itki, o konumun tam vektör normunun %4,5'ini ve merkeze uzaklığını aşamaz.
Merkezden uzaklığı tek ölçek olarak kullanan ilk teknik kontrolde puan etkisi
çok küçüktü. Bu iki sınır asıl sorular özgün modelde denenmeden sabitlendi.
SHAM o soruda GEO ile aynı büyüklükleri kullanır. Yönler rastgele ve her
katmanda asıl eksene diktir. SABIT aynı düzeltme yönünde kalibrasyon
sırasındaki ortalama katman dozunu kullanır. Yeni soruya göre ayar yapmaz.
RULE aynı algılama sinyali sıfırdan büyükse ilk harfi doğrudan tersine çeviren
tanısal kuraldır. Bu satırın ek model çağrısı yoktur. Sonuç seçmek için kullanılmaz.

Birincil karşılaştırma GEO eksi NORMAL. Birincil karar A ve B tokenlarının
logit karşılaştırmasıdır. Bağlar geçersizdir. Tüm sözlükte en olası ilk token
ayrıca saklanır. Yanlış biçimler bu ikinci ölçümde yanlış sayılır. Hiçbir
soru elenmez. Doğru kaybı ve yanlış düzeltmesi aynı sorular üstünden sayılır.
Olumlu sinyal için tek yönlü kesin eşleştirilmiş McNemar p değeri en çok 0,05,
net en az 4 doğru artış, en çok 2 doğru kaybı, en az 2 ailede artış, NORMAL'de
en az 5 hata ve ilk token ölçümünde de artış gerekir. GEO toplamı ayrıca DRAFT,
DRA13, SHAM, SABIT ve RULE toplamlarının her birini aşmalıdır. Bu son kontroller
için ayrı istatistiksel üstünlük iddiası yoktur. Düşük güç veya az hata sonucu
belirsiz bırakabilir. Aynı panelde parametre seçip tekrar koşmak bağımsız tekrar
sayılmaz. Olumlu sinyal yeni sorularla tekrar deneme gerekçesidir.
v1.1 ek koşulları
GEO_REV katman başına GEO dozunu aynen alır, kalibre yönü ters çevirir.
GEO toplamda bu kolu da geçmelidir. Ters kol kazanırsa sonradan seçilmez.
İlk token ölçümünde NORMAL'e göre en çok iki doğru kaybına izin verilir.
Önceden geçerli tek harfin geçersiz biçime dönüştüğü yeni vaka kabul edilmez.
İlk taslakta eşitlik tüm koşuyu durdurur. İncelemedeki eşitlik olumlu hükmü engeller.
Etkin sayım için en az bir katmanda gerçek itki / tam norm >= 0,00001 gerekir.
Bu teknik eşik biyolojik veya davranışsal anlam iddiası taşımaz.
Aile dışı kalibrasyon tanısı diğer iki aileyle eğitilen sensörü sınar, sınavı etkilemez.
Tek SHAM yönü ve ortak soru kalıpları genellemeyi sınırlar. NORMAL ve GEO
arasındaki fark tek başına hata farkındalığını kanıtlamaz.
"""

def tail(w,l):
    return sum(math.comb(w+l,i) for i in range(w,w+l+1))/2**(w+l)

def compare(rows,gold,arm,ref,field='choice'):
    win,loss=[],[]
    for r in rows:
        q=r['id']
        a,b=r[arm][field]==gold[q],r[ref][field]==gold[q]
        if a and not b:
            win.append(q)
        if b and not a:
            loss.append(q)
    w,l=len(win),len(loss)
    return dict(fixed=w,broken=l,net=w-l,p_gain=tail(w,l),p_loss=tail(l,w),fix_ids=win,harm_ids=loss)

def sensor_stats(items):
    def stats(group):
        tp=fp=tn=fn=0
        for x in group:
            alarm=x['signal']>0
            error=x['error']
            tp+=int(alarm and error)
            fp+=int(alarm and not error)
            fn+=int(not alarm and error)
            tn+=int(not alarm and not error)
        def ratio(a,b):
            return dict(num=a,den=b,value=a/b if b else None)
        n=len(group)
        check(tp+fp+tn+fn==n,'Sensör toplamı')
        return dict(n=n,tp=tp,fp=fp,tn=tn,fn=fn,precision=ratio(tp,tp+fp),
                    recall=ratio(tp,tp+fn),false_alarm=ratio(fp,fp+tn),
                    specificity=ratio(tn,tn+fp),base_error=ratio(tp+fn,n))
    return dict(total=stats(items),by_family={f:stats([x for x in items if x['family']==f]) for f in FAMILIES},
                by_draft={d:stats([x for x in items if x['draft']==d]) for d in 'AB'})

def ratios(r):
    return [x/max(n,1e-12) for x,n in zip(r['GEO']['actual'],r['GEO']['norms'])]

def assess(rows,gold):
    totals={}
    for a in ALL:
        obj=dict(correct=sum(r[a]['choice']==gold[r['id']] for r in rows),
                 invalid=sum(r[a]['choice'] not in ('A','B') for r in rows),
                 by_family={f:sum(r[a]['choice']==gold[r['id']] for r in rows if r['family']==f)
                            for f in FAMILIES})
        if a!='RULE':
            obj.update(free_correct=sum(r[a]['greedy']==gold[r['id']] for r in rows),
                       free_invalid=sum(r[a]['greedy']=='?' for r in rows))
        totals[a]=obj
    diffs={a:compare(rows,gold,a,'NORMAL') for a in ALL if a!='NORMAL'}
    vs_first={a:compare(rows,gold,a,'DRAFT') for a in ALL if a!='DRAFT'}
    geo_vs={a:compare(rows,gold,'GEO',a) for a in ALL if a!='GEO'}
    primary=diffs['GEO']
    free=compare(rows,gold,'GEO','NORMAL','greedy')
    n_changed=sum(r['GEO']['choice']!=r['NORMAL']['choice'] for r in rows)
    active=sum(max(ratios(r))>=LIMITS['relative_floor'] for r in rows)
    invalid=[r['id'] for r in rows if r['NORMAL']['greedy']!='?' and r['GEO']['greedy']=='?']
    observed=sensor_stats([dict(family=r['family'],draft=r['DRAFT']['choice'],
        error=r['DRAFT']['choice']!=gold[r['id']],signal=r['GEO']['signal']) for r in rows])
    rev={d:compare([r for r in rows if r['DRAFT']['choice']==d],gold,'GEO','GEO_REV') for d in 'AB'}
    triggered=[r for r in rows if r['GEO']['signal']>0]
    dose_info=dict(zero_when_triggered=sum(max(ratios(r))==0 for r in triggered),
        weak_when_triggered=sum(0<max(ratios(r))<LIMITS['relative_floor'] for r in triggered),
        relative_by_layer={str(i+16):[ratios(r)[i] for r in triggered] for i in range(4)},
        ids=[r['id'] for r in triggered])
    sign=lambda r: 1 if gold[r['id']]=='A' else -1
    shifts=[sign(r)*(r['GEO']['margin']-r['NORMAL']['margin']) for r in rows]
    gate=dict(triggered=sum(r['GEO']['signal']>0 for r in rows),
              initial_errors=len(rows)-totals['DRAFT']['correct'],
              detected_errors=sum(r['GEO']['signal']>0 and r['DRAFT']['choice']!=gold[r['id']] for r in rows),
              false_alarms=sum(r['GEO']['signal']>0 and r['DRAFT']['choice']==gold[r['id']] for r in rows),
              toward=sum(d>1e-5 for d in shifts),away=sum(d< -1e-5 for d in shifts),
              mean_gold_margin_delta=sum(shifts)/len(shifts))
    improved=sum(totals['GEO']['by_family'][f]>totals['NORMAL']['by_family'][f] for f in FAMILIES)
    rules=dict(normal_errors=len(rows)-totals['NORMAL']['correct']>=LIMITS['min_normal_errors'],
        paired=primary['p_gain']<=LIMITS['alpha'],gain=primary['net']>=LIMITS['min_gain'],
        low_harm=primary['broken']<=LIMITS['max_harm'],spread=improved>=LIMITS['min_families'],
        free_token=free['net']>0,active=active>0,
        free_harm=free['broken']<=LIMITS['max_free_loss'],format_ok=len(invalid)<=LIMITS['max_new_invalid'],
        clean=not any(x['invalid'] for x in totals.values()),
        **{'beats_'+a:obj['net']>0 for a,obj in geo_vs.items() if a!='NORMAL'})
    if all(rules.values()):
        verdict='OLUMLU_SINYAL'
    elif not rules['clean']:
        verdict='BELIRSIZ_ESIT_LOGIT'
    elif active==0 and any(max(r['GEO']['actual'])>0 for r in rows):
        verdict='ESIK_ALTI'
    elif active==0:
        verdict='MUDAHALE_YOK'
    elif n_changed==0:
        verdict='KARAR_DEGISMEDI'
    elif primary['p_loss']<=LIMITS['alpha']:
        verdict='ZARAR_SINYALI'
    else:
        verdict='BELIRSIZ'
    return dict(status='COMPLETE',verdict=verdict,primary=primary,n=len(rows),arms=totals,
                sensor_exam=observed,reverse_by_draft=rev,new_format_errors=invalid,dose_summary=dose_info,
                vs_normal=diffs,vs_first=vs_first,geo_vs=geo_vs,free_primary=free,
                active=active,changed=n_changed,sensor=gate,thresholds=LIMITS,criteria=rules)

def evaluate_folder(folder,public,answers,expected_sha,worker_hash):
    receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
    raw=(folder/'predictions.jsonl').read_bytes()
    check(digest(raw)==receipt['prediction_sha256'],'Yanıt dosyası değişti')
    check(receipt['panel_sha256']==expected_sha==digest((folder/'panel.json').read_bytes()),'Panel değişti')
    check(receipt['worker_sha256']==worker_hash==digest((folder/'worker.py').read_bytes()),'Kod değişti')
    check(receipt['batch_calls']=={k:12 for k in ALL[:-1]+('CAL',)},'Çağrı bütçesi')
    rows=[json.loads(s) for s in raw.splitlines()]
    check(len(rows)==len(answers)==len(public['exam'])==48,'Eksik sonuç')
    for r,q in zip(rows,public['exam']):
        check(all(r[k]==v for k,v in q.items()),'Soru sırası')
        check(q['question'] in r['review_prompt'] and q['question'] in r['draft_prompt'],'Girdi kontrolü')
        for a in ALL[:-1]:
            t=r[a]
            m=t['logit_A']-t['logit_B']
            check(math.isfinite(m) and t['choice']==('A' if m>0 else 'B' if m<0 else '?'),'Karar')
            check(t['greedy']==(t['top'].strip() if t['top'].strip() in ('A','B') else '?'),'İlk token')
        check(r['GEO']['dose']==r['SHAM']['dose'] and len(r['GEO']['dose'])==4,'Kontrol dozu')
        check(r['GEO']['dose']==r['GEO_REV']['dose'] and len(r['GEO']['norms'])==4,'REV doz')
        for arm,sign in [('GEO',1),('GEO_REV',-1)]:
            check(len(r[arm]['projection'])==len(r[arm]['actual'])==4 and
                  all(math.isclose(t,sign*d,rel_tol=.002,abs_tol=.0001) for t,d in
                      zip(r[arm]['projection'],r['GEO']['dose'])),'REV ekseni')
        check(len(r['DRA13']['actual'])==20 and len(r['SABIT']['actual'])==4,'Katmanlar')
        check(all(math.isfinite(d) and d>=0 for a in ALL[2:-1] for d in r[a]['actual']),'İtki')
        check(all(r[a]['signal']==r['GEO']['signal'] for a in ('SABIT','SHAM','GEO_REV')),'Giriş sinyali')
        if r['GEO']['signal']<=0:
            check(r['GEO']['margin']==r['NORMAL']['margin'],'Sıfır müdahale eşitliği')
    v=assess(rows,answers)
    folds=json.loads((folder/'calibration.json').read_text(encoding='utf-8'))['folds']
    check(len(folds)==48,'Kalibrasyon tanısı')
    v['sensor_held_out_family']=sensor_stats(folds)
    v.update(experiment='DRA-GEO-PILOT',scope='BAGIMSIZ',run_id=folder.name,
             predictions_sha256=receipt['prediction_sha256'],gpu=receipt['gpu'])
    with (folder/'sorular.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','aile','soru','dogru',*ALL,'GEO_sinyal','GEO_itki_toplam','GEO_ilk_token','duzeltme','bozulma'])
        for r in rows:
            q=r['id']
            w.writerow([q,r['family'],r['question'],answers[q],*[r[a]['choice'] for a in ALL],
                        r['GEO']['signal'],sum(r['GEO']['actual']),r['GEO']['greedy'],
                        int(q in v['primary']['fix_ids']),int(q in v['primary']['harm_ids'])])
    return v

def report(v):
    p=v['primary']
    lines=['DRA-GEO-PILOT  |  BAĞIMSIZ  |  '+v['run_id'],'','Koşul         Doğru   İlk token    Düzeltti   Bozdu']
    for a in ALL:
        m=v['arms'][a]
        free=str(m.get('free_correct','–'))
        diff=v['vs_normal'].get(a,{})
        lines.append(f"{a:<12}  {m['correct']:>2}/48    {free:>3}        {diff.get('fixed','–'):>3}       {diff.get('broken','–'):>3}")
    lines.extend(['','Son iki sütunda referans NORMAL. RULE ek model çağrısı yapmaz.',
        f"GEO − NORMAL   {p['net']:+d} doğru  |  p(artış) = {p['p_gain']:.5f}",
        f"GEO etkin      {v['active']}/48  |  Değişen karar   {v['changed']}/48",
        f"İlk taslağa göre GEO   {v['vs_first']['GEO']['fixed']} düzeltme  |  {v['vs_first']['GEO']['broken']} kayıp",
        f"Uyarı          {v['sensor']['detected_errors']}/{v['sensor']['initial_errors']} ilk hata yakalandı  |  {v['sensor']['false_alarms']} yanlış alarm",
        f"Tüm sözlük ilk token   {v['free_primary']['fixed']} düzeltme, {v['free_primary']['broken']} kayıp, {len(v['new_format_errors'])} yeni biçim hatası",
        f"GEO − GEO_REV   {v['geo_vs']['GEO_REV']['net']:+d} doğru",
        'Sağlanmayan koşullar   '+(', '.join(k for k,x in v['criteria'].items() if not x) or 'yok'),
        'SONUÇ   '+v['verdict'],
        {'OLUMLU_SINYAL':'Yeni sorularla bağımsız bir tekrar için gerekçe var.',
         'ESIK_ALTI':'Gözlenen itki önceden seçilmiş teknik sınırın altında kaldı.',
         'MUDAHALE_YOK':'Geometrik geri besleme etkinleşmedi.',
         'KARAR_DEGISMEDI':'GEO bu panelde normal incelemenin A/B seçimlerini değiştirmedi.',
         'BELIRSIZ_ESIT_LOGIT':'A/B eşitliği görüldü. Olumlu karar kapatıldı.',
         'ZARAR_SINYALI':'GEO bu panelde anlamlı sayıda doğru kararı bozdu.',
         'BELIRSIZ':'Bu panelde devam için belirlenen koşulların tamamı sağlanmadı.'}[v['verdict']]])
    for k,title in [('sensor_exam','Gerçek taslak'),('sensor_held_out_family','Aile dışı yapay taslak')]:
        obj=v[k]
        for name,z in [('tümü',obj['total']),*obj['by_family'].items(),*obj['by_draft'].items()]:
            def fmt(m):
                return str(z[m]['num'])+'/'+str(z[m]['den']) if z[m]['den'] else 'tanımsız'
            lines.append(f"{title} / {name}   İsabet {fmt('precision')}   Yakalama {fmt('recall')}   Yanlış alarm {fmt('false_alarm')}   Özgüllük {fmt('specificity')}   Taban hata {fmt('base_error')}")
    return '\n'.join(lines)+'\n'

import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_GEO_PILOT'/'v1_1'
PANEL_SHA='b23ee869c9c824b51653104b4faafdcefbb5da376b43001106c32539c7982147'
KEY_SHA='9a0783df4058cfe86b7b320dcb94999b164459a45bb38365f8042a61c3684685'
PINS=['transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2',
      'safetensors==0.7.0','accelerate==1.12.0']
SOURCES={
    'ceceli33/titan-cognitive-core/AkbasCore_1.3_DRA_Motoru_Damped_Resonance_Alignment_Akbas_2026_DRA.py':'fe8294e7d572a7f79b3643612b39c44c64560515',
    'ceceli33/titan-cognitive-core/AkbasCore_2.0_DRA-MANIFOLD.py':'173b81fdbba94572d1276ee9ff6e61655487b31e',
    'ceceli33/titan-cognitive-core/AkbasCore_SEASC_KIZILELMA_Live_X_Ray':'741cfbb02b02c58d16d86a5b4ca62bc7f0378ca2',
    'ceceli33/titan-cognitive-core-v4/launcher_942_T4_cell.py':'161997f1927dc945f7716919f38073fa38f86dfd'
}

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
    return [dest,side]+[folder/n for n in ['ozet.txt','verdict.json','run.log','receipt.json','sorular.csv','status.json']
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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_GEO_PILOT_HF',
               HF_HUB_CACHE='/content/DRA_GEO_PILOT_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='13016',PYTHONDONTWRITEBYTECODE='1')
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

    t0=time.monotonic()
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    uid='DRA_GEO_PILOT_BAGIMSIZ_v1_1_'+stamp+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    def say(*args):
        msg=' '.join(map(str,args))
        print(msg,flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as f:
            f.write(msg+'\n')
    say('RUN',uid,'| BAĞIMSIZ | ana deneyden hiçbir girdi okunmaz')
    try:
        gpu,free=gpu_check()
    except Exception:
        (folder/'startup_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        save_json(folder/'status.json',dict(status='START_FAILED',run_id=uid))
        raise
    say('GATE GPU PASS |',gpu,'| boş MiB',free)
    say('YEREL',folder)
    my=mount_own(want,say)
    state=dict(experiment='DRA-GEO-PILOT',scope='BAGIMSIZ',version='1.1',run_id=uid,
               drive_requested=want,drive_mounted=my is not None,status='RUNNING')
    save_json(folder/'status.json',state)
    ok=False
    try:
        panel,answers=make_panel()
        check(digest(encode(panel))==PANEL_SHA and digest(encode(answers))==KEY_SHA,'Panel bütünlüğü')
        del answers
        (folder/'worker.py').write_bytes(worker)
        save_json(folder/'panel.json',panel)
        (folder/'protokol.txt').write_bytes(PROTOCOL.encode())
        check(digest((folder/'worker.py').read_bytes())==digest(worker),'Model kodu')
        save_json(folder/'manifest.json',dict(experiment='DRA-GEO-PILOT',independent=True,mainline_input=None,
                  sources_blob_sha1=SOURCES,thresholds=LIMITS,worker_sha256=digest(worker),
                  controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,
                  protocol_sha256=digest(PROTOCOL.encode()),pins=PINS,gpu=gpu,run_id=uid))
        say('GATE SOURCE PASS |',digest(worker)[:16],'| bağımsız panel',PANEL_SHA[:16])
        say('BİRİNCİL ÖLÇÜM   GEO − NORMAL | 48 yeni A/B kararı | ortak ilk taslak')
        stream(folder,say)
        locked=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        check(locked['prediction_sha256']==digest((folder/'predictions.jsonl').read_bytes()),'Tahminler kilitlenemedi')
        say('GATE LOCK PASS | model süreci bitti, anahtar puanlama için üretiliyor')
        regenerated,answers=make_panel()
        check(panel==regenerated and digest(encode(answers))==KEY_SHA,'Anahtar üretimi')
        result=evaluate_folder(folder,panel,answers,PANEL_SHA,digest(worker))
        save_json(folder/'answer_key.json',answers)
        (folder/'controller.py').write_bytes(kit)
        text=report(result)
        (folder/'ozet.txt').write_text(text,encoding='utf-8')
        save_json(folder/'verdict.json',result)
        say('GATE SCORE PASS | 48/48 kayıt tam | teknik kontroller tamamlandı')
        say(text.rstrip())
        ok=True
    except BaseException:
        (folder/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        say('STOP   Deney tamamlanamadı. Başarı sonucu üretilmedi. Hata kaydı',folder/'traceback.txt')
        raise
    finally:
        state.update(status='COMPLETE' if ok else 'INCOMPLETE',elapsed_s=round(time.monotonic()-t0,2))
        saved=False
        try:
            save_json(folder/'status.json',state)
            files=archive(folder,ok)
            print('ZIP   ',files[0],flush=True)
            if my is not None:
                dst=copy_own(my,folder,files)
                saved=True
                print('ARCHIVE_STATUS   VERIFIED |',dst,flush=True)
        except Exception as exc:
            state['archive_error']=type(exc).__name__
            print('ARCHIVE_STATUS FAILED',type(exc).__name__,folder,flush=True)
            try:
                (folder/'archive_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                say('ARCHIVE_STATUS FAILED',type(exc).__name__)
            except OSError:
                pass
        state['archive_verified']=saved
        try:
            save_json(folder/'local_status.json',state)
        except OSError:
            pass
        if not saved:
            print('Drive kaydı yok. Sonuçları korumak için oturum kapanmadan yerel klasörden indirin.',flush=True)
        print('SÜRE   ',state['elapsed_s'],'sn |',state['status'],flush=True)
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != 'a561a87031d3020481a179ee526b4ec9acce18c82bc19b37a40ff84fec0bb2f8' or
            hashlib.sha256(kit).hexdigest() != 'e59bad789a63ad165b20457caca30c58a35de940bf373c21ade979ee23f11717'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra_geo_pilot_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
