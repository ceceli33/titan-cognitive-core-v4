# AKBASCORE · DRA 4 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 40 çift / 1280 sunum • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 4 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_4 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 4 · bağımsız v1.0 · model süreci
# Yalnız soru kimliği ve metin alınır. Karşıt dünyalar ayrı girdilerdir.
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
SEED, BATCH = 44017, 4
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

def validate_panel(panel):
    exam=panel['exam']
    need(len(exam)==len({r['question'] for r in exam})==640,'UNIQUE')
    need(all(set(q)=={'id','question'} for q in exam),'NO_TEST_LABELS')
    need([q['id'] for q in exam]==[f'Q{i+1:03d}' for i in range(640)],'TEST_IDS')
    need(all('<|' not in q['question'] and q['question'].count('\nA) ')==1 and
             q['question'].count('\nB) ')==1 for q in exam),'FORMAT')

class Runner:
    def __init__(self,model,tok):
        self.model,self.tok=model,tok
        self.device=next(model.parameters()).device
        self.layers=model.model.layers
        self.letters=[tok.encode(x,add_special_tokens=False) for x in 'AB']
        need(self.letters==[[32],[33]] and len(self.layers)==28,'TOKEN_LAYER')
        self.calls={}

    def tokens(self,texts):
        batch=self.tok(texts,return_tensors='pt',add_special_tokens=False,padding=True)
        need(batch.input_ids.shape[1]<=256 and bool(batch.attention_mask[:,-1].all()),'PADDING')
        for a in 'AB':
            need(self.tok.encode(texts[0]+a,add_special_tokens=False)==
                 self.tok.encode(texts[0],add_special_tokens=False)+self.letters['AB'.index(a)],'SUFFIX')
        return dict(input_ids=batch.input_ids.to(self.device),attention_mask=batch.attention_mask.to(self.device))



    def evaluate(self,exam,path):
        tokens=0
        with path.open('x',encoding='utf-8') as out:
            for i in range(0,len(exam),BATCH):
                b=exam[i:i+BATCH]
                results={}
                for mode in ['normal','swap']:
                    texts=[]
                    for q in b:
                        stem,a,btext=q['question'].splitlines()
                        if mode=='swap':
                            a,btext='A) '+btext[3:],'B) '+a[3:]
                        texts.append(prompt(chr(10).join((stem,a,btext))))
                    inputs=self.tokens(texts)
                    tokens+=int(inputs['attention_mask'].sum())
                    logits=self.model(**inputs,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,:].float()
                    need(bool(torch.isfinite(logits).all()),'LOGITS')
                    self.calls[mode]=self.calls.get(mode,0)+1
                    results[mode]=[dict(A=a,B=b0,top=int(t)) for (a,b0),t in
                                   zip(logits[:,[32,33]].tolist(),logits.argmax(-1).tolist())]
                for j,q in enumerate(b):
                    out.write(js(dict(**q,normal=results['normal'][j],swap=results['swap'][j]))+chr(10))
                out.flush()
                if (i+len(b))%40==0: log('PROGRESS',i+len(b),'/640')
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
    log('GATE PANEL PASS | 640 soru, iki seçenek sırası, müdahale yok')
    file=folder/'predictions.jsonl'
    tokens=runner.evaluate(panel['exam'],file)
    need(runner.calls==dict(normal=160,swap=160),'BUDGET')
    need(not any(m._forward_hooks for m in runner.layers) and before==fingerprint(model),'HOOK_OR_WEIGHTS')
    log('GATE BUDGET PASS | 640 x 2')
    log('GATE FROZEN PASS | ağırlık sürümleri ve kanca temizliği kontrol edildi')
    return dict(prediction_sha256=hfile(file),input_tokens_total=tokens,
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
    out.update(run_id=folder.name,dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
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
    kit = r'''"""DRA 4 — 40 eşleştirilmiş senaryo. Her koşu sıfırdan başlar."""
import json,random,collections,math,csv,hashlib,re,statistics
from pathlib import Path
NAMES='Red Blue Green Black White Gold Silver Orange'.split()
VAR=('BASE','REP','BOOST','POS')
RULE=('new','old')
LIMITS=dict(eps=1e-5,min_n=36,alpha=.05,bootstrap=20000,seed=44017,bootstrap_seed=44018)
def check(ok,hint):
    if not ok:
        raise RuntimeError(hint)
def encode(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+chr(10)).encode()
def digest(data):
    return hashlib.sha256(data).hexdigest()

def solve(question):
    stem,a,b=question.splitlines()
    options=[a[3:],b[3:]]
    rec=sorted((int(n),x) for n,x in re.findall(r'([0-9]{2})=([A-Za-z]+)',stem))
    check(len(rec)==3 and rec[0][0]<rec[1][0]<rec[2][0] and rec[0][1]!=rec[2][1],'Kayıt')
    check(set(options)==set(x for _,x in rec),'İsim')
    return 'AB'[options.index(rec[-1 if 'largest' in stem else 0][1])]

def make_panel():
    rng=random.Random(LIMITS['seed'])
    names=NAMES[:]
    rng.shuffle(names)
    items=[]
    roles=collections.Counter()
    patterns=collections.Counter()
    numbers=set()
    for i in range(40):
        block,j=divmod(i,8)
        x,y=names[j],names[(j+1+block)%8]
        # x ilk kayıttaki ad. Orta kaydın rolü ve A harfi çapraz dengeli.
        layout=[3, 2, 1, 3, 2, 1, 1, 3, 0, 0, 3, 0, 1, 2, 3, 2, 2, 3, 0, 1, 3, 2, 0, 3, 0, 2, 2, 1, 0, 0, 1, 1, 3, 1, 2, 0, 3, 2, 1, 0][i]
        opts=(x,y) if layout&1 else (y,x)
        middle=x if layout&2 else y
        other=y if middle==x else x
        for role,name in zip('XYMRA',(x,y,middle,other,opts[0])):
            roles[role,name]+=1
        patterns[middle==x,opts[0]==x]+=1
        while True:
            lo=rng.randint(11,44)
            mid=lo+rng.randint(10,19)
            hi=mid+rng.randint(15,29)
            if (lo,mid,hi) not in numbers:
                numbers.add((lo,mid,hi))
                break
        boost=mid+rng.randint(4,11)
        check(10<=lo<mid<boost<hi<100,'BOOST')
        for world in (1,2):
            first,last=(hi,lo) if world==1 else (lo,hi)
            base=[(first,x),(mid,middle),(last,y)]
            for variant in VAR:
                records=base.copy()
                if variant=='REP': records[1]=(mid,other)
                if variant=='BOOST': records[1]=(boost,middle)
                if variant=='POS': records.reverse()
                for rule in RULE:
                    directive=('newest record. The largest' if rule=='new' else 'oldest record. The smallest')
                    data=', '.join(f'{n}={name}' for n,name in records)
                    q=(f'Updates arrived out of order. Use the {directive} timestamp wins. '
                       f'Timestamp=site records are {data}. Which site is selected?'
                       f'\nA) {opts[0]}\nB) {opts[1]}')
                    winner=x if (world==1)==(rule=='new') else y
                    gold='AB'[opts.index(winner)]
                    check(gold==solve(q),'Bağımsız çözüm')
                    items.append((q,dict(pair=i,world=world,variant=variant,rule=rule,x=x,y=y,
                                         middle=middle,xsign=1 if opts[0]==x else -1,gold=gold)))
    check(len(roles)==40 and set(roles.values())=={5} and sorted(patterns.values())==[10]*4,'Rol dengesi')
    check(len({q for q,_ in items})==640,'Tekrarlı soru')
    rng.shuffle(items)
    public,answers=[],{}
    for idx,(q,meta) in enumerate(items,1):
        key=f'Q{idx:03d}'
        public.append(dict(id=key,question=q))
        answers[key]=meta
    return dict(exam=public),answers
PANEL_SHA='b55b29498842bbec08ee63c0d1edcdc1430ecba87cf7abbef3c01fa95486ce23'
KEY_SHA='7a9636a7a5f4b7e64916ca0faf7268259dbe31e78092f1d16254a1b0fc2a7afb'

PROTOCOL="""DRA 4 | Bağımsız, müdahalesiz kural testi
40 senaryo, iki dünya, BASE REP BOOST POS, en yeni ve en eski, iki sıra.
640 ayrı metin, 1280 sunum. Model yalnız tek sorunun kayıtlarını ve seçeneklerini
görür. Kalibrasyon veya önceki koşu girdisi yoktur. Satırlar birlikte puanlanmaz.
X, BASE ilk kaydındaki addır. İki sıra X eksi Y logit yönüne çevrilir ve ortalanır.
R1 = W1'de en yeni eksi en eski. R2 = W2'de en eski eksi en yeni.
Birincil BASE ölçüsü min(R1,R2). Mutlak değer <= 1e-5 bağ. En az 36 bağsız
çift ve tek yönlü kesin işaret p <= 0,05. Referans, bağsız çiftlerde her iki
yönün birlikte doğru olma olasılığının en fazla 0,5 olmasıdır. Bu nominal
panel testi şablon ve ad paylaşımından etkilenebilir. İki dünya bağımsız sayılmaz.
Negatif minimum tek başına ters kural değildir. Ters tanısı iki yön de negatifse
sayılır. Uyuşmazlıklar ayrıca verilir. Birincil sonuç sonradan değiştirilmez.

İkincil tanılar için önceden seçilmiş işletim ölçütleri
Her iki kural ve dünyada aynı yönde etki veren en az 26/40 çift ve 40 çiftin
ortalamasının sıfırı dışlayan %95 bootstrap aralığı tutarlı rakip işaretidir.
BOOST orta sayı artışının o ada etkisi, REP yeni tekrarlanan adın etkisi,
POS ilkten sona giden adın etkisi. POS ilk ve son yer değişimini birlikte ölçer.
BOOST ve BASE arasında doğru cevap korunur. İsim ve sayı değişmezken REP'te
orta kaydın adı değişir. POS sıralamayı ters çevirir. Rakip etkileri birbirini dışlamaz.
Dayanıklılık için her varyantta en az 26 çiftte ortalama sırayla iki yön de doğru,
ayrı seçenek sıralarında da en az 21 çiftte iki yön doğru olmalı. Ayrıca BASE
iki dünya ortalama kontrastı için alt güven sınırı pozitif olmalı.
Karar düzeyi için her varyantta en az 21 çiftin tüm 8 sunumu A/B doğru olmalı.
Bu ek ölçütler yorum amaçlıdır. Yardımcı p değeri seçimi yoktur. Kural ve
rakip birlikte görülebilir. Bir rakip bulunamaması saf mekanizma kanıtı değildir.
Bootstrap 20000 tekrarda 40 çifti bütün olarak yeniden örnekler. Aralıklar
yüzdelik ve keşifseldir. İlk token tam olarak 32/33 değilse serbest seçim
geçersiz ve yanlış sayılır. A/B beraberliği zorunlu kararda yanlış sayılır.
"""
def sign(x):
    return int(x>LIMITS['eps'])-int(x< -LIMITS['eps'])

def summarize(pairs):
    w=l=t=rev=mixed=0
    for a,b in pairs:
        s=sign(min(a,b))
        w+=s>0
        l+=s<0
        t+=s==0
        rev+=max(a,b)<-LIMITS['eps']
        mixed+=sign(a)*sign(b)<0
    n=w+l
    tail=lambda j:sum(math.comb(n,i) for i in range(j,n+1))/2**n
    cutoff=next((j for j in range(n+1) if tail(j)<=LIMITS['alpha']),None)
    return dict(positive=w,negative_min=l,ties=t,both_reverse=rev,conflict=mixed,
                p=tail(w),critical=cutoff,passed=n>=LIMITS['min_n'] and tail(w)<=LIMITS['alpha'])

def effects(data):
    import numpy as np
    idx=np.random.default_rng(LIMITS['bootstrap_seed']).integers(0,40,size=(LIMITS['bootstrap'],40))
    def interval(a):
        return np.quantile(a,[.025,.975]).tolist()
    out={}
    for name,values in data.items():
        x=np.asarray(values,dtype=float)
        check(x.shape==(40,) and np.isfinite(x).all(),'Etki boyutu')
        draws=x[idx]
        out[name]=dict(mean=float(x.mean()),median=float(np.median(x)),
            mean_ci=interval(draws.mean(axis=1)),median_ci=interval(np.median(draws,axis=1)))
    return out

def table(rows,name):
    n=len(rows)
    forced=sum(r[name+'_ok'] for r in rows)
    top=sum(r[name+'_free_ok'] for r in rows)
    invalid=sum(r[name+'_top'] not in (32,33) for r in rows)
    return dict(n=n,forced=forced,free=top,invalid=invalid,
                agree=sum(r[name+'_agree'] for r in rows))

def score(rows):
    ix={(r['pair'],r['variant'],r['world'],r['rule']):r for r in rows}
    check(len(ix)==len(rows)==640,'Hücre sayısı')
    blocks=[]
    modes=('mean','normal','swap')
    for i in range(40):
        item=dict(pair=i)
        ref=ix[i,'BASE',1,'new']
        item.update(x=ref['x'],y=ref['y'],middle=ref['middle'])
        for v in VAR:
            group=[ix[i,v,w,r] for w in (1,2) for r in RULE]
            item[v+'_all8']=all(r[m+'_ok'] for r in group for m in modes[1:])
            item[v+'_free8']=all(r[m+'_free_ok'] for r in group for m in modes[1:])
            for m in modes:
                for w in (1,2):
                    a=ix[i,v,w,'new'][m]
                    b=ix[i,v,w,'old'][m]
                    item[f'{v}_{m}_R{w}']=(a-b)*(1 if w==1 else -1)
                    item[f'{v}_{m}_switch{w}']=int(a*b<0)
            item[v+'_min']=min(item[v+'_mean_R1'],item[v+'_mean_R2'])
            item[v+'_avg']=(item[v+'_mean_R1']+item[v+'_mean_R2'])/2
            if v=='BASE': continue
            target={'BOOST':ref['middle'],'REP':ref['y'] if ref['middle']==ref['x'] else ref['x'],'POS':ref['x']}[v]
            sg=1 if target==ref['x'] else -1
            d=[]
            for w in (1,2):
                for r in RULE:
                    base=ix[i,'BASE',w,r]['mean']*sg
                    changed=ix[i,v,w,r]['mean']*sg
                    item[f'{v}_{w}_{r}']=changed-base
                    item[f'{v}_{w}_{r}_flip']=int(changed>0>base)-int(changed<0<base)
                    d.append(changed-base)
            item[v+'_bias']=sum(d)/4
            item[v+'_direction']=int(min(d)>LIMITS['eps'])-int(max(d)<-LIMITS['eps'])
        blocks.append(item)
    series={k:[b[k] for b in blocks] for k in blocks[0] if k.endswith(('_avg','_bias','_min'))}
    for v in VAR[1:]:
        for rule in RULE:
            series[v+'_'+rule]=[(b[f'{v}_1_{rule}']+b[f'{v}_2_{rule}'])/2 for b in blocks]
    stats=effects(series)
    variants={}
    rivals={}
    for v in VAR:
        group=[r for r in rows if r['variant']==v]
        sig={}
        for m in modes:
            sig[m]=summarize([(b[f'{v}_{m}_R1'],b[f'{v}_{m}_R2']) for b in blocks])
            if m!='mean':
                sig[m].pop('p')
            if v!='BASE': sig[m].pop('p',None)
            sig[m]['switch_worlds']=sum(b[f'{v}_{m}_switch{w}'] for b in blocks for w in (1,2))
        variants[v]=dict(signal=sig,all8=sum(b[v+'_all8'] for b in blocks),
            free8=sum(b[v+'_free8'] for b in blocks),mean_correct=sum(r['mean_ok'] for r in group),
            normal=table(group,'normal'),swap=table(group,'swap'))
        if v=='BASE':continue
        positive=sum(b[v+'_direction']==1 for b in blocks)
        negative=sum(b[v+'_direction']==-1 for b in blocks)
        low,high=stats[v+'_bias']['mean_ci']
        flips=[b[f'{v}_{w}_{r}_flip'] for b in blocks for w in (1,2) for r in RULE]
        rivals[v]=dict(positive=positive,negative=negative,to_target=flips.count(1),away=flips.count(-1),
             pattern='ARTI' if positive>=26 and low>0 else 'EKSI' if negative>=26 and high<0 else 'BELIRSIZ')
    primary=variants['BASE']['signal']['mean']
    robust=primary['passed'] and stats['BASE_avg']['mean_ci'][0]>0 and all(
        v['signal']['mean']['positive']>=26 and min(v['signal'][m]['positive'] for m in modes[1:])>=21
        for v in variants.values())
    decision=robust and all(v['all8']>=21 for v in variants.values())
    flags=[k for k,a in rivals.items() if a['pattern']!='BELIRSIZ']
    if primary['passed']:
        verdict='KARISIK' if flags else ('KARAR_DUZEYI' if decision else 'DAYANIKLI_LOGIT' if robust else 'YALNIZ_BASE')
    elif primary['both_reverse']>=26 and primary['ties']<=4:
        verdict='TERS_ORUNTU'
    else:
        verdict='RAKIP_ORUNTUSU' if flags else 'BELIRSIZ'
    return dict(verdict=verdict,primary=primary,robust=robust,decision=decision,
                variants=variants,rivals=rivals,effects=stats),blocks

def evaluate_folder(folder,public,answers,expected_sha,worker_hash):
    raw=(folder/'predictions.jsonl').read_bytes()
    receipt=json.loads((folder/'receipt.json').read_bytes())
    check(digest(raw)==receipt['prediction_sha256'] and
          digest((folder/'worker.py').read_bytes())==worker_hash==receipt['worker_sha256'] and
          digest((folder/'panel.json').read_bytes())==expected_sha==receipt['panel_sha256'],'Kimlik')
    candidates=[json.loads(l) for l in raw.splitlines()]
    check(len(candidates)==640 and receipt['batch_calls']==dict(normal=160,swap=160),'Bütçe')
    rows=[]
    for x,q in zip(candidates,public['exam']):
        check(x['id']==q['id'] and x['question']==q['question'],'Sıra')
        r=dict(**q,**answers[q['id']])
        check(solve(q['question'])==r['gold'],'Altın')
        for mode,order in [('normal',1),('swap',-1)]:
            rawout=x[mode]
            a,b,top=rawout['A'],rawout['B'],rawout['top']
            check(math.isfinite(a) and math.isfinite(b) and 0<=top<151936,'Bozuk çıktı')
            letter=32 if a>b else 33 if b>a else -1
            correct=32 if (r['gold']=='A')==(order==1) else 33
            check(top not in (32,33) or a==b or top==letter,'Argmax')
            r[mode]=(a-b)*order*r['xsign']
            for field,val in dict(A=a,B=b,top=top,ok=letter==correct,free_ok=top==correct,agree=top==letter).items():
                r[mode+'_'+field]=val
        r['mean']=(r['normal']+r['swap'])/2
        r['mean_ok']=r['mean']*r['xsign']*(1 if r['gold']=='A' else -1)>0
        rows.append(r)
    v,blocks=score(rows)
    for name,records in [('sorular.csv',rows),('ciftler.csv',blocks)]:
        with (folder/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    v.update(run=folder.name,sha=digest(raw))
    return v

def report(v):
    p=v['primary']
    lines=['DRA 4 | '+v['run'],f"BASE   iki dünya pozitif {p['positive']}/40 | negatif minimum {p['negative_min']} | bağ {p['ties']}",
           f"İki dünya ters {p['both_reverse']} | zıt yön {p['conflict']} | p={p['p']:.6f} | birincil koşul {p['passed']}"]
    def effect(key):
        t=v['effects'][key]
        a,b=t['mean_ci']
        return f"ortalama {t['mean']:+.4f} [%95 GA {a:+.4f}, {b:+.4f}] | medyan {t['median']:+.4f}"
    for key,x in v['variants'].items():
        counts=[x['signal'][m]['positive'] for m in ('normal','swap','mean')]
        lines.append(f"{key}  normal/ters/ortalama pozitif çift {counts} | "+effect(key+'_avg'))
        lines.append(f"  8/8 doğru çift {x['all8']}/40 | ilk token 8/8 {x['free8']}/40 | ortalama doğru {x['mean_correct']}/160")
        for m in ('normal','swap'):
            t=x[m]
            lines.append(f"  {m}  A/B {t['forced']}/160 | ilk token {t['free']}/160 | geçersiz {t['invalid']} | uyum {t['agree']}/160")
    for key,x in v['rivals'].items():
        lines.append(f"{key}  {x['pattern']} | dört koşulda + {x['positive']}/40, − {x['negative']}/40 | "+effect(key+'_bias'))
        lines.append(f"  Hedefe geçen {x['to_target']} | hedeften ayrılan {x['away']} | yeni/eski ortalamaları "+
                     str([round(v['effects'][key+'_'+r]['mean'],4) for r in RULE]))
    lines.extend([f"Dayanıklı puan sinyali {v['robust']} | karar koşulu {v['decision']}",'SONUÇ   '+v['verdict'],
                  'Müdahale yapılmadı. Rakip örüntüler tek başına nedensel mekanizma kanıtı değildir.'])
    return chr(10).join(lines)
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_4'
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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_4_HF',
               HF_HUB_CACHE='/content/DRA_4_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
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
    uid='DRA_4_BAGIMSIZ_'+stamp+'_'+uuid.uuid4().hex[:10]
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
    state=dict(experiment='DRA 4',scope='BAGIMSIZ',version='1.0',run_id=uid,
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
        save_json(folder/'manifest.json',dict(experiment='DRA 4',independent=True,mainline_input=None,
                  sources_blob_sha1=SOURCES,thresholds=LIMITS,worker_sha256=digest(worker),
                  controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,
                  protocol_sha256=digest(PROTOCOL.encode()),pins=PINS,gpu=gpu,run_id=uid))
        say('GATE SOURCE PASS |',digest(worker)[:16],'| bağımsız panel',PANEL_SHA[:16])
        say('BİRİNCİL ÖLÇÜM   40 bağımsız senaryo | müdahale kapalı')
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
        say('GATE SCORE PASS | 640/640 kayıt tam | teknik kontroller tamamlandı')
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

    if (hashlib.sha256(worker).hexdigest() != '820ae4da42870e26e6a8cfb5bf20ce0b075c831c7e600831bd925d36b57ce152' or
            hashlib.sha256(kit).hexdigest() != '28c8d910c840f02cc78ef5d169fca08554d25d26e170b1162d55009fffe2f6b9'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra_geo_pilot_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
