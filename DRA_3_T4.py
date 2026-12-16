# AKBASCORE · DRA 3 v1.0 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 48 çift / 96 soru • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 3 v1.0  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_3 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 3 · bağımsız v1.0 · model süreci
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
    need(len(exam)==len({r['question'] for r in exam})==96,'UNIQUE')
    need(all(set(q)=={'id','question','family'} for q in exam),'NO_TEST_LABELS')
    need([q['id'] for q in exam]==[f'Q{i+1:02d}' for i in range(96)],'TEST_IDS')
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
                log('PROGRESS',i+len(b),'/96')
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
    log('GATE PANEL PASS | 96 soru, iki seçenek sırası, müdahale yok')
    file=folder/'predictions.jsonl'
    tokens=runner.evaluate(panel['exam'],file)
    need(runner.calls==dict(normal=24,swap=24),'BUDGET')
    need(not any(m._forward_hooks for m in runner.layers) and before==fingerprint(model),'HOOK_OR_WEIGHTS')
    log('GATE BUDGET PASS | 96 x 2')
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
    out.update(dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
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

def make_panel(test_seed=330617):
    exam,key=[],{}
    for index,f in enumerate(FAMILIES):
        for i,(rev,orient,rep) in enumerate(itertools.product(range(2),range(2),range(4))):
            p=pair(f,test_seed+100*index+i,True,rev,orient)
            for gold in 'AB':
                q=p[gold]
                key[q]=(gold,index*16+i)
                exam.append(dict(question=q,family=f))
    random.Random(314159).shuffle(exam)
    for i,row in enumerate(exam):
        row['id']=f'Q{i+1:02d}'
    answers={q['id']:list(key[q['question']]) for q in exam}

    check(len(key)==96,'Tekrarlı soru')
    return dict(exam=exam),answers
import math,csv
LIMITS=dict(eps=1e-5,alpha=.05,min_pairs=40)
PROTOCOL="""DRA 3 | Bağımsız kanıt duyarlılığı testi | T4
48 yeni çift, 3 tanıdık aile. Her örnek iki seçenek sırasıyla ayrı olarak okunur.
Birincil ölçüm ilk sırada A logiti eksi B logitinin, A doğru olduğunda B doğru
olduğu duruma göre daha büyük olup olmadığıdır. Tek yönlü kesin işaret testi,
en az 40 bağsız çift, p <= 0,05 ve en az iki ailede pozitif net fark gerekir.
Ters sırada harf yönü orijinal seçeneklere çevrilir. Aynı eşikler bu kontrolde
de geçerse iki sırada da sinyal rapor edilir. Çiftler iki kez sayılmaz.
Mutlak 1e-5 ve altı farklar bağdır. İki sıra arasındaki ortalama puan, gerçek
A/B doğruluğu, harf tercihi ve çiftin iki üyesini birden çözme sayısı tanısaldır.
A/B eşitliği yanlış sayılır. Soru eşleri ve altın etiketler modele verilmez.
Aynı kalıplar nedeniyle p değerleri keşif amaçlıdır. Hata sensörü veya
müdahale yararı bu deneyin konusu değildir. Model çağrılarında kanca yoktur.
"""
def signature(values):
    counts={f:[0,0,0] for f in FAMILIES}
    for f,x in values:
        counts[f][2 if abs(x)<=LIMITS['eps'] else int(x<0)]+=1
    w,l,t=map(sum,zip(*counts.values()))
    p=sum(math.comb(w+l,i) for i in range(w,w+l+1))/2**(w+l)
    ok=w+l>=LIMITS['min_pairs'] and p<=LIMITS['alpha'] and sum(a>b for a,b,c in counts.values())>=2
    return dict(w=w,l=l,t=t,p=p,passed=ok,families=counts)

def evaluate_folder(folder,public,answers,expected_sha,worker_hash):
    raw=(folder/'predictions.jsonl').read_bytes()
    receipt=json.loads((folder/'receipt.json').read_bytes())
    check(digest(raw)==receipt['prediction_sha256'] and
          digest((folder/'worker.py').read_bytes())==worker_hash==receipt['worker_sha256'] and
          digest((folder/'panel.json').read_bytes())==expected_sha==receipt['panel_sha256'],'Kimlik')
    rows=[json.loads(l) for l in raw.splitlines()]
    check(len(rows)==96 and receipt['batch_calls']==dict(normal=24,swap=24),'Bütçe')
    pairs={}
    for r,q in zip(rows,public['exam']):
        check(all(r[k]==v for k,v in q.items()),'Sıra')
        gold,pid=answers[r['id']]
        m=r['normal']['A']-r['normal']['B']
        s=r['swap']['B']-r['swap']['A']
        check(math.isfinite(m) and math.isfinite(s),'Logit')
        r.update(gold=gold,pair=pid,first=m,reverse=s,mean_score=(m+s)/2)
        pairs.setdefault(pid,{})[gold]=r
    check(len(pairs)==48,'Çift sayısı')
    obj={}
    for key in ('first','reverse','mean_score'):
        values=[]
        solved=changed=0
        for g in pairs.values():
            a,b=g['A'],g['B']
            check(a['family']==b['family'] and a['question'].splitlines()[1:]==b['question'].splitlines()[1:],'Eşleme')
            gap=a[key]-b[key]
            values.append((a['family'],gap))
            solved+=int(a[key]>0>b[key])
            changed+=int(a[key]*b[key]<0)
            a[key+'_gap']=b[key+'_gap']=gap
        obj[key]=dict(**signature(values),solved=solved,changed=changed,
            correct=sum((1 if r['gold']=='A' else -1)*r[key]>0 for r in rows))
    verdict=('IKI_SIRADA_SINYAL' if obj['reverse']['passed'] else 'YALNIZ_ILK_SIRA') if obj['first']['passed'] else 'BELIRSIZ'
    fields='id pair family question gold first reverse mean_score first_gap reverse_gap mean_score_gap'.split()
    with (folder/'sorular.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    return dict(verdict=verdict,run=folder.name,results=obj,same_option=sum(r['first']*r['reverse']>0 for r in rows),
                same_letter=sum(r['first']*r['reverse']<0 for r in rows),sha=digest(raw))

def report(v):
    lines=['DRA 3 | '+v['run']]
    for key,title in [('first','Birincil'),('reverse','Ters sıra'),('mean_score','İki sıra ortalaması')]:
        a=v['results'][key]
        lines.extend([f"{title} | {a['w']} beklenen / {a['l']} ters / {a['t']} bağ | p={a['p']:.6f}",
            f"Doğru {a['correct']}/96 | karar değişimi {a['changed']}/48 | iki cevap da doğru {a['solved']}/48",
            'Beklenen / ters / bağ '+str(a['families'])])
    lines.extend([f"Sıra değişince aynı seçenek {v['same_option']}/96 | aynı harf {v['same_letter']}/96",
                  'SONUÇ   '+v['verdict'],'Puan yönü ve doğru karar ayrı ölçümlerdir.'])
    return chr(10).join(lines)
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_3'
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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_3_HF',
               HF_HUB_CACHE='/content/DRA_3_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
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
    uid='DRA_3_BAGIMSIZ_'+stamp+'_'+uuid.uuid4().hex[:10]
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
    state=dict(experiment='DRA 3',scope='BAGIMSIZ',version='1.0',run_id=uid,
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
        save_json(folder/'manifest.json',dict(experiment='DRA 3',independent=True,mainline_input=None,
                  sources_blob_sha1=SOURCES,thresholds=LIMITS,worker_sha256=digest(worker),
                  controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,
                  protocol_sha256=digest(PROTOCOL.encode()),pins=PINS,gpu=gpu,run_id=uid))
        say('GATE SOURCE PASS |',digest(worker)[:16],'| bağımsız panel',PANEL_SHA[:16])
        say('BİRİNCİL ÖLÇÜM   48 kanıt çifti | müdahale kapalı')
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
        say('GATE SCORE PASS | 96/96 kayıt tam | teknik kontroller tamamlandı')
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

PANEL_SHA='5319a8067f7172e2a505787e99e37c2869bf6b5b8dedc6d3bdb7718e077a09bf'
KEY_SHA='0877b1993d35c86f5824ee3fc8e675b089f667f8ae2de857ebd8a5e565ea8c94'
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != 'ff9bc059dcc72c5019e71957cdcef595aac82efdc42b752d90eab8e718a87f51' or
            hashlib.sha256(kit).hexdigest() != 'a75b83609e9705f2deac50277eab3b3f0f0f3d4003cf8214b81c0967d0a89442'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra_geo_pilot_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
