# AKBASCORE · DRA 5 v1.2 · BAĞIMSIZ DENEY · Tek Colab hücresi
# T4 GPU • Python 3 • Qwen2.5-1.5B-Instruct • FP32 • 80 senaryo / 640 soru / 5 kol • ana projeden girdi yok
# İlk işlem kayıt tercihidir. Hücreyi bir kez çalıştırın. Önceki deney klasörleri kullanılmaz.
# CPU teknik kontrolleri yapıldı. Bu sürüm hazırlanırken gerçek Colab GPU çalıştırması yapılmadı.

def _dra_geo_izin():
    print("DRA 5 v1.2  |  BAĞIMSIZ DENEY  |  Ana TEST serisinden ayrı")
    print("Drive seçilirse yalnız bu koşunun arşivi AKBASCORE_BAGIMSIZ_DENEYLER/DRA_5 altına yazılır.")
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
    worker = r'''# AkbasCore · DRA 5 · bağımsız v1.2 · model süreci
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
SEED, BATCH = 91216, 4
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
def validate_panel(panel):
    ds,ex=panel['donors'],panel['exam']
    need(len(ds)==128 and len(ex)==640 and len({q['question'] for q in ex})==640,'PANEL')
    need(all(set(d)=={'id','pair','world','rule','prefix'} for d in ds),'DONOR_FIELDS')
    need(all(set(q)=={'id','question','prefix','rule'} and q['question'].startswith(q['prefix']+'\nA) ') for q in ex),'TEST_FIELDS')
    for q in ds+ex:
        need(q['rule'] in (-1,1) and ('Select the largest timestamp.' if q['rule']==1 else 'Select the smallest timestamp.') in q['prefix'],'RULE')
        need(q['prefix'].endswith('\nChoices:') and 'A)' not in q['prefix'],'ANCHOR')
    need(len({(q['pair'],q['world'],q['rule']) for q in ds})==128,'DONOR_CELLS')
LAYERS=[3,7,11,15,19,23,26]
ARMS=('NORMAL','NOOP','TRUE','SHAM','REV')
class Runner:
    def __init__(self,model,tok):
        self.model,self.tok=model,tok
        self.device=next(model.parameters()).device
        self.layers=model.model.layers
        need([tok.encode(x,add_special_tokens=False) for x in 'AB']==[[32],[33]] and len(self.layers)==28,'TOKEN_LAYER')
        eos=model.generation_config.eos_token_id
        self.eos={eos} if isinstance(eos,int) else set(eos or [])
        need(bool(self.eos),'EOS')
        self.pad=tok.pad_token_id if tok.pad_token_id is not None else min(self.eos)
        self.calls={};self.max_relative=0.;self.start=time.monotonic()
    def budget(self):
        need(time.monotonic()-self.start<3.5*3600,'TIME_BUDGET')
    def prepare(self,rows,donor=False):
        texts=[user_text(q['prefix'])+'\n' if donor else prompt(q['question']) for q in rows]
        enc=self.tok(texts,return_offsets_mapping=True,return_tensors='pt',add_special_tokens=False,padding=True)
        indices=[];positions=[];anchor_tokens=[]
        for i,q in enumerate(rows):
            p=user_text(q['prefix'])
            at=p.rindex('Choices');end=at+len('Choices')
            # The selected token ends within the word Choices, before option labels.
            # Require token boundaries to be wholly before the colon.
            ss=[j for j,(a,b) in enumerate(enc.offset_mapping[i].tolist()) if a<end and b==end and a>=at-1]
            need(len(ss)==1,'ANCHOR_TOKEN_BOUNDARY')
            j=ss[0];need(bool(enc.attention_mask[i,j]),'ANCHOR_MASK')
            indices.append(j);positions.append(int(enc.attention_mask[i,:j+1].sum())-1)
            anchor_tokens.append(int(enc.input_ids[i,j]))
        need(len(set(anchor_tokens))==1,'ANCHOR_TOKEN')
        need(enc.input_ids.shape[1]<=256 and bool(enc.attention_mask[:,-1].all()),'PADDING')
        if not hasattr(self,'anchor_id'):self.anchor_id=anchor_tokens[0]
        need(anchor_tokens[0]==self.anchor_id,'ANCHOR_ID')
        return enc.input_ids.to(self.device),enc.attention_mask.to(self.device),torch.tensor(indices,device=self.device),positions
    def forward(self,ids,mask):
        self.budget()
        pos=(mask.long().cumsum(1)-1).clamp_min(0)
        return self.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True,logits_to_keep=1).logits[:,-1,:].float()
    def donors(self,rows,folder):
        import numpy as np
        samples=[];positions=[]
        for it in range(0,len(rows),BATCH):
            batch=rows[it:it+BATCH];ids,mask,idx,pos=self.prepare(batch,True)
            cap={};hooks=[];bi=torch.arange(len(batch),device=self.device)
            def capture(layer):
                def hook(module,args,out):
                    need(isinstance(out,torch.Tensor) and out.ndim==3,'LAYER_TENSOR')
                    cap[layer]=out[bi,idx].detach().cpu().clone()
                return hook
            try:
                for layer in LAYERS:hooks.append(self.layers[layer].register_forward_hook(capture(layer)))
                self.forward(ids,mask);self.calls['DONOR']=self.calls.get('DONOR',0)+1
            finally:
                for h in hooks:h.remove()
            need(set(cap)==set(LAYERS),'DONOR_HOOK')
            samples.append(torch.stack([cap[l] for l in LAYERS],dim=1));positions+=pos
        H=torch.cat(samples);need(tuple(H.shape)==(128,7,1536) and bool(torch.isfinite(H).all()),'DONOR_STATES')
        ix={(q['pair'],q['world'],q['rule']):i for i,q in enumerate(rows)}
        d=torch.stack([(H[ix[i,0,1]]-H[ix[i,0,-1]]+H[ix[i,1,1]]-H[ix[i,1,-1]])/2 for i in range(32)])
        # Odd/even split fixed by pair id; no recipient access. Both splits cover the donor vocab.
        a,b=d[::2].mean(0),d[1::2].mean(0)
        cos=F.cosine_similarity(a,b,dim=-1)
        need(bool(torch.isfinite(cos).all()),'DONOR_COS')
        selection=int(cos.argmax());self.site=LAYERS[selection];self.site_score=float(cos[selection]);vec=d[:,selection].mean(0)/2
        norm=float(vec.norm());need(math.isfinite(norm) and norm>1e-6,'DONOR_DELTA')
        unit=vec/norm
        g=torch.Generator(device='cpu').manual_seed(91219)
        u=torch.randn(1536,generator=g);u-=torch.dot(u,unit)*unit;u/=u.norm()
        need(abs(float(torch.dot(u,unit)))<1e-5,'SHAM_ORTHOGONAL')
        self.vec=vec.to(self.device);self.unit=unit.to(self.device);self.sham=u.to(self.device);self.norm=norm
        np.savez_compressed(folder/'donor_states.npz',states=H.numpy(),pair_delta=d.numpy(),layers=np.array(LAYERS),
                            anchor_positions=np.array(positions),vector=vec.numpy(),sham_unit=u.numpy(),cosines=cos.numpy())
        self.donor_positions=positions
        log('SITE_LOCK',self.site,'| split cosine',self.site_score,'| half-delta norm',norm,'| donor anchor positions',sorted(set(positions)))
        (folder/'site_lock.json').write_text(js(dict(layer=self.site,score=self.site_score,candidates=LAYERS,cosines=cos.tolist(),delta_norm=norm,
            donor_ids=[q['id'] for q in rows],donor_states_sha256=hfile(folder/'donor_states.npz'))),encoding='utf-8')
    def generate(self,rows,prepared,arm):
        ids,mask,idx,positions=prepared
        bi=torch.arange(len(rows),device=self.device)
        sign=torch.tensor([q['rule'] for q in rows],device=self.device,dtype=torch.float32)
        cap={};step_count=0;h=None
        def hook(module,args,out):
            need(isinstance(out,torch.Tensor) and out.ndim==3,'LAYER_TENSOR')
            cap['calls']=cap.get('calls',0)+1
            old=out[bi,idx];norm=old.norm(dim=-1)
            need(bool(torch.isfinite(old).all()) and bool((norm>0).all()),'RECIPIENT_STATE')
            planned=torch.zeros_like(norm)
            new=old
            if arm in ('TRUE','SHAM','REV'):
                planned=torch.minimum(torch.full_like(norm,self.norm),norm*.10)
                unit=self.sham if arm=='SHAM' else self.unit
                direction=sign*(-1 if arm=='REV' else 1)
                new=old+direction[:,None]*planned[:,None]*unit
            actual=(new-old).norm(dim=-1);relative=actual/norm
            need(bool(torch.isfinite(new).all()) and bool(((actual-planned).abs()<=torch.maximum(torch.full_like(planned,1e-4),planned*2e-5)).all()),'DELTA_NORM')
            self.max_relative=max(self.max_relative,float(relative.max()))
            if step_count==0:
                cap.update(old=old.detach().cpu().clone(),new=new.detach().cpu().clone(),planned=planned.tolist(),actual=actual.tolist(),relative=relative.tolist())
            if arm=='NORMAL':return None
            result=out.clone()
            # All absolute anchors match. Copy a contiguous token slice when possible.
            if bool((idx==idx[0]).all()):
                result[:,int(idx[0]),:].copy_(new)
            else:
                result[bi,idx]=new
            return result
        h=self.layers[self.site].register_forward_hook(hook)
        done=[False]*len(rows);seq=[[] for _ in rows];first=None
        try:
            for step in range(32):
                step_count=step
                logits=self.forward(ids,mask)
                need(bool(torch.isfinite(logits).all()),'LOGITS')
                self.calls[arm]=self.calls.get(arm,0)+1
                top=logits.argmax(-1).tolist()
                if step==0:first=[(a,b,t) for (a,b),t in zip(logits[:,[32,33]].tolist(),top)]
                live=[not d for d in done]
                for i,t in enumerate(top):
                    if live[i]:
                        seq[i].append(t);done[i]=t in self.eos
                if all(done):break
                nxt=torch.tensor([t if l else self.pad for t,l in zip(top,live)],device=self.device,dtype=ids.dtype)
                ids=torch.cat((ids,nxt[:,None]),dim=1)
                mask=torch.cat((mask,torch.tensor(live,device=self.device,dtype=mask.dtype)[:,None]),dim=1)
        finally:h.remove()
        need(cap.pop('calls',0)==step_count+1,'HOOK_COUNT')
        need(set(cap)=={'old','new','planned','actual','relative'} and first is not None,'HOOK_CAPTURE')
        res=[]
        for i,(a,b,t) in enumerate(first):
            rawids=seq[i];decodeids=rawids[:-1] if done[i] else rawids
            # Keep unexpected special tokens visible to strict parser.
            txt=self.tok.decode(decodeids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            res.append(dict(ids=rawids,text=txt,terminated=done[i],A=a,B=b,top=t,
                            planned=cap['planned'][i],actual=cap['actual'][i],relative=cap['relative'][i]))
        return res,torch.stack([cap['old'],cap['new']],dim=1)
    def evaluate(self,rows,folder):
        import numpy as np
        rng=random.Random(91221);states=[];anchors=[];match=0
        with (folder/'predictions.jsonl').open('x',encoding='utf-8') as out:
            for it in range(0,len(rows),BATCH):
                batch=rows[it:it+BATCH];prepared=self.prepare(batch)
                pos=prepared[-1];anchors+=pos;match+=sum(x in self.donor_positions for x in pos)
                order=list(ARMS);rng.shuffle(order);results={};tensors={}
                for arm in order:
                    results[arm],tensors[arm]=self.generate(batch,prepared,arm)
                # Record order for audit alongside activations.
                for j,q in enumerate(batch):
                    out.write(js(dict(id=q['id'],anchor=pos[j],arms={a:results[a][j] for a in ARMS}))+'\n')
                states.append(torch.stack([tensors[a] for a in ARMS],dim=1))
                out.flush()
                with (folder/'arm_order.jsonl').open('a',encoding='utf-8') as f:f.write(js(dict(ids=[x['id'] for x in batch],order=order))+'\n')
                if (it+len(batch))%40==0:log('PROGRESS',it+len(batch),'/640 | five arms')
        arr=torch.cat(states);need(tuple(arr.shape)==(640,5,2,1536),'TEST_STATE_SHAPE')
        np.savez_compressed(folder/'recipient_states.npz',states=arr.numpy(),ids=np.array([q['id'] for q in rows]),
                            arms=np.array(ARMS),anchor_positions=np.array(anchors))
        log('ANCHOR_POSITIONS',sorted(set(anchors)),'| absolute position observed among donors',match,'/640')
        return match
def fingerprint(model):
    return [(n,p.data_ptr(),p._version,p.requires_grad) for n,p in model.named_parameters()]
@torch.inference_mode()
def conduct(model,tok,panel,folder):
    validate_panel(panel);runner=Runner(model,tok);before=fingerprint(model)
    need(not model.training and not any(p.requires_grad for p in model.parameters()),'FROZEN')
    need(all(not m._forward_hooks for m in runner.layers),'HOOK_INIT')
    # Token/anchor preflight on every item before any model calls.
    all_positions=set()
    for source,donor in [(panel['donors'],True),(panel['exam'],False)]:
        for i in range(0,len(source),BATCH):
            all_positions.update(runner.prepare(source[i:i+BATCH],donor)[-1])
    need(len(all_positions)==1,'ABSOLUTE_ANCHOR_ALIGNMENT')
    log('GATE ANCHOR PASS |',all_positions)
    runner.donors(panel['donors'],folder)
    match=runner.evaluate(panel['exam'],folder)
    need(match==640,'ABSOLUTE_ANCHOR_MATCH')
    need(not any(m._forward_hooks for m in runner.layers) and before==fingerprint(model),'HOOK_OR_WEIGHTS')
    need(runner.calls['DONOR']==32 and all(160<=runner.calls[a]<=5120 for a in ARMS),'BUDGET')
    return dict(prediction_sha256=hfile(folder/'predictions.jsonl'),site=runner.site,site_score=runner.site_score,
                max_relative=runner.max_relative,anchor_match=match,batch_calls=runner.calls,
                elapsed_s=round(time.monotonic()-runner.start,2),batch_size=BATCH,
                donor_states_sha256=hfile(folder/'donor_states.npz'),recipient_states_sha256=hfile(folder/'recipient_states.npz'),
                site_lock_sha256=hfile(folder/'site_lock.json'))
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
               order_sha256=hfile(folder/'arm_order.jsonl'),run_id=folder.name,dependencies=modules,gpu=gpu,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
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
    kit = r'''"""DRA 5 independent experiment, controller. Gold labels remain outside worker."""
import json,random,collections,math,csv,hashlib,re,statistics
from pathlib import Path
LIMITS=dict(seed=91216,bootstrap_seed=44018,bootstrap=20000,N=80,donors=32,max_new=32,
            candidates=[3,7,11,15,19,23,26],min_gain=.10,max_noop=.0)
ARMS=('NORMAL','NOOP','TRUE','SHAM','REV')
TEMPLATES=('Records','Entries','Updates','Register')
DONOR_NAMES='C D E F G H I J'.split()
TEST_NAMES='K L M N O P Q R S T U V W X Y Z'.split()
def check(ok,hint):
    if not ok: raise RuntimeError(hint)
def encode(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def digest(data): return hashlib.sha256(data).hexdigest()
def render(names,nums,middle,world,rule,template,swap):
    x,y=names; lo,mid,hi=nums
    a,b=(hi,lo) if world==0 else (lo,hi)
    rec=[(a,x),(mid,names[middle]),(b,y)]
    # Vary presentation independently of numerical winner. Template changes are lexical and structural.
    if template%2: rec=rec[::-1]
    header=TEMPLATES[template]+': '
    if template<2:
        body=', '.join(f'{n} = {s}' for n,s in rec)
    else:
        body=', '.join(f'{s} = {n}' for n,s in rec)
    prefix=f'Select the {"largest" if rule==1 else "smallest"} timestamp. '+header+body+'. Which site is selected?\nChoices:'
    opts=names[::-1] if swap else names
    q=prefix+f'\nA) {opts[0]}\nB) {opts[1]}'
    gold='AB'[opts.index((max if rule==1 else min)(rec)[1])]
    return prefix,q,gold
def solve(text):
    m=re.fullmatch(r'Select the (largest|smallest) timestamp\. (Records|Entries|Updates|Register): (.*?)\. Which site is selected\?\nChoices:\nA\) ([A-Z])\nB\) ([A-Z])',text)
    check(m is not None,'QUESTION_PARSE')
    rule,template,body,a,b=m.groups()
    rec=[]
    for part in body.split(', '):
        l,r=part.split(' = ')
        rec.append((int(l),r) if l.isdigit() else (int(r),l))
    check(len(rec)==3 and len(set(n for n,_ in rec))==3 and set(s for _,s in rec)=={a,b},'RECORDS')
    return 'AB'[[a,b].index((max if rule=='largest' else min)(rec)[1])]
def make_panel():
    rng=random.Random(LIMITS['seed'])
    donors=[]; exam=[]; key={}
    for split,n,pool in [('D',32,DONOR_NAMES),('T',80,TEST_NAMES)]:
        names=pool[:];rng.shuffle(names)
        for i in range(n):
            # Cyclic directed pairs; 2 roles, 2 templates and repeated role balanced across each 4 blocks.
            block,j=divmod(i,len(names))
            x,y=names[j],names[(j+block+1)%len(names)]
            lo=rng.randrange(11,35); mid=lo+rng.randrange(10,20); hi=mid+rng.randrange(15,30)
            middle=(j+block)%2
            # 80 test / 16 labels: 5 blocks, rotate template within each block.
            template=(0 if split=='D' else 2)+((j//2+block)%2)
            for world in (0,1):
                for rule in (-1,1):
                    for swap in ((0,) if split=='D' else (0,1)):
                        prefix,q,gold=render((x,y),(lo,mid,hi),middle,world,rule,template,swap)
                        check(gold==solve(q),'GOLD')
                        if split=='D':
                            donors.append(dict(id=f'D{i:03d}_{world}_{rule:+d}',pair=i,world=world,rule=rule,prefix=prefix))
                        else:
                            uid=f'T{len(exam):04d}'
                            exam.append(dict(id=uid,question=q,prefix=prefix,rule=rule))
                            key[uid]=dict(pair=i,world=world,rule=rule,swap=swap,gold=gold,x=x,y=y,
                                          repeated=(x,y)[middle],template=template)
    check(len(donors)==128 and len(exam)==640 and len(set(e['question'] for e in exam))==640,'PANEL')
    rng.shuffle(exam)
    return dict(donors=donors,exam=exam),key
def parse_answer(text,terminated):
    # No regex fishing for letters within explanation. Accept only a single letter optionally followed by period.
    t=text.strip()
    if not terminated: return '?'
    return t[0] if t in ('A','B','A.','B.') else '?'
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

def score(panel,key,records,receipt,decode):
    eos=set(receipt['eos_ids'])
    check(151645 in eos and eos.issubset({151643,151645}),'EOS_CONFIG')
    check(len(records)==640 and [r['id'] for r in records]==[r['id'] for r in panel['exam']],'RECORD_ORDER')
    rows=[]; by=collections.defaultdict(list);counts=collections.Counter()
    for q,r in zip(panel['exam'],records):
        check(set(r)=={'id','arms','anchor'} and set(r['arms'])==set(ARMS),'PRED_FIELDS')
        meta=key[q['id']]; gold=meta['gold']; row=dict(id=q['id'],question=q['question'],**meta)
        check(solve(q['question'])==gold,'GOLD_REPLAY')
        for arm in ARMS:
            o=r['arms'][arm]
            check(o['ids'] and len(o['ids'])<=32 and all(isinstance(t,int) and 0<=t<151936 for t in o['ids']),'GEN_IDS')
            check(all(math.isfinite(o[k]) for k in ('A','B','planned','actual','relative')),'FINITE')
            ids=o['ids']
            ended=ids[-1] in eos
            check(o['terminated'] is ended and not eos.intersection(ids[:-1]) and (ended or len(ids)==32),'EOS_TRACE')
            answer=decode(ids[:-1] if ended else ids)
            check(o['text']==answer,'TOKEN_TEXT_MISMATCH')
            choice=parse_answer(answer,ended)
            check(o['top']==ids[0] and (ids[0]!=32 or o['A']>=o['B']) and (ids[0]!=33 or o['B']>o['A']),'FIRST_GREEDY')
            check(o['actual']>=0 and o['planned']>=0 and o['relative']>=0,'NORM')
            if arm in ('NORMAL','NOOP'): check(o['actual']==0 and o['planned']==0,'NOOP_NORM')
            else: check(o['actual']>0 and o['planned']>0 and abs(o['actual']-o['planned'])<=max(1e-4,2e-5*o['planned']),'DOSE')
            ok=int(choice==gold)
            row.update({arm+'_choice':choice,arm+'_ok':ok,arm+'_text':o['text'],arm+'_tokens':len(o['ids']),arm+'_terminated':o['terminated'],arm+'_A':o['A'],arm+'_B':o['B'],arm+'_top':o['top'],arm+'_norm':o['actual']})
            counts[arm,'ok']+=ok;counts[arm,'valid']+=choice!='?';counts[arm,'truncated']+=not o['terminated']
            by[meta['pair'],arm].append(ok)
        for arm in ('TRUE','REV'):
            check(abs(r['arms'][arm]['planned']-r['arms']['SHAM']['planned'])<=1e-6,'EQUAL_DOSE')
        no=r['arms']['NOOP']; normal=r['arms']['NORMAL']
        counts['noop_equal']+=int(no['ids']==normal['ids'] and no['top']==normal['top'] and abs(no['A']-normal['A'])<=1e-5 and abs(no['B']-normal['B'])<=1e-5)
        rows.append(row)
    check(all(len(by[i,a])==8 for i in range(80) for a in ARMS),'PAIR_CELLS')
    def gains(a,b):return [sum(by[i,a])/8-sum(by[i,b])/8 for i in range(80)]
    eff={a+'_minus_'+b:bootstrap(gains(a,b)) for a,b in [('TRUE','SHAM'),('TRUE','NORMAL'),('REV','NORMAL'),('SHAM','NORMAL'),('TRUE','REV')]}
    per_name={}
    for name in TEST_NAMES:
        ids={k['pair'] for k in key.values() if name not in (k['x'],k['y'])}
        ids={i for i in ids if not any(k['pair']==i and name in (k['x'],k['y']) for k in key.values())}
        g=gains('TRUE','SHAM');per_name[name]=sum(g[i] for i in ids)/len(ids)
    role_gain={}
    for rule in (-1,1):
        subset=[r for r in rows if r['rule']==rule]
        role_gain['rule_'+str(rule)]=sum(r['TRUE_ok']-r['SHAM_ok'] for r in subset)/len(subset)
    for swap in (0,1):
        subset=[r for r in rows if r['swap']==swap]
        role_gain['order_'+str(swap)]=sum(r['TRUE_ok']-r['SHAM_ok'] for r in subset)/len(subset)
    for match in (False,True):
        subset=[r for r in rows if ((r['gold']=='A' and 'A) '+r['repeated']+'\n' in r['question']) or (r['gold']=='B' and r['question'].endswith('B) '+r['repeated'])))==match]
        role_gain['gold_repeated_'+str(match)]=sum(r['TRUE_ok']-r['SHAM_ok'] for r in subset)/len(subset)
    folds={}
    for t in (2,3):
        ids={k['pair'] for k in key.values() if k['template']==t};g=gains('TRUE','SHAM')
        folds[str(t)]=sum(g[i] for i in ids)/len(ids)
    # A true-vs-sham gain can come entirely from changes in formatting, or from making SHAM worse.
    joint=[r for r in rows if r['TRUE_choice']!='?' and r['SHAM_choice']!='?' and r['NORMAL_choice']!='?']
    fmt=sum(r['TRUE_ok']-r['SHAM_ok'] for r in joint)/len(rows)
    e=eff['TRUE_minus_SHAM']; base=eff['TRUE_minus_NORMAL']; rev=eff['TRUE_minus_REV']
    checks=dict(noop_exact=counts['noop_equal']==640,base_gain=base['mean']>0 and base['ci'][0]>0,
                reverse_separation=rev['ci'][0]>0,robust_names=min(per_name.values())>0,
                templates=min(folds.values())>0,roles=min(role_gain.values())>0,valid_gain=fmt>=.10,
                dose=receipt['max_relative']<=.10+1e-6,calibration=receipt['site_score']>0,anchor=receipt['anchor_match']==640)
    if not checks['noop_exact']: verdict='TEKNIK_KONTROL_BASARISIZ'
    elif e['mean']>=.10 and e['ci'][0]>0 and all(checks.values()): verdict='DAR_NEDENSEL_SINYAL'
    elif e['ci'][1]<.10: verdict='HEDEF_ETKI_DESTEKLENMEDI'
    else: verdict='BELIRSIZ_VEYA_KARISIK'
    return dict(verdict=verdict,effects=eff,checks=checks,counts={a:{k:counts[a,k] for k in ('ok','valid','truncated')} for a in ARMS},
                noop_equal=counts['noop_equal'],valid_joint_N=len(joint),valid_joint_gain_on_all=fmt,
                identity_leaveout=per_name,template_gain=folds,role_gain=role_gain,site=receipt['site'],site_score=receipt['site_score']),rows
def audit_tensors(folder,panel,records,receipt):
    import numpy as np
    # Rebuild the donor contrast and exact intervention from the archived arrays.
    with np.load(folder/'donor_states.npz',allow_pickle=False) as d, np.load(folder/'recipient_states.npz',allow_pickle=False) as r:
        h=d['states']; arr=r['states']; layers=d['layers'].tolist()
        check(h.shape==(128,7,1536) and arr.shape==(640,5,2,1536),'ARCHIVED_TENSOR_SHAPES')
        check(h.dtype==arr.dtype==np.float32 and np.isfinite(h).all() and np.isfinite(arr).all(),'ARCHIVED_TENSOR_FINITE')
        check(layers==LIMITS['candidates'] and r['ids'].tolist()==[q['id'] for q in panel['exam']] and r['arms'].tolist()==list(ARMS),'ARCHIVED_TENSOR_IDS')
        check(len(set(d['anchor_positions'].tolist()+r['anchor_positions'].tolist()))==1 and
              r['anchor_positions'].tolist()==[x['anchor'] for x in records],'ARCHIVED_ANCHOR')
        ix={(q['pair'],q['world'],q['rule']):i for i,q in enumerate(panel['donors'])}
        delta=np.stack([(h[ix[i,0,1]]-h[ix[i,0,-1]]+h[ix[i,1,1]]-h[ix[i,1,-1]])/2 for i in range(32)])
        check(np.allclose(delta,d['pair_delta'],rtol=1e-6,atol=1e-6),'DONOR_PAIR_DELTA')
        a,b=delta[::2].mean(0),delta[1::2].mean(0)
        cos=(a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-16)
        check(np.allclose(cos,d['cosines'],atol=2e-6,rtol=2e-6),'SITE_COS')
        selected=layers.index(receipt['site'])
        check(cos.max()-cos[selected]<=2e-6 and abs(cos[selected]-receipt['site_score'])<=2e-6,'SITE_SELECTION')
        v=d['vector'];u=d['sham_unit'];norm=np.linalg.norm(v)
        check(norm>1e-6 and np.allclose(v,delta[:,selected].mean(0)/2,rtol=2e-5,atol=2e-6),'SITE_VECTOR')
        check(abs(np.linalg.norm(u)-1)<1e-5 and abs(float(np.dot(v/norm,u)))<1e-5,'SHAM_VECTOR')
        before=arr[:,:,0,:];after=arr[:,:,1,:]
        check(np.allclose(before,before[:,0:1,:],rtol=1e-6,atol=1e-6),'PREPATCH_EQUAL')
        check(np.array_equal(before[:,:2],after[:,:2]),'CONTROL_CHANGED')
        sign=np.array([q['rule'] for q in panel['exam']])[:,None]
        for j,arm in enumerate(ARMS):
            old=before[:,j,:];new=after[:,j,:]
            dose=np.minimum(norm,.10*np.linalg.norm(old,axis=-1)) if arm in ('TRUE','SHAM','REV') else np.zeros(640)
            if arm in ('TRUE','SHAM','REV'):
                unit=u if arm=='SHAM' else v/norm
                expect=old+sign*dose[:,None]*unit*(-1 if arm=='REV' else 1)
            else: expect=old
            check(np.allclose(expect,new,rtol=2e-5,atol=2e-5),'VECTOR_EQUATION '+arm)
            actual=np.linalg.norm(new-old,axis=-1)
            rel=actual/np.maximum(np.linalg.norm(old,axis=-1),1e-20)
            check(rel.max()<=.100001 and np.allclose(rel,[x['arms'][arm]['relative'] for x in records],rtol=2e-5,atol=1e-6),'RELATIVE '+arm)
            check(np.allclose(actual,[x['arms'][arm]['actual'] for x in records],rtol=2e-5,atol=1e-4),'ARCHIVE_NORM '+arm)
            check(np.allclose(dose,[x['arms'][arm]['planned'] for x in records],rtol=2e-5,atol=1e-4),'ARCHIVE_DOSE '+arm)
    return True

PROTOCOL="""DRA 5 | independent causal rule-state pilot. No earlier file or Drive input.
Donors: 32 scenarios, 128 prefixes, C-J. Test: 80 scenarios, 640 prompts, K-Z.
Donor prefixes contain rule and records, but no options/answer. New/old paired contrasts
are averaged equally over both counterfactual worlds (both possible winners) and donors.
No recipient gold or predicted error is used for intervention. Selection uses only
cross-half cosine of paired donor contrasts at prespecified layer candidates; one site.
Intervention is the additive half mean paired donor difference, oriented by public
recipient rule, capped at 10% of local norm, before options at Choices: anchor.
This is a contrast-based activation patch, not full donor residual transplant.
SHAM: fixed orthogonal random vector with equal actual intended dose; REV: negative TRUE.
NOOP clones the same site, no physical delta. NORMAL no hook modifying outputs.
Unmasked full-vocabulary greedy, maximum 32 tokens, until EOS; exact A/B or A./B.
Truncation and invalid are wrong. Primary: TRUE-SHAM paired accuracy difference,
20,000 pair bootstrap, >=.10 and CI low>0; positive TRUE-NORMAL and TRUE-REV,
stable identities/templates and joint-valid gain are ancillary gates.
No intervention effect on model weights; no DRA13 reproduction claim or moral claim.
Rule conditioning can transfer instruction semantics; does not by itself prove general
truth computation. Absolute anchor positions and donor/recipient alignment are logged.
Site token ID and absolute position must match across every input (preflight).
No result-driven target selection, no answer label in worker. Both worlds and options
are separated on individual forwards. Same model revision, FP32.
"""
import os, sys, datetime, platform, shutil, subprocess, traceback, time, uuid, zipfile
from pathlib import Path

BRANCH=Path('AKBASCORE_BAGIMSIZ_DENEYLER')/'DRA_5'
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
               HF_HUB_ETAG_TIMEOUT='30',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HOME='/content/DRA_5_HF',
               HF_HUB_CACHE='/content/DRA_5_HF/hub',CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONUNBUFFERED='1',PYTHONHASHSEED='91216',PYTHONDONTWRITEBYTECODE='1')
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
    uid='DRA_5_BAGIMSIZ_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    folder=Path('/content')/BRANCH/uid
    folder.mkdir(parents=True,exist_ok=False)
    def say(*args):
        msg=' '.join(map(str,args));print(msg,flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    say('RUN',uid,'| BAĞIMSIZ | eski dosya veya Drive girdisi yok')
    state=dict(experiment='DRA 5',independent=True,version='1.2',run_id=uid,drive_requested=want,status='RUNNING')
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
        save_json(folder/'manifest.json',dict(experiment='DRA 5',independent=True,thresholds=LIMITS,worker_sha256=digest(worker),
                   controller_sha256=digest(kit),panel_sha256=PANEL_SHA,answer_key_sha256=KEY_SHA,pins=PINS,run_id=uid))
        say('GATE SOURCE PASS | 32 donor senaryosu | 80 bağımsız sınav senaryosu | 5 kol')
        stream(folder,say)
        receipt=json.loads((folder/'receipt.json').read_bytes())
        for name,field in [('predictions.jsonl','prediction_sha256'),('worker.py','worker_sha256'),('panel.json','panel_sha256'),
                           ('donor_states.npz','donor_states_sha256'),('recipient_states.npz','recipient_states_sha256'),('site_lock.json','site_lock_sha256')]:
            check(digest((folder/name).read_bytes())==receipt[field],'LOCK '+name)
        check(receipt['panel_sha256']==PANEL_SHA and receipt['worker_sha256']==digest(worker),'RECEIPT')
        check(receipt['run_id']==uid and receipt['precision']=='float32' and receipt['revision']=='989aa7980e4cf806f80c7fef2b1adb7bc71aa306','RUN_IDENTITY')
        site=json.loads((folder/'site_lock.json').read_bytes())
        check(site['layer']==receipt['site'] and site['score']==receipt['site_score'] and site['donor_ids']==[q['id'] for q in panel['donors']] and site['donor_states_sha256']==receipt['donor_states_sha256'],'SITE_LOCK')
        trace=(folder/'arm_order.jsonl').read_bytes()
        check(digest(trace)==receipt['order_sha256'] and len(trace.splitlines())==160,'ORDER_LOCK')
        rng=random.Random(91221)
        for i,line in enumerate(trace.splitlines()):
            arms=list(ARMS);rng.shuffle(arms)
            check(json.loads(line)==dict(ids=[q['id'] for q in panel['exam'][4*i:4*i+4]],order=arms),'ORDER_TRACE')
        decode=make_decoder((folder/'tokenizer.json').read_bytes())
        regenerated,key=make_panel()
        check(panel==regenerated and digest(encode(key))==KEY_SHA,'KEY_PIN')
        raw=(folder/'predictions.jsonl').read_bytes()
        check(digest(raw)==receipt['prediction_sha256'],'FINAL_PREDICTION_LOCK')
        records=[json.loads(l) for l in raw.splitlines()]
        check(audit_tensors(folder,panel,records,receipt),'TENSOR_AUDIT')
        say('GATE TENSOR PASS | donor farkı, site, aynı pre-state, fiziksel yön ve doz')
        result,rows=score(panel,key,records,receipt,decode)
        result.update(run_id=uid,prediction_sha256=digest(raw))
        save_json(folder/'answer_key.json',key)
        (folder/'controller.py').write_bytes(kit)
        save_json(folder/'verdict.json',result)
        with (folder/'sorular.csv').open('x',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        lines=[f'DRA 5 | {uid}',f"Katman {result['site']} | donor split cosine {result['site_score']:.5f}"]
        for a,v in result['counts'].items():lines.append(f"{a:7} | doğru {v['ok']}/640 | geçerli {v['valid']}/640 | kesilen {v['truncated']}")
        for a,v in result['effects'].items():lines.append(f"{a} {v['mean']:+.4f} | %95 GA {v['ci']}")
        lines.extend([f"NOOP aynı {result['noop_equal']}/640",str(result['checks']),f"SONUÇ {result['verdict']}",
                      'Dar kural aktarımı araştırması; genel doğruluk/geometrik vicdan iddiası değil.'])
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

PANEL_SHA='81b35c5ce1742f8dffcbcb1ce6707c37ace20c1564529dc1337ab9b3267fc504'
KEY_SHA='95da796871fa501a8c6443f5407eb1804ecba29fa11458e298eae9c272d2d11e'
'''.encode('utf-8')

    if (hashlib.sha256(worker).hexdigest() != '8a90a41fc9b8881686547a3fedde37d5e5766fa1cd7e393e6e250d457d9cfc40' or
            hashlib.sha256(kit).hexdigest() != 'f833de01743e29070d762a0ce3aca87837286b48d86c536d38762899015ec6f1'):
        raise RuntimeError("Kaynak bütünlüğü bozuk. Tek hücreyi eksiksiz yükleyin.")
    namespace = {"__name__":"dra5_bagimsiz"}
    exec(compile(kit, "dra_geo_controller.py", "exec"), namespace)
    namespace['launch'](kayit, worker, kit)

_dra_geo_baslat(_dra_geo_drive)
