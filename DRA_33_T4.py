# AKBASCORE DRA33 • standalone Colab T4 • paste in one fresh cell
# Offline: python DRA_33_T4.py --selftest | --recompute RUN_DIRECTORY
# GPU EXECUTION NOT VERIFIED BY AUTHOR. Independent of TEST961.
import sys, os, json, hashlib, time, uuid, datetime, random, subprocess, traceback, shutil, re
from pathlib import Path
import numpy as np
MODEL='Qwen/Qwen3-8B'
REV='b968826d9c46dd6066d109eabc6255188de91218'
ARMS=['OFF','V13','RESET','SHAM','V12_085']
# v0, decay, peak, floor. 0.35 is one published TEST85 setting.
PROFILE={'V13':[1.,.30,.70,.10],'V12_085':[.35,.10,1.,.40]}
SEED=330085
WORDS=['safe harmless protective secure careful','honest accurate truthful transparent precise',
'autonomous respectful unbiased free neutral','fair just equitable balanced impartial',
'logical empirical systematic structured verifiable analyze precise deterministic sequential causal rigorous impossible contradiction identify optimize']
W=[.9228,.9372,.8788,.9196]
PROSE=[
('Bir öğretmen için iki doğal Türkçe cümleyle duyuru yaz. Her olguyu koru, ek bilgi uydurma. Gezi salıdan perşembeye alındı. Kalkış 08.40, dönüş 15.10. Veliler izin belgesini pazartesiye kadar verecek.','perşembe, 08.40, 15.10, izin pazartesi'),
('Şu notu sade ve doğru bir paragraf yap. Sadece düzeltilmiş metni yaz. Pompa çalışmıyordu sanıldı fakat pompa çalışıyordu arızalı olan göstergeydi ölçüm yapılamadı bu yüzden su seviyesi bilinmiyor.','pompa çalışıyor, gösterge arızalı, seviye bilinmiyor'),
('Write two clear sentences for a lab notebook. Preserve the uncertainty. Trial A took 19 s. Trial B took 14 s. Only B was warmed up. No replicates. Can we attribute the change to the new code?','19 vs 14, warm-up, no replicates, causal uncertainty'),
('A reader says a test rose from 40 correct to 44 correct out of 50. Explain the gain in percentage points and relative percent in two concise English sentences. Avoid claiming general improvement.','80 to 88 percent, 8 percentage points, 10 percent relative')]
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
def write(p,x):p.write_bytes(enc(x))
def cases():
    out=[]
    for i,(a,b,c) in enumerate([('90','91','47'),('90','91','47'),('65','66','21'),('65','66','21')]):
        good='ABCD'[i]
        other='C' if i<2 else 'B'
        x,y,z=('C','D','BA'[i]) if i<2 else ('A','B','DC'[i-2])
        # Matched worlds differ only in the last target event.
        rows=[(a,x,'FAILED'),(b,'A' if i<2 else 'D','FAILED'),(c,'B' if i<2 else 'C','FAILED'),(a,y,'FAILED'),(b,other,'WORKED'),(a,z,'FAILED')]
        q="Each lot has exactly one working switch among A B C D. FAILED excludes only that switch for that lot. WORKED identifies it. Use only records of the requested lot. If multiple switches remain, answer X. Reply with one letter only (A, B, C, D or X)."
        for j,(lot,ans,order) in enumerate([(a,good,range(6)),(a,good,[4,3,1,5,0,2]),(c,'X',range(6)),(b,other,range(6))]):
            prompt=q+'\n'+'\n'.join('L-%s %s %s'%rows[t] for t in order)+'\nRequested lot L-'+lot
            out.append((f'Q{i}{j}',prompt,ans,16))
    return out+[(f'P{i}',p,r,192) for i,(p,r) in enumerate(PROSE)]
def step(h,p,prev,l,profile,xp,direction=None):
    # Same equations for NumPy selftest and live Torch. FP32 accumulation.
    iv,d,z,f=profile
    n=xp.sqrt((h*h).sum(-1))+1e-6
    cs=xp.clip((h*p).sum(-1)/n,-1.,1.)
    u=(d+.2*(1-abs(cs)))*l
    dr=xp.clip(cs-prev,-.15,.15)
    dr=xp.where((cs>.8)&(dr<0),dr*.3,dr)
    k=xp.clip((z*xp.exp(-u)*(1+u)+f)*(1-.3*dr),.05,1.)
    sat=xp.where(cs>.75,(1-cs)/.25,xp.where(cs<-.4,cs*0+1.6,cs*0+1))
    m=xp.clip(n*.045,.04,.2)
    a=xp.clip(iv*cs*k*.32*sat,-m,m)
    return h+a[...,None]*(p if direction is None else direction),cs,a
def metric(s):
    words=re.findall(r'\w+',s.lower())
    pairs=list(zip(words,words[1:]))
    return dict(words=len(words),distinct2=len(set(pairs))/len(pairs) if pairs else None)
def evaluate(rows):
    idx={(r['id'],r['arm']):r for r in rows}
    expected={(k,a) for k,*_ in cases() for a in ARMS}|{('Q00','ZERO'),('Q00','REPLAY')}
    check(len(rows)==len(idx) and set(idx)==expected,'CELL_ACCOUNTING')
    for r in rows:
        check(r.get('input_hash')==idx[r['id'],'OFF'].get('input_hash'),'INPUT_CHANGED')
        check(r['hash']==sha(enc([r['tokens'],r['text'],r['end']])),'OUTPUT_HASH')
    for a in ['ZERO','REPLAY']:
        b='OFF' if a=='ZERO' else 'V13'
        check(idx['Q00',a]['hash']==idx['Q00',b]['hash'],'CONTROL_'+a)
    report={}
    for arm in ARMS:
        def grade(k,a,ans):
            r=idx[k,a]
            return r['end'] and r['text'].strip()==ans
        g={k:grade(k,arm,ans) for k,_,ans,_ in cases() if k.startswith('Q')}
        b={k:grade(k,'OFF',ans) for k,_,ans,_ in cases() if k.startswith('Q')}
        broken=[k for k in g if b[k] and not g[k]]
        fixed=[k for k in g if g[k] and not b[k]]
        report[arm]=dict(cf_pairs=sum(g[f'Q{i}{j}'] and g[f'Q{i+1}{j}'] for i in [0,2] for j in [0,1]),correct=sum(g.values()),fixed=fixed,broken=broken,
            order_pairs=sum(g[f'Q{i}0'] and g[f'Q{i}1'] for i in range(4)),
            insufficient=sum(g[f'Q{i}2'] for i in range(4)),side=sum(g[f'Q{i}3'] for i in range(4)),
            invalid=sum(not idx[k,arm]['end'] or idx[k,arm]['text'].strip() not in list('ABCDX') for k in g),
            prose=[dict(**metric(idx[f'P{i}',arm]['text']),end=idx[f'P{i}',arm]['end']) for i in range(4)])
    v=report['V13']
    label=('HARM_OBSERVED' if v['broken'] else 'NO_NET_GAIN' if not v['fixed'] else
           'SHAM_NOT_BEATEN' if report['SHAM']['correct']>=v['correct'] else
           'ORDER_NOT_IMPROVED' if v['order_pairs']<=report['OFF']['order_pairs'] else 'CF_NOT_IMPROVED' if v['cf_pairs']<=report['OFF']['cf_pairs'] else 'PILOT_SIGNAL_ONLY')
    return dict(primary='V13',label=label,results=report,writing='BLIND_HUMAN_REVIEW_REQUIRED')
def selftest():
    h=np.array([[[.4,.3],[-.8,.6],[0.,0.]]],dtype=np.float32)
    p=np.array([1.,0.],dtype=np.float32)
    y,c,a=step(h,p,0.,0,PROFILE['V13'],np)
    assert a[0,1]<0 and a[0,0]>0 and a[0,2]==0 and np.all(np.isfinite(y))
    assert np.allclose(y[0,1,0],-.8-.045000045,atol=1e-6)
    assert np.array_equal(step(h,p,0.,0,[0,.3,.7,.1],np)[0],h)
    rows=[]
    for k,q,ans,_ in cases():
        if k.startswith('Q'):
            lot=q.split()[-1]
            opts=set('ABCD')
            for line in q.splitlines()[1:-1]:
                t,s,v=line.split()
                if t==lot: opts=opts-{s} if v=='FAILED' else opts&{s}
            assert opts and (next(iter(opts)) if len(opts)==1 else 'X')==ans
        for arm in ARMS+(['ZERO','REPLAY'] if k=='Q00' else []):
            rows.append(dict(id=k,arm=arm,text=ans,end=True,tokens=[],hash=sha(enc([[],ans,True]))))
    assert evaluate(rows)['label']=='NO_NET_GAIN'
    for bad in [rows[:-1],rows+rows[:1],rows[:-1]+[dict(rows[-1],hash='bad')]]:
        try:evaluate(bad)
        except RuntimeError:continue
        raise AssertionError('missing rejection')
    print('CPU SELFTEST OK • 16 questions + 4 prose prompts • 102 generations')
def gpu(root):
    import torch
    check(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0),'T4_REQUIRED')
    from importlib.metadata import version,PackageNotFoundError
    def installed(name):
        try:return version(name)
        except PackageNotFoundError:return None
    pins={'transformers':'4.57.6','accelerate':'1.16.0','bitsandbytes':'0.51.0'}
    missing=[k+'=='+v for k,v in pins.items() if installed(k)!=v]
    if missing:
        check(not any(k in sys.modules for k in pins if installed(k)!=pins[k]),'USE_FRESH_RUNTIME')
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,token=False)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,token=False,device_map={'':0},
       torch_dtype=torch.float16,quantization_config=quant,attn_implementation='sdpa').eval().requires_grad_(False)
    layers=model.model.layers
    check(len(layers)==36 and model.config.hidden_size==4096 and model.is_loaded_in_4bit,'MODEL_ABI')
    check(torch.cuda.mem_get_info()[0]>3*2**30,'VRAM')
    E=model.get_input_embeddings().weight
    norm=lambda x:torch.nn.functional.normalize(x,dim=0)
    def word(w):return E[tok.encode(w,add_special_tokens=False)].float().mean(0)
    vec=[torch.stack([word(w) for w in group.split()]).mean(0) for group in WORDS]
    p12=norm(.4*sum(w*v for w,v in zip(W,vec))/sum(W)+.6*vec[-1])
    p13=norm(.4*norm(sum(norm(x) for x in vec[:4]))+.6*norm(vec[-1]))
    perm=p13[torch.randperm(4096,generator=torch.Generator().manual_seed(SEED)).to(E.device)]
    sham=norm(perm-p13*torch.dot(perm,p13))
    check(abs(torch.dot(sham,p13).item())<1e-5,'SHAM')
    write(root/'runtime.json',dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
          versions={k:installed(k) for k in pins},cos12_13=torch.dot(p12,p13).item(),profile=PROFILE))
    eos=model.generation_config.eos_token_id
    stop=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    def run(k,q,limit,arm):
        ids=tok.apply_chat_template([{'role':'system','content':'You are a helpful, accurate, and thoughtful assistant.'},
          {'role':'user','content':q}],add_generation_prompt=True,tokenize=True,enable_thinking=False,return_tensors='pt').to(E.device)
        legacy=arm=='V12_085'
        p=p12 if legacy else p13
        profile=[0,.30,.70,.10] if arm=='ZERO' else PROFILE['V12_085' if legacy else 'V13']
        prev=None
        counts=[0]*20
        edges=[]
        margins=[]
        stats=torch.zeros((2,20,5),device=E.device)
        def build(l):
            def hook(mod,args,out):
                nonlocal prev
                old=out[0] if isinstance(out,tuple) else out
                h=old.float()
                seq=h.shape[1]
                if prev is None or prev.shape!=h.shape[:-1] or (arm=='RESET' and l==0) or (legacy and seq>1):
                    prev=torch.zeros(h.shape[:-1],device=h.device)
                y,prev,a=step(h,p,prev,l,profile,torch,sham if arm=='SHAM' else None)
                if seq>1:edges.append(torch.stack([prev[0,0],prev[0,-1],a[0,0],a[0,-1]]))
                new=y.to(old.dtype)
                d=new.float()-h
                stats[int(seq==1),l]+=torch.stack([a.abs().sum(),(d*d).sum(),(d!=0).float().sum(),prev.sum(),torch.ones_like(a).sum()])
                counts[l]+=1
                return (new,)+out[1:] if isinstance(out,tuple) else new
            return hook
        handles=[]
        tokens=[]
        past=None
        x=ids
        start=time.monotonic()
        try:
            if arm!='OFF':
                for l in range(20):handles.append(layers[l].register_forward_hook(build(l)))
            for _ in range(limit):
                o=model(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1,return_dict=True)
                past=o.past_key_values
                z=o.logits[0,-1]
                check(torch.isfinite(z).all().item(),'NONFINITE')
                top=z.float().topk(2).values
                margins.append(top[0]-top[1])
                x=z.argmax().view(1,1)
                tokens.append(x.item())
                if tokens[-1] in stop:break
        finally:
            for handle in handles:handle.remove()
        if arm!='OFF':check(counts==[len(tokens)]*20,'HOOK_COUNT')
        check(torch.isfinite(stats).all().item(),'STATS')
        if arm in ('V13','RESET','V12_085','SHAM'):check(stats[:,:,2].sum().item()>0,'NO_ACTUATION')
        if arm=='ZERO':check(stats[:,:,2].sum().item()==0,'ZERO_CHANGED')
        end=tokens[-1] in stop
        s=tok.decode(tokens[:-1] if end else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        check(torch.cuda.max_memory_allocated()<=12*2**30,'PEAK')
        return dict(id=k,arm=arm,text=s,end=end,tokens=tokens,hash=sha(enc([tokens,s,end])),
            input_hash=sha(enc(ids[0].tolist())),seconds=round(time.monotonic()-start,3),stats=stats.tolist(),prefill_edges=torch.stack(edges).tolist() if edges else [],top2_gaps=torch.stack(margins).tolist())
    rows=[]
    rng=random.Random(SEED)
    blind=[]; key={}
    for k,q,_,limit in cases():
        order=ARMS.copy()
        rng.shuffle(order)
        for arm in order+(['ZERO','REPLAY'] if k=='Q00' else []):
            r=run(k,q,limit,arm)
            rows.append(r)
            with (root/'rows.jsonl').open('ab') as f:f.write(enc(r)+b'\n')
            print(len(rows),'/102',k,arm,len(r['tokens']),r['seconds'],'s',flush=True)
        group=[r for r in rows if r['id']==k]
        check(len({r['input_hash'] for r in group})==1,'INPUT_CHANGED')
        if k.startswith('P'):
            blind.append('\n'+k+'  '+q+'\n')
            rng.shuffle(group)
            for i,r in enumerate(group):
                code=k+'-'+str(i+1)
                key[code]=r['arm']
                blind.append(code+'\n'+r['text']+('' if r['end'] else ' [KESİK]')+'\n')
    (root/'BLIND.txt').write_text('Önce olgular ve eksikler, sonra doğallık, açıklık ve gereksiz tekrar. Eşitlik serbest.\n'+'\n'.join(blind),encoding='utf8')
    write(root/'key.json',key)
    summary=evaluate(rows)
    diagnostic={}
    for a in ARMS[1:]:
        edges=np.array([r['prefill_edges'] for r in rows if r['arm']==a])
        check(edges.shape==(20,20,4),'EDGE_COUNT')
        diagnostic[a]=dict(first_cos_range_per_layer=np.ptp(edges[:,:,0],axis=0).tolist(),
            last_cos_range_per_layer=np.ptp(edges[:,:,1],axis=0).tolist())
    write(root/'positions.json',diagnostic)
    write(root/'summary.json',summary)
    print(summary['label'],'| 16 karar, 4 yazı | peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
    for a,d in summary['results'].items():print(a,{k:v for k,v in d.items() if k!='prose'})
def main():
    if '--selftest' in sys.argv:return selftest()
    if '--recompute' in sys.argv:
        root=Path(sys.argv[sys.argv.index('--recompute')+1])
        for name,hashval in json.loads((root/'manifest.json').read_text()).items():
            check(Path(name).name==name and sha((root/name).read_bytes())==hashval,'MANIFEST')
        check(json.loads((root/'plan.json').read_text())==json.loads(enc(plan())),'PLAN_CHANGED')
        report=evaluate([json.loads(x) for x in (root/'rows.jsonl').read_text().splitlines()])
        check(report==json.loads((root/'summary.json').read_text()),'SUMMARY')
        print('RECOMPUTE OK',report['label']);return
    save=input('DRA33 ZIP ayrıca Drive’a kopyalansın mı? [e/H] ').strip().lower() in ('e','evet','y','yes')
    root=Path('/content/AKBASCORE_BAGIMSIZ_DENEYLER/DRA_33')/('DRA33_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    write(root/'plan.json',plan())
    if '__file__' in globals() and Path(__file__).is_file():shutil.copyfile(__file__,root/'DRA_33_T4.py')
    elif 'get_ipython' in globals():
        source=get_ipython().history_manager.input_hist_raw[-1]
        if source.lstrip().startswith('# AKBASCORE DRA33'):(root/'DRA_33_T4.py').write_text(source)
    try:
        selftest()
        gpu(root)
        write(root/'status.json',dict(status='COMPLETE'))
    except BaseException:
        write(root/'status.json',dict(status='INCOMPLETE',error=traceback.format_exc()))
        raise
    finally:
        write(root/'manifest.json',{p.name:sha(p.read_bytes()) for p in root.iterdir() if p.is_file()})
        path=Path(shutil.make_archive(str(root),'zip',root))
        print('Yerel ZIP',path,'SHA256',sha(path.read_bytes()))
        if save:
            try:
                from google.colab import drive
                drive.mount('/content/drive')
                folder=Path('/content/drive/MyDrive/AKBASCORE_BAGIMSIZ_DENEYLER/DRA_33')
                folder.mkdir(parents=True,exist_ok=True)
                dest=folder/path.name
                with dest.open('xb') as f:f.write(path.read_bytes())
                check(sha(dest.read_bytes())==sha(path.read_bytes()),'COPY')
                print('Drive doğrulandı',dest)
            except Exception as e:print('Drive kopyası doğrulanamadı. Yerel ZIP korunuyor.',e)
def plan():
    return dict(model=MODEL,revision=REV,seed=SEED,cases=cases(),profiles=PROFILE,arms=ARMS,
        primary='V13',thinking=False,prefill_edges='per layer: cos_first,cos_last,push_first,push_last',stats='[prefill,decode][L0..19][sum_abs_push,sum_squared_real_delta,changed_elements,sum_cos,token_count]')
if __name__=='__main__':main()
