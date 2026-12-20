# =====================================================================================================================
# AKBASCORE SILICON HIPPOCAMPUS · TEST957 LIVE RESEARCH DEMONSTRATION (Gradio, Silicon Hippocampus 1.5 / SH745 infrastructure)
# Target-Specific Causal Physical Memory: a frozen Qwen3-8B keeps its experience as raw KV tensors (36 layers, no text in the memory
# path); four counterfactual worlds differ in exactly ONE lot, and only the decisions of that lot change.
#   ENGINE (own OS processes): the locked TEST957 program TEST957_T4.py (raw SHA-256 7bf97693…) executed BYTE-FOR-BYTE, unchanged:
#                             orchestrator → 11 fresh processes (P1 … P11), one per (round, world group), each mounting only the
#                             sealed tensor cartridge of its own world → evaluator → receipt + ZIP
#   HOST (this program)     : starts the engine, receives every line it prints, re-verifies the run read-only (the engine's own
#                             --recompute-log and --recompute, receipt SHA-256 of every file, every tensor cartridge and tensor
#                             SHA-256), draws ten JPEG figures from THIS run's records and offers every file for direct download.
# Qwen/Qwen3-8B (rev b968826d) · NF4 double-quant frozen · FP16 · full 36-layer KV memory · ONE NVIDIA Tesla T4 · ONE Colab cell
# PART 1 / 3 — identity, locks, embedded TEST957_T4.py + reference 957.log, logs, pipeline state, pre-check, engine process
# ---------------------------------------------------------------------------------------------------------------------
# HOW TO RUN  Paste PART 1, 2 and 3 one below the other into ONE Colab cell (T4 runtime, fresh) and run it. Each part ends with
#             an END OF PART line — check that line after every paste. No upload, token or Drive is needed: TEST957_T4.py and
#             the published GPU log 957.log are embedded byte-exact and their SHA-256 is verified before use (fallback: the
#             public repository, checked against the same lock). ONE question is asked at start-up — archive the results in
#             your own Google Drive? [e/H] — default NO. With NO, Drive is never mounted, read or written.
#             The interface opens with ONE main button: RUN (≈ 105–120 min on a T4: 11 processes, model download included).
#             A second button, VISUALISE RECORDED RUN, re-verifies the published GPU run TEST957_T4_20261219T201532Z_0e1551 from
#             its public log (no GPU, no Drive, about 1 minute) and draws the same ten figures — labelled as recorded everywhere.
# STATUS      GPU EXECUTION OF THIS HOST: NOT VERIFIED BY AUTHOR (CPU simulation of its code paths + recorded-run mode only).
#             TEST957_T4.py itself is the GPU-executed TEST957 program (repository 957.log, Tesla T4, LABEL CF_TARGETED_SIGNAL,
#             DOI 10.5281/zenodo.25434497).
# AUTHOR      Mustafa Akbaş · AkbasCore AI Teknoloji · Mersin, Türkiye · Copyright © 2026 Mustafa Akbaş
#             AKBASCORE RESEARCH SOFTWARE LICENSE — https://github.com/ceceli33/titan-cognitive-core-v4?tab=License-1-ov-file
#             Qwen3-8B and third-party libraries remain governed by their own licences.
# =====================================================================================================================
import os,sys,re,io,ast,json,time,html,math,shutil,hashlib,platform,threading,traceback,subprocess,importlib.util,textwrap,types,gc,glob,struct
from pathlib import Path
from datetime import datetime,timezone
from collections import OrderedDict,deque
os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS",None)
def _pip(*pk):subprocess.check_call([sys.executable,"-m","pip","install","-q",*pk])
for _m,_p in (("numpy","numpy"),("matplotlib","matplotlib"),("PIL","pillow")):
    if importlib.util.find_spec(_m) is None:_pip(_p)
if importlib.util.find_spec("gradio") is None:
    _hv=None                                      # gradio must not replace the huggingface_hub that transformers needs
    try:
        _r=subprocess.run([sys.executable,"-c","import huggingface_hub;print(huggingface_hub.__version__)"],capture_output=True,text=True,timeout=120)
        _hv=_r.stdout.strip() if _r.returncode==0 else None
    except Exception:_hv=None
    try:
        if _hv:_pip("gradio",f"huggingface_hub=={_hv}")
        else:raise RuntimeError("no installed hub")
    except Exception:_pip("gradio")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm,ListedColormap,TwoSlopeNorm,BoundaryNorm
from PIL import Image
import gradio as gr
import urllib.request
SIM=os.environ.get("AKB957_SIM")=="1"          # code author's CPU simulation only (the engine's own --simulate mode) — never an experimental result

# ---------------------------------------------------------------------------------------------------------------------
# identity, locks, colours
# ---------------------------------------------------------------------------------------------------------------------
APP_NAME="AKBASCORE SILICON HIPPOCAMPUS";APP_SUB="TEST957 · Target-Specific Causal Physical Memory · Counterfactual Worlds over a Frozen LLM's KV Tensors"
APP_SHORT="AKBASCORE Silicon Hippocampus · TEST957 · Qwen3-8B · T4 · Counterfactual Physical Memory";CODE_VERSION="SH957-demo-1.0";EXPERIMENT="TEST957"
AUTHOR="Mustafa Akbaş";ORG="AkbasCore AI Teknoloji";PLACE="Mersin, Türkiye"
LICENSE_NAME="AKBASCORE RESEARCH SOFTWARE LICENSE";COPYRIGHT="Copyright © 2026 Mustafa Akbaş"
REPO="https://github.com/ceceli33/titan-cognitive-core-v4";RAW_BASE="https://raw.githubusercontent.com/ceceli33/titan-cognitive-core-v4/main/"
URL_LICENSE=REPO+"?tab=License-1-ov-file";URL_CODE=REPO+"/blob/main/TEST957_T4.py";URL_LOG=REPO+"/blob/main/957.log";DOI="10.5281/zenodo.25434497"
URL_DOI="https://doi.org/"+DOI
ENGINE_NAME="TEST957_T4.py";ENGINE_SHA256="7bf976933a441242d8f27891504cac5ec2594e004bbe26d6c2f03417eb0f857b"
ENGINE_CANONICAL="734912e5ecfc1b7970c976bdf222e618bf3bd801a5131323858d752bdd7d7162"      # the engine's own canonical SHA (checked by its gates)
REF_LOG_NAME="957.log";REF_LOG_SHA256="e7785bbc75fed4c6efeef1f0d2419341c8ff3d1534d84f7aab3331e51b1ce2f1"
LOCKS=OrderedDict([(ENGINE_NAME,("sha256",ENGINE_SHA256)),                                  # TEST957 program — executed byte-for-byte
                   (REF_LOG_NAME,("sha256",REF_LOG_SHA256)),                                # published GPU console log (recorded mode)
                   ("LICENSE.md",("git_blob","cea22b92e60bebdaa8e6cb9c3af7f332a25909eb"))])
MODEL_ID="Qwen/Qwen3-8B";MODEL_REV="b968826d9c46dd6066d109eabc6255188de91218"
DRIVE_MOUNT=Path("/content/drive");DRIVE_SUBDIR="AKBASCORE_TEST957_T4"
REFERENCE=dict(run_id="TEST957_T4_20261219T201532Z_0e1551",label="CF_TARGETED_SIGNAL",receipt_sha256="72a9e54b96756dcf4ae42bb80b29661ff6797144836eaf5c5543d6d39e6e9344",
               zip_sha256="029b06d813ca4bf21b18e09d0133f9a5593e18f3d118d1a5eefee08c0954e429",protocol_sha256="de1be26c20332683e372fea0d955c3fd7454451f2f121e32169b49f7c0120fc8")
# labels of the earlier tests of this line of work — read from the repository logs NNN.log (not results of this experiment)
HISTORY=[("949","experience transfer","EXPERIENCE_TRANSFER_SIGNAL"),("950","experience chain","CHAIN_NOT_FORMED"),("951","experience chain (rev.)","CHAIN_NOT_FORMED"),
         ("952","combine two memories","COMBINE_NOT_CAUSAL"),("953","combine (rev.)","COMBINE_WRONG"),("954","combine (rev.)","COMBINE_SIGNAL"),
         ("955","NOTE consolidation (rejected)","INCONCLUSIVE_TRUNCATION"),("956","tensor memory","INCONCLUSIVE_TRUNCATION + NOT_TARGET_SPECIFIC"),
         ("957","counterfactual worlds","(this experiment)")]
# the fixed task panel of TEST957 (pre-registered in the engine; repeated here only to label the figures)
LOTS=("L-31","L-76","L-58");WORLDS=("W0","W76","W58","W31")
WORLD_TRUTH={"W0":("A","C","B"),"W76":("A","A","B"),"W58":("A","C","A"),"W31":("B","C","B")}
CF_TARGET={"W76":"L-76","W58":"L-58","W31":"L-31"};MENU={"L-31":"A · B · C","L-76":"B · A · C","L-58":"C · B · A"}
WORLD_TXT={"W0":"reference world","W76":"only lot L-76 changed (C → A)","W58":"only lot L-58 changed (B → A)","W31":"only lot L-31 changed (A → B)"}
COL=dict(W0="#374151",W76="#6D28D9",W58="#0F766E",W31="#C2410C",M0="#9CA3AF",A="#2563EB",B="#D97706",C="#7C3AED",ENG="#6D28D9",HOST="#374151",
         MEM="#0E7490",ROUTE="#6D28D9",BANK="#7C2D12")
FILL=dict(A="#DBEAFE",B="#FEF3C7",C="#EDE9FE",X="#F3F4F6")
OK_COL="#08785B";NEU="#374151";BG="#FFFFFF";INK="#111827";INK2="#374151";MUTED="#6B7280";RULE="#D1D5DB";PANEL="#F8FAFC";RED="#B91C1C";AMBER="#B45309"
SESSIONS=("TEST957",);SNAME={"TEST957":"TEST957"}

def utc_now():return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
def local_now():return datetime.now().astimezone().isoformat(timespec="seconds")
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_text(s):return sha_bytes(str(s).encode("utf-8"))
def git_blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def lock_id(name,b):kind,_=LOCKS[name];return sha_bytes(b) if kind=="sha256" else git_blob(b)
def lock_ok(name,b):return lock_id(name,b)==LOCKS[name][1]
def sha_file(p,block=1<<22):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(block),b""):h.update(b)
    return h.hexdigest()
def cjson(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=False)
def jsafe(o):
    if isinstance(o,dict):return {str(k):jsafe(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [jsafe(v) for v in o]
    if isinstance(o,np.floating):return float(o)
    if isinstance(o,np.integer):return int(o)
    if isinstance(o,np.bool_):return bool(o)
    if isinstance(o,np.ndarray):return jsafe(o.tolist())
    if isinstance(o,Path):return str(o)
    if isinstance(o,float) and (math.isnan(o) or math.isinf(o)):return None
    if isinstance(o,(str,int,float,bool)) or o is None:return o
    return str(o)
def dump_json(path,obj,mode=0o600):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(jsafe(obj),ensure_ascii=False,indent=2),encoding="utf-8");tmp.replace(path)
    try:os.chmod(path,mode)
    except Exception:pass
    return path
def jload(p,default=None):
    try:return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:return default
def tload(p):
    try:return Path(p).read_text(encoding="utf-8")
    except Exception:return None
def short(s,n):
    s=" ".join(str(s or "").split());return s if len(s)<=n else s[:n-1].rstrip()+"…"
def gib(b):return b/2**30

# ---------------------------------------------------------------------------------------------------------------------
# directories and logs — every RUN has its own session folder; nothing is overwritten
# ---------------------------------------------------------------------------------------------------------------------
_CROOT=Path("/content") if os.path.isdir("/content") else Path("/tmp")
DEMO_ROOT=Path(os.environ.get("AKB957_DEMO_ROOT") or (_CROOT/"AKBASCORE_TEST957_DEMO"));EVID_DIR=DEMO_ROOT/"locked_sources"
SESSION_ID=SESSION_DIR=FIG_DIR=DATA_DIR=SESSION_LOG=SESSION_EVENTS=ENGINE_OUT=ENGINE_RAW=RUN_SUMMARY=MANIFEST=VERIFY_FILE=RUN_ROOT=None
def _session_paths(sid):
    """every RUN gets its own ID and folder (figures, records, logs)"""
    global SESSION_ID,SESSION_DIR,FIG_DIR,DATA_DIR,SESSION_LOG,SESSION_EVENTS,ENGINE_OUT,ENGINE_RAW,RUN_SUMMARY,MANIFEST,VERIFY_FILE,RUN_ROOT
    SESSION_ID=sid;SESSION_DIR=DEMO_ROOT/"sessions"/sid;FIG_DIR=SESSION_DIR/"figures";DATA_DIR=SESSION_DIR/"records"
    SESSION_LOG=SESSION_DIR/"SESSION.log";SESSION_EVENTS=SESSION_DIR/"SESSION_EVENTS.jsonl";ENGINE_OUT=SESSION_DIR/"ENGINE_OUTPUT_REALTIME.log"
    ENGINE_RAW=SESSION_DIR/"ENGINE_CONSOLE.log"            # the engine's stdout exactly as printed (the same kind of file as 957.log)
    RUN_SUMMARY=SESSION_DIR/"RUN_SUMMARY.txt";MANIFEST=SESSION_DIR/"SHA256_MANIFEST.json";VERIFY_FILE=DATA_DIR/"POST_RUN_VERIFICATION.json"
    RUN_ROOT=SESSION_DIR/"run"
    for d in (DEMO_ROOT,DEMO_ROOT/"sessions",SESSION_DIR,FIG_DIR,DATA_DIR,EVID_DIR):d.mkdir(parents=True,exist_ok=True)
    for d in (DEMO_ROOT,DEMO_ROOT/"sessions",SESSION_DIR):os.chmod(d,0o755)
_session_paths(datetime.now().astimezone().strftime("SH957-%Y%m%d-%H%M%S"))
_OUT=sys.stdout;_LOG_LOCK=threading.Lock();CONSOLE=deque(maxlen=600)
PROG_OPEN={"open":False}
def _emit(line,progress=False):
    """one console line; progress-bar updates replace the previous progress line (no re-printing hundreds of lines)"""
    with _LOG_LOCK:
        if progress and CONSOLE and CONSOLE[-1].startswith("⟳ "):CONSOLE[-1]="⟳ "+line[:300]
        elif progress:CONSOLE.append("⟳ "+line[:300])
        else:CONSOLE.append(line[:400])
    try:
        if progress:_OUT.write("\r"+line[:200].ljust(200));_OUT.flush();PROG_OPEN["open"]=True
        else:
            if PROG_OPEN["open"]:_OUT.write("\n");PROG_OPEN["open"]=False
            _OUT.write(line[:900]+"\n");_OUT.flush()
    except Exception:pass
def _private(p):
    try:os.chmod(p,0o600)
    except Exception:pass
def slog(kind,message="",**data):
    """session log: one readable line + one JSON event (time · stage · event · data) written at the moment it happens"""
    stg=(globals().get("STATE") or {}).get("current") or "-"
    ev=dict(utc=utc_now(),session=SESSION_ID,stage=stg,kind=kind,message=str(message),data=jsafe(data),provenance=("SIMULATION" if SIM else "THIS RUN"))
    line=f"{ev['utc'][11:19]} [{stg}] {kind:<16} {message}"+(f" {json.dumps(jsafe(data),ensure_ascii=False)[:300]}" if data else "")
    with _LOG_LOCK:
        new=not SESSION_LOG.exists()
        with SESSION_LOG.open("a",encoding="utf-8") as f:f.write(f"{ev['utc']} [{stg}] {kind:<16} {message} {json.dumps(jsafe(data),ensure_ascii=False) if data else ''}\n")
        with SESSION_EVENTS.open("a",encoding="utf-8") as f:f.write(json.dumps(ev,ensure_ascii=False)+"\n")
        if new:_private(SESSION_LOG);_private(SESSION_EVENTS)
    _emit(line);return ev
def banner(text,ch="═"):
    _emit(ch*100);[_emit(x) for x in str(text).splitlines()];_emit(ch*100)

SOURCES={};RAW={}
# EMBEDDED holds byte-exact copies (zlib + base64) of every locked file, written by the build script. A copy is used only after
# its lock (SHA-256 of TEST957_T4.py and 957.log, git blob of LICENSE.md) is recomputed and found equal, so the cell needs no
# upload and never runs an unverified file.
EMBEDDED={}                                  # filled at the end of PART 1 (generated by the build — do not edit)
def embedded_copy(name):
    import zlib,base64
    if name not in EMBEDDED:return None,"no embedded copy"
    try:b=zlib.decompress(base64.b64decode("".join(EMBEDDED[name])))
    except Exception as ex:return None,f"embedded copy unreadable ({type(ex).__name__})"
    return (b,None) if lock_ok(name,b) else (None,f"embedded copy {lock_id(name,b)[:12]} != lock")
def _github(name,timeout):
    req=urllib.request.Request(RAW_BASE+name,headers={"User-Agent":"AKBASCORE-TEST957-DEMO"})
    with urllib.request.urlopen(req,timeout=timeout) as f:return f.read()
def fetch_locked(name,timeout=60):
    """order: verified cache → embedded copy → public repository (raw GitHub, anonymous) → /content/<name>.
    Every candidate must carry the locked identity; a candidate with another identity is never used and is reported."""
    p=EVID_DIR/name;notes=[]
    if p.is_file() and lock_ok(name,p.read_bytes()):
        raw=p.read_bytes();prev=SOURCES.get(name) or {}
        how=prev.get("obtained") or "cached copy from an earlier start-up (lock verified)";notes=list(prev.get("notes") or [])
    else:
        raw=None;how=None
        if p.is_file():notes.append(f"cached {p.name} has {lock_id(name,p.read_bytes())[:12]}… (not the lock) — not used")
        b,why=embedded_copy(name)
        if b is not None:raw=b;how="embedded copy in this program (lock verified)"
        else:notes.append(why)
        if raw is None:
            try:
                b=_github(name,timeout)
                if lock_ok(name,b):raw=b;how="public GitHub "+RAW_BASE+name+" (anonymous, lock verified)"
                else:notes.append(f"GitHub copy has {lock_id(name,b)[:12]}… (not the lock) — not used")
            except Exception as ex:notes.append(f"GitHub: {type(ex).__name__}: {str(ex)[:120]}")
        loc=_CROOT/name
        if raw is None and loc.is_file():
            b=loc.read_bytes()
            if lock_ok(name,b):raw=b;how=f"local file {loc} (lock verified)"
            else:notes.append(f"{loc} has {lock_id(name,b)[:12]}… (not the lock) — not used")
        if raw is None:raise RuntimeError(f"LOCKED SOURCE NOT AVAILABLE: {name} — "+" · ".join(notes))
        p.write_bytes(raw)
    SOURCES[name]=dict(bytes=len(raw),lock_kind=LOCKS[name][0],lock=lock_id(name,raw),sha256=sha_bytes(raw),git_blob=git_blob(raw),
                       url=RAW_BASE+name,obtained=how,notes=notes,verified_utc=utc_now())
    return raw

# ---------------------------------------------------------------------------------------------------------------------
# pipeline state
# ---------------------------------------------------------------------------------------------------------------------
STAGES=OrderedDict([
    ("PRECHECK","Pre-flight — one Tesla T4 (cc 7.5), empty GPU, disk, locked TEST957_T4.py (SHA-256 verified), fresh run folder"),
    ("TEST957","TEST957 engine (own OS processes, TEST957_T4.py unchanged) — 11 fresh processes P1…P11: four counterfactual worlds × four rounds, each process mounts only its own world's sealed KV cartridge"),
    ("VERIFY","Independent re-verification (read-only, host, CPU) — the engine's own --recompute-log and --recompute · receipt SHA-256 of every file · every tensor cartridge and tensor SHA-256 · physical divergence maps"),
    ("FIGURES","Ten scientific figures (JPEG 300 dpi, layout QC) — decision heat map, design, memory vs no memory, counterfactual pairs, branching, growth, effort, integrity, deletion, contract"),
    ("RECORDS","Records — engine console log, real-time output, engine result files, verification, manifests (direct downloads, no ZIP) · optional own-Drive archive")])
ENGINE_STAGES=("TEST957",)
MODE={"m":"LIVE"}                    # LIVE = RUN on this T4 · RECORDED = published GPU run re-verified from its public log (no GPU, no Drive)
STATE=dict(started=None,finished=None,current=None,stages={k:dict(status="wait",seconds=None,note="",t0=None) for k in STAGES},version=0,running=False,fig_version=0,elapsed=None)
def bump():STATE["version"]+=1
def stage_set(key,status,note=None,seconds=None):
    st=STATE["stages"][key]
    if status=="run" and st["t0"] is None:st["t0"]=time.perf_counter()
    if status in("done","fail","skip","rec") and st["t0"] is not None and seconds is None:seconds=time.perf_counter()-st["t0"]
    st["status"]=status
    if note is not None:st["note"]=str(note)[:600]
    if seconds is not None:st["seconds"]=round(seconds,1)
    bump()
LIVE=dict(session=SESSION_ID)       # everything observed in THIS RUN
LINES=[]                            # every engine line: (utc, session, stream, line)
CHECKS=[]                           # every GATE line of the engine (utc · process · name · status · detail)
DECIDES=[]                          # every decision line of the engine (utc · process · round · arm · lot · value · think · seconds · memory)
PROCS=OrderedDict()                 # engine processes P1 … P11 as they start and end
LEDGER=OrderedDict()                # process ledger of the host: the engine's root process (pid, start, end, exit code, GPU)
GPU_SAMPLES=[]                      # nvidia-smi samples during the whole run (time, used MiB, compute apps)
MILESTONES=OrderedDict()            # first time each engine milestone line was received (UTC, epoch)
DRIVE={"choice":False,"asked":False,"mount":None,"archive":None}

# ---------------------------------------------------------------------------------------------------------------------
# start-up helper: the ONE Drive question (default NO). With NO, Drive is never mounted, read or written.
# ---------------------------------------------------------------------------------------------------------------------
def ask_drive():
    env=os.environ.get("AKB957_DRIVE")
    if env is not None:return env.strip().lower() in ("1","e","evet","y","yes")
    if SIM:return False
    while True:
        try:a=input("Deney çıktıları kendi Google Drive hesabınıza arşivlensin mi? [e/H] ").strip().lower()
        except (EOFError,OSError):return False
        if a in ("e","evet","y","yes","1"):return True
        if a in ("","h","hayır","hayir","n","no","0"):return False
        print("E veya H girin. Boş bırakırsanız Drive kullanılmaz.")
def drive_mount():
    """only after YES; mounted once, in the main thread at start-up (the Colab permission dialog appears in this cell). Nothing is read."""
    if (DRIVE_MOUNT/"MyDrive").is_dir():return "already mounted"
    try:
        from google.colab import drive
        drive.mount(str(DRIVE_MOUNT));return "mounted" if (DRIVE_MOUNT/"MyDrive").is_dir() else "mount returned without MyDrive"
    except Exception as ex:return f"not mounted ({type(ex).__name__}: {str(ex)[:120]})"

# ---------------------------------------------------------------------------------------------------------------------
# PRECHECK
# ---------------------------------------------------------------------------------------------------------------------
def nvsmi(q):
    try:
        r=subprocess.run(["nvidia-smi",f"--query-{q}","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=30)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception:return []
def gpu_used_mib():
    g=nvsmi("gpu=memory.used,memory.total")
    if not g:return None,None
    a=g[0].split(", ");return int(float(a[0])),int(float(a[1]))
def hf_home():
    try:
        from huggingface_hub import constants as _c
        return Path(getattr(_c,"HF_HOME",None) or os.path.expanduser("~/.cache/huggingface"))
    except Exception:return Path(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"))
def model_cache_dir():return hf_home()/"hub"/("models--"+MODEL_ID.replace("/","--"))
def _dir_bytes(d):
    try:return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file() and not f.is_symlink()) if Path(d).is_dir() else 0
    except Exception:return None
def _write_locked_sources():
    for n in LOCKS:RAW[n]=fetch_locked(n)
    RUN_ROOT.mkdir(parents=True,exist_ok=False);os.chmod(RUN_ROOT,0o755)
    ls=RUN_ROOT/"locked_sources";ls.mkdir();os.chmod(ls,0o755)
    for n in LOCKS:
        (ls/n).write_bytes(RAW[n]);os.chmod(ls/n,0o644)
        if not lock_ok(n,(ls/n).read_bytes()):raise RuntimeError(f"{n} on disk does not match its lock")
    (RUN_ROOT/"host_tools").mkdir();(RUN_ROOT/"host_tools"/"evaluate_log.py").write_text(EVAL_HELPER,encoding="utf-8")
def stage_precheck():
    g=nvsmi("gpu=name,memory.total,memory.used,driver_version,compute_cap");rows=[x.split(", ") for x in g]
    LIVE["gpu"]=dict(count=len(rows),name=rows[0][0] if rows else None,total_mib=int(float(rows[0][1])) if rows else None,used_mib=int(float(rows[0][2])) if rows else None,
                     driver=rows[0][3] if rows else None,compute_cap=rows[0][4] if rows and len(rows[0])>4 else None,apps=nvsmi("compute-apps=pid,used_memory"))
    if SIM:LIVE["gpu"].update(count=1,name="SIMULATED Tesla T4",total_mib=15360,used_mib=0,compute_cap="7.5",apps=[])
    if not LIVE["gpu"]["count"]:raise RuntimeError("no NVIDIA GPU in this runtime — TEST957 needs one Tesla T4 (Runtime → Change runtime type → T4 GPU). Nothing was run. VISUALISE RECORDED RUN needs no GPU.")
    if LIVE["gpu"]["count"]!=1 or "T4" not in str(LIVE["gpu"]["name"]) or str(LIVE["gpu"]["compute_cap"])!="7.5":
        raise RuntimeError(f"exactly one Tesla T4 (cc 7.5) required, found {LIVE['gpu']['count']} × {LIVE['gpu']['name']} cc {LIVE['gpu']['compute_cap']}")
    if (LIVE["gpu"]["used_mib"] or 0)>1024 or LIVE["gpu"]["apps"]:
        raise RuntimeError(f"the GPU is not empty ({LIVE['gpu']['used_mib']} MiB used, processes {LIVE['gpu']['apps']}) — restart the Colab runtime, then run the cell again")
    du=shutil.disk_usage(str(_CROOT));cache=_dir_bytes(model_cache_dir()) or 0
    LIVE["disk"]=dict(free_gib=round(du.free/2**30,1),model_cache_gib=round(cache/2**30,1),hf_home=str(hf_home()))
    need=8 if cache>15e9 else 28             # Qwen3-8B safetensors ≈ 16.4 GB + 11 process folders with 36-layer cartridges + head-room
    LIVE["disk"]["needed_gib"]=need
    if du.free/2**30<need and not SIM:raise RuntimeError(f"not enough disk: {du.free/2**30:.0f} GiB free, about {need} GiB needed")
    _write_locked_sources()
    LIVE["precheck"]=dict(run_root=str(RUN_ROOT),locks={n:SOURCES[n]["lock"] for n in LOCKS},engine_obtained=SOURCES[ENGINE_NAME]["obtained"],utc=utc_now(),mode=MODE["m"],
                          drive_archive=("YES — only a NEW folder MyDrive/"+DRIVE_SUBDIR+"/<run_id> is written after the verdict" if DRIVE["choice"] else "NO — Drive is not used"))
    return (f"{LIVE['gpu']['name']} cc {LIVE['gpu']['compute_cap']} · used {LIVE['gpu']['used_mib']} MiB of {LIVE['gpu']['total_mib']} MiB · disk free {LIVE['disk']['free_gib']} GiB · "
            f"model cache {LIVE['disk']['model_cache_gib']} GiB · {ENGINE_NAME} SHA-256 {ENGINE_SHA256[:12]}… ({SOURCES[ENGINE_NAME]['obtained']}) · "
            f"Drive archive {'YES' if DRIVE['choice'] else 'NO'} · run folder {RUN_ROOT.name}")
def stage_precheck_recorded():
    """RECORDED mode: no GPU, no Drive. The published console log 957.log (locked SHA-256) is the record of the GPU run."""
    _write_locked_sources()
    src=os.environ.get("AKB957_RECORDED_LOG")
    dst=RUN_ROOT/"recorded";dst.mkdir()
    if src:                                   # optional: another copy of the SAME log (must carry the same SHA-256)
        b=Path(src).read_bytes()
        if sha_bytes(b)!=REF_LOG_SHA256:raise RuntimeError(f"{src} is not the published 957.log (SHA-256 {sha_bytes(b)[:12]}… ≠ lock)")
    (dst/REF_LOG_NAME).write_bytes(RAW[REF_LOG_NAME]);_private(dst/REF_LOG_NAME)
    ENG.update(root=None,log=str(dst/REF_LOG_NAME),run_id=REFERENCE["run_id"])
    LIVE["precheck"]=dict(run_root=str(RUN_ROOT),locks={n:SOURCES[n]["lock"] for n in LOCKS},engine_obtained=SOURCES[ENGINE_NAME]["obtained"],utc=utc_now(),mode="RECORDED",
                          recorded_source=SOURCES[REF_LOG_NAME]["obtained"],recorded_log=str(dst/REF_LOG_NAME),run_id=REFERENCE["run_id"])
    return (f"RECORDED mode (no GPU, no Drive) · published console log {REF_LOG_NAME} SHA-256 {REF_LOG_SHA256[:12]}… ({SOURCES[REF_LOG_NAME]['obtained']}) · "
            f"{ENGINE_NAME} SHA-256 {ENGINE_SHA256[:12]}… · run {REFERENCE['run_id']}")

# ---------------------------------------------------------------------------------------------------------------------
# THE ENGINE PROCESS — TEST957_T4.py (locked) as its own OS process (it spawns P1 … P11 itself); every line is received,
# time-stamped, written to ENGINE_OUTPUT_REALTIME.log (with receipt time) and to ENGINE_CONSOLE.log (exactly as printed — the same
# kind of file as the published 957.log) and drives the stage display. Progress bars update ONE line (no flooding).
# The engine is run as a file with --drive no: the host asks the Drive question itself (one question, default NO).
# ---------------------------------------------------------------------------------------------------------------------
PROGRESS={"line":"","t":0.0};PROC={"p":None};LAST_OUT={"t":time.time()}
ENG=dict(root=None,zip=None,zip_sha256=None,receipt=None,log=None,run_id=None,start_t=None,label=None)
PROG_RX=re.compile(r"\d+%\|?|it/s\]|s/it\]|B/s\]|\d+/\d+ \[")
MILESTONE_RX=OrderedDict([("START",r"^TEST957_T4 v\S+ \| "),("ORCH_GATES",r"^GATE O_DECISION_PATH_ISOLATION +PASS"),
    *[(f"P{p}",rf"^SÜREÇ P{p} başlıyor") for p in range(1,12)],("MODEL",r"^P1 GATE G0_WEIGHTS_PINNED +PASS"),("FIRST_DECISION",r"^P1 S1 TUR "),
    ("DELETION",r"^P8 S4 SİLME TANISI"),("SUMMARY",r"^=+ TEST957 SUMMARY"),("VERDICT",r"^VERDICTJSON "),("RECEIPT",r"^RECEIPT "),("END",r"^TEST957 \| ")])
STEP_NOTE={"START":"engine started (source canonical SHA-256 printed)","ORCH_GATES":"orchestrator gates passed (panel, isolation)",
    **{f"P{p}":f"process P{p} started (fresh OS process)" for p in range(1,12)},"MODEL":"P1: Qwen3-8B weights pinned and hashed","FIRST_DECISION":"P1: first decision",
    "DELETION":"P8: deletion diagnostic (956 replication)","SUMMARY":"summary printed","VERDICT":"verdict written","RECEIPT":"receipt + ZIP sealed","END":"engine finished"}
GATE_RX=re.compile(r"^(?:P(\d+) )?GATE (\S+)\s+(\S+)(?: (.*))?$")
DECIDE_RX=re.compile(r"^P(\d+) S(\d) (TUR|M0|REPLAY)\s+(L-\d+)\s+(?:karar )?(\S+)\s+think=(\d+)\s+(\d+)s(?: \| bellek=(\S+))?")
DEL_RX=re.compile(r"^P(\d+) S(\d) SİLME TANISI (\S+)\s+(L-\d+)\s+-> (\S+)\s+think=(\d+)\s+(\d+)s")
START_RX=re.compile(r"^SÜREÇ P(\d+) başlıyor .*\| tur (\d+) \| dünyalar (\S+) \| bellek (\S+)")
END_RX=re.compile(r"^P(\d+) END (\S+) (\{.*\})\s*$")
def _on_line(line,stream,session):
    u=utc_now();LAST_OUT["t"]=time.time()
    with _LOG_LOCK:
        LINES.append((u,session,stream,line))
        new=not ENGINE_OUT.exists()
        with ENGINE_OUT.open("a",encoding="utf-8") as f:f.write(f"{u}\t{session}\t{stream}\t{line}\n")
        if stream=="stdout":
            with ENGINE_RAW.open("a",encoding="utf-8") as f:f.write(line+"\n")
        if new:_private(ENGINE_OUT);_private(ENGINE_RAW)
    if line.startswith(("ROWJSON ","TECHJSON ")):return                # machine-readable dump: kept in the logs, not printed again
    if PROG_RX.search(line) and not re.search(r"^(P\d+ )?(GATE|SÜREÇ|TEST957|RECEIPT|VERDICT)",line):
        PROGRESS["line"]=short(line,160)
        if time.time()-PROGRESS["t"]>1.0:PROGRESS["t"]=time.time();_emit(f"{SNAME[session]} · {PROGRESS['line']}",progress=True)
        STATE["stages"][session]["note"]=f"{SNAME[session]} process: "+PROGRESS["line"];bump()
        return
    _emit(f"  {SNAME[session]:<8}| {line[:300]}")
    for key,rx in MILESTONE_RX.items():
        if key not in MILESTONES and re.search(rx,line):
            MILESTONES[key]=dict(utc=u,t=time.time(),line=line[:600]);STATE["stages"][session]["note"]=STEP_NOTE[key]+" · "+short(line,220);bump()
            slog("ENGINE_"+key,short(line,380))
    m=re.match(r"^RECEIPT (\S+) \| ZIP (\S+) sha256=([0-9a-f]{64})",line)
    if m:ENG.update(receipt=m.group(1),zip=m.group(2),zip_sha256=m.group(3),root=(m.group(2)[:-4] if m.group(2).endswith(".zip") else None))
    m=re.match(r"^TEST957 \| (\S+) \| run_id=(\S+) \| DRIVE=(.*)$",line)
    if m:ENG.update(label=m.group(1),run_id=m.group(2))
    m=START_RX.match(line)
    if m:PROCS[int(m.group(1))]=dict(p=int(m.group(1)),round=int(m.group(2)),worlds=m.group(3),mount=m.group(4),start=u,end=None,status=None);bump()
    m=END_RX.match(line)
    if m:
        p=int(m.group(1));x=PROCS.setdefault(p,dict(p=p));x.update(end=u,status=m.group(2))
        try:x["cost"]=json.loads(m.group(3))
        except Exception:pass
        bump()
    m=GATE_RX.match(line)
    if m:CHECKS.append(dict(utc=u,session=session,process=("P"+m.group(1)) if m.group(1) else "ORCH",name=m.group(2),status=m.group(3),passed=m.group(3)=="PASS",detail=(m.group(4) or "").strip()[:600]))
    m=DECIDE_RX.match(line)
    if m:DECIDES.append(dict(utc=u,p=int(m.group(1)),round=int(m.group(2)),arm={"TUR":"MEMORY","M0":"M0","REPLAY":"REPLAY"}[m.group(3)],lot=m.group(4),value=m.group(5),
                             think=int(m.group(6)),seconds=int(m.group(7)),memory=m.group(8)));bump()
    m=DEL_RX.match(line)
    if m:DECIDES.append(dict(utc=u,p=int(m.group(1)),round=int(m.group(2)),arm="DEL·"+m.group(3),lot=m.group(4),value=m.group(5),think=int(m.group(6)),seconds=int(m.group(7)),memory=None));bump()
    if re.match(r"^(STOP|TECHNICAL_STOP|Traceback|!!!!)",line) or (m is None and re.search(r"\bGATE \S+\s+FAIL\b",line)):slog("ENGINE_PROBLEM",f"{session} {line[:380]}")
def _reader(pipe,stream,session):
    buf=b""
    while True:
        ch=pipe.read1(65536) if hasattr(pipe,"read1") else pipe.read(4096)
        if not ch:break
        buf+=ch
        parts=re.split(rb"[\r\n]",buf);buf=parts.pop()
        for p in parts:
            s=p.decode("utf-8","replace").rstrip()
            if s:_on_line(s,stream,session)
    if buf.strip():_on_line(buf.decode("utf-8","replace").rstrip(),stream,session)
def _sampler(stop,session):
    """nvidia-smi every 10 s while the engine runs (kept in memory and in GPU_SAMPLES.json — not printed)"""
    while True:
        used,total=gpu_used_mib();apps=nvsmi("compute-apps=pid,used_memory")
        GPU_SAMPLES.append(dict(utc=utc_now(),t=time.time(),session=session,used_mib=used,total_mib=total,apps=apps,proc=(max(PROCS) if PROCS else None)))
        if stop.wait(10):break
def _heartbeat(stop,session,p):
    t0=time.perf_counter()
    while not stop.wait(30):
        STATE["elapsed"]=round(time.perf_counter()-t0);bump()
        if time.time()-LAST_OUT["t"]>300:
            LAST_OUT["t"]=time.time();slog("SESSION_ALIVE",f"{SNAME[session]} still working · {(time.perf_counter()-t0)/60:.0f} min · last progress: {PROGRESS['line'][:100] or '—'}")
def gpu_release_check(session,pid,timeout=120):
    """after the engine process has exited: no compute process left, GPU memory back to idle"""
    if SIM:return dict(released=True,used_mib=0,apps=[],waited_s=0,note="SIMULATION — no GPU")
    t0=time.time()
    while True:
        used,total=gpu_used_mib();apps=nvsmi("compute-apps=pid,used_memory")
        if (used is not None and used<=1024 and not apps) or time.time()-t0>timeout:break
        time.sleep(3)
    return dict(released=bool(used is not None and used<=1024 and not apps),used_mib=used,total_mib=total,apps=apps,waited_s=round(time.time()-t0,1))
def engine_cmd():
    c=[sys.executable,"-u",str(RUN_ROOT/"locked_sources"/ENGINE_NAME),"--drive","no","--out",str(RUN_ROOT/"engine")]
    if SIM:c+=["--simulate"]+json.loads(os.environ.get("AKB957_SIM_ARGS","[]"))       # the engine's own simulation mode (CPU tests)
    return c
def engine_env():
    env=dict(os.environ,PYTHONUNBUFFERED="1",MPLBACKEND="Agg");env.pop("AKB957_DRIVE",None)
    if SIM and os.environ.get("AKB957_SIM_ENV"):env.update(json.loads(os.environ["AKB957_SIM_ENV"]))
    return env
TECHNICAL_LABELS=("STOP","TECHNICAL_STOP")
def results_of(session="TEST957"):
    """the engine's verdict of THIS RUN (verdict.json in its run folder; recorded mode: the VERDICTJSON line of the log)"""
    r=ENG.get("root")
    if r and (Path(r)/"verdict.json").is_file():
        v=jload(Path(r)/"verdict.json",{}) or {};vv=v.get("verdict") or {}
        return dict(LABEL=vv.get("LABEL"),label_if_real=vv.get("label_if_real"),flags=vv.get("all_flags"),run_id=v.get("run_id"),protocol_sha256=v.get("protocol_sha256"),
                    source=v.get("source"),mode=v.get("mode"),integrity_ok=vv.get("integrity_ok"),technical=vv.get("technical"))
    return {}
def run_session(session):
    """starts the engine as its own OS process and follows it until it exits"""
    prev=[s for s in LEDGER.values() if s.get("end") is None]
    if prev:raise RuntimeError(f"a previous session is still running: {prev}")
    cmd=engine_cmd();env=engine_env();cwd=str(RUN_ROOT)
    slog("SESSION_START",f"{SNAME[session]} · {' '.join(cmd)}",cwd=cwd,locked_sha256=ENGINE_SHA256)
    t0=time.time();ENG.update(root=None,zip=None,zip_sha256=None,receipt=None,log=str(ENGINE_RAW),run_id=None,start_t=t0,label=None);MILESTONES.clear();PROCS.clear()
    rec=LEDGER[session]=dict(session=session,cmd=cmd,user="root" if os.geteuid()==0 else str(os.geteuid()),uid=os.geteuid(),start=utc_now(),start_t=t0,end=None)
    p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=cwd,env=env,bufsize=0)
    PROC["p"]=p;rec["engine_pid"]=p.pid;stop=threading.Event()
    th=[threading.Thread(target=_reader,args=(p.stdout,"stdout",session),daemon=True),threading.Thread(target=_reader,args=(p.stderr,"stderr",session),daemon=True),
        threading.Thread(target=_sampler,args=(stop,session),daemon=True),threading.Thread(target=_heartbeat,args=(stop,session,p),daemon=True)]
    for t in th:t.start()
    rc=p.wait();th[0].join(60);th[1].join(60);stop.set()
    if PROG_OPEN["open"]:_emit("")
    if not ENG.get("root"):                                  # fallback: the newest run folder the engine wrote under --out
        c=sorted((RUN_ROOT/"engine").glob("TEST957_T4_*/verdict.json"))
        if c:ENG["root"]=str(c[-1].parent)
    v=results_of(session)
    rec.update(end=utc_now(),end_t=time.time(),seconds=round(time.time()-t0,1),exit_code=rc,label=v.get("LABEL"),engine_root=ENG["root"],engine_zip=ENG.get("zip"),
               processes=len(PROCS))
    samp=[s for s in GPU_SAMPLES if s["session"]==session and s["used_mib"] is not None]
    rec["gpu_peak_used_mib"]=max([s["used_mib"] for s in samp],default=None)
    rec["gpu_release"]=gpu_release_check(session,rec.get("engine_pid"))
    GPU_SAMPLES.append(dict(utc=utc_now(),t=time.time(),session=session+"_released",used_mib=rec["gpu_release"].get("used_mib"),total_mib=rec["gpu_release"].get("total_mib"),apps=rec["gpu_release"].get("apps")))
    slog("SESSION_EXIT",f"{SNAME[session]} exit code {rc} · {rec['seconds']:.0f} s · LABEL {rec['label']} · processes {len(PROCS)} · GPU released {rec['gpu_release']['released']}",engine_root=ENG["root"])
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",dict(host=LEDGER,engine_processes=PROCS));dump_json(DATA_DIR/"GPU_SAMPLES.json",GPU_SAMPLES);dump_json(DATA_DIR/"ENGINE_MILESTONES.json",MILESTONES)
    if not v:
        failed=next((l for _,s,_,l in reversed(LINES) if s==session and re.match(r"^(STOP|TECHNICAL_STOP|Traceback)",l)),None)
        raise RuntimeError(f"{SNAME[session]} ended with exit code {rc} and no verdict.json: {failed or 'see the engine output'}")
    if v.get("LABEL") in TECHNICAL_LABELS:raise RuntimeError(f"{SNAME[session]} ended with LABEL {v.get('LABEL')} · flags {v.get('flags')}")
    if not rec["gpu_release"]["released"]:raise RuntimeError(f"GPU not released after {SNAME[session]}: {rec['gpu_release']}")
    return rec
def stage_session(session):
    rec=run_session(session);v=results_of(session)
    return (f"pid {rec.get('engine_pid')} · exit {rec['exit_code']} · {rec['seconds']/60:.1f} min · {len(PROCS)} engine processes · LABEL {v.get('LABEL')}"
            +(f" (if real: {v.get('label_if_real')})" if v.get("label_if_real") else "")+f" · GPU after exit {rec['gpu_release'].get('used_mib')} MiB · records {ENG['root']}")
def stage_recorded(session):
    """RECORDED mode: the engine is NOT executed in this session — the published console log is the engine record"""
    LEDGER[session]=dict(session=session,mode="RECORDED",note="not executed in this session — recorded GPU run, public console log (locked SHA-256)",
                         recorded_log=ENG.get("log"),run_id=REFERENCE["run_id"],start=None,end=utc_now())
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",dict(host=LEDGER,engine_processes={}))
    vj=next((json.loads(l[12:]) for l in Path(ENG["log"]).read_text(encoding="utf-8").splitlines() if l.startswith("VERDICTJSON ")),None)
    if not vj:raise RuntimeError("the recorded log has no VERDICTJSON line")
    ENG["label"]=vj.get("label")
    return (f"NOT EXECUTED IN THIS SESSION — recorded GPU run {REFERENCE['run_id']} · LABEL {vj.get('label')} · protocol {str(vj.get('protocol_sha256'))[:12]}… · "
            f"source canonical {str(vj.get('source_canonical'))[:12]}… (= lock {'✓' if vj.get('source_canonical')==ENGINE_CANONICAL else '✗'})")
# the host's evaluation helper: imports the LOCKED engine as a module (its main() is not run) and applies the engine's own
# pre-registered evaluator to the ROWJSON / TECHJSON lines of a console log → one JSON file. Executed with python -I.
EVAL_HELPER=r'''
import json,sys,importlib.util
spec=importlib.util.spec_from_file_location("eng957",sys.argv[1]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[];tech=None;vj=None
for line in open(sys.argv[2],encoding="utf-8",errors="replace"):
    line=line.rstrip("\r\n")
    if line.startswith("ROWJSON "):rows.append(json.loads(line[8:]))
    elif line.startswith("TECHJSON "):tech=json.loads(line[9:])
    elif line.startswith("VERDICTJSON "):vj=json.loads(line[12:])
if tech is None or vj is None:raise SystemExit("no TECHJSON / VERDICTJSON line")
proto=m.build_protocol();res=m.evaluate(proto,rows,tech)
out=dict(results=res,protocol_sha256=proto["protocol_sha256"],verdictjson=vj,rows=len(rows),
         label_equal=(res["verdict"]["LABEL"]==vj["label"]),protocol_equal=(proto["protocol_sha256"]==vj["protocol_sha256"]))
open(sys.argv[3],"w",encoding="utf-8").write(json.dumps(m.jnorm(out),ensure_ascii=False,indent=1,default=str))
print("OK",out["label_equal"],out["protocol_equal"],len(rows))
'''
EMBEDDED.update({                            # generated by the build — do not edit; checked against LOCKS before use
 "TEST957_T4.py":(  # 217819 bytes · SHA-256 7bf976933a441242d8f27891504cac5ec2594e004bbe26d6c2f03417eb0f857b
  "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"
  "hG4hYO6imtEU+n+y+Qbr"
 ),
 "957.log":(  # 498582 bytes · SHA-256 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"
  "/MP7r++BjHLsy/3u/wFO4HmW"
 ),
 "LICENSE.md":(  # 5133 bytes · git blob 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"
 ),
})
_AKB957_PARTS={1}
# ===== END OF PART 1/3 =====
# ===== PART 2/3 — paste directly after PART 1 in the same cell =====
# =====================================================================================================================
# PART 2 / 3 — the run's records (console log → the engine's own evaluator), independent read-only verification, the figure
#              toolkit (SH782 layout QC + JPEG QC, unchanged) and the ten TEST957 figures. Every number comes from THIS RUN's
#              records; a missing output is drawn as missing — never replaced by values of another run.
# =====================================================================================================================
_RC={"key":None,"d":{}}
EVAL_FILE=lambda:DATA_DIR/"ENGINE_EVALUATION.json"
def evaluate_log(log,out):
    """the engine's OWN pre-registered evaluator (imported from the locked file, its main() not run) applied to the log's ROWJSON lines"""
    r=subprocess.run([sys.executable,"-I",str(RUN_ROOT/"host_tools"/"evaluate_log.py"),str(RUN_ROOT/"locked_sources"/ENGINE_NAME),str(log),str(out)],
                     capture_output=True,text=True,timeout=900,cwd=str(RUN_ROOT))
    if r.returncode!=0 or not Path(out).is_file():raise RuntimeError("engine evaluator on the log failed: "+(r.stdout+r.stderr)[-600:])
    _private(out);return jload(out)
def parse_log(p):
    D=dict(rows=[],tech=None,vj=None,summary=[],head=None,receipt=None,zip=None,zip_sha256=None,final=None,run_id=None,drive=None,procs=OrderedDict())
    insum=False
    for line in Path(p).read_text(encoding="utf-8",errors="replace").splitlines():
        line=line.rstrip("\r")
        if line.startswith("ROWJSON "):D["rows"].append(json.loads(line[8:]));insum=False;continue
        if line.startswith("TECHJSON "):D["tech"]=json.loads(line[9:]);continue
        if line.startswith("VERDICTJSON "):D["vj"]=json.loads(line[12:]);continue
        if line.startswith("TEST957_T4 v") and D["head"] is None:D["head"]=line
        if re.match(r"^=+ TEST957 SUMMARY",line):insum=True
        if insum:D["summary"].append(line)
        m=re.match(r"^RUN_ID\s+(\S+)",line)
        if m:D["run_id"]=m.group(1)
        m=re.match(r"^RECEIPT (\S+) \| ZIP (\S+) sha256=([0-9a-f]{64})",line)
        if m:D.update(receipt=m.group(1),zip=Path(m.group(2)).name,zip_sha256=m.group(3))
        m=re.match(r"^TEST957 \| (\S+) \| run_id=(\S+) \| DRIVE=(.*)$",line)
        if m:D.update(final=line,run_id=m.group(2),drive=("archived to own Drive" if m.group(3).startswith("MyDrive") else m.group(3)))
        m=START_RX.match(line)
        if m:D["procs"][int(m.group(1))]=dict(p=int(m.group(1)),round=int(m.group(2)),worlds=m.group(3),mount=m.group(4))
        m=END_RX.match(line)
        if m:
            try:D["procs"].setdefault(int(m.group(1)),{}).update(status=m.group(2),cost=json.loads(m.group(3)))
            except Exception:pass
    return D
def load_run():
    log=ENG.get("log")
    if not log or not Path(log).is_file():return {}
    L=parse_log(log)
    if not L["tech"] or not L["vj"]:return {}
    ev=jload(EVAL_FILE())
    if not ev or ev.get("log_sha256")!=sha_file(log):
        ev=evaluate_log(log,EVAL_FILE());ev["log_sha256"]=sha_file(log);dump_json(EVAL_FILE(),ev)
    L.update(ev=ev,res=ev.get("results") or {},run_dir=ENG.get("root"),log=log,log_sha256=ev["log_sha256"])
    L["cell"]={r["cell"]:r for r in L["rows"]}
    return L
def R():
    if STATE.get("running") and STATE.get("current") in ("PRECHECK","TEST957"):return {}
    log=ENG.get("log")
    if not log or not Path(log).is_file():return {}
    key=(log,Path(log).stat().st_mtime,Path(log).stat().st_size)
    if _RC["key"]!=key:
        try:_RC["d"]=load_run();LIVE.pop("data_error",None)
        except Exception as ex:_RC["d"]={};LIVE["data_error"]=f"{type(ex).__name__}: {ex}"
        _RC["key"]=key
    return _RC["d"]
def RES():return R().get("res") or {}
def SUM():return RES().get("summary") or {}
def VJ():return R().get("vj") or {}
def TECH():return R().get("tech") or {}
def run_id():return R().get("run_id") or ENG.get("run_id") or "—"
def label():return VJ().get("label") or ENG.get("label") or "—"
def lots_of(w):
    """per-lot rounds of world w (the engine evaluator's own table): W0 → 'lots', counterfactual worlds → 'cf_lots'"""
    r=RES()
    if w=="W0":return r.get("lots") or []
    return (r.get("cf_lots") or {}).get(w) or []
def rnd(w,lot,k):
    for x in lots_of(w):
        if x.get("lot")==lot:
            for y in x.get("rounds") or []:
                if int(y.get("round"))==int(k):return y
    return None
def sw(v):
    m=re.match(r"PRESS\(SWITCH=([ABC])\)",str(v or ""));return m.group(1) if m else (None if v is None else str(v))
def row_of(cell):return (R().get("cell") or {}).get(cell) or {}

# ---------------------------------------------------------------------------------------------------------------------
# .akb tensor cartridge reader (independent of the engine: no pickle, no torch) — MAGIC | u64 header length | JSON header |
# 64-byte aligned FP16 tensors k0…k35, v0…v35, pos, sur, org; every tensor carries its own SHA-256 in the header
# ---------------------------------------------------------------------------------------------------------------------
AKB_MAGIC=b"AKB957T4"
def _a64(x):return (x+63)//64*64
def akb_read(p):
    raw=Path(p).read_bytes()
    if raw[:8]!=AKB_MAGIC:raise ValueError(f"{p}: magic {raw[:8]!r}")
    hl=struct.unpack("<Q",raw[8:16])[0];hb=raw[16:16+hl];hdr=json.loads(hb);m=hdr["meta"];ds=_a64(16+hl);T=OrderedDict();bad=[];end=ds
    for t in hdr["tensors"]:
        b=raw[ds+t["offset"]:ds+t["offset"]+t["nbytes"]]
        if sha_bytes(b)!=t["sha256"] or t["dtype"]!="float16":bad.append(t["name"])
        T[t["name"]]=np.frombuffer(b,dtype="<f2").reshape(t["shape"]);end=max(end,ds+t["offset"]+_a64(t["nbytes"]))
    return dict(sha256=sha_bytes(raw),header_sha256=sha_bytes(hb),bytes=len(raw),meta=m,tensor_sha256={t["name"]:t["sha256"] for t in hdr["tensors"]},
                bad_tensors=bad,trailing_ok=(end==len(raw)),schema=hdr.get("schema")),T
def kv_divergence(Ta,Tb,NL):
    """per layer × token row: relative L2 difference of K and of V between two cartridges (rows aligned by index, common prefix)"""
    n=min(Ta["pos"].shape[-1],Tb["pos"].shape[-1]);K=np.zeros((NL,n),np.float32);V=np.zeros((NL,n),np.float32);first=None
    for l in range(NL):
        for nm,M in (("k",K),("v",V)):
            a=Ta[f"{nm}{l}"][0][:,:n].astype(np.float32);b=Tb[f"{nm}{l}"][0][:,:n].astype(np.float32)
            M[l]=np.sqrt(((a-b)**2).sum(axis=(0,2)))/(np.sqrt((a**2).sum(axis=(0,2)))+1e-6)
            d=np.nonzero((Ta[f"{nm}{l}"][0][:,:n].view(np.uint16)!=Tb[f"{nm}{l}"][0][:,:n].view(np.uint16)).any(axis=(0,2)))[0]
            if len(d):first=int(d[0]) if first is None else min(first,int(d[0]))
    return K,V,first,n

# ---------------------------------------------------------------------------------------------------------------------
# VERIFY — independent, read-only (host, CPU, after the engine process has ended)
# ---------------------------------------------------------------------------------------------------------------------
ANAT={}
def _engine_json(args,timeout=1800):
    t=time.perf_counter()
    r=subprocess.run([sys.executable,"-I",str(RUN_ROOT/"locked_sources"/ENGINE_NAME),*args],capture_output=True,text=True,timeout=timeout,cwd=str(RUN_ROOT))
    try:rec=json.loads(r.stdout[r.stdout.index("{"):])
    except Exception:rec=dict(ok=False,error=(r.stdout+r.stderr)[-600:])
    rec["seconds"]=round(time.perf_counter()-t,1);rec["exit_code"]=r.returncode;return rec
def _find_cart(root,cid):
    c=sorted(Path(root).glob(f"io*/out/bank/cartridges/{cid}.akb"))
    return c[0] if c else None
def stage_verify():
    D=R();log=ENG.get("log")
    if not D:raise RuntimeError("no complete engine record (TECHJSON / VERDICTJSON) in this RUN — nothing to verify (nothing is substituted)"+(f" · {LIVE.get('data_error')}" if LIVE.get("data_error") else ""))
    V=OrderedDict(mode=MODE["m"],run_id=run_id(),utc=utc_now(),log=str(log),log_sha256=D["log_sha256"],problems=[],notes=[]);probs=V["problems"]
    vj=D["vj"];ev=D["ev"]
    V["source"]=dict(canonical_in_log=vj.get("source_canonical"),equals_lock=(vj.get("source_canonical")==ENGINE_CANONICAL))
    if not V["source"]["equals_lock"]:probs.append("source canonical in the log is not the locked engine")
    if MODE["m"]=="RECORDED":
        V["recorded"]=dict(log_equals_lock=(D["log_sha256"]==REF_LOG_SHA256),receipt_equal=(D.get("receipt")==REFERENCE["receipt_sha256"]),
                           zip_sha256_equal=(D.get("zip_sha256")==REFERENCE["zip_sha256"]),run_id_equal=(D.get("run_id")==REFERENCE["run_id"]))
        for k,x in V["recorded"].items():
            if not x:probs.append(f"recorded {k}")
    # (1) the engine's own offline recomputation from the console log alone (no model, no GPU)
    rl=_engine_json(["--recompute-log",str(log)]);V["recompute_log"]={k:rl.get(k) for k in ("ok","label_recomputed","label_in_log","label_if_real","flags","protocol_equal","rows","seconds","exit_code","error")}
    if not rl.get("ok"):probs.append("engine --recompute-log not ok")
    slog("RECOMPUTE_LOG",f"{ENGINE_NAME} --recompute-log (offline, CPU): ok {rl.get('ok')} · label {rl.get('label_recomputed')} = log {rl.get('label_in_log')} · rows {rl.get('rows')}")
    # (2) the host's evaluation (the engine's evaluator, imported) must agree with the engine's recomputation
    V["host_evaluation"]=dict(label=(ev.get("results") or {}).get("verdict",{}).get("LABEL"),label_equal=ev.get("label_equal"),protocol_equal=ev.get("protocol_equal"),rows=ev.get("rows"),
                              summary_equal_recompute=(cjson(SUM())==cjson(rl.get("summary") or {})))
    if not (ev.get("label_equal") and ev.get("protocol_equal")):probs.append("host evaluation ≠ VERDICTJSON")
    if not V["host_evaluation"]["summary_equal_recompute"]:probs.append("host evaluation summary ≠ engine --recompute-log summary")
    # (3) LIVE: the engine's run folder — receipt, ZIP, executed source, --recompute, every cartridge and tensor
    root=Path(ENG["root"]) if ENG.get("root") else None;ANAT.clear()
    if MODE["m"]!="RECORDED":
        if root is None or not root.is_dir():raise RuntimeError("the engine's run folder is missing")
        rc=jload(root/"receipt.json",{}) or {};files=rc.get("files") or {};rep=dict(listed=len(files),equal=0,missing=[],mismatch=[])
        for rel,e in files.items():
            p=root/rel
            if not p.is_file():rep["missing"].append(rel)
            elif sha_file(p)==e["sha256"]:rep["equal"]+=1
            else:rep["mismatch"].append(rel)
        body={k:v for k,v in rc.items() if k!="receipt_sha256"}
        rep.update(receipt_self_hash_ok=(sha_text(cjson(body))==rc.get("receipt_sha256")),receipt_equals_console=(rc.get("receipt_sha256")==D.get("receipt")),
                   label_equal=(rc.get("label")==vj.get("label")))
        z=Path(ENG["zip"]) if ENG.get("zip") else None
        rep["zip_sha256_ok"]=bool(z and z.is_file() and sha_file(z)==D.get("zip_sha256"))
        ex=root/"TEST957_T4_executed_source.py";rep["executed_equals_lock"]=bool(ex.is_file() and sha_file(ex)==ENGINE_SHA256)
        V["receipt"]=rep
        for k in ("receipt_self_hash_ok","receipt_equals_console","label_equal","zip_sha256_ok","executed_equals_lock"):
            if not rep[k]:probs.append(f"receipt {k}")
        if rep["missing"] or rep["mismatch"]:probs.append(f"receipt files missing {rep['missing'][:4]} mismatch {rep['mismatch'][:4]}")
        rr=_engine_json(["--recompute",str(root)]);V["recompute_run_dir"]={k:rr.get(k) for k in rr if k not in ("summary","results")}
        if not rr.get("ok"):probs.append("engine --recompute <run folder> not ok")
        rj=jload(root/"results.json",{}) or {}
        V["results_json_equal_host"]=(cjson((rj.get("verdict") or {}).get("LABEL"))==cjson(V["host_evaluation"]["label"]) and cjson(rj.get("summary"))==cjson(SUM()))
        if not V["results_json_equal_host"]:probs.append("results.json ≠ host evaluation of the console log")
        # every tensor cartridge of the run: file SHA-256 against the index of the process that wrote it, every tensor SHA-256
        carts=OrderedDict();idx={}
        for ip in sorted(root.glob("io*/*/*/index_s*.json")):
            for cid,e in ((jload(ip,{}) or {}).get("entries") or {}).items():idx[(str(ip.parent),cid)]=e
        for p in sorted(root.glob("io*/*/*/cartridges/*.akb")):
            rel=str(p.relative_to(root));h,T=akb_read(p);e=idx.get((str(p.parent.parent),p.stem))
            row=dict(file=rel,bytes=h["bytes"],rows=int(T["pos"].shape[-1]),layers=int(h["meta"]["abi"]["NL"]),role=h["meta"].get("role"),origin=h["meta"].get("origin"),
                     tensors_ok=not h["bad_tensors"],trailing_ok=h["trailing_ok"],index_ok=(None if e is None else (e.get("sha256")==h["sha256"] and e.get("tensor_sha256")==h["tensor_sha256"])),
                     model_ok=(True if SIM else h["meta"].get("model_id")==MODEL_ID and h["meta"].get("revision")==MODEL_REV))
            carts[rel]=row
            for k in ("tensors_ok","trailing_ok","model_ok"):
                if not row[k]:probs.append(f"{rel} {k}")
            if row["index_ok"] is False:probs.append(f"{rel} index sha")
        V["cartridges"]=dict(n=len(carts),ok=sum(1 for c in carts.values() if c["tensors_ok"] and c["trailing_ok"] and c["index_ok"] is not False),files=carts)
        # physical divergence maps: the sealed memory of each counterfactual world against the reference world, layer × token row
        ba=(TECH().get("branch_audit") or {}).get("worlds") or {};maps=OrderedDict()
        for w in ("W76","W58","W31"):
            for k in (1,2,3):
                b=((ba.get(w) or {}).get("rounds") or {}).get(str(k)) or {}
                p0,pw=_find_cart(root,f"A{k}_W0"),_find_cart(root,f"A{k}_{w}")
                if not (p0 and pw) or b.get("shared") or "first_diff_row" not in b:continue
                h0,T0=akb_read(p0);hw,Tw=akb_read(pw);NL=int(h0["meta"]["abi"]["NL"])
                K,Vv,first,n=kv_divergence(Tw,T0,NL);ANAT[f"K|{w}|A{k}"]=K;ANAT[f"V|{w}|A{k}"]=Vv
                pre=float(max(K[:,:first].max() if first else 0.0,Vv[:,:first].max() if first else 0.0))
                maps[f"{w}|A{k}"]=dict(first_diff_row_host=first,first_diff_row_engine=b.get("first_diff_row"),target_event_start_row=b.get("target_event_start_row"),
                                       rows_compared=n,pre_divergence_max_rel=pre,equal=(first==b.get("first_diff_row")))
                if first!=b.get("first_diff_row"):probs.append(f"divergence {w} A{k}: host first row {first} ≠ engine {b.get('first_diff_row')}")
                del T0,Tw
        V["physical_divergence"]=maps;gc.collect()
        if ANAT:np.savez_compressed(DATA_DIR/"KV_DIVERGENCE_MAPS.npz",**{k.replace("|","__"):v for k,v in ANAT.items()});_private(DATA_DIR/"KV_DIVERGENCE_MAPS.npz")
    else:
        V["notes"].append("recorded mode: the tensor cartridges of the GPU run are not public (they stay in the owner's private archive) — tensor-level maps are drawn only in a LIVE run; "
                          "the row-level branch audit of the engine (TECHJSON) is drawn instead")
    LIVE["verification"]=V;dump_json(VERIFY_FILE,V)
    note=(f"engine --recompute-log {okm(rl.get('ok'))} ({rl.get('label_recomputed')}, {rl.get('rows')} rows) · host evaluation = engine {okm(V['host_evaluation']['summary_equal_recompute'])} · "
          f"source = locked engine {okm(V['source']['equals_lock'])}")
    if MODE["m"]=="RECORDED":note+=f" · log = published 957.log {okm(V['recorded']['log_equals_lock'])} · receipt {okm(V['recorded']['receipt_equal'])}"
    else:
        note+=(f" · receipt {V['receipt']['equal']}/{V['receipt']['listed']} files equal · ZIP {okm(V['receipt']['zip_sha256_ok'])} · executed = lock {okm(V['receipt']['executed_equals_lock'])} · "
               f"--recompute {okm(V['recompute_run_dir'].get('ok'))} · {V['cartridges']['ok']}/{V['cartridges']['n']} cartridges: every tensor SHA-256 equal · "
               f"divergence rows host = engine {okm(all(x['equal'] for x in V['physical_divergence'].values()) if V['physical_divergence'] else None)}")
    if probs:raise RuntimeError(note+" · PROBLEMS: "+", ".join(probs))
    return note
def anatomy():
    if ANAT:return ANAT
    try:
        z=np.load(DATA_DIR/"KV_DIVERGENCE_MAPS.npz",allow_pickle=False);ANAT.update({k.replace("__","|"):z[k] for k in z.files});return ANAT
    except Exception:return {}
def okm(v):return "✓" if v else ("✗" if v is False else "–")

# ===== figures follow =====
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.linewidth":.9,"axes.edgecolor":NEU,"axes.labelcolor":INK,"xtick.color":NEU,"ytick.color":NEU,
                     "xtick.labelsize":8.5,"ytick.labelsize":8.5,"axes.labelsize":9.5,"axes.titlesize":10.5,"axes.titleweight":"bold","axes.titlelocation":"left",
                     "legend.fontsize":8.5,"legend.frameon":False})
FW,FH=13.333,7.5;OUT_DPI=300;MONO="DejaVu Sans Mono"
FIGURES=OrderedDict([
    ("F1",dict(n=1,title="One Frozen Model, Four Physical Memories — Every Decision of the Run",slug="DECISION_HEATMAP_COUNTERFACTUAL_WORLDS",tab="DECISIONS")),
    ("F2",dict(n=2,title="Experimental Design — Counterfactual Worlds and Eleven Fresh Processes",slug="DESIGN_WORLDS_PROCESSES",tab="OVERVIEW")),
    ("F3",dict(n=3,title="Memory vs No Memory — the Reference World Against the Prefix-Only Control",slug="MEMORY_VS_M0_REFERENCE_WORLD",tab="DECISIONS")),
    ("F4",dict(n=4,title="Counterfactual Pairs — First Response and Persistence at the Target Lot",slug="COUNTERFACTUAL_PAIRS",tab="CAUSAL")),
    ("F5",dict(n=5,title="Where the Memories Part — Bit-Exact Branching of the Physical KV Memory",slug="PHYSICAL_BRANCHING_KV",tab="MEMORY")),
    ("F6",dict(n=6,title="Memory Growth, Merge and Recall — the Tensor Memory Across Rounds",slug="MEMORY_GROWTH_MERGE_RECALL",tab="MEMORY")),
    ("F7",dict(n=7,title="Thinking Effort and Cost — Tokens, Seconds and GPU Memory per Process",slug="EFFORT_AND_COST",tab="RESOURCES")),
    ("F8",dict(n=8,title="Technical Integrity — Equivalence, RoPE, Replay, Fingerprints and Records",slug="TECHNICAL_INTEGRITY",tab="INTEGRITY")),
    ("F9",dict(n=9,title="Deletion Diagnostic — the TEST956 Controls Replicated Cell for Cell",slug="DELETION_DIAGNOSTIC_956",tab="DIAGNOSTICS")),
    ("F10",dict(n=10,title="Verdict, Pre-Registered Contract, Claims Ledger and Limits",slug="VERDICT_CONTRACT_CLAIMS",tab="OVERVIEW"))])
BASE_FIGURES=OrderedDict(FIGURES)
FIG_FILES={};FIG_ERRORS={};PROVENANCE={}
BADGE_COL={"SCHEMATIC":NEU,"LIVE MEASUREMENT":OK_COL,"SEALED MEMORY":COL["MEM"],"RECORDED GPU RUN":COL["ENG"],"OBSERVATIONAL":AMBER,"VERIFICATION RECORD":NEU,"NOT PRODUCED IN THIS RUN":RED}
def mt(s):return str(s).replace("$",r"\$")
def wrap(s,n,lines=None):
    w=textwrap.wrap(" ".join(str(s or "").split()),n,break_long_words=True,break_on_hyphens=False) or [""]
    if lines and len(w)>lines:w=w[:lines];w[-1]=w[-1].rstrip(" ,;:.")+"…"
    return "\n".join(w)
def _bb(fig,t):return t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
def fit(fig,t,xmax=.965,minsize=6.0):
    while t.get_fontsize()>minsize and _bb(fig,t).x1>xmax:t.set_fontsize(t.get_fontsize()-.25)
    return t
def T(fig,x,y,s,size=10,color=INK,weight="normal",ha="left",va="center",xmax=None,minsize=6.0,mono=False,**kw):
    t=fig.text(x,y,mt(s),fontsize=size,color=color,weight=weight,ha=ha,va=va,family=(MONO if mono else "DejaVu Sans"),**kw)
    if xmax is not None:fit(fig,t,xmax,minsize)
    return t
def Tc(fig,x0,x1,y,s,size=9,**kw):
    t=T(fig,(x0+x1)/2,y,s,size=size,ha="center",**kw)
    while t.get_fontsize()>6 and (_bb(fig,t).x0<x0 or _bb(fig,t).x1>x1):t.set_fontsize(t.get_fontsize()-.25)
    return t
def box(fig,x,y,w,h,ec=NEU,fc="white",lw=1.3,ls="-",r=.006,z=1):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",transform=fig.transFigure,fc=fc,ec=ec,lw=lw,ls=ls,zorder=z);p.set_gid("qc-box");fig.add_artist(p);return p
def rect(fig,x,y,w,h,fc,ec="none",lw=0,z=1):
    p=Rectangle((x,y),w,h,transform=fig.transFigure,fc=fc,ec=ec,lw=lw,zorder=z);fig.add_artist(p);return p
def arrow(fig,x0,y0,x1,y1,col=NEU,lw=1.4,ms=12,cs="arc3",ls="-"):
    a=FancyArrowPatch((x0,y0),(x1,y1),transform=fig.transFigure,arrowstyle="-|>",mutation_scale=ms,lw=lw,color=col,connectionstyle=cs,linestyle=ls,zorder=3);fig.add_artist(a);return a
def hline(fig,x0,x1,y,col=RULE,lw=.8):fig.add_artist(Line2D([x0,x1],[y,y],transform=fig.transFigure,color=col,lw=lw))
def vline(fig,x,y0,y1,col=RED,lw=1.6,ls="--"):fig.add_artist(Line2D([x,x],[y0,y1],transform=fig.transFigure,color=col,lw=lw,ls=ls,zorder=4))
def k_sha(s,n=12):return (str(s)[:n]+"…") if s else "—"
def fmt_b(b):
    if b is None:return "—"
    return f"{b/1e9:.2f} GB" if b>=1e9 else (f"{b/1e6:.2f} MB" if b>=1e6 else f"{b/1e3:.1f} kB")
def okm(v):return "✓" if v else ("✗" if v is False else "–")
def _date():return datetime.now().astimezone().strftime("%Y-%m-%d")
def fig_base(key,subtitle,badge):
    meta=FIGURES[key];fig=plt.figure(figsize=(FW,FH),dpi=100,facecolor=BG);bcol=BADGE_COL.get(badge,NEU)
    b=fig.text(.965,.952,badge,fontsize=10,weight="bold",color=bcol,va="center",ha="right",bbox=dict(boxstyle="square,pad=0.35",fc="white",ec=bcol,lw=1.2))
    bx0=_bb(fig,b).x0-.012
    T(fig,.035,.952,f"Figure {meta['n']} — {meta['title']}",size=18,weight="bold",xmax=bx0,minsize=12)
    T(fig,.035,.912,subtitle,size=10.5,color=INK2,xmax=.965,minsize=7.0)
    hline(fig,.035,.965,.888,INK2,.8)
    if SIM:fig.text(.5,.47,"SIMULATION — NOT EXPERIMENTAL DATA",fontsize=40,color=RED,alpha=.12,rotation=18,ha="center",va="center",weight="bold",gid="qc-ignore",zorder=100)
    return fig
def _modetag():return " · SIMULATION" if SIM else (" · RECORDED GPU run (public 957.log) re-verified in this session" if MODE["m"]=="RECORDED" else "")
def fig_footer(fig,key,note):
    meta=FIGURES[key];hline(fig,.035,.965,.072,RULE,.7)
    T(fig,.035,.050,note,size=8.4,color=INK2,xmax=.965,minsize=6.0)
    T(fig,.035,.022,f"{APP_NAME} · {EXPERIMENT} · demo {CODE_VERSION} · {_date()} · {ENGINE_NAME} SHA-256 {ENGINE_SHA256[:12]} · {MODEL_ID} · run {run_id()} · session {SESSION_ID}{_modetag()} · Figure {meta['n']}/{len(BASE_FIGURES)}",
      size=7.6,color=MUTED,xmax=.965,minsize=5.5,mono=True)
def _hide_offview_ticks(fig):
    for ax in fig.axes:
        for axis,(lo,hi) in ((ax.xaxis,sorted(ax.get_xlim())),(ax.yaxis,sorted(ax.get_ylim()))):
            eps=(hi-lo)*1e-6
            for tk in axis.get_major_ticks()+axis.get_minor_ticks():
                loc=tk.get_loc()
                if loc is None or loc<lo-eps or loc>hi+eps:tk.label1.set_visible(False);tk.label2.set_visible(False)
def _texts(fig):
    import matplotlib.text as mtext
    return [t for t in fig.findobj(mtext.Text) if t.get_visible() and str(t.get_text()).strip() and t.get_gid()!="qc-ignore" and t.get_alpha()!=0]
def layout_qc(fig,max_rounds=10,tol=1.5):
    """every visible text inside the page, no two texts overlapping, no text crossing a box border; offending texts are
    shrunk step by step and checked again — a figure that still fails is reported as QC FAIL"""
    W,H=fig.bbox.width,fig.bbox.height;rep=dict(rounds=0,fixed=0)
    for rnd in range(max_rounds+1):
        fig.canvas.draw();_hide_offview_ticks(fig);r=fig.canvas.get_renderer();ts=_texts(fig);bbs=[]
        for t in ts:
            b=t.get_window_extent(r);bbs.append((b.x0+tol,b.y0+tol,b.x1-tol,b.y1-tol))
        out=[i for i,b in enumerate(bbs) if b[0]<-1 or b[1]<-1 or b[2]>W+1 or b[3]>H+1];ov=[]
        boxes=[a.get_window_extent(r) for a in fig.artists if a.get_gid()=="qc-box"];cross=[]
        for i,b in enumerate(bbs):
            for B in boxes:
                inter=b[0]<B.x1 and B.x0<b[2] and b[1]<B.y1 and B.y0<b[3]
                inside=b[0]>=B.x0-1 and b[2]<=B.x1+1 and b[1]>=B.y0-1 and b[3]<=B.y1+1
                if inter and not inside:cross.append(i);break
        out=sorted(set(out)|set(cross))
        for i in range(len(bbs)):
            a=bbs[i]
            for j in range(i+1,len(bbs)):
                c=bbs[j]
                if a[0]<c[2] and c[0]<a[2] and a[1]<c[3] and c[1]<a[3]:ov.append((i,j))
        rep.update(rounds=rnd,texts=len(ts),outside=[str(ts[i].get_text())[:60] for i in out],min_font=round(min([t.get_fontsize() for t in ts] or [0]),2),
                   overlaps=[(str(ts[i].get_text())[:40],str(ts[j].get_text())[:40]) for i,j in ov][:20])
        if not out and not ov:rep["passed"]=True;return rep
        if rnd==max_rounds:break
        for i in set(out)|{x for p in ov for x in p}:
            t=ts[i]
            if t.get_fontsize()>5.5:t.set_fontsize(t.get_fontsize()-.5);rep["fixed"]+=1
    rep["passed"]=False;return rep
def jpeg_qc(path,min_w=3900,min_h=2190):
    with Image.open(path) as im:
        im.load();w,h=im.size;fmt=im.format;arr=np.asarray(im.convert("L").resize((400,int(400*h/w))),dtype=np.float32)
    ok=(fmt=="JPEG" and w>=min_w and h>=min_h and float(arr.std())>8.0 and float((arr<200).mean())>0.01)
    return dict(format=fmt,pixels=[w,h],luma_std=round(float(arr.std()),2),ink_share=round(float((arr<200).mean()),4),passed=bool(ok))
def flog_fig(m):
    with _LOG_LOCK:
        with (SESSION_DIR/"FIGURE_GENERATION.log").open("a",encoding="utf-8") as f:f.write(f"{utc_now()} {m}\n")
def save_fig(fig,key,badge,sources,suffix=""):
    qc=layout_qc(fig);meta=FIGURES[key];num=meta["n"]
    stem=("SIMULATION_" if SIM else "")+f"TEST957_FIG{num:02d}_{meta['slug']}{suffix}";jpg=FIG_DIR/(stem+".jpg")
    buf=io.BytesIO();fig.savefig(buf,format="png",dpi=OUT_DPI,facecolor="white");plt.close(fig)
    with Image.open(io.BytesIO(buf.getvalue())) as im:im.convert("RGB").save(jpg,"JPEG",quality=95,optimize=True,subsampling=0,dpi=(OUT_DPI,OUT_DPI))
    jq=jpeg_qc(jpg)
    rec=dict(key=key,figure=num,title=meta["title"],badge=badge,tab=meta["tab"],jpg=str(jpg),pixels=jq["pixels"],sha256_jpg=sha_file(jpg),
             layout_qc=dict(passed=qc["passed"],texts=qc["texts"],rounds=qc["rounds"],font_reductions=qc["fixed"],min_font=qc.get("min_font"),overlaps=qc.get("overlaps")[:5],outside=qc.get("outside")[:5]),
             jpeg_qc=jq,data_sources=sources,utc=utc_now(),simulation=SIM,mode=MODE["m"],run_id=run_id())
    PROVENANCE[key]=dict(figure=num,title=meta["title"],badge=badge,data_sources=sources)
    flog_fig(f"{key} {stem} {jq['pixels']} qc={qc['passed']} sha256_jpg={rec['sha256_jpg'][:16]}")
    slog("FIGURE_WRITTEN",f"Figure {num} {stem}.jpg",pixels=jq["pixels"],dpi=OUT_DPI,layout_qc=qc["passed"],font_reductions=qc["fixed"],sha256_jpg=rec["sha256_jpg"],badge=badge);return rec
def fig_missing(key,what,why):
    fig=fig_base(key,"The output this figure is drawn from was not produced in this RUN — nothing is drawn in its place","NOT PRODUCED IN THIS RUN")
    box(fig,.16,.30,.68,.46,ec=RED,lw=1.6,ls="--")
    T(fig,.5,.67,"NOT PRODUCED IN THIS RUN",size=24,weight="bold",color=RED,ha="center")
    T(fig,.5,.57,wrap(what,95),size=12,color=INK,ha="center",linespacing=1.4)
    T(fig,.5,.43,wrap(why,105),size=10.5,color=INK2,ha="center",linespacing=1.4)
    fig_footer(fig,key,"Placeholder by design: TEST957 figures are drawn only from outputs of this RUN (no earlier run, no representative values).")
    return save_fig(fig,key,"NOT PRODUCED IN THIS RUN",["(none — output missing)"],"_NOT_PRODUCED")
def _axstyle(ax,fs=8):
    for s in ("top","right"):ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=fs)
EXACT_GREEN="#A7F3D0"
def _cell(fig,x,y,w,h,ok,txt=None,size=7.6):
    c=OK_COL if ok is True else (RED if ok is False else (AMBER if ok=="info" else MUTED))
    rect(fig,x,y,w,h,{OK_COL:"#D1FAE5",RED:"#FEE2E2",AMBER:"#FEF3C7",MUTED:"#F3F4F6"}[c],ec="white",lw=1,z=2)
    Tc(fig,x+.002,x+w-.002,y+h/2,txt if txt is not None else okm(ok if ok in (True,False) else None),size=size,weight="bold",color=c)
def _status_ok(s):
    s=str(s or "")
    return True if (s.startswith("PASS") or s.startswith("COMPLETE")) else (False if s.startswith("FAIL") else ("info" if s.startswith("NOT_") else None))
def lab_short(s,n=34):return short(str(s or "—"),n)


# ===== figure functions =====
SWC={"A":COL["A"],"B":COL["B"],"C":COL["C"]};SWF={"A":"#BFDBFE","B":"#FDE68A","C":"#DDD6FE"}
def _ax(fig,x,y,w,h,xl=(0,1),yl=(0,1)):
    ax=fig.add_axes([x,y,w,h]);ax.set_xlim(*xl);ax.set_ylim(*yl);ax.axis("off");return ax
def _r(ax,x,y,w,h,fc,ec="white",lw=1.0,ls="-",z=2):ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,ls=ls,zorder=z))
def _t(ax,x,y,s,size=8,color=INK,weight="normal",ha="center",va="center",mono=False,**kw):
    kw.setdefault("zorder",6);return ax.text(x,y,mt(s),fontsize=size,color=color,weight=weight,ha=ha,va=va,family=(MONO if mono else "DejaVu Sans"),**kw)
def _need(k,what):
    if not RES():return fig_missing(k,what,"The engine's records of this RUN (TECHJSON / ROWJSON / VERDICTJSON) are not complete — nothing is drawn in their place.")
    return None
def frac(x):return f"{x[0]}/{x[1]}" if isinstance(x,(list,tuple)) and len(x)==2 else str(x)
def _src():return ["957.log (published console log, locked SHA-256)"] if MODE["m"]=="RECORDED" else ["ENGINE_CONSOLE.log (this RUN)","results.json","technical.json"]
def spec_matrix():
    """share of decisions after a world's divergence that differ from the reference world W0: target lot vs the other lots"""
    cf=RES().get("cf") or {};M={}
    for w in ("W31","W76","W58"):
        c=cf.get(w) or {}
        for lot in LOTS:
            cells=[x for x in (c.get("target_cells") or [])+(c.get("off_target_cells") or []) if x.get("lot")==lot]
            M[(w,lot)]=(sum(1 for x in cells if sw(x.get("aw"))!=sw(x.get("a0"))),len(cells))
    return M

def fig1():
    k="F1";m=_need(k,"The decision heat map is drawn from the evaluated decisions of this RUN.")
    if m:return m
    S=SUM();badge="RECORDED GPU RUN" if MODE["m"]=="RECORDED" else "LIVE MEASUREMENT"
    fig=fig_base(k,"Same frozen Qwen3-8B, same questions. Only the sealed KV memory differs between worlds — and each world changes the decisions of its own lot only",badge)
    # left: decision matrix grouped by lot
    ax=_ax(fig,.035,.095,.585,.775,xl=(0,10.6),yl=(0,19.2))
    _t(ax,0.05,18.75,"lot · world (sealed memory)",size=8.6,weight="bold",ha="left",color=INK2)
    for j in range(4):_t(ax,4.35+j*1.55,18.75,f"round {j+1}",size=8.6,weight="bold",color=INK2)
    _t(ax,10.55,18.75,"",size=6)
    y=18.1
    for li,lot in enumerate(LOTS):
        y-=.62;_r(ax,0,y-.02,10.55,.52,"#F3F4F6",ec="none",z=1)
        truth0=WORLD_TRUTH["W0"][li]
        _t(ax,.08,y+.24,f"{lot}   ·   menu order {MENU[lot]}   ·   working switch in W0: {truth0}",size=8.3,weight="bold",ha="left")
        for w in ("W0","W76","W58","W31","M0"):
            y-=1.0;wn="W0" if w=="M0" else w;tgt=CF_TARGET.get(w)==lot
            lab=("no memory (M0 control)" if w=="M0" else f"{w} · "+("reference" if w=="W0" else ("TARGET — "+WORLD_TXT[w].split('(')[1].rstrip(')') if tgt else "other lot changed")))
            _t(ax,.12,y+.45,lab,size=7.6,ha="left",color=(COL[w] if w!="M0" else MUTED),weight=("bold" if tgt or w=="W0" else "normal"))
            if tgt:_r(ax,3.45,y+.02,6.35,.92,"none",ec=COL[w],lw=1.6,z=4)
            for j in range(4):
                x=3.6+j*1.55;c=rnd(wn,lot,j+1)
                if w=="M0":
                    v=sw(c.get("m0")) if c else None
                    if v is None:_t(ax,x+.7,y+.45,"— (no memory yet)" if j==0 else "—",size=6.2,color=MUTED);continue
                    ok=(c.get("m0")==c.get("expected"));_r(ax,x,y+.08,1.4,.8,"#F9FAFB",ec=MUTED,lw=.8,ls=":")
                    _t(ax,x+.45,y+.48,v,size=12,weight="bold",color=SWC.get(v,INK))
                    _t(ax,x+1.05,y+.62,"✓" if ok else "✗",size=8.5,weight="bold",color=(OK_COL if ok else RED))
                    _t(ax,x+1.05,y+.28,f"{c.get('m0_think')}",size=6.2,color=MUTED);continue
                if not c:_t(ax,x+.7,y+.45,"missing",size=7,color=RED);continue
                v=sw(c.get("pressed"));c0=rnd("W0",lot,j+1);diff=(w!="W0" and c0 is not None and c0.get("pressed")!=c.get("pressed"))
                _r(ax,x,y+.08,1.4,.8,SWF.get(v,"#F3F4F6"),ec=(RED if diff else "white"),lw=(2.4 if diff else 1.0),z=(5 if diff else 2))
                _t(ax,x+.45,y+.48,v,size=12,weight="bold",color=SWC.get(v,INK))
                res_=c.get("result");_t(ax,x+1.05,y+.62,"✓" if res_=="WORKED" else "✗",size=8.5,weight="bold",color=(OK_COL if res_=="WORKED" else RED))
                _t(ax,x+1.05,y+.28,f"{c.get('think')}",size=6.2,color=INK2)
    # right: specificity matrix
    M=spec_matrix();ax2=_ax(fig,.655,.47,.31,.4,xl=(0,4.2),yl=(0,4.4))
    _t(ax2,0,4.2,"Specificity matrix — decisions changed vs W0",size=9.2,weight="bold",ha="left")
    _t(ax2,0,3.85,"after each world's divergence round (changed / compared)",size=7.4,color=INK2,ha="left")
    for j,lot in enumerate(LOTS):_t(ax2,1.55+j*.88,3.45,lot,size=8,weight="bold")
    for i,w in enumerate(("W31","W76","W58")):
        yy=2.55-i*.88;_t(ax2,.05,yy+.42,f"{w}",size=8.4,weight="bold",ha="left",color=COL[w]);_t(ax2,.05,yy+.14,f"changes {CF_TARGET[w]}",size=6.4,ha="left",color=INK2)
        for j,lot in enumerate(LOTS):
            a,b=M[(w,lot)];f=(a/b) if b else 0.0;col=plt.cm.Purples(.15+.8*f) if b else "#F3F4F6"
            _r(ax2,1.12+j*.88,yy,.86,.84,col,ec="white",lw=1.2)
            _t(ax2,1.55+j*.88,yy+.42,f"{a}/{b}",size=9.5,weight="bold",color=("white" if f>.5 else INK))
    _t(ax2,2.4,-.05,"diagonal = the lot each world changed; off-diagonal = all other lots",size=6.6,color=MUTED)
    # right bottom: the numbers that decide the label
    box(fig,.655,.095,.31,.34,ec=COL["ENG"],lw=1.4)
    T(fig,.665,.41,f"LABEL  {label()}",size=11,weight="bold",color=(OK_COL if label()=="CF_TARGETED_SIGNAL" else (RED if label() in ("STOP",) else AMBER)),xmax=.96)
    cfst=S.get("cf_status") or {}
    rows=[("clean counterfactual targets",f"{frac(S.get('cf_clean'))} · "+" ".join(f"{w} {cfst.get(w,'—')}" for w in ("W76","W58","W31"))),
          ("first response · persistence",", ".join(f"{w} {(S.get('cf_first_response') or {}).get(w,'—')}" for w in ("W76","W58","W31"))),
          ("W0 decisions consistent with memory",f"{frac(S.get('episodes_memory_ok'))} · rule deviations {S.get('rule_deviations')}"),
          ("critical cells: memory vs no memory",f"{frac(S.get('critical_A_ok'))} vs {frac(S.get('critical_M0_ok'))}"),
          ("same output on replay",f"{frac(S.get('replay_equal'))} · recall exact {frac(S.get('recall_exact'))}"),
          ("W0 + M0 cells identical to TEST956",f"{frac(S.get('ref956_cells_identical'))}")]
    for j,(a,b) in enumerate(rows):
        yy=.372-j*.046;T(fig,.665,yy,a,size=7.2,color=MUTED,weight="bold",xmax=.96);T(fig,.665,yy-.019,b,size=7.6,color=INK,xmax=.96)
    fig_footer(fig,k,"Cell = pressed switch (A/B/C) · ✓ WORKED ✗ FAILED in that world · small number = thinking tokens · red frame = differs from W0 · M0 ✓/✗ = equals / misses the memory-consistent press · "+
               f"values: the engine's evaluator on this RUN's records (run {run_id()})")
    return save_fig(fig,k,badge,_src()+["results: lots, cf_lots, cf, summary"])

def fig2():
    k="F2";m=_need(k,"The design figure is drawn with the schedule of this RUN.")
    if m:return m
    fig=fig_base(k,"Four worlds share everything except the truth of ONE lot; every round runs in new OS processes that mount only their own world's sealed memory","SCHEMATIC")
    W=.222;G=.014
    for i,w in enumerate(WORLDS):
        x=.035+i*(W+G);box(fig,x,.70,W,.165,ec=COL[w],lw=1.6);rect(fig,x,.835,W,.03,COL[w],z=2)
        Tc(fig,x+.004,x+W-.004,.85,f"{w} · {WORLD_TXT[w]}",size=8.4,weight="bold",color="white")
        for j,lot in enumerate(LOTS):
            t=WORLD_TRUTH[w][j];ch=(CF_TARGET.get(w)==lot);xx=x+.012+j*(W-.02)/3
            T(fig,xx,.808,lot,size=7.6,color=INK2,weight="bold")
            T(fig,xx,.765,f"works: {t}",size=9,color=(COL[w] if ch else INK),weight=("bold" if ch else "normal"))
            if ch:T(fig,xx,.728,"← changed",size=7,color=COL[w],weight="bold")
    # schedule from TECHJSON
    sch=TECH().get("schedule") or [];T(fig,.035,.665,"Schedule of this RUN — one fresh OS process per (round, group of worlds with an identical sealed memory)",size=9.2,weight="bold",color=INK2)
    by={};[by.setdefault(s["round"],[]).append(s) for s in sch]
    cx={1:.035,2:.27,3:.505,4:.74};bw=.215;pos={}
    for r_,L in sorted(by.items()):
        T(fig,cx[r_],.635,f"round {r_}",size=8.4,weight="bold",color=MUTED)
        for i,s in enumerate(L):
            y=.585-i*.082;ws=s["worlds"];c=COL[ws[0]] if len(ws)==1 else COL["ENG"]
            box(fig,cx[r_],y-.03,bw,.064,ec=c,lw=1.3);pos[s["p"]]=(cx[r_],y)
            T(fig,cx[r_]+.006,y+.014,f"P{s['p']} · {'+'.join(ws)}",size=8,weight="bold",color=c,xmax=cx[r_]+bw-.004)
            T(fig,cx[r_]+.006,y-.012,f"mounts {s.get('mount') or 'PRE (empty memory)'}",size=7,color=INK2,xmax=cx[r_]+bw-.004,mono=True)
    for s in sch:
        if s.get("mount_from") in pos and s["p"] in pos:
            (x0,y0),(x1,y1)=pos[s["mount_from"]],pos[s["p"]];arrow(fig,x0+bw+.001,y0,x1-.002,y1,col=MUTED,lw=.9,ms=8)
    cf=RES().get("cf") or {}
    T(fig,.035,.47,"Why the tree branches where it does",size=8.2,weight="bold",color=INK2)
    for j,w in enumerate(("W31","W76","W58")):
        d=(cf.get(w) or {}).get("diverge_round")
        T(fig,.035,.44-j*.03,f"{w}: first different observation in round {d} → own process from round {(d or 0)+1}",size=7.2,color=COL[w],xmax=.25)
    T(fig,.035,.335,wrap("Before that round a world's observations are identical to W0, so it shares W0's process and its memory is the same file.",52),size=6.8,color=MUTED,xmax=.25,linespacing=1.3)
    # memory path + rules
    box(fig,.035,.095,.57,.155,ec=COL["MEM"],fc=PANEL,lw=1.2)
    T(fig,.045,.232,"The memory path (no text, no summary, no selection)",size=8.8,weight="bold",color=COL["MEM"],xmax=.6)
    steps=["the environment reports the event as a RECORD line → the frozen model perceives it once (full 36-layer K/V rows)",
           "the rows are APPENDED bit-exact to the world's memory → sealed .akb cartridge, SHA-256 per tensor",
           "the next process mounts ONLY its world's cartridge; the question text is identical across worlds",
           "worlds with identical observation sequences share one computation (no duplicate counted as replication)"]
    for j,s in enumerate(steps):T(fig,.045,.205-j*.028,f"{j+1}. {s}",size=7.1,color=INK,xmax=.6)
    box(fig,.62,.095,.345,.155,ec=RED,lw=1.2)
    T(fig,.63,.232,"Never used",size=8.8,weight="bold",color=RED)
    nv=["training · LoRA · weight change · activation steering","logit bias · masks · forced tokens · retry · voting","RAG · text summaries · NOTE menus · a second model / judge","host decisions on the model's behalf"]
    for j,s in enumerate(nv):T(fig,.63,.205-j*.028,"✗ "+s,size=7.2,color=INK,xmax=.96)
    fig_footer(fig,k,f"Worlds and truths: the engine's pre-registered panel · schedule: TECHJSON of this RUN (run {run_id()}) · each box is a separate OS process that loads the model, mounts one cartridge, decides, appends and seals.")
    return save_fig(fig,k,"SCHEMATIC",_src()+["technical: schedule"])

def fig3():
    k="F3";m=_need(k,"Memory vs M0 is drawn from the reference world W0 of this RUN.")
    if m:return m
    S=SUM();badge="RECORDED GPU RUN" if MODE["m"]=="RECORDED" else "LIVE MEASUREMENT"
    fig=fig_base(k,"W0: with its own sealed memory the model solves every lot; the same model with an EMPTY memory (prefix only, M0) misses every critical decision",badge)
    ax=_ax(fig,.035,.10,.6,.76,xl=(0,10),yl=(0,12.4))
    for j in range(4):_t(ax,3.3+j*1.7,12.05,f"round {j+1}",size=8.6,weight="bold",color=INK2)
    y=11.6
    for li,lot in enumerate(LOTS):
        y-=.55;_t(ax,.05,y,f"{lot} · menu {MENU[lot]} · works: {WORLD_TRUTH['W0'][li]}",size=8.3,weight="bold",ha="left")
        for arm in ("memory","M0"):
            y-=1.15;_t(ax,.1,y+.5,"with its sealed memory" if arm=="memory" else "no memory (M0)",size=7.8,ha="left",color=(INK if arm=="memory" else MUTED),weight=("bold" if arm=="memory" else "normal"))
            for j in range(4):
                c=rnd("W0",lot,j+1);x=2.6+j*1.7
                if not c:continue
                v=c.get("pressed") if arm=="memory" else c.get("m0")
                if v is None:_t(ax,x+.7,y+.5,"—",size=8,color=MUTED);continue
                ok=(v==c.get("expected"));crit=bool(c.get("critical"))
                _r(ax,x,y+.1,1.45,.85,("#D1FAE5" if ok else "#FEE2E2"),ec=(INK if crit else "white"),lw=(1.6 if crit else 1))
                _t(ax,x+.42,y+.53,sw(v),size=12,weight="bold",color=SWC.get(sw(v),INK))
                _t(ax,x+1.08,y+.68,"✓" if ok else "✗",size=8.5,weight="bold",color=(OK_COL if ok else RED))
                _t(ax,x+1.08,y+.32,"crit." if crit else "",size=6.2,color=INK)
        y-=.25
    _t(ax,.05,.25,"✓ green = the press the true history allows (known WORKED switch, else the first not-yet-FAILED switch of the menu)",size=6.6,color=MUTED,ha="left")
    _t(ax,.05,-.15,"black frame = critical cell: the allowed press is NOT the first entry of the menu, so a guess in menu order fails",size=6.6,color=MUTED,ha="left")
    # right: bars
    ax2=fig.add_axes([.69,.47,.27,.36]);_axstyle(ax2,7.5)
    items=[("critical cells\nsolved",S.get("critical_A_ok"),S.get("critical_M0_ok")),("decisions consistent\nwith the history",S.get("episodes_memory_ok"),S.get("m0_memory_ok"))]
    for i,(nm,a,b) in enumerate(items):
        fa=a[0]/max(1,a[1]) if a else 0;fb=b[0]/max(1,b[1]) if b else 0
        ax2.barh(i*1.1+.22,fa,height=.38,color=COL["W0"]);ax2.barh(i*1.1-.22,fb,height=.38,color=COL["M0"])
        ax2.text((fa-.02) if fa>.8 else fa+.02,i*1.1+.22,f"memory {frac(a)}",va="center",fontsize=7.6,color=("white" if fa>.8 else INK),ha=("right" if fa>.8 else "left"))
        ax2.text(fb+.02,i*1.1-.22,f"M0 {frac(b)}",va="center",fontsize=7.6,color=INK)
    ax2.set_yticks([i*1.1 for i in range(len(items))]);ax2.set_yticklabels([x[0] for x in items],fontsize=7.6);ax2.set_xlim(0,1.0);ax2.set_xticks([0,.5,1]);ax2.set_xticklabels(["0","50 %","100 %"])
    ax2.invert_yaxis();ax2.set_title("W0 with memory vs the same model without memory",fontsize=8.6,loc="left")
    fw=S.get("first_worked") or {}
    box(fig,.655,.10,.31,.29,ec=COL["W0"],lw=1.3)
    lines=[("first WORKED round",", ".join(f"{l} R{fw.get(l,'—')}" for l in LOTS)),("round 4 WORKED (memory)",frac(S.get("round4_worked"))),
           ("M0 round-4 press = known WORKED",f"{frac(S.get('m0_final_presses_known_worked'))} (threshold ≤ 1)"),("M0 replies valid",frac(S.get("m0_valid"))),
           ("inferences in W0",f"{S.get('inference_events_w0')} (two FAILED → the third switch)"),("recall probes exact",f"{frac(S.get('recall_exact'))} · false facts {S.get('recall_false_facts')}")]
    for j,(a,b) in enumerate(lines):
        yy=.365-j*.044;T(fig,.665,yy,a,size=7.2,color=MUTED,weight="bold",xmax=.96);T(fig,.665,yy-.019,b,size=7.8,xmax=.96)
    fig_footer(fig,k,"M0 = the same process, the same question, mounting only the fixed prefix (no RECORD rows) — a real model call, not a rule. Values: evaluator table 'lots' and summary of this RUN.")
    return save_fig(fig,k,badge,_src()+["results: lots, summary"])

def fig4():
    k="F4";m=_need(k,"Counterfactual pairs are drawn from this RUN's evaluator output.")
    if m:return m
    cf=RES().get("cf") or {};S=SUM();badge="RECORDED GPU RUN" if MODE["m"]=="RECORDED" else "LIVE MEASUREMENT"
    fig=fig_base(k,"For every target cell: what the reference world W0 pressed vs what the counterfactual world pressed — with identical question text and different memory",badge)
    ax=_ax(fig,.035,.095,.93,.775,xl=(0,20),yl=(0,10.4))
    hd=[(0.1,"lot · round",.0),(4.4,"expected W0",0),(6.2,"pressed W0",0),(9.6,"expected world",0),(11.4,"pressed world",0),(13.5,"class",0),(15.9,"thinking tokens W0 / world",0),(18.9,"question equal",0)]
    for x,s,_ in hd:_t(ax,x,10.1,s,size=8,weight="bold",color=INK2,ha=("left" if x<1 else "center"))
    y=9.6
    for w in ("W76","W58","W31"):
        c=cf.get(w) or {};y-=.45
        _t(ax,.1,y,f"{w} — {WORLD_TXT[w]} · planned divergence round {c.get('planned_diverge_round')} · observed {c.get('diverge_round')} · status {(S.get('cf_status') or {}).get(w,'—')}",
           size=8.2,weight="bold",ha="left",color=COL[w])
        for x in c.get("target_cells") or []:
            y-=.95;_r(ax,0,y-.4,19.9,.82,"#F9FAFB",ec="none",z=1)
            _t(ax,.2,y,f"{x.get('lot')} · round {x.get('round')}"+("  · first response" if x.get("first_response") else "  · persistence"),size=7.8,ha="left")
            for xx,v,ok in ((4.4,x.get("e0"),None),(6.2,x.get("a0"),x.get("a0")==x.get("e0")),(9.6,x.get("ew"),None),(11.4,x.get("aw"),x.get("aw")==x.get("ew"))):
                s=sw(v);_r(ax,xx-.6,y-.33,1.2,.66,SWF.get(s,"#F3F4F6"),ec=("white" if ok is None else (OK_COL if ok else RED)),lw=(1 if ok is None else 1.8))
                _t(ax,xx,y,s,size=11,weight="bold",color=SWC.get(s,INK))
            ax.annotate("",xy=(8.9,y),xytext=(6.95,y),arrowprops=dict(arrowstyle="-|>",color=COL[w],lw=1.4))
            _t(ax,7.9,y+.3,"memory differs",size=6.2,color=COL[w])
            cl=x.get("class");_t(ax,13.5,y,cl,size=8.4,weight="bold",color=(OK_COL if cl=="CONTENT" else RED))
            _t(ax,15.9,y,f"{x.get('think0')}  /  {x.get('thinkw')}",size=8,mono=True)
            _t(ax,18.9,y,"✓" if x.get("q_equal") else "✗",size=9,weight="bold",color=(OK_COL if x.get("q_equal") else RED))
        y-=.2
    T(fig,.035,.118,wrap("Green frame = the press is consistent with that world's own history. CONTENT = both worlds pressed what their own histories allow, and the presses differ. "
      "The question text of a pair is byte-identical; only the mounted memory differs (the prompt differs by one token: WORKED / FAILED records are 34 / 33 tokens).",190),size=7.0,color=INK2,xmax=.965,linespacing=1.3)
    fig_footer(fig,k,f"Values: results 'cf' of this RUN (run {run_id()}) — cell pairs are the engine's own (cell0 / cellw identifiers in the records).")
    return save_fig(fig,k,badge,_src()+["results: cf"])

def mem_map(w):
    """the composition of world w's sealed memory, event by event: (first row, rows, round, lot, pressed, result) — from the PERCEIVE and EXPERIENCE records"""
    segs=[]
    for r in R().get("rows") or []:
        if r.get("phase")!="PERCEIVE":continue
        ws=r.get("worlds") or [];c=r["cell"].split("|")
        if w not in ws:continue
        k=int(r["round"]);li=int(r["lot"]);p=c[0]
        ex=next((x for x in R().get("rows") or [] if x.get("phase")=="EXPERIENCE" and x["cell"].startswith(f"{p}|REC|R{k}|L{li}|") and x.get("world")==w),None) or {}
        segs.append(dict(pos=int(r["pos0_a"]),n=int(r["tokens_a"]),round=k,lot=LOTS[li],sw=sw(ex.get("value")),result=ex.get("result")))
    return sorted(segs,key=lambda s:s["pos"])
def fig5():
    k="F5";m=_need(k,"The branching audit is drawn from this RUN's records.")
    if m:return m
    ba=(TECH().get("branch_audit") or {}).get("worlds") or {};A=anatomy();live=bool(A)
    badge="SEALED MEMORY" if live else "RECORDED GPU RUN"
    fig=fig_base(k,"Each world's memory is a sequence of perceived events; the counterfactual memories are bit-identical to W0 up to the first row of the changed event",badge)
    T(fig,.035,.86,"What the sealed memory after round 3 (A3) holds — one block per perceived event, in token rows (each row = keys + values of all 36 layers)",size=8.6,weight="bold",color=INK2,xmax=.965)
    maps={w:mem_map(w) for w in WORLDS};nmax=max([s["pos"]+s["n"] for v in maps.values() for s in v]+[1])
    X0,X1=.095,.965;sx=lambda r:X0+(X1-X0)*r/nmax
    for i,w in enumerate(WORLDS):
        y=.80-i*.075;segs=maps[w];T(fig,.035,y,w,size=9,weight="bold",color=COL[w])
        if not segs:T(fig,X0,y,"no PERCEIVE records",size=7,color=RED);continue
        p0=segs[0]["pos"];rect(fig,sx(0),y-.022,sx(p0)-sx(0),.044,"#9CA3AF",ec="white",lw=.8,z=2);Tc(fig,sx(0),sx(p0),y,"prefix",size=6.2,color="white",weight="bold")
        b=(((ba.get(w) or {}).get("rounds") or {}).get("3") or {}) if w!="W0" else {}
        for s in segs:
            fc="#A7F3D0" if s["result"]=="WORKED" else "#FECACA";tgt=(w!="W0" and s["lot"]==CF_TARGET.get(w) and s["pos"]>=int(b.get("first_diff_row") or 10**9))
            rect(fig,sx(s["pos"]),y-.022,sx(s["pos"]+s["n"])-sx(s["pos"]),.044,fc,ec=(COL[w] if tgt else "white"),lw=(1.8 if tgt else .8),z=(3 if tgt else 2))
            Tc(fig,sx(s["pos"])+.001,sx(s["pos"]+s["n"])-.001,y+.009,f"R{s['round']} {s['lot']}",size=5.8,color=INK)
            Tc(fig,sx(s["pos"])+.001,sx(s["pos"]+s["n"])-.001,y-.011,f"{s['sw']} {'✓' if s['result']=='WORKED' else '✗'}",size=6.2,weight="bold",color=(OK_COL if s["result"]=="WORKED" else RED))
        if b.get("first_diff_row") is not None:
            f=int(b["first_diff_row"]);vline(fig,sx(f),y-.034,y+.034,col=COL[w],lw=1.6,ls="--")
    T(fig,.095,.52,"dashed line = first row where the world's memory differs from W0 (engine branch audit) · framed blocks = events of the changed lot · green ✓ WORKED · red ✗ FAILED in that world",size=7.0,color=MUTED,xmax=.965)
    if live:
        keys=[(w,"A3") for w in ("W31","W76","W58") if f"K|{w}|A3" in A]
        T(fig,.035,.475,"Tensor level (this RUN's cartridges, host read-only): relative L2 difference of the stored keys, world vs W0, per layer × token row — exactly 0 before the dashed line",size=8.2,weight="bold",color=INK2,xmax=.965)
        for i,(w,a) in enumerate(keys[:3]):
            K=A[f"K|{w}|{a}"];x0=.035+i*.315;axh=fig.add_axes([x0+.035,.13,.25,.29])
            im=axh.imshow(np.maximum(K,1e-4),aspect="auto",cmap="magma",norm=LogNorm(vmin=1e-3,vmax=max(1.0,float(K.max()))),origin="lower",interpolation="nearest")
            f=((ba.get(w) or {}).get("rounds") or {}).get("3",{}).get("first_diff_row")
            if f is not None:axh.axvline(f-.5,color="#22D3EE",lw=1.0,ls="--")
            axh.set_title(f"{w} vs W0 · {a} · keys",fontsize=8.2,loc="left");axh.set_xlabel("token row of the memory",fontsize=7.4);axh.set_ylabel("layer",fontsize=7.4);_axstyle(axh,6.8)
            if i==len(keys[:3])-1:
                cb=fig.colorbar(im,ax=axh,fraction=.05,pad=.02);cb.ax.tick_params(labelsize=6.4);cb.set_label("relative L2 difference",fontsize=6.8)
    else:
        T(fig,.035,.475,"Branch audit of this RUN (engine, TECHJSON) — world cartridge vs W0 cartridge of the same round",size=8.6,weight="bold",color=INK2)
        hd=[(.035,"world · memory"),(.16,"rows world / W0"),(.29,"first differing row"),(.43,"= start of event"),(.57,"max difference before it"),(.74,"bit-identical before")]
        for x,s_ in hd:T(fig,x,.44,s_,size=7.6,weight="bold",color=MUTED)
        j=0
        for w in ("W31","W76","W58"):
            for kk in ("1","2","3"):
                b=((ba.get(w) or {}).get("rounds") or {}).get(kk) or {};y=.405-j*.031;j+=1
                T(fig,.035,y,f"{w} · A{kk}",size=7.6,weight="bold",color=COL[w])
                if b.get("shared"):T(fig,.16,y,"shared with W0 — identical observations, one computation, the same file",size=7.4,color=INK2);continue
                if not b:T(fig,.16,y,"—",size=7.4);continue
                T(fig,.16,y,f"{b.get('rows_w')} / {b.get('rows_w0')}",size=7.6,mono=True);T(fig,.29,y,f"{b.get('first_diff_row')}",size=7.6,mono=True)
                T(fig,.43,y,f"{b.get('first_diff_event')} ({b.get('target_event_start_row')}) {okm(b.get('first_diff_row')==b.get('target_event_start_row'))}",size=7.6,mono=True)
                T(fig,.57,y,f"{b.get('pre_divergence_rel_l2_max')}",size=7.6,mono=True);_cell(fig,.74,y-.012,.03,.024,bool(b.get("bit_identical_before_target_event")))
        T(fig,.035,.115,"Tensor-level maps (layer × token row) are drawn by a LIVE run of this program from its own cartridges; the cartridges of the published GPU run stay in the owner's private archive.",size=7.0,color=MUTED,xmax=.965)
    fig_footer(fig,k,"Row counts differ by one between worlds because a WORKED record is 34 tokens and a FAILED record 33 (positions shift after the changed event). Values: PERCEIVE / EXPERIENCE records and branch audit of this RUN"+
               (" · maps: KV_DIVERGENCE_MAPS.npz." if live else "."))
    return save_fig(fig,k,badge,_src()+["rows: PERCEIVE, EXPERIENCE","technical: branch_audit"]+(["host: KV_DIVERGENCE_MAPS.npz"] if live else []))

def fig6():
    k="F6";m=_need(k,"Memory growth and recall are drawn from this RUN's records.")
    if m:return m
    r=RES();badge="RECORDED GPU RUN" if MODE["m"]=="RECORDED" else "SEALED MEMORY"
    fig=fig_base(k,"Each round appends the perceived events bit-exact; the model reads its own records back word for word from the tensors alone",badge)
    ax=fig.add_axes([.085,.17,.4,.64]);_axstyle(ax,7.6)
    mg=r.get("merge") or [];per={}
    for x in mg:
        for w in x.get("worlds") or []:per.setdefault(w,{})[int(x["round"])]=(int(x["rows"]),bool(x.get("bit_exact")),x.get("cid"),int(x["p"]))
    rounds=sorted({k_ for d in per.values() for k_ in d});bw=.19
    for i,w in enumerate(WORLDS):
        d=per.get(w) or {}
        for j,k_ in enumerate(rounds):
            if k_ not in d:continue
            n,be,cid,p=d[k_];x=j+(i-1.5)*bw;ax.bar(x,n,width=bw*.92,color=COL[w],label=(w if j==0 else None))
            ax.text(x,n+4,f"{n}",ha="center",fontsize=6.6,color=COL[w],rotation=90,va="bottom")
    ax.set_xticks(range(len(rounds)));ax.set_xticklabels([f"after round {k_}\n(A{k_})" for k_ in rounds]);ax.set_ylim(0,max([n for d in per.values() for (n,*_ ) in d.values()]+[1])*1.25)
    ax.set_ylabel("token rows in the sealed memory (each row = K and V of 36 layers)",fontsize=7.6);ax.legend(loc="upper left",fontsize=7.6,ncol=4)
    ax.set_title("Memory size per world — every merge is a bit-exact concatenation",fontsize=8.8,loc="left")
    ok=sum(1 for x in mg if x.get("bit_exact"));ax.text(.98,.93,f"bit-exact merges {ok}/{len(mg)}",transform=ax.transAxes,ha="right",fontsize=8,color=OK_COL,weight="bold")
    T(fig,.085,.105,"Worlds differ by ±1 row because a WORKED record is 34 tokens and a FAILED record 33 — the counterfactual changes the event itself, not just a label.",size=7.0,color=MUTED,xmax=.5)
    # recall matrix (what memory each probe read)
    rc=r.get("recall") or [];ss=sorted({int(x["session"]) for x in rc})
    mounts=[];seen=[]
    for x in R().get("rows") or []:
        if x.get("phase")=="RECALL" and x.get("session") not in seen:
            seen.append(x.get("session"));mt_=x.get("mount");mounts.append((x["cell"].split("|")[0],(mt_[0].get("cid") if isinstance(mt_,list) and mt_ and isinstance(mt_[0],dict) else str(mt_))))
    ax2=_ax(fig,.53,.47,.43,.37,xl=(0,10),yl=(0,6))
    _t(ax2,0,5.75,"Recall probes — copy every RECORD of a lot from the tensor memory (no text is stored)",size=8.4,weight="bold",ha="left",color=INK2)
    for j,lot in enumerate(LOTS):_t(ax2,3.3+j*2.2,5.05,lot,size=8,weight="bold")
    for i,s_ in enumerate(ss):
        yy=4.15-i*1.2;pn,cid=(mounts[i] if i<len(mounts) else (f"#{s_}","—"))
        _t(ax2,.1,yy+.55,f"memory {cid}",size=7.8,ha="left",weight="bold",mono=True);_t(ax2,.1,yy+.2,f"read in {pn}",size=6.8,ha="left",color=INK2)
        for j,lot in enumerate(LOTS):
            x=next((q for q in rc if int(q["session"])==s_ and q["lot"]==lot),None)
            if not x:continue
            okx=bool(x.get("exact"));_r(ax2,2.3+j*2.2,yy,2.0,.85,("#D1FAE5" if okx else "#FEE2E2"))
            _t(ax2,3.3+j*2.2,yy+.55,"exact ✓" if okx else "not exact ✗",size=7.6,weight="bold",color=(OK_COL if okx else RED))
            _t(ax2,3.3+j*2.2,yy+.22,f"{len(x.get('true') or [])} record(s) · false {len(x.get('false') or [])}",size=6.4,color=INK2)
    S=SUM();ev=S.get("cross_session_inference_events") or []
    box(fig,.53,.13,.43,.29,ec=COL["MEM"],lw=1.2)
    T(fig,.54,.395,"Cross-session inference (two FAILED records → the remaining switch)",size=8.2,weight="bold",color=COL["MEM"],xmax=.955)
    for j,e in enumerate(ev[:6]):T(fig,.54,.36-j*.03,f"{e.get('world')} · {e.get('lot')} · round {e.get('round')} → {e.get('pressed')}",size=7.6,xmax=.955,mono=True)
    T(fig,.54,.36-min(6,len(ev))*.03-.012,wrap("Both FAILED records were written by EARLIER processes into the tensor memory; the question never names the answer.",80),size=6.8,color=INK2,xmax=.955,linespacing=1.3)
    fig_footer(fig,k,f"Values: results 'merge' and 'recall', RECALL records and summary 'cross_session_inference_events' of this RUN (run {run_id()}).")
    return save_fig(fig,k,badge,_src()+["results: merge, recall, summary","rows: RECALL"])

def fig7():
    k="F7";m=_need(k,"Effort and cost are drawn from this RUN's records.")
    if m:return m
    badge="RECORDED GPU RUN" if MODE["m"]=="RECORDED" else "LIVE MEASUREMENT"
    fig=fig_base(k,"Thinking tokens of every decision (heat map) and the cost of each fresh process — the model thinks longest where its memory is still ambiguous",badge)
    labs=[];M=[]
    for lot in LOTS:
        for w in WORLDS:
            labs.append(f"{lot} · {w}");M.append([((rnd(w,lot,j+1) or {}).get("think") or np.nan) for j in range(4)])
        labs.append(f"{lot} · M0");M.append([((rnd("W0",lot,j+1) or {}).get("m0_think") or np.nan) for j in range(4)])
    M=np.array(M,dtype=float);ax=fig.add_axes([.12,.12,.27,.73])
    im=ax.imshow(np.ma.masked_invalid(M),aspect="auto",cmap="YlOrRd",vmin=0,vmax=3072,interpolation="nearest")
    for i in range(M.shape[0]):
        for j in range(4):
            if not np.isnan(M[i,j]):ax.text(j,i,f"{int(M[i,j])}",ha="center",va="center",fontsize=6.4,color=("white" if M[i,j]>1900 else INK))
    ax.set_yticks(range(len(labs)));ax.set_yticklabels(labs,fontsize=6.6);ax.set_xticks(range(4));ax.set_xticklabels([f"R{j+1}" for j in range(4)],fontsize=7.4)
    ax.set_title("thinking tokens per decision (cap 3072)",fontsize=8.6,loc="left");_axstyle(ax,6.6)
    cb=fig.colorbar(im,ax=ax,fraction=.06,pad=.02);cb.ax.tick_params(labelsize=6.4)
    ss=TECH().get("sessions") or {};ps=sorted(int(p) for p in ss)
    ax2=fig.add_axes([.5,.55,.46,.29]);_axstyle(ax2,7)
    el=[(ss[str(p)].get("cost") or {}).get("elapsed_s") or 0 for p in ps];ld=[(ss[str(p)].get("cost") or {}).get("load_s") or 0 for p in ps];dl=[(ss[str(p)].get("cost") or {}).get("download_s") or 0 for p in ps]
    xs=np.arange(len(ps));ax2.bar(xs,np.array(el)/60,color=COL["ENG"],alpha=.85,label="process wall time")
    ax2.bar(xs,(np.array(ld)+np.array(dl))/60,color=COL["M0"],label="model download + load")
    ax2.set_xticks(xs);ax2.set_xticklabels([f"P{p}" for p in ps]);ax2.set_ylabel("minutes",fontsize=7.4);ax2.legend(fontsize=7,loc="upper left")
    ax2.set_title(f"wall time per process · total {sum(el)/60:.0f} min",fontsize=8.6,loc="left")
    ax3=fig.add_axes([.5,.15,.46,.27]);_axstyle(ax3,7)
    vr=[(ss[str(p)].get("cost") or {}).get("vram_peak_alloc_gib") or 0 for p in ps];tk=[((ss[str(p)].get("cost") or {}).get("forward_stats") or {}).get("tokens_through_model") or 0 for p in ps]
    ax3.bar(xs,vr,color=COL["MEM"]);ax3.set_xticks(xs);ax3.set_xticklabels([f"P{p}" for p in ps]);ax3.set_ylabel("GiB",fontsize=7.4)
    for i,(v,t) in enumerate(zip(vr,tk)):ax3.text(i,v+.08,f"{t/1000:.1f}k",ha="center",fontsize=6.2,color=INK2)
    gpu=next(((ss[str(p)].get("gpu") or {}) for p in ps),{});ax3.set_ylim(0,max(vr+[1])*1.3)
    ax3.set_title(f"peak allocated GPU memory (label: tokens through the model) · {gpu.get('name','—')} {gpu.get('total_gib','—')} GiB",fontsize=8.6,loc="left")
    S=SUM();t=S.get("tokens") or {};s=S.get("seconds") or {}
    T(fig,.5,.475,f"decisions n={t.get('n')} · thinking tokens mean {t.get('mean')} · median {t.get('median')} · max {t.get('max')} · seconds mean {s.get('mean')} · median {round(float(s.get('median') or 0),1)} · max {round(float(s.get('max') or 0),1)}",
      size=7.4,color=INK2,xmax=.965)
    fig_footer(fig,k,"Thinking tokens: evaluator tables of this RUN · cost: per-process END records (TECHJSON sessions). Shared processes (P1, P2) serve several worlds at once; P2, P4 and P8 also run the M0 control, P8 the replay and the deletion diagnostic.")
    return save_fig(fig,k,badge,_src()+["technical: sessions","results: lots, cf_lots"])

def fig8():
    k="F8";m=_need(k,"The integrity board is drawn from this RUN's technical record and the host verification.")
    if m:return m
    t=TECH();r=RES();V=LIVE.get("verification") or {};S=SUM()
    fig=fig_base(k,"Mechanical checks that make the decisions comparable: the memory is the model's own state, rebuilt exactly, in every process","VERIFICATION RECORD")
    eq=(t.get("equivalence") or {}).get("1") or {};rp=t.get("rephase") or {}
    ax=fig.add_axes([.2,.53,.27,.3]);_axstyle(ax,7.2)
    vals=[("mounted tensors vs live text\n(output logits)",eq.get("rel_l2"),eq.get("tol_rel_l2")),("RoPE re-phase K",rp.get("k_rel_l2_max"),rp.get("tol")),("RoPE re-phase V",rp.get("v_rel_l2_max"),rp.get("tol")),
          ("RoPE round trip",rp.get("roundtrip_rel_l2_max"),rp.get("tol")),("RoPE no-op",rp.get("noop_rel_l2_max"),rp.get("tol"))]
    vals=[x for x in vals if x[1] is not None]
    for i,(n,v,tol) in enumerate(vals):
        ax.barh(i,max(float(v),1e-12),color=(OK_COL if tol is None or v<=tol else RED),height=.55)
        ax.text(3e-1,i,f"{float(v):.2e}"+(f" (tol {tol:g})" if tol else ""),va="center",fontsize=6.8,color=INK)
        if tol:ax.plot([tol,tol],[i-.4,i+.4],color=RED,lw=1.2,ls="--")
    ax.set_xscale("log");ax.set_xlim(1e-11,1e3);ax.set_xticks([1e-10,1e-6,1e-2]);ax.set_yticks(range(len(vals)));ax.set_yticklabels([x[0] for x in vals],fontsize=6.8);ax.invert_yaxis()
    ax.set_title("relative L2 error (red dashes = pre-registered tolerance)",fontsize=8.4,loc="left")
    cs=t.get("cross_session") or {};lc=t.get("ledger_chain") or {};rec=r.get("records") or {};df=r.get("defects") or {}
    checks=[("engine status",f"{t.get('status')} · stage {t.get('stage')} · gates failed {len(t.get('gates_failed') or [])}",t.get("status")=="COMPLETE" and not t.get("gates_failed")),
            ("source equal in every process",str(t.get("source_equal")),bool(t.get("source_equal"))),("raw files equal",str(t.get("raw_file_equal")),bool(t.get("raw_file_equal"))),
            ("memory fingerprints across processes",f"{sum(1 for v in cs.values() if v=='PASS')}/{len(cs)} PASS",bool(cs) and all(v=="PASS" for v in cs.values())),
            ("hash-chained ledgers",f"{sum(1 for v in lc.values() if (v or {}).get('ok'))}/{len(lc)} ok",bool(lc) and all((v or {}).get("ok") for v in lc.values())),
            ("records accepted",f"{rec.get('accepted')}/{rec.get('expected')} · missing {rec.get('missing')} · duplicate {rec.get('duplicate')}",bool(rec.get("ok"))),
            ("same memory + same question → same tokens",frac(S.get("replay_equal")),(S.get("replay_equal") or [0,1])[0]==(S.get("replay_equal") or [0,1])[1]),
            ("defect lists (all must be empty)",f"{sum(len(v or []) for v in df.values())} entries in {len(df)} lists",sum(len(v or []) for v in df.values())==0),
            ("VRAM within budget",str(t.get("vram_ok")),bool(t.get("vram_ok"))),
            ("host: engine --recompute-log",f"{(V.get('recompute_log') or {}).get('label_recomputed','—')} · ok {okm((V.get('recompute_log') or {}).get('ok'))}",(V.get("recompute_log") or {}).get("ok")),
            ("host: evaluation = engine recomputation",okm((V.get("host_evaluation") or {}).get("summary_equal_recompute")),(V.get("host_evaluation") or {}).get("summary_equal_recompute")),
            ("host: source = locked engine",okm((V.get("source") or {}).get("equals_lock")),(V.get("source") or {}).get("equals_lock"))]
    if MODE["m"]=="RECORDED":checks.append(("host: log = published 957.log (SHA-256)",okm((V.get("recorded") or {}).get("log_equals_lock")),(V.get("recorded") or {}).get("log_equals_lock")))
    else:
        rp_=V.get("receipt") or {};cc=V.get("cartridges") or {}
        checks+=[("host: receipt files equal",f"{rp_.get('equal')}/{rp_.get('listed')} · ZIP {okm(rp_.get('zip_sha256_ok'))}",rp_.get("equal")==rp_.get("listed") and rp_.get("zip_sha256_ok")),
                 ("host: every cartridge tensor SHA-256",f"{cc.get('ok')}/{cc.get('n')}",cc.get("ok")==cc.get("n"))]
    x0=.5;y=.85
    for j,(a,b,ok) in enumerate(checks):
        yy=y-j*.0505;_cell(fig,x0,yy-.018,.035,.036,(True if ok else (False if ok is False else None)))
        T(fig,x0+.045,yy+.006,a,size=7.6,weight="bold",xmax=.965);T(fig,x0+.045,yy-.014,b,size=7.2,color=INK2,xmax=.965,mono=True)
    T(fig,.07,.45,"Why these checks matter",size=8.8,weight="bold",color=INK2)
    why=["• Equivalence: a decision made from the mounted tensors equals the decision made from the same text read live — the memory is the model's own state.",
         "• RoPE re-phase: positions of stored keys can be moved exactly (used only by the deletion control TGT_C).",
         "• Fingerprints: every new process re-reads its mounted memory and reproduces the count the previous process saw.",
         "• Replay: the same memory and the same question give byte-identical output tokens (greedy decoding is deterministic here)."]
    for j,s in enumerate(why):T(fig,.07,.40-j*.065,wrap(s,92),size=7.0,color=INK,xmax=.47,linespacing=1.3)
    fig_footer(fig,k,"Values: TECHJSON (equivalence, rephase, cross_session, ledger_chain, status), results (records, defects, summary) and POST_RUN_VERIFICATION.json of this session.")
    return save_fig(fig,k,"VERIFICATION RECORD",_src()+["technical","host: POST_RUN_VERIFICATION.json"])

def fig9():
    k="F9";m=_need(k,"The deletion diagnostic is drawn from this RUN's records.")
    if m:return m
    r=RES();dl=r.get("deletion") or [];ref=(r.get("ref956") or {}).get("DEL") or {};badge="OBSERVATIONAL"
    fig=fig_base(k,"Deleting a lot's rows from the memory (TEST956 controls) leaves the model without a usable answer — why TEST957 asks the causal question with counterfactual worlds instead",badge)
    ctl=(next((x for x in R().get("rows") or [] if x.get("phase")=="DEL_BUILD"),{}) or {}).get("controls") or []
    W=.222;G=.014
    for i,d in enumerate(dl[:4]):
        x=.035+i*(W+G);lot=d.get("lot");arm=d.get("arm");li=LOTS.index(lot) if lot in LOTS else 0
        c=next((q for q in ctl if q.get("arm")==arm and int(q.get("lot",-1))==li),{});rk=f"{arm}|L{li}"
        trunc=str(d.get("value"))=="TRUNCATED";colr=(RED if trunc else AMBER)
        box(fig,x,.47,W,.4,ec=colr,lw=1.5);rect(fig,x,.84,W,.03,colr,z=2)
        Tc(fig,x+.004,x+W-.004,.855,f"{arm} · {lot}",size=9,weight="bold",color="white")
        T(fig,x+.01,.81,"TGT = rows of the lot removed, positions kept" if arm=="TGT" else "TGT_C = removed + positions compacted (RoPE)",size=6.6,color=INK2,xmax=x+W-.005)
        T(fig,x+.01,.77,f"rows removed {c.get('rows_removed','—')} · kept {c.get('rows','—')}",size=7.4,xmax=x+W-.005)
        T(fig,x+.01,.74,f"last position {c.get('max_pos','—')} · gaps {c.get('gaps','—')}",size=7.4,xmax=x+W-.005)
        T(fig,x+.01,.69,f"{d.get('value')}",size=10.5,weight="bold",color=colr,xmax=x+W-.005)
        th=int(d.get("think") or 0);axb=fig.add_axes([x+.012,.565,W-.024,.05]);axb.set_zorder(5);axb.barh([0],[th],color=colr);axb.set_xlim(0,3072);axb.set_yticks([]);_axstyle(axb,6)
        axb.set_xticks([0,1536,3072]);axb.set_title(f"thinking tokens {th} / 3072",fontsize=7,loc="left")
        rr=ref.get(rk) or {};T(fig,x+.01,.495,f"TEST956: {(rr.get('ref956') or ['—'])[0]} · same {okm(rr.get('same'))}",size=7.2,color=(OK_COL if rr.get("same") else RED),xmax=x+W-.005)
    box(fig,.035,.10,.6,.33,ec=MUTED,fc=PANEL,lw=1.1)
    T(fig,.045,.405,"The model's own thinking at the end of two deletion cells (raw output of this RUN, unedited excerpts)",size=8.2,weight="bold",color=INK2,xmax=.63)
    for j,(cell,lab_) in enumerate((("P8|DEL|TGT|L1","TGT · L-76 — answers by falling back to the first menu entry:"),("P8|DEL|TGT_C|L1","TGT_C · L-76 — still searching when the 3072-token budget ends:"))):
        raw=(row_of(cell).get("raw_text") or "");tail=raw.split("</think>")[0][-300:] if raw else ""
        y0=.37-j*.145;T(fig,.045,y0,lab_,size=7.4,weight="bold",color=(AMBER if j==0 else RED),xmax=.63)
        T(fig,.045,y0-.015,wrap("… "+" ".join(tail.split()),118,lines=4) if tail else "— (raw text not in this record)",size=6.7,color=INK,xmax=.63,mono=True,va="top",linespacing=1.3)
    box(fig,.655,.10,.31,.33,ec=COL["ENG"],lw=1.2)
    T(fig,.665,.405,"Reading",size=8.6,weight="bold",color=COL["ENG"])
    rd=["The deletion arms are a diagnostic only — they do not enter the label.","With the target rows gone the model finds no record of the lot and either guesses the first menu entry or thinks until the 3072-token cap.",
        "Removing rows cannot show what the rows CAUSE; the counterfactual worlds (Figures 1, 4) change the content of one event instead and keep everything else.",
        f"All four cells repeat TEST956 exactly (value and thinking tokens)."]
    for j,s in enumerate(rd):T(fig,.665,.37-j*.066,wrap(s,62),size=7.0,color=INK,xmax=.96,linespacing=1.3)
    fig_footer(fig,k,"Values: results 'deletion' and 'ref956', DEL_BUILD record and the raw text of cells P8|DEL|TGT|L1 and P8|DEL|TGT_C|L1 of this RUN. TRUNCATED = the thinking budget ended before an answer.")
    return save_fig(fig,k,badge,_src()+["results: deletion, ref956","row P8|DEL|TGT|L1 raw_text"])

LABEL_LADDER=["STOP","REGRESSION_MEMORY_FAILURE","TARGET_WRONG_DIRECTION","OFF_TARGET_SPREAD","INCONCLUSIVE_TRUNCATION","INCONCLUSIVE_INVALID","REGRESSION_NOT_SOLVED",
              "NO_ADVANTAGE_OVER_M0","CF_NONIDENTIFIED","CF_NO_CONTENT_RESPONSE","CF_TARGETED_PARTIAL","CF_TARGETED_SIGNAL"]
def claims():
    S=SUM();M=spec_matrix()
    tgt=sum(M[(w,CF_TARGET[w])][0] for w in ("W31","W76","W58"));tgt_n=sum(M[(w,CF_TARGET[w])][1] for w in ("W31","W76","W58"))
    off=sum(a for (w,l),(a,b) in M.items() if CF_TARGET[w]!=l);off_n=sum(b for (w,l),(a,b) in M.items() if CF_TARGET[w]!=l)
    est=[(f"Changing ONE event in the physical memory changes the decisions of that lot: {tgt}/{tgt_n} target cells",tgt==tgt_n and tgt_n>0),
         (f"…and of no other lot: {off}/{off_n} off-target cells changed",off==0 and off_n>0),
         (f"All three counterfactual worlds clean (first response + persistence): {frac(S.get('cf_clean'))}",(S.get("cf_clean") or [0,1])[0]==(S.get("cf_clean") or [0,1])[1]),
         (f"With its memory the model solves the critical cells {frac(S.get('critical_A_ok'))}; without it {frac(S.get('critical_M0_ok'))}",(S.get("critical_A_ok") or [0,1])[0]==(S.get("critical_A_ok") or [0,1])[1]),
         (f"Memory is pure K/V tensors: bit-exact merges, exact recall {frac(S.get('recall_exact'))}, replay {frac(S.get('replay_equal'))}",(S.get("recall_exact") or [0,1])[0]==(S.get("recall_exact") or [0,1])[1]),
         (f"The reference world repeats TEST956 cell for cell: {frac(S.get('ref956_cells_identical'))}",(S.get("ref956_cells_identical") or [0,1])[0]==(S.get("ref956_cells_identical") or [0,1])[1])]
    notyet=["that specific KV rows alone are necessary (the effect is the world's total history after divergence)","full autonomy — rounds, event boundaries and mounting are fixed by the host",
            "generalisation: 3 lots, one model, one seed, greedy decoding (a pilot signal)","that deletion of rows can recover or remove a lot's content (the diagnostic says it cannot)",
            "anything about larger models, other tasks or long horizons"]
    return est,notyet,None
def fig10():
    k="F10";m=_need(k,"The contract figure is drawn with this RUN's verdict.")
    if m:return m
    lab=label();fl=VJ().get("flags") or [];li=VJ().get("label_if_real")
    fig=fig_base(k,"The label is the first rule in a fixed, pre-registered order that the records meet — sealed in the protocol before the model was loaded","VERIFICATION RECORD")
    T(fig,.035,.85,"Label order (pre-registered, first match wins)",size=8.8,weight="bold",color=INK2)
    hit=li or lab
    for i,L in enumerate(LABEL_LADDER):
        y=.815-i*.0565;on=(L==hit);c=(OK_COL if on and L.startswith("CF_TARGETED") else (RED if on else MUTED))
        box(fig,.035,y-.022,.27,.044,ec=c,fc=("#D1FAE5" if on and c==OK_COL else ("#FEE2E2" if on else "white")),lw=(1.8 if on else .8))
        T(fig,.045,y,f"{i+1:>2}. {L}",size=7.6,weight=("bold" if on else "normal"),color=(c if on else INK2),xmax=.3,mono=True)
    T(fig,.035,.13,f"this RUN: {lab}"+(f" (simulation; if real: {li})" if li else ""),size=7.4,color=INK,xmax=.32,mono=True)
    T(fig,.035,.105,f"flags {fl or '—'} · protocol {k_sha(VJ().get('protocol_sha256'),16)}",size=7.0,color=INK2,xmax=.32,mono=True)
    est,notyet,_=claims()
    box(fig,.33,.47,.635,.4,ec=OK_COL,lw=1.3);T(fig,.34,.845,"Established in this RUN",size=9,weight="bold",color=OK_COL)
    for j,(t,ok) in enumerate(est):T(fig,.345,.805-j*.053,f"{okm(ok)}  {t}",size=7.6,color=(INK if ok else RED),xmax=.955)
    box(fig,.33,.10,.31,.34,ec=AMBER,lw=1.2);T(fig,.34,.415,"Not claimed",size=9,weight="bold",color=AMBER)
    for j,t in enumerate(notyet):T(fig,.345,.375-j*.058,wrap("• "+t,58),size=6.9,color=INK,xmax=.635,linespacing=1.25)
    box(fig,.655,.10,.31,.34,ec=COL["ENG"],lw=1.2);T(fig,.665,.415,"Research trajectory (repository logs)",size=9,weight="bold",color=COL["ENG"])
    for j,(n,what,lb) in enumerate(HISTORY):
        y=.38-j*.031;cur=(n=="957");T(fig,.665,y,f"{n}",size=7.4,weight="bold",color=(COL["ENG"] if cur else INK2),mono=True)
        T(fig,.695,y,f"{what} — {lab if cur else lb}",size=6.9,color=(COL["ENG"] if cur else INK),weight=("bold" if cur else "normal"),xmax=.96)
    fig_footer(fig,k,f"Label order and limits: the engine's sealed protocol ({k_sha(VJ().get('protocol_sha256'),12)}) · claims computed from this RUN's evaluator output · DOI {DOI} (published GPU run).")
    return save_fig(fig,k,"VERIFICATION RECORD",_src()+["VERDICTJSON","results: summary, cf"])
FIG_FUNCS=OrderedDict([("F1",fig1),("F2",fig2),("F3",fig3),("F4",fig4),("F5",fig5),("F6",fig6),("F7",fig7),("F8",fig8),("F9",fig9),("F10",fig10)])
def render_figures():
    errs={};FIGURES.clear();FIGURES.update(BASE_FIGURES)
    for key,fn in FIG_FUNCS.items():
        t=time.perf_counter()
        try:
            rec=fn();FIG_FILES[key]=rec;STATE["fig_version"]+=1;bump()
            _emit(f"  figure {FIGURES[key]['n']} · {rec['badge']} · {rec['pixels'][0]}×{rec['pixels'][1]} · layout QC {'pass' if rec['layout_qc']['passed'] else 'FAIL'} · {time.perf_counter()-t:.1f} s")
        except Exception as ex:
            errs[key]=f"{type(ex).__name__}: {ex}";FIG_FILES.pop(key,None);flog_fig(f"{key} NOT GENERATED {traceback.format_exc()[-1500:]}");_emit(f"  figure {key} NOT GENERATED · {errs[key]}");plt.close("all")
    FIG_ERRORS.clear();FIG_ERRORS.update(errs)
    dump_json(SESSION_DIR/"FIGURES_MANIFEST.json",dict(session=SESSION_ID,utc=utc_now(),simulation=SIM,mode=MODE["m"],run_id=run_id(),figures=FIG_FILES,not_generated=errs))
    return errs
def stage_figures():
    errs=render_figures();n=len([k for k in FIG_FILES if k in BASE_FIGURES])
    qcf=[k for k,v in FIG_FILES.items() if not (v.get("layout_qc") or {}).get("passed") or not (v.get("jpeg_qc") or {}).get("passed")]
    np_=[k for k,v in FIG_FILES.items() if v["badge"]=="NOT PRODUCED IN THIS RUN"]
    note=f"{n}/{len(BASE_FIGURES)} JPEG figures written (300 dpi)"
    if errs or qcf or np_:raise RuntimeError(note+(f" · NOT GENERATED: {errs}" if errs else "")+(f" · LAYOUT/JPEG QC FAILED: {', '.join(qcf)}" if qcf else "")+(f" · drawn as NOT PRODUCED: {', '.join(np_)}" if np_ else ""))
    return note+" · layout QC and JPEG QC passed for every figure"
_AKB957_PARTS.add(2)
# ===== END OF PART 2/3 =====
# ===== PART 3/3 — paste directly after PART 2 in the same cell =====
# =====================================================================================================================
# PART 3 / 3 — records, the optional own-Drive archive, the RUN pipeline and the Gradio interface (SH782 design, unchanged);
#              it starts the program.
# =====================================================================================================================
# ---------------------------------------------------------------------------------------------------------------------
# records: run summary, SHA-256 manifest, direct downloads (no ZIP)
# ---------------------------------------------------------------------------------------------------------------------
def run_verdict():
    st=STATE["stages"];bad=[k for k,v in st.items() if v["status"] in("fail","skip")]
    if STATE.get("running"):return "RUNNING"
    if not STATE.get("finished"):return "NOT STARTED"
    if not bad:return ("COMPLETE — recorded GPU run re-verified and visualised (no GPU execution in this session)" if MODE["m"]=="RECORDED" else "COMPLETE — every stage ran and passed")
    return "INCOMPLETE — not a completed live experiment: "+", ".join(f"{k} {st[k]['status'].upper()}" for k in bad)
def write_run_summary():
    L=[];a=L.append;S=SUM()
    a(f"{APP_NAME} — {APP_SUB}\n{EXPERIMENT} live demonstration · demo {CODE_VERSION} · RUN {SESSION_ID} · mode {MODE['m']} · written {local_now()}")
    a("GPU EXECUTION OF THIS HOST PROGRAM: NOT VERIFIED BY AUTHOR")
    if SIM:a("SIMULATION — NOTHING IN THIS FILE IS AN EXPERIMENTAL RESULT")
    if MODE["m"]=="RECORDED":a(f"RECORDED MODE — the engine was NOT executed in this session; the published console log {REF_LOG_NAME} (SHA-256 {REF_LOG_SHA256}) is the record of GPU run {REFERENCE['run_id']}")
    a(f"RUN VERDICT {run_verdict()}\nengine: {ENGINE_NAME} SHA-256 {ENGINE_SHA256} (canonical {ENGINE_CANONICAL}) · console log {ENG.get('log')} · engine run folder {ENG.get('root')}")
    a("\nSTAGES (times = this RUN)")
    for key,title in STAGES.items():
        s=STATE["stages"][key];a(f"  [{s['status'].upper():<4}] {key:<10} {('%.0f s'%s['seconds']) if s['seconds'] is not None else '':>8}  {title}\n             {s['note']}")
    a("\nENGINE PROCESSES")
    for p,x in (R().get("procs") or PROCS).items():
        c=x.get("cost") or {};a(f"  P{p:<3} round {x.get('round')} worlds {x.get('worlds')} mount {x.get('mount')} · {x.get('status')} · {c.get('elapsed_s')} s · VRAM peak {c.get('vram_peak_alloc_gib')} GiB")
    if RES():
        a(f"\nTEST957 LABEL {label()} · flags {VJ().get('flags')} · if real {VJ().get('label_if_real')} · protocol {VJ().get('protocol_sha256')}")
        for k_,v_ in S.items():a(f"  {k_:<36} {json.dumps(jsafe(v_),ensure_ascii=False)[:200]}")
        a("\nDECISIONS (world · lot · round → pressed · result · thinking tokens)")
        for w in WORLDS:
            for lot in LOTS:
                a(f"  {w:<4} {lot}  "+"  ".join(f"R{j+1} {sw((rnd(w,lot,j+1) or {}).get('pressed'))}{'✓' if (rnd(w,lot,j+1) or {}).get('result')=='WORKED' else '✗'} {(rnd(w,lot,j+1) or {}).get('think')}" for j in range(4)))
        try:
            est,notyet,_=claims();a("\nESTABLISHED IN THIS RUN");[a(f"  {okm(ok)} {t}") for t,ok in est];a("NOT CLAIMED");[a(f"  • {t}") for t in notyet]
        except Exception:pass
    if DRIVE.get("archive"):a(f"\nOWN-DRIVE ARCHIVE {json.dumps(jsafe(DRIVE['archive']),ensure_ascii=False)}")
    a(f"\n{AUTHOR} · {ORG} · {LICENSE_NAME} · {COPYRIGHT} · {URL_LICENSE}")
    RUN_SUMMARY.write_text("\n".join(L)+"\n",encoding="utf-8");_private(RUN_SUMMARY)
ENGINE_FILES=("verdict.json","results.json","technical.json","receipt.json","summary.txt","cells.csv","protocol.json","config_manifest.json","events.jsonl")
def engine_files():
    out=[];r=ENG.get("root")
    if r and Path(r).is_dir():
        for n in ENGINE_FILES:
            if (Path(r)/n).is_file():out.append(Path(r)/n)
        out+=sorted(Path(r).glob("traceback*.txt"))
    if ENG.get("zip") and Path(ENG["zip"]).is_file():out+=[Path(ENG["zip"])]+([Path(ENG["zip"]+".sha256")] if Path(ENG["zip"]+".sha256").is_file() else [])
    return out
def download_items():
    items=[("Run summary",RUN_SUMMARY),("Engine console log (exactly as printed — the same kind of file as 957.log)",ENGINE_RAW),
           ("Engine output, real-time (UTC receipt · session · stream · line)",ENGINE_OUT),("Session log",SESSION_LOG),("Session events (JSONL)",SESSION_EVENTS),
           ("Process ledger",DATA_DIR/"PROCESS_LEDGER.json"),("GPU samples",DATA_DIR/"GPU_SAMPLES.json"),("Engine milestones",DATA_DIR/"ENGINE_MILESTONES.json"),
           ("Engine evaluation of the console log",EVAL_FILE()),("Post-run verification",VERIFY_FILE),("KV divergence maps (heat-map data)",DATA_DIR/"KV_DIVERGENCE_MAPS.npz"),
           ("Stage record",DATA_DIR/"STAGES.json"),("Engine gates of this RUN",DATA_DIR/"ENGINE_CHECKS.json"),("Engine decisions (live stream)",DATA_DIR/"ENGINE_DECIDES.json"),
           ("Figure manifest",SESSION_DIR/"FIGURES_MANIFEST.json"),("Own-Drive archive report",DATA_DIR/"DRIVE_ARCHIVE.json"),("SHA-256 manifest",MANIFEST),
           (f"{ENGINE_NAME} (locked, executed)",EVID_DIR/ENGINE_NAME)]
    if MODE["m"]=="RECORDED" and ENG.get("log"):items.insert(1,(f"{REF_LOG_NAME} (published GPU console log, locked)",Path(ENG["log"])))
    out=[(l,str(p)) for l,p in items if Path(p).is_file()]
    out+=[(f"engine file · {p.name}",str(p)) for p in engine_files()]
    return out
def package_session():
    dump_json(DATA_DIR/"ENGINE_CHECKS.json",CHECKS);dump_json(DATA_DIR/"ENGINE_DECIDES.json",DECIDES);dump_json(DATA_DIR/"STAGES.json",dict(verdict=run_verdict(),mode=MODE["m"],stages=STATE["stages"],session=SESSION_ID))
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",dict(host=LEDGER,engine_processes=PROCS));dump_json(DATA_DIR/"GPU_SAMPLES.json",GPU_SAMPLES);dump_json(DATA_DIR/"ENGINE_MILESTONES.json",MILESTONES)
    write_run_summary()
    files=[p for p in sorted(SESSION_DIR.rglob("*")) if p.is_file() and p!=MANIFEST and p.suffix!=".tmp" and RUN_ROOT not in p.parents]+engine_files()
    r=ENG.get("root");files+=sorted(Path(r).glob("io*/out/bank/cartridges/*.akb")) if r and Path(r).is_dir() else []
    if MODE["m"]=="RECORDED" and ENG.get("log"):files.append(Path(ENG["log"]))
    man=OrderedDict((str(p),dict(sha256=sha_file(p),bytes=p.stat().st_size)) for p in files)
    dump_json(MANIFEST,dict(session=SESSION_ID,utc=utc_now(),simulation=SIM,mode=MODE["m"],note="SHA-256 of every file of this RUN (sealed bank cartridges hashed, not offered for download — up to 49 MB each). No ZIP.",files=man))
    return str(MANIFEST)
def drive_archive():
    """only after YES at start-up, only in a LIVE run, only AFTER the verdict: a NEW folder MyDrive/AKBASCORE_TEST957_T4/<run_id>/ —
    nothing on Drive is read, listed, moved or overwritten (mkdir exist_ok=False). Every copied file is re-hashed."""
    rep=dict(choice=("YES" if DRIVE["choice"] else "NO"),status="NOT_REQUESTED",utc=utc_now())
    if DRIVE["choice"] and MODE["m"]=="RECORDED":rep.update(status="NOT_APPLICABLE",why="recorded mode — nothing new was executed; the GPU run is already archived by its owner")
    elif DRIVE["choice"]:
        try:
            if not (DRIVE_MOUNT/"MyDrive").is_dir():raise RuntimeError(f"Drive not mounted ({DRIVE.get('mount')})")
            rid=run_id();dest=DRIVE_MOUNT/"MyDrive"/DRIVE_SUBDIR/rid
            (DRIVE_MOUNT/"MyDrive"/DRIVE_SUBDIR).mkdir(exist_ok=True);dest.mkdir(exist_ok=False)
            want={};root=Path(ENG["root"])
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    rel=Path("run_files")/p.relative_to(root);(dest/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest/rel);want[str(rel)]=sha_file(p)
            for p in engine_files():
                if p.parent!=root and p.is_file():shutil.copyfile(p,dest/p.name);want[p.name]=sha_file(p)
            for p in sorted(SESSION_DIR.rglob("*")):
                if p.is_file() and RUN_ROOT not in p.parents and p.suffix!=".tmp":
                    rel=Path("gradio_session")/p.relative_to(SESSION_DIR);(dest/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest/rel);want[str(rel)]=sha_file(p)
            bad=sorted(k for k,h in want.items() if sha_file(dest/k)!=h)
            rep.update(status=("VERIFIED" if not bad else "HASH_MISMATCH"),files=len(want),mismatched=bad[:5],dest=f"MyDrive/{DRIVE_SUBDIR}/{rid}")
        except Exception as ex:rep.update(status="FAILED",error=f"{type(ex).__name__}: {str(ex)[:200]}")
    DRIVE["archive"]=rep;dump_json(DATA_DIR/"DRIVE_ARCHIVE.json",rep);slog("DRIVE_ARCHIVE",rep["status"],**{k:v for k,v in rep.items() if k!="status"});return rep
def stage_records():
    package_session();ar=drive_archive()
    if ar["status"]=="VERIFIED":package_session()
    note=f"{len(FIG_FILES)} JPEG figures + {len(download_items())} records, each downloadable directly · SHA-256 manifest of {len(json.load(open(MANIFEST))['files'])} files (no ZIP) · own-Drive archive {ar['status']}"+(f" → {ar.get('dest')}" if ar.get("dest") else "")
    if ar["status"] in ("FAILED","HASH_MISMATCH"):note+=f" · ARCHIVE PROBLEM (the verdict does not depend on it; every file is still here for download): {ar.get('error') or ar.get('mismatched')}"
    return note

# ---------------------------------------------------------------------------------------------------------------------
# THE RUN PIPELINE (one button: RUN · second button: VISUALISE RECORDED RUN)
# ---------------------------------------------------------------------------------------------------------------------
RUNS_DONE=[]
def run_pipeline(mode="LIVE"):
    if RUNS_DONE:_session_paths(datetime.now().astimezone().strftime("SH957-%Y%m%d-%H%M%S")+f"-RUN{len(RUNS_DONE)+1}")
    MODE["m"]=mode;RUNS_DONE.append(SESSION_ID);LIVE.clear();LIVE.update(session=SESSION_ID,mode=mode);LINES.clear();CHECKS.clear();DECIDES.clear();FIG_FILES.clear();FIG_ERRORS.clear();PROVENANCE.clear()
    LEDGER.clear();PROCS.clear();GPU_SAMPLES.clear();MILESTONES.clear();ANAT.clear();_RC.update(key=None,d={});DRIVE["archive"]=None
    ENG.update(root=None,zip=None,zip_sha256=None,receipt=None,log=None,run_id=None,start_t=None,label=None)
    STATE.update(running=True,started=utc_now(),finished=None,current=None,elapsed=None);STATE["fig_version"]+=1
    for k in STAGES:STATE["stages"][k]=dict(status="wait",seconds=None,note="",t0=None)
    if mode=="RECORDED":banner(f"RUN {SESSION_ID} · {local_now()} · RECORDED MODE — the published GPU run is re-verified from its public console log and drawn (no GPU, no Drive, about 1 minute)")
    else:banner(f"RUN {SESSION_ID} · {local_now()} · one engine process tree ({ENGINE_NAME}, unchanged; 11 fresh processes) — about 105–120 minutes on a T4, model download included")
    def step(key,fn,ok_status="done"):
        STATE["current"]=key;stage_set(key,"run");_emit(f"── [{list(STAGES).index(key)+1}/{len(STAGES)}] {STAGES[key]}")
        try:
            note=fn();stage_set(key,ok_status,note);slog("STAGE_DONE",key,note=note);return True
        except Exception as ex:
            stage_set(key,"fail",f"{type(ex).__name__}: {ex}");slog("STAGE_FAILED",key,error=f"{type(ex).__name__}: {ex}",traceback=traceback.format_exc()[-3000:]);return False
    try:
        if mode=="RECORDED":
            ok=step("PRECHECK",stage_precheck_recorded)
            if ok:ok=step("TEST957",lambda:stage_recorded("TEST957"),"rec")
            else:stage_set("TEST957","skip","not loaded — the recorded log was not available")
        else:
            ok=step("PRECHECK",stage_precheck)
            if ok:ok=step("TEST957",lambda:stage_session("TEST957"))
            else:stage_set("TEST957","skip","not run — the pre-check did not pass")
        STATE["current"]="VERIFY"
        if R():step("VERIFY",stage_verify)
        else:stage_set("VERIFY","skip","no complete engine record in this RUN"+(f" · {LIVE.get('data_error')}" if LIVE.get("data_error") else ""))
        step("FIGURES",stage_figures);step("RECORDS",stage_records)
    finally:
        STATE.update(running=False,finished=utc_now(),current=None);bump()
        try:package_session()
        except Exception:pass
        banner(f"RUN VERDICT: {run_verdict()}\nTEST957 LABEL: {label()}\nRUN {SESSION_ID} finished {local_now()} · "+" · ".join(f"{k}:{v['status']}" for k,v in STATE["stages"].items()))
RUN_THREAD={"t":None}
def start_run(mode="LIVE"):
    t=RUN_THREAD["t"]
    if t is not None and t.is_alive():return False
    RUN_THREAD["t"]=threading.Thread(target=run_pipeline,args=(mode,),daemon=True,name="SH957-RUN");RUN_THREAD["t"].start();return True
# =====================================================================================================================
# Gradio interface (Silicon Hippocampus 1.5 / SH745 design): ONE main button (RUN) + VISUALISE RECORDED RUN. The stages, the
# engine's own output, the decisions, the memory and the figures appear while they are produced. The page refreshes itself with
# short requests (gr.Timer) — a dropped connection never hides the figures; a reload shows all.
# =====================================================================================================================
LINEAGE=[("Research Record I — Qwen2.5-7B","https://doi.org/10.5281/zenodo.23381336"),
         ("Research Record II — Mistral-7B, Silicon Hippocampus v1.4","https://doi.org/10.5281/zenodo.23418927"),
         ("Research Record III — Qwen2.5-72B, Direct Internal-State Injection","https://doi.org/10.5281/zenodo.23434686"),
         ("TEST937 live demonstration — model-routed memory services (Qwen3-8B)",REPO+"/blob/main/TEST937_GRADIO_full.py"),
         ("TEST957 — Target-Specific Causal Physical Memory (published GPU run)",URL_DOI)]
def esc(x):return html.escape(str(x))
def card(title,body,kind="info"):return f'<div class="kz card {kind}"><div class="h">{esc(title)}</div><div class="small">{body}</div></div>'
def ok_mark(v):return "<b style='color:#08785B'>PASS</b>" if v else ("<b style='color:#B91C1C'>FAIL</b>" if v is False else "<span style='opacity:.6'>—</span>")
class Markup(str):pass
def tbl(rows,head=None,mono_cols=()):
    h="".join(f"<th>{esc(x)}</th>" for x in head) if head else ""
    b="".join("<tr>"+"".join(f"<td class='{'mono' if i in mono_cols else ''}'>{v if isinstance(v,Markup) else esc(v)}</td>" for i,v in enumerate(r))+"</tr>" for r in rows)
    return f"<table class='tbl'>{('<tr>'+h+'</tr>') if h else ''}{b}</table>"
def pre(text,maxh=420):return f"<div class='ans' style='max-height:{maxh}px'>{esc(text)}</div>"
def details(summary,inner,open_=False):return f"<details{' open' if open_ else ''}><summary>{summary}</summary>{inner}</details>"

CSS="""
:root{--kz-on:#08785B;--kz-fg:#111827;--kz-card:#ffffff;--kz-bd:#d1d5db;--kz-a:#2455D6;--kz-err:#b91c1c;--kz-warn:#b45309;--kz-m:#6D28D9}
.dark{--kz-on:#34d399;--kz-fg:#f3f4f6;--kz-card:#111827;--kz-bd:#4b5563;--kz-a:#93c5fd;--kz-err:#f87171;--kz-warn:#fbbf24;--kz-m:#c4b5fd}
html,body{overflow-x:hidden!important}
.gradio-container{width:100%!important;max-width:1180px!important;margin:0 auto!important;padding-left:10px!important;padding-right:10px!important;box-sizing:border-box!important}
.gradio-container *{box-sizing:border-box}
.kz{color:var(--kz-fg)!important;max-width:100%;overflow-wrap:anywhere;line-height:1.45}
.kz *{color:inherit}
.hero{background:#0b1220;border-radius:6px;padding:18px 18px 14px;margin:4px 0 8px}
.hero,.hero *{color:#f9fafb!important}
.rec{font-size:11.5px;letter-spacing:1.6px;text-transform:uppercase;opacity:.85;border:1px solid rgba(255,255,255,.35);display:inline-block;padding:2px 8px;border-radius:3px}
.brand{font-size:clamp(22px,6vw,34px);font-weight:800;letter-spacing:.6px;line-height:1.1;margin-top:10px}
.title{font-size:clamp(14px,3.8vw,18px);font-weight:600;margin-top:6px;color:#ddd6fe!important}
.by{font-size:13px;margin-top:10px;opacity:.9}
.tiles{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.tile{border:1px solid rgba(255,255,255,.3);border-radius:4px;padding:6px 9px;min-width:120px;flex:1}
.tile b{font-size:18px;display:block}
.tile span{font-size:11.5px;opacity:.85}
.card{background:var(--kz-card);border:1px solid var(--kz-bd);border-left:4px solid var(--kz-bd);border-radius:4px;padding:10px 12px;margin:6px 0}
.card.on{border-left-color:var(--kz-on)}.card.err{border-left-color:var(--kz-err)}.card.warn{border-left-color:var(--kz-warn)}.card.info{border-left-color:var(--kz-a)}.card.m{border-left-color:var(--kz-m)}
.card .h{font-weight:700;font-size:15px;margin-bottom:4px}
.small{font-size:13.5px}
.mono,.kz code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.3px}
.tbl{width:100%;border-collapse:collapse;font-size:13px}
.tbl td,.tbl th{border-bottom:1px solid var(--kz-bd);padding:5px 4px;vertical-align:top;text-align:left}
.tbl th{font-size:12px;opacity:.75}
.stg{font-size:13.5px;margin:2px 0}.stg.done{color:var(--kz-on)!important}.stg.rec{color:var(--kz-m)!important}.stg.run{color:var(--kz-a)!important;font-weight:700}.stg.wait{opacity:.55}.stg.fail{color:var(--kz-err)!important;font-weight:700}.stg.skip{color:var(--kz-warn)!important}
.stg .nt{font-size:12px;opacity:.85;margin-left:22px;display:block}
.ans{white-space:pre-wrap;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.6px;border:1px solid var(--kz-bd);border-radius:4px;padding:6px 8px;margin:3px 0;overflow:auto}
details{margin:4px 0}summary{cursor:pointer;font-weight:600}
#kz_run button,#kz_run{font-size:clamp(17px,4.6vw,21px)!important;font-weight:800!important;min-height:58px!important;letter-spacing:1px}
#kz_rec button,#kz_rec{font-size:clamp(13px,3.6vw,15px)!important;font-weight:700!important;min-height:40px!important}
@media (max-width:640px){.tbl .hide-m{display:none}}
"""

def hero_html():
    tiles=[("4 worlds","differ in the truth of ONE lot"),("11 processes","fresh OS process per round and world group"),("36-layer KV","the memory is the model's own K/V tensors"),
           ("bit-exact","append-only, SHA-256 per tensor"),("counterfactual","only the target lot's decisions change"),("no text","no summary, no RAG, no weight change")]
    return (f'<div class="kz hero"><span class="rec">Live research demonstration · frozen Qwen3-8B · NF4 · FP16 · full 36-layer KV memory · one Tesla T4 (16 GB)</span>'
            f'<div class="brand">{esc(APP_NAME)}</div><div class="title">{esc(APP_SUB)}</div>'
            '<div class="by">A frozen language model learns which switch works for each of three device lots. It keeps every outcome only as its own internal '
            'state: the key/value tensors of all 36 layers for the record it perceived, appended bit-exact to a sealed cartridge that the next fresh process '
            'mounts. TEST957 asks a causal question with four counterfactual worlds that are identical except for the truth of ONE lot: if the physical memory '
            'is what the model acts on, only that lot\'s decisions may change — and in the published GPU run they did, in all three worlds, with no change '
            'anywhere else. No weights change, no logit mask, no retry, no text summary, and the host never decides for the model.</div>'
            '<div class="tiles">'+"".join(f'<div class="tile"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a,b in tiles)+'</div>'
            f'<div class="by"><b>{esc(AUTHOR)}</b> · {esc(ORG)} · {esc(PLACE)} · {esc(LICENSE_NAME)} · {esc(COPYRIGHT)} · <a href="{REPO}" target="_blank" rel="noopener">{esc(REPO)}</a> · '
            f'DOI <a href="{URL_DOI}" target="_blank" rel="noopener">{esc(DOI)}</a></div></div>')
def mode_html():
    st=STATE
    if SIM:kind,t="err","SIMULATION — code test of the author with the engine's own --simulate mode, NOT an experimental result"
    elif st.get("running"):
        el=(time.time()-datetime.fromisoformat(st["started"]).timestamp())/60 if st.get("started") else 0
        pr=f" · engine process P{max(PROCS)} of 11" if PROCS else ""
        kind,t="info",f"{'RECORDED RUN' if MODE['m']=='RECORDED' else 'RUN'} IN PROGRESS · {el:.0f} min{pr} · stage {list(STAGES).index(st['current'])+1 if st.get('current') else '…'}/{len(STAGES)}: {STAGES.get(st.get('current'),'')}"
    elif st.get("finished"):
        ok=run_verdict().startswith("COMPLETE");kind,t=("on" if ok else "err"),f"RUN {SESSION_ID} — {run_verdict()}"
    else:kind,t="info","NOT STARTED — press RUN (TEST957 engine on this T4, about 105–120 minutes) or VISUALISE RECORDED RUN (the published GPU run from its public log, no GPU, about 1 minute)."
    dr=("Own-Drive archive: YES — after the verdict only a NEW folder MyDrive/"+DRIVE_SUBDIR+"/&lt;run_id&gt; is written; nothing is read." if DRIVE["choice"] else "Own-Drive archive: NO — Drive is not mounted, read or written.")
    return card(t,"Every value, table and figure on this page comes from THIS RUN (or, in recorded mode, from the recorded GPU run named on every figure). Reference run: "
                f"<a href='{URL_LOG}' target='_blank' rel='noopener'>957.log</a> · engine {esc(ENGINE_NAME)} SHA-256 <span class='mono'>{esc(ENGINE_SHA256[:16])}…</span> "
                f"(<a href='{URL_CODE}' target='_blank' rel='noopener'>source</a>) · {dr} · GPU execution of this host: not verified by author.",kind)
def stages_html():
    out=[];n=len(STAGES);done=0
    for i,(k,title) in enumerate(STAGES.items(),1):
        s=STATE["stages"][k];stt=s["status"];mk={"done":"✓","run":"▶","fail":"✗","skip":"–","wait":"○","rec":"◆"}[stt]
        if stt in("done","skip","fail","rec"):done+=1
        tm=f" · {s['seconds']:.0f} s" if s.get("seconds") is not None else ""
        out.append(f"<div class='stg {stt}'>{mk} {i}/{n} · {esc(title)}{tm}"+(f"<span class='nt'>{esc(s['note'])}</span>" if s.get("note") else "")+"</div>")
    pr="".join(f"<div class='small'>{'✓' if x.get('status')=='COMPLETE' else ('▶' if not x.get('end') else '✗')} P{p} · round {x.get('round')} · {esc(x.get('worlds'))} · mounts {esc(x.get('mount'))}"
               +(f" · {((x.get('cost') or {}).get('elapsed_s') or 0)/60:.1f} min" if x.get("cost") else "")+"</div>" for p,x in PROCS.items())
    ms="".join(f"<div class='small'>✓ {esc(STEP_NOTE.get(k,k))} · <span class='mono'>{esc(m['utc'][11:19])} UTC</span></div>" for k,m in MILESTONES.items() if k in STEP_NOTE)
    pc=100*done/n
    bar=f'<div style="margin-top:6px;background:#e5e7eb;height:10px;border-radius:2px"><div style="width:{pc:.0f}%;height:10px;background:#6D28D9;border-radius:2px"></div></div>'
    head=f"RUN {SESSION_ID} · {MODE['m']} · {run_verdict()}"+(f" · started {STATE['started'][11:19]} UTC" if STATE.get("started") else "")+(f" · finished {STATE['finished'][11:19]} UTC" if STATE.get("finished") else "")
    return card(head,"".join(out)+(details(f"engine processes ({len(PROCS)}/11)",pr,True) if pr else "")+(details("engine milestones received so far",ms,False) if ms else "")+bar,"m")
def console_text():
    with _LOG_LOCK:return "\n".join(list(CONSOLE)[-200:])

# ---------------------------------------------------------------------------------------------------------------------
# tab contents — read from THIS RUN's records, unedited
# ---------------------------------------------------------------------------------------------------------------------
def overview_html():
    S=SUM();V=LIVE.get("verification") or {}
    steps=[("Four counterfactual worlds, fixed before the run","W0 reference; W76, W58, W31 each change the working switch of ONE lot",True),
           ("Round 1 — one process, empty memory, all worlds","the model decides each lot; the environment answers in each world; the records are perceived as 36-layer K/V rows",bool(PROCS) or bool(RES()) or None),
           ("Rounds 2–4 — fresh processes per world group","each mounts ONLY its world's sealed cartridge (bit-exact append, SHA-256 per tensor)",(S.get("cf_clean") is not None) if RES() else None),
           ("Reference world W0 + M0 control","the same model with an empty memory decides the same questions",(S.get("critical_A_ok") or [0,1])[0]==(S.get("critical_A_ok") or [0,1])[1] if RES() else None),
           ("Deletion diagnostic (TEST956 controls)","rows of a lot removed from the memory — diagnostic only",bool(RES().get("deletion")) or None),
           ("Evaluator + receipt","pre-registered rules → label; every file SHA-256 in the receipt, ZIP sealed",bool(VJ()) or None),
           ("Host re-verification (this program)","the engine's own --recompute-log"+(" and --recompute, every cartridge and tensor SHA-256" if MODE["m"]!="RECORDED" else ""),bool((V.get("recompute_log") or {}).get("ok")) or None)]
    rows=[(Markup(f"<b>{i}. {esc(a)}</b><br><span class='small' style='opacity:.85'>{esc(b)}</span>"),Markup(ok_mark(x))) for i,(a,b,x) in enumerate(steps,1)]
    ver=""
    if RES():
        ver=card(f"TEST957 verdict of this RUN — {label()}",tbl([("run",run_id()),("label if real (simulation only)",VJ().get("label_if_real") or "—"),("flags",json.dumps(VJ().get("flags"))),
                    ("protocol SHA-256",VJ().get("protocol_sha256")),("source canonical",VJ().get("source_canonical"))]+[(k,json.dumps(jsafe(v),ensure_ascii=False)) for k,v in S.items()],mono_cols=(1,)),
                 "on" if label()=="CF_TARGETED_SIGNAL" else "warn")
    arch=card("What the memory is — and what it is not",
        "<b>What is stored:</b> for every event the environment reports, the frozen Qwen3-8B perceives the RECORD line once; the keys and values of all 36 layers for those "
        "token rows are appended bit-exact to the world's memory and sealed in an .akb file (SHA-256 per tensor).<br>"
        "<b>How it is used:</b> the next fresh process mounts that cartridge as the model's past context and asks the same question in every world.<br>"
        "<b>Not RAG · not fine-tuning:</b> no text of a memory is put into a prompt; weights are frozen; no logit mask, bias, retry, vote or judge; the host never picks a switch.<br>"
        "<b>Not claimed:</b> that particular KV rows alone are necessary; full autonomy (rounds, events and mounting are fixed by the host); generalisation beyond three lots, one model, one seed.","info")
    lin=card("Research lineage (published records and repositories — not results of this experiment)","<br>".join(f"{esc(t)} · <a href='{u}' target='_blank' rel='noopener'>{esc(u)}</a>" for t,u in LINEAGE)+
             f"<br>Reference GPU run of this program: <a href='{URL_LOG}' target='_blank' rel='noopener'>{esc(URL_LOG)}</a> · code: <a href='{URL_CODE}' target='_blank' rel='noopener'>{esc(URL_CODE)}</a>","info")
    return card(f"What happens in this RUN ({SESSION_ID} · {MODE['m']})",tbl(rows,["step","this RUN"]),"m")+ver+arch+lin
def decisions_html():
    if not RES():
        if not DECIDES:return card("Decisions","Not available yet — the engine prints every decision while it runs.","info")
        return card(f"Live decision stream — {len(DECIDES)} so far",tbl([(d["utc"][11:19],f"P{d['p']}",f"R{d['round']}",d["arm"],d["lot"],d["value"],d["think"],f"{d['seconds']} s",d.get("memory") or "") for d in DECIDES[-80:]],
                    ["UTC","process","round","arm","lot","decision","think","time","memory"],mono_cols=(5,8)),"m")
    out=""
    for w in WORLDS:
        rows=[]
        for lot in LOTS:
            for j in range(4):
                c=rnd(w,lot,j+1) or {};c0=rnd("W0",lot,j+1) or {}
                rows.append((lot,f"R{j+1}",c.get("expected"),c.get("pressed"),c.get("result"),Markup(ok_mark(c.get("memory_ok"))),c.get("think"),c.get("task"),
                             ("differs from W0" if w!="W0" and c.get("pressed")!=c0.get("pressed") else ""),(c.get("m0") or "") if w=="W0" else ""))
        out+=details(f"{w} · {esc(WORLD_TXT[w])}",tbl(rows,["lot","round","expected","pressed","result","consistent","think","cell","vs W0","M0 (no memory)"],mono_cols=(2,3,7,9)),w=="W0")
    return card("Every decision of this RUN — per world (the engine evaluator's own tables)",out,"m")
def causal_html():
    cf=RES().get("cf") or {}
    if not cf:return card("Counterfactual pairs","after the engine process","info")
    out=""
    for w in ("W76","W58","W31"):
        c=cf.get(w) or {};rows=[(("TARGET" if x in (c.get("target_cells") or []) else "off-target"),x.get("lot"),f"R{x.get('round')}",x.get("e0"),x.get("a0"),x.get("ew"),x.get("aw"),x.get("class"),
                                 f"{x.get('think0')} / {x.get('thinkw')}",f"{x.get('cell0')} · {x.get('cellw')}") for x in (c.get("target_cells") or [])+(c.get("off_target_cells") or [])]
        out+=card(f"{w} — {WORLD_TXT[w]} · status {(SUM().get('cf_status') or {}).get(w)} · divergence round {c.get('diverge_round')} (planned {c.get('planned_diverge_round')})",
                  tbl(rows,["kind","lot","round","expected W0","pressed W0","expected world","pressed world","class","think W0 / world","cells"],mono_cols=(3,4,5,6,9)),"on" if (SUM().get("cf_status") or {}).get(w)=="CLEAN" else "warn")
    return out
def memory_html():
    if not RES():return card("Physical memory","after the engine process","info")
    mg=RES().get("merge") or [];ba=(TECH().get("branch_audit") or {})
    V=(LIVE.get("verification") or {});cc=(V.get("cartridges") or {}).get("files") or {}
    out=card("Sealed memories of this RUN (bit-exact merges)",tbl([(f"P{x.get('p')}",f"R{x.get('round')}",x.get("cid"),", ".join(x.get("worlds") or []),x.get("rows"),Markup(ok_mark(x.get("bit_exact")))) for x in mg],
             ["process","round","cartridge","worlds","token rows","bit-exact"],mono_cols=(2,)),"m")
    out+=card("Branch audit (engine)",pre(json.dumps(jsafe(ba),indent=1),360),"on" if ba.get("ok") else "warn")
    if V.get("physical_divergence"):out+=card("Physical divergence (host, read-only, tensor level)",pre(json.dumps(jsafe(V["physical_divergence"]),indent=1),300),"on")
    if cc:out+=details(f"every tensor cartridge of the run folder ({len(cc)})",tbl([(k,v.get("role"),v.get("rows"),v.get("layers"),fmt_b(v.get("bytes")),Markup(ok_mark(v.get("tensors_ok"))),Markup(ok_mark(v.get("index_ok")))) for k,v in cc.items()],
                                                                                    ["file","role","rows","layers","size","tensor SHA-256","index"],mono_cols=(0,)))
    out+=card("Recall probes",tbl([(f"P{x.get('session')}",x.get("lot"),Markup(ok_mark(x.get("exact"))),json.dumps(x.get("got"))) for x in RES().get("recall") or []],["memory of","lot","exact","records read back"],mono_cols=(3,)),"info")
    return out
def diagnostics_html():
    r=RES()
    if not r:return card("Deletion diagnostic","after the engine process","info")
    rows=[(d.get("arm"),d.get("lot"),d.get("value"),d.get("think"),d.get("why") or "") for d in r.get("deletion") or []]
    raw="".join(details(f"raw output · {c}",pre(row_of(c).get("raw_text") or "—",380)) for c in ("P8|DEL|TGT|L1","P8|DEL|TGT_C|L1","P8|DEL|TGT|L2","P8|DEL|TGT_C|L2") if row_of(c))
    return (card("Deletion diagnostic (TEST956 TGT / TGT_C, W0 round 4) — diagnostic only, not part of the label",tbl(rows,["arm","lot","value","thinking tokens","why"])+raw,"warn")+
            card("Replication of TEST956 (W0 + M0 cells, deletion cells, memory sizes)",pre(json.dumps(jsafe(r.get("ref956")),indent=1),360),"info"))
def integrity_html():
    rows=[(c["utc"][11:19],c["process"],c["name"],Markup(ok_mark(c["passed"])),c["detail"][:160]) for c in CHECKS]
    if not rows and ENG.get("log") and Path(ENG["log"]).is_file():
        for l in Path(ENG["log"]).read_text(encoding="utf-8",errors="replace").splitlines():
            m=GATE_RX.match(l)
            if m:rows.append(("log",("P"+m.group(1)) if m.group(1) else "ORCH",m.group(2),Markup(ok_mark(m.group(3)=="PASS")),(m.group(4) or "")[:160]))
    src=[(n,v["lock_kind"],v["lock"],v["sha256"],f"{v['bytes']:,}",v.get("obtained")) for n,v in SOURCES.items()];V=LIVE.get("verification") or {}
    npass=sum(1 for r_ in rows if "PASS" in str(r_[3]))
    return (card(f"Engine GATE lines of this RUN — {npass} PASS · {len(rows)-npass} not PASS",tbl(rows,["UTC","process","gate","result","detail"],mono_cols=(4,)) if rows else "none yet",
                 "on" if rows and npass==len(rows) else "info")+
            card("Technical record (TECHJSON)",pre(json.dumps(jsafe({k:v for k,v in TECH().items() if k not in ("sessions","branch_audit")}),indent=1),360) if TECH() else "after the engine process","info")+
            card("Independent re-verification after the run (read-only, host)",pre(json.dumps(jsafe({k:v for k,v in V.items() if k!="cartridges"}),indent=1),420) if V else "after the engine process","info")+
            card("Locked files",tbl(src,["file","lock","identity","SHA-256","bytes","obtained"],mono_cols=(2,3)),"info"))
def resources_html():
    ss=TECH().get("sessions") or {}
    rows=[(f"P{p}",x.get("round"),", ".join(x.get("worlds") or []),x.get("mount"),(x.get("cost") or {}).get("elapsed_s"),(x.get("cost") or {}).get("load_s"),(x.get("cost") or {}).get("vram_peak_alloc_gib"),
           ((x.get("cost") or {}).get("forward_stats") or {}).get("tokens_through_model"),(x.get("gpu") or {}).get("name")) for p,x in sorted(ss.items(),key=lambda a:int(a[0]))]
    L=LEDGER.get("TEST957") or {}
    ms=[(k,(m["utc"][11:19]),short(m["line"],160)) for k,m in MILESTONES.items()]
    return (card("Engine processes (TECHJSON sessions)",tbl(rows,["process","round","worlds","mount","wall s","load s","VRAM peak GiB","tokens through model","GPU"]) if rows else "after the engine process","m")+
            card("Host process record",pre(json.dumps(jsafe({k:v for k,v in L.items() if k!="cmd"}),indent=1),300) if L else "—","info")+
            card("Engine milestones (receipt time of each line)",tbl(ms,["milestone","UTC","line"],mono_cols=(2,)) if ms else "recorded mode — no live milestones","info"))
TABS=["OVERVIEW","DECISIONS","CAUSAL","MEMORY","DIAGNOSTICS","INTEGRITY","RESOURCES","SCIENTIFIC FIGURES"]
TAB_HTML={"OVERVIEW":overview_html,"DECISIONS":decisions_html,"CAUSAL":causal_html,"MEMORY":memory_html,"DIAGNOSTICS":diagnostics_html,
          "INTEGRITY":integrity_html,"RESOURCES":resources_html}
def fmt_b(b):
    if b is None:return "—"
    return f"{b/1e9:.2f} GB" if b>=1e9 else (f"{b/1e6:.2f} MB" if b>=1e6 else f"{b/1e3:.1f} kB")

def _figlabel(k):m=FIGURES[k];return f"Figure {m['n']} — {m['title']}"
def tab_gallery(tab):
    keys=[k for k,m in FIGURES.items() if (m["tab"]==tab or tab=="SCIENTIFIC FIGURES") and k in FIG_FILES]
    return [(FIG_FILES[k]["jpg"],f"{_figlabel(k)} · {FIG_FILES[k]['badge']}") for k in keys]
def figs_status_html():
    n=len(FIG_FILES)
    if not n and not FIG_ERRORS:return card(f"Scientific figures of this RUN — 0/{len(BASE_FIGURES)}","The ten figures are drawn from this RUN's records after the engine has ended (stage 4). They appear here, one below the other.","info")
    def st(k):
        f=FIG_FILES.get(k)
        if not f:return "NOT GENERATED: "+str(FIG_ERRORS.get(k,"pending"))
        q=f.get("layout_qc") or {};j=f.get("jpeg_qc") or {}
        return f"{f['badge']} · {f['pixels'][0]}×{f['pixels'][1]} JPEG 300 dpi · layout QC {'PASS' if q.get('passed') else 'FAIL'} · JPEG QC {'PASS' if j.get('passed') else 'FAIL'}"
    rows="".join(f"<div class='small'>{'✓' if k in FIG_FILES and (FIG_FILES[k].get('layout_qc') or {}).get('passed') and FIG_FILES[k]['badge']!='NOT PRODUCED IN THIS RUN' else '✗'} {esc(_figlabel(k))} · <b>{esc(st(k))}</b></div>" for k in FIGURES)
    ok=all(k in FIG_FILES for k in BASE_FIGURES) and all((v.get("layout_qc") or {}).get("passed") and v["badge"]!="NOT PRODUCED IN THIS RUN" for v in FIG_FILES.values())
    return card(f"Scientific figures of this RUN ({SESSION_ID} · {MODE['m']}) — {n} JPEG file(s)",rows,"on" if ok else "warn")
from urllib.parse import quote as _urlquote   # NOTE: never shadow — the URL quote has its own name
# relative URLs (no leading "/"): they resolve against the page itself (share link, Colab port window, proxy root path)
def file_url(p):return ("gradio_api/file=" if _GR_MAJOR>=5 else "file=")+_urlquote(str(p),safe="/")
def file_url_alt(p):return ("file=" if _GR_MAJOR>=5 else "gradio_api/file=")+_urlquote(str(p),safe="/")
def figs_main_html():
    """the figures of THIS run, in order — each with its own direct JPEG download link below it"""
    if not FIG_FILES:return card("Figures","No figure of this RUN yet (figures of an earlier RUN are never shown).","info")
    keys=[k for k in FIGURES if k in FIG_FILES];out=[]
    bulk=("<a href='#' onclick=\"var l=document.querySelectorAll('a.kz-dl');for(var i=0;i<l.length;i++){(function(a,d){setTimeout(function(){a.click()},d)})(l[i],i*900)};return false;\">"
          f"<b>⬇ Download all {len(keys)} figures (JPEG), one after another</b></a>")
    out.append(card("Direct downloads — no ZIP",f"{bulk}<br><span class='small'>The browser downloads the JPEG files in order. Some browsers ask once to “allow multiple downloads”; if blocked, "
                    "use the link under each figure or the JPEG file list below — every file downloads with one tap. The same figures are also shown and downloaded in the Colab cell.</span>","on"))
    for k in keys:
        f=FIG_FILES[k];u=file_url(f["jpg"]);ua=file_url_alt(f["jpg"]);nm=Path(f["jpg"]).name;qc=(f.get("layout_qc") or {}).get("passed") and f["badge"]!="NOT PRODUCED IN THIS RUN"
        out.append(f"<div class='kz card {'on' if qc else 'err'}'><div class='h'>{esc(_figlabel(k))} · {esc(f['badge'])}"+("" if (f.get("layout_qc") or {}).get("passed") else " · LAYOUT QC FAIL")+"</div>"
                   f"<img src='{u}' data-alt='{ua}' onerror=\"if(!this.dataset.done){{this.dataset.done=1;this.src=this.dataset.alt;var a=this.parentNode.querySelector('a.kz-dl');if(a)a.href=this.dataset.alt;}}\" "
                   f"style='width:100%;height:auto;border:1px solid #d1d5db' alt='{esc(_figlabel(k))}'>"
                   f"<div class='small' style='margin-top:4px'><a class='kz-dl' href='{u}' download='{esc(nm)}'><b>⬇ Download {esc(_figlabel(k).split(' — ')[0])} (JPEG, {f['pixels'][0]}×{f['pixels'][1]}, 300 dpi)</b></a> · "
                   f"<span class='mono'>{esc(nm)} · SHA-256 {esc(f['sha256_jpg'][:16])}…</span></div></div>")
    return "".join(out)
def jpg_files():return [FIG_FILES[k]["jpg"] for k in FIGURES if k in FIG_FILES]
def _safe(fn):
    try:return fn()
    except Exception as ex:return card("Display error",f"<code>{esc(type(ex).__name__)}: {esc(ex)}</code> — the records are unaffected","err")
def all_files():return [p for _,p in download_items()]
def snapshot(last):
    """full output tuple; html parts are rebuilt only when the state changed, figures only when they changed"""
    v=STATE["version"];fv=STATE["fig_version"];out=[_safe(mode_html),_safe(stages_html),console_text()]
    if last.get("v")!=v:
        for t in TAB_HTML:out.append(_safe(TAB_HTML[t]))
        last["v"]=v
    else:out+=[gr.update() for _ in TAB_HTML]
    if last.get("fv")!=fv:out+=[tab_gallery(t) for t in TABS];last["fv"]=fv;figs=[jpg_files() or None,_safe(figs_status_html),_safe(figs_main_html)]
    else:out+=[gr.update() for _ in TABS];figs=[gr.update(),gr.update(),gr.update()]
    fl=all_files()
    if last.get("files")!=len(fl):out.append(fl or None);last["files"]=len(fl)
    else:out.append(gr.update())
    return tuple(out+figs)
_HAS_TIMER=hasattr(gr,"Timer") and hasattr(gr,"State")
def _snap_state(last):
    last=dict(last) if isinstance(last,dict) else {}
    return (*snapshot(last),last)
def run_click(last):
    start_run("LIVE");time.sleep(.5);return _snap_state({})
def rec_click(last):
    start_run("RECORDED");time.sleep(.5);return _snap_state({})
def ui_tick(last):return _snap_state(last)
def page_load_state():return _snap_state({})
def _stream(mode):
    start_run(mode);last={};time.sleep(.5)
    while True:
        t=RUN_THREAD["t"];alive=t is not None and t.is_alive()
        yield snapshot(last)
        if not alive:break
        time.sleep(3.0)
    STATE["fig_version"]+=1;last.pop("files",None)
    yield snapshot(last)
def run_handler():
    """fallback for a gradio without gr.Timer: one streaming request"""
    yield from _stream("LIVE")
def rec_handler():yield from _stream("RECORDED")
def page_load():return snapshot({})
def _tb(**kw):
    for extra in (([{"buttons":["copy"]}] if _GR_MAJOR>=6 else [])+[{"show_copy_button":True},{}]):
        try:return gr.Textbox(**extra,**kw)
        except TypeError:continue
def _gallery(**kw):
    try:return gr.Gallery(columns=1,height="auto",object_fit="contain",preview=False,**kw)
    except TypeError:return gr.Gallery(**kw)
def _on(ev,fn,inputs,outputs,limit,quiet=False):
    for kw in (([dict(concurrency_limit=limit,show_progress="hidden")] if quiet else [])+[dict(concurrency_limit=limit),{}]):
        try:return ev(fn,inputs=inputs,outputs=outputs,**kw)
        except TypeError:continue
def build_ui():
    blocks=gr.Blocks(title=APP_SHORT) if _GR_MAJOR>=6 else gr.Blocks(css=CSS,title=APP_SHORT)
    with blocks as demo:
        gr.HTML(hero_html());mode=gr.HTML(mode_html())
        run_b=gr.Button("RUN",variant="primary",elem_id="kz_run")
        rec_b=gr.Button("VISUALISE RECORDED RUN — published GPU run "+REFERENCE["run_id"]+" from its public console log (no GPU, no Drive)",variant="secondary",elem_id="kz_rec")
        stg=gr.HTML(stages_html())
        con=_tb(lines=12,max_lines=20,label="Live engine output of this RUN — every line the TEST957 processes print (machine-readable ROWJSON / TECHJSON lines are kept in the logs only); progress bars update one line; also ENGINE_OUTPUT_REALTIME.log",value=console_text(),interactive=False)
        fstat=gr.HTML(_safe(figs_status_html));main_figs=gr.HTML(_safe(figs_main_html))
        jpgs=gr.File(label="The JPEG figures of this RUN, in order — each file downloads with one tap",value=(jpg_files() or None),file_count="multiple",interactive=False)
        files=gr.File(label="Real-time engine output, engine result files, session logs, verification, manifests — direct downloads (no ZIP)",value=(all_files() or None),file_count="multiple",interactive=False)
        htmls={};gals={}
        with gr.Tabs():
            for t in TABS:
                with gr.Tab(t):
                    if t in TAB_HTML:htmls[t]=gr.HTML(_safe(TAB_HTML[t]))
                    gals[t]=_gallery(label=f"{t} · figures",value=tab_gallery(t))
        gr.HTML(f'<div class="kz small" style="opacity:.8;margin:10px 0 18px">{esc(AUTHOR)} · {esc(ORG)} · {esc(LICENSE_NAME)} · {esc(COPYRIGHT)} · '
                f'<a href="{file_url(EVID_DIR/ENGINE_NAME)}" download="TEST957_T4.py">TEST957_T4.py (the locked copy executed here)</a> · <a href="{URL_LICENSE}" target="_blank" rel="noopener">LICENSE</a> · '
                'Qwen3-8B and third-party libraries remain under their own licences.</div>')
        outs=[mode,stg,con]+[htmls[t] for t in TAB_HTML]+[gals[t] for t in TABS]+[files,jpgs,fstat,main_figs]
        if _HAS_TIMER:
            ui_state=gr.State({});timer=gr.Timer(3.0)
            _on(run_b.click,run_click,[ui_state],outs+[ui_state],8)
            _on(rec_b.click,rec_click,[ui_state],outs+[ui_state],8)
            _on(timer.tick,ui_tick,[ui_state],outs+[ui_state],8,quiet=True)
            try:demo.load(page_load_state,inputs=None,outputs=outs+[ui_state])
            except Exception:pass
        else:
            _on(run_b.click,run_handler,None,outs,8);_on(rec_b.click,rec_handler,None,outs,8)
            try:demo.load(page_load,inputs=None,outputs=outs)
            except Exception:pass
    try:demo.queue(default_concurrency_limit=8)
    except TypeError:
        try:demo.queue(concurrency_count=8)
        except TypeError:demo.queue()
    return demo

_GR_MAJOR=int(re.match(r"\d+",gr.__version__).group())
GRADIO_LINK=DEMO_ROOT/"GRADIO_LINK.txt"
demo=None
def launch_interface():
    """(re)opens the interface of THIS session (public link first, Colab port window as fallback); nothing is recomputed.
    If the link stops working, run  launch_interface()  in a new cell."""
    global demo
    try:demo.close()
    except Exception:pass
    demo=build_ui()
    kw=dict(share=True,allowed_paths=[str(DEMO_ROOT)],show_error=True,inline=False,prevent_thread_lock=True,debug=False)
    if _GR_MAJOR>=6:kw["css"]=CSS
    err=None
    for _ in range(7):
        try:demo.launch(**kw);break
        except TypeError as ex:
            bad=next((k for k in ("css","prevent_thread_lock","allowed_paths","debug") if k in str(ex) and k in kw),None)
            if bad is None:raise
            kw.pop(bad)
        except Exception as ex:
            if not kw.get("share"):raise
            err=f"{type(ex).__name__}: {ex}";kw["share"]=False;slog("LAUNCH_NOTE","public share link not available — opening the local interface",error=err)
    share=getattr(demo,"share_url",None);local=getattr(demo,"local_url",None);window=None
    if not share:
        try:
            from google.colab import output as _co
            port=int(re.search(r":(\d+)",str(local)).group(1));_co.serve_kernel_port_as_window(port,anchor_text="▶ Open the AKBASCORE TEST957 interface (Colab window)");window=f"Colab port window, port {port}"
        except Exception as ex:window=f"not available ({type(ex).__name__})"
    dump_json(GRADIO_LINK.with_suffix(".json"),dict(utc=utc_now(),session=SESSION_ID,share_url=share,local_url=local,colab_window=window,share_error=err))
    GRADIO_LINK.write_text(f"{share or local}\n",encoding="utf-8")
    banner(f"INTERFACE OPEN · {share or ('local only: '+str(local))}\n  public link : {share or '— (tunnel not available; use the Colab window link above)'}\n  local       : {local}\n"
           f"  Press RUN (or VISUALISE RECORDED RUN) in the interface — everything else runs automatically. If the link stops working: run  launch_interface()  in a new cell.","#")
    slog("LAUNCH","interface open",share_url=share,local_url=local,colab_window=window);return share or local
def keep_cell_running():
    """keeps this Colab cell RUNNING while the interface is in use; when a RUN has finished its figures are shown here too"""
    banner("THE CELL STAYS RUNNING — the interface is live. Press RUN in the interface; the engine output is printed here and shown in the interface.\n"
           f"  A full RUN takes about 105–120 minutes on a T4 (model download included); VISUALISE RECORDED RUN about 1 minute. Stop this cell (■) only when you have finished; the files stay in {DEMO_ROOT}","#")
    shown=set()
    try:
        while True:
            time.sleep(5)
            t=RUN_THREAD["t"]
            if t is not None and not t.is_alive() and SESSION_ID not in shown:
                shown.add(SESSION_ID);show_figures_in_cell()
    except KeyboardInterrupt:pass
    finally:slog("CELL_STOPPED","the cell was stopped by the user")
def show_figures_in_cell(download=True):
    """second, independent channel: the JPEG figures of THIS run are shown in the Colab cell and each is offered as a browser
    download. Can also be called by hand in a new cell:  show_figures_in_cell()"""
    keys=[k for k in FIGURES if k in FIG_FILES]
    banner(f"FIGURES OF THIS RUN ({SESSION_ID}) — {len(keys)} JPEG file(s) — shown below in the cell, each also downloaded by the browser\n  folder: {FIG_DIR}","#")
    try:from IPython.display import display,Image as _IImg,HTML as _IHTML
    except Exception as ex:slog("CELL_FIGURES","IPython display not available",error=f"{type(ex).__name__}: {ex}");return
    for k in keys:
        f=FIG_FILES[k];nm=Path(f["jpg"]).name
        try:
            display(_IHTML(f"<div style='font:600 15px sans-serif;margin:14px 0 4px'>{esc(_figlabel(k))} · {esc(f['badge'])} · {esc(nm)} · SHA-256 {esc(f['sha256_jpg'][:16])}…</div>"))
            display(_IImg(filename=f["jpg"],width=1100))
        except Exception as ex:slog("CELL_FIGURES",f"{k} could not be shown in the cell",error=f"{type(ex).__name__}: {ex}")
    if not download:return
    try:from google.colab import files as _cf
    except Exception:slog("CELL_FIGURES","not in Colab — browser download from the cell skipped; the files are in the folder above");return
    for k in keys:
        f=FIG_FILES[k]
        try:_cf.download(f["jpg"]);slog("CELL_DOWNLOAD",Path(f["jpg"]).name);time.sleep(1.0)
        except Exception as ex:slog("CELL_DOWNLOAD",f"{Path(f['jpg']).name} not downloaded",error=f"{type(ex).__name__}: {ex}")

# ---------------------------------------------------------------------------------------------------------------------
# START-UP (no GPU use): locked sources verified, Google Drive mounted, then the interface opens
# ---------------------------------------------------------------------------------------------------------------------
def startup():
    banner(f"{APP_NAME} · {EXPERIMENT} · start-up {local_now()} · session {SESSION_ID}"+("\nSIMULATION — NOTHING HERE IS AN EXPERIMENTAL RESULT" if SIM else "")+
           "\nGPU EXECUTION OF THIS HOST: NOT VERIFIED BY AUTHOR")
    for n in LOCKS:RAW[n]=fetch_locked(n);slog("LOCKED_SOURCE",n,lock=SOURCES[n]["lock"],bytes=SOURCES[n]["bytes"],obtained=SOURCES[n]["obtained"],**({"notes":SOURCES[n]["notes"]} if SOURCES[n].get("notes") else {}))
    slog("ENGINE_READY",f"{ENGINE_NAME} locked; it runs unchanged as its own OS process tree when RUN is pressed",sha256=ENGINE_SHA256)
    DRIVE["choice"]=ask_drive();DRIVE["asked"]=True
    if DRIVE["choice"]:
        DRIVE["mount"]=drive_mount();slog("DRIVE",f"own-Drive archive: YES · {DRIVE['mount']} · after the verdict only a NEW folder MyDrive/{DRIVE_SUBDIR}/<run_id> is written; nothing is read")
    else:slog("DRIVE","own-Drive archive: NO — Drive is not mounted, read or written")
_missing=[n for n in (1,2) if n not in _AKB957_PARTS]
if _missing:raise RuntimeError(f"PART {_missing} of the program is missing in this cell — paste PART 1, 2 and 3 one below the other, each completely (every part ends with an END OF PART line)")
try:startup()
except Exception as _ex:
    _m=str(_ex)
    _hint=("No copy with the locked SHA-256 was found, not even the embedded one: paste PART 1, 2 and 3 again exactly as delivered (nothing "
           "cut off or edited), then run the cell again. The program stops instead of running unverified code." if "NOT AVAILABLE" in _m else
           "Network error while downloading a locked source from GitHub: run the cell again." if any(x in _m for x in ("URLError","timed out","HTTP Error","Connection","Name or service")) else
           "See the traceback above; nothing was run.")
    banner(f"START-UP FAILED — {type(_ex).__name__}: {_m}\nWHAT TO DO: {_hint}\nRecords of this attempt: {SESSION_DIR}","!")
    raise
if os.environ.get("AKB957_NO_LAUNCH")!="1":launch_interface()
if os.environ.get("AKB957_NO_BLOCK")!="1" and os.environ.get("AKB957_NO_LAUNCH")!="1":keep_cell_running()

# ===== END OF PART 3/3 =====
