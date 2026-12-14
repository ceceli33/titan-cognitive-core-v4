# =====================================================================================================================
# AKBASCORE SILICON HIPPOCAMPUS · TEST937 LIVE RESEARCH DEMONSTRATION (Gradio, Silicon Hippocampus 1.5 / SH745 infrastructure)
# Model-routed memory services over a persistent CUT3 cartridge bank: the frozen Qwen3-8B routes its own SCAN · CHECK · ACQUIRE ·
# RESOLVE · STOP · MEMORY services (ROUTE ABI), writes what it learned as a physical cartridge and reuses it in a fresh process.
#   ENGINE (own OS processes): the locked TEST937 program 937_T4.py (raw SHA-256 18ebc8aa…) executed BYTE-FOR-BYTE, unchanged:
#                             supervisor → worker A (real 936 bank · routed panel · D0/D1 renderer diagnostics · bank growth)
#                             → bank sealed → worker B (fresh process · sealed bank read-only · routed reuse · bank-vs-empty pair)
#   HOST (this program)     : starts the engine, receives every line it prints, re-verifies the run read-only (receipt SHA-256,
#                             the engine's own offline --recompute, every bank cartridge and tensor SHA-256), draws eight JPEG
#                             figures from THIS run's records and offers every figure and record for direct download (no ZIP).
# Qwen/Qwen3-8B (rev b968826d) · NF4 double-quant frozen · FP16 · FP32 RoPE · CUT3 · ONE NVIDIA Tesla T4 · ONE Google Colab cell
# PART 1 / 3 — identity, locks, embedded 937_T4.py, logs, pipeline state, pre-check and the engine process
# ---------------------------------------------------------------------------------------------------------------------
# HOW TO RUN  Paste PART 1, 2 and 3 one below the other into ONE Colab cell (T4 runtime, fresh) and run it. Each part ends with
#             an END OF PART line — check that line after every paste. No upload is needed: 937_T4.py is embedded byte-exact and
#             its SHA-256 is verified before use (fallback: the repository launcher, whose payload is parsed — never executed —
#             and checked against the same lock). Google Drive is mounted at start-up (TEST937 reads the 936 / 935 runs there).
#             The interface opens with ONE main button: RUN (≈ 12–20 min on a T4, model download included). A second button,
#             VISUALISE RECORDED RUN, re-verifies the published GPU run 20261214T151017Z_b314f7 from Drive (read-only copy) and
#             draws the same eight figures without using the GPU — it is labelled as a recorded run everywhere.
# STATUS      The host program was NOT executed on a GPU by its author (CPU simulation of its code paths + recorded-run mode only).
#             937_T4.py itself is the GPU-executed TEST937 program (repository 937.log, Tesla T4, LABEL NDC937_GO).
# AUTHOR      Mustafa Akbaş · AkbasCore AI Teknoloji · Mersin, Türkiye · Copyright © 2026 Mustafa Akbaş
#             AKBASCORE RESEARCH SOFTWARE LICENSE — https://github.com/ceceli33/titan-cognitive-core-v4?tab=License-1-ov-file
#             Qwen3-8B and third-party libraries remain governed by their own licences.
# =====================================================================================================================
import os,sys,re,io,ast,json,time,html,math,shutil,hashlib,platform,threading,traceback,subprocess,importlib.util,textwrap,types,gc,glob,difflib
from pathlib import Path
from datetime import datetime,timezone
from collections import OrderedDict,deque
os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS",None)
def _pip(*pk):subprocess.check_call([sys.executable,"-m","pip","install","-q",*pk])
for _m,_p in (("numpy","numpy"),("matplotlib","matplotlib"),("PIL","pillow"),("psutil","psutil")):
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
SIM=os.environ.get("AKB937_SIM")=="1"          # code author's CPU simulation only (the engine's own --simulate mode) — never an experimental result

# ---------------------------------------------------------------------------------------------------------------------
# identity, locks, colours
# ---------------------------------------------------------------------------------------------------------------------
APP_NAME="AKBASCORE SILICON HIPPOCAMPUS";APP_SUB="TEST937 · Model-Routed Memory Services over a Persistent CUT3 Cartridge Bank · ROUTE ABI"
APP_SHORT="AKBASCORE Silicon Hippocampus · TEST937 · Qwen3-8B · T4 · ROUTE ABI";CODE_VERSION="SH937-demo-1.0";EXPERIMENT="TEST937"
AUTHOR="Mustafa Akbaş";ORG="AkbasCore AI Teknoloji";PLACE="Mersin, Türkiye"
LICENSE_NAME="AKBASCORE RESEARCH SOFTWARE LICENSE";COPYRIGHT="Copyright © 2026 Mustafa Akbaş"
REPO="https://github.com/ceceli33/titan-cognitive-core-v4";RAW_BASE="https://raw.githubusercontent.com/ceceli33/titan-cognitive-core-v4/main/"
URL_LICENSE=REPO+"?tab=License-1-ov-file";URL_CODE=REPO+"/blob/main/launcher_937_T4_cell.py";URL_LOG=REPO+"/blob/main/937.log"
ENGINE_NAME="937_T4.py";ENGINE_SHA256="18ebc8aa486a7ed9d2ffc47ce7750ccdb659b640e630b22c92e0f546d78d8940"
ENGINE_CANONICAL="82c56c11ab93b47fe8789e16bc4f6afb695b48f3b06dba37706c31e52074723f"      # the engine's own canonical SHA (checked by its G0 gate)
LAUNCHER_NAME="launcher_937_T4_cell.py";LAUNCHER_BLOB="eacc123b68071c1fbe8284ac23e95699030d548c"   # repository launcher that carries 937_T4.py
LOCKS=OrderedDict([("937_T4.py",("sha256",ENGINE_SHA256)),                                  # TEST937 program — executed byte-for-byte
                   ("LICENSE.md",("git_blob","9aad4724d1072f9e56486650a9527380c867a53b"))])
MODEL_ID="Qwen/Qwen3-8B";MODEL_REV="b968826d9c46dd6066d109eabc6255188de91218"
DRIVE_MOUNT=Path("/content/drive")
SOURCE936_DIR=DRIVE_MOUNT/"MyDrive"/"AKBASCORE_TEST936_T4"/"20261214T132040Z_98194a"         # read by the engine (read-only)
SOURCE935_DIR=DRIVE_MOUNT/"MyDrive"/"AKBASCORE_TEST935_T4"/"20261214T095533Z_1884c2"
REFERENCE=dict(run_id="20261214T151017Z_b314f7",label="NDC937_GO",zip_sha256="1da60d2e4c1425caba92ce418d60f642ee97afc65a91dbb24ebcff4da7822a5e",
               zip_bytes=54749201,drive_dir=str(DRIVE_MOUNT/"MyDrive"/"AKBASCORE_TEST937_T4"/"20261214T151017Z_b314f7"))
# labels of the earlier tests of this line of work — read from the repository logs NNN.log (not results of this experiment)
HISTORY=[("928","native appraisal · bounded live recursion","NDC928_REGRESSION_PASS"),("929","decomposed native appraisal · UNKNOWN terminal","NDC929_REGRESSION_PASS"),
         ("930","self-named records · first bounded LIVE loop","NDC930_BOUNDED_LIVE_RECURSION_PASS"),("931","physical continuity across a process boundary","TECHNICAL_STOP"),
         ("932","native selective memory bank (STORE / SKIP)","TECHNICAL_STOP"),("933","recall + growth of the real 932 bank","NDC933_PARTIAL"),
         ("934","native SAME / DIFF recall loop","NDC934_PARTIAL"),("935","bank-level SCAN + recall loop","NDC935_GO"),
         ("936","ROUTE ABI: model-routed services","NDC936_PARTIAL"),("937","ROUTE ABI: neutral state rendering","(this experiment)")]
GATES_936=OrderedDict([("G0","PASS"),("R1","PASS"),("M0","PASS"),("M1","PASS"),("M2","PASS"),("N1","PASS"),("N2","FAIL"),("P1","PASS"),("S1","PASS"),("E1","COMPLETE"),
                       ("R2","NOT_EXERCISED")])                                                    # 936.log SUMMARY (repository)
COL=dict(ROUTE="#6D28D9",TROUTE="#1D4ED8",PROUTE="#0F766E",RSCAN="#C2410C",RCHECK="#A16207",RANSWER="#047857",RMEMORY="#0E7490",APPR="#6B7280",
         INVALID="#B91C1C",ENV="#BE185D",BANK="#7C2D12",A="#4338CA",B="#0F766E",ENG="#6D28D9",HOST="#374151")
FILL=dict(ROUTE="#EDE9FE",TROUTE="#DBEAFE",PROUTE="#CCFBF1",RSCAN="#FFEDD5",RCHECK="#FEF3C7",RANSWER="#D1FAE5",RMEMORY="#CFFAFE",APPR="#F3F4F6",INVALID="#FEE2E2")
OK_COL="#08785B";NEU="#374151";BG="#FFFFFF";INK="#111827";INK2="#374151";MUTED="#6B7280";RULE="#D1D5DB";PANEL="#F8FAFC";RED="#B91C1C";AMBER="#B45309"
SESSIONS=("TEST937",);SCOL={"TEST937":COL["ENG"]};SNAME={"TEST937":"TEST937"}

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
DEMO_ROOT=Path(os.environ.get("AKB937_DEMO_ROOT") or (_CROOT/"AKBASCORE_TEST937_DEMO"));EVID_DIR=DEMO_ROOT/"locked_sources"
SESSION_ID=SESSION_DIR=FIG_DIR=DATA_DIR=SESSION_LOG=SESSION_EVENTS=ENGINE_OUT=RUN_SUMMARY=MANIFEST=VERIFY_FILE=RUN_ROOT=None
def _session_paths(sid):
    """every RUN gets its own ID and folder (figures, records, logs)"""
    global SESSION_ID,SESSION_DIR,FIG_DIR,DATA_DIR,SESSION_LOG,SESSION_EVENTS,ENGINE_OUT,RUN_SUMMARY,MANIFEST,VERIFY_FILE,RUN_ROOT
    SESSION_ID=sid;SESSION_DIR=DEMO_ROOT/"sessions"/sid;FIG_DIR=SESSION_DIR/"figures";DATA_DIR=SESSION_DIR/"records"
    SESSION_LOG=SESSION_DIR/"SESSION.log";SESSION_EVENTS=SESSION_DIR/"SESSION_EVENTS.jsonl";ENGINE_OUT=SESSION_DIR/"ENGINE_OUTPUT_REALTIME.log"
    RUN_SUMMARY=SESSION_DIR/"RUN_SUMMARY.txt";MANIFEST=SESSION_DIR/"SHA256_MANIFEST.json";VERIFY_FILE=DATA_DIR/"POST_RUN_VERIFICATION.json"
    RUN_ROOT=SESSION_DIR/"run"
    for d in (DEMO_ROOT,DEMO_ROOT/"sessions",SESSION_DIR,FIG_DIR,DATA_DIR,EVID_DIR):d.mkdir(parents=True,exist_ok=True)
    for d in (DEMO_ROOT,DEMO_ROOT/"sessions",SESSION_DIR):os.chmod(d,0o755)
_session_paths(datetime.now().astimezone().strftime("SH937-%Y%m%d-%H%M%S"))
_OUT=sys.stdout;_LOG_LOCK=threading.Lock();CONSOLE=deque(maxlen=600)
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
PROG_OPEN={"open":False}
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
# its lock (SHA-256 of 937_T4.py, git blob of LICENSE.md) is recomputed and found equal, so the cell needs no upload and never runs
# an unverified file.
EMBEDDED={}                                  # filled at the end of PART 1 (generated by the build — do not edit)
def embedded_copy(name):
    import zlib,base64
    if name not in EMBEDDED:return None,"no embedded copy"
    try:b=zlib.decompress(base64.b64decode("".join(EMBEDDED[name])))
    except Exception as ex:return None,f"embedded copy unreadable ({type(ex).__name__})"
    return (b,None) if lock_ok(name,b) else (None,f"embedded copy {lock_id(name,b)[:12]} != lock")
def launcher_payload(src):
    """the repository launcher carries 937_T4.py as PAYLOAD = (\"…\", …): read with ast.literal_eval — the launcher is NEVER executed"""
    import zlib,base64
    tree=ast.parse(src)
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="PAYLOAD" for t in node.targets):
            return zlib.decompress(base64.b64decode("".join(ast.literal_eval(node.value))))
    raise ValueError("no PAYLOAD in the launcher")
def _github(name,timeout):
    req=urllib.request.Request(RAW_BASE+name,headers={"User-Agent":"AKBASCORE-TEST937-DEMO"})
    with urllib.request.urlopen(req,timeout=timeout) as f:return f.read()
def fetch_locked(name,timeout=60):
    """order: verified cache → embedded copy → repository (raw GitHub; 937_T4.py from the launcher's payload) → /content/<name>.
    Every candidate must carry the locked identity; a candidate with another identity is never executed and is reported."""
    p=EVID_DIR/name;want=LOCKS[name][1];notes=[]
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
                if name==ENGINE_NAME:
                    lb=_github(LAUNCHER_NAME,timeout)
                    if git_blob(lb)!=LAUNCHER_BLOB:notes.append(f"GitHub launcher has git blob {git_blob(lb)[:12]}… (not {LAUNCHER_BLOB[:12]}…) — not used")
                    else:
                        b=launcher_payload(lb.decode("utf-8"))
                        if lock_ok(name,b):raw=b;how=f"payload of GitHub {LAUNCHER_NAME} (git blob {LAUNCHER_BLOB[:12]}…, parsed not executed; SHA-256 verified)"
                        else:notes.append("launcher payload SHA-256 is not the lock — not used")
                else:
                    b=_github(name,timeout)
                    if lock_ok(name,b):raw=b;how="GitHub "+RAW_BASE+name+" (lock verified)"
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
                       url=(RAW_BASE+LAUNCHER_NAME if name==ENGINE_NAME else RAW_BASE+name),obtained=how,notes=notes,verified_utc=utc_now())
    return raw

# ---------------------------------------------------------------------------------------------------------------------
# pipeline state
# ---------------------------------------------------------------------------------------------------------------------
STAGES=OrderedDict([
    ("PRECHECK","Pre-flight — one Tesla T4 (cc 7.5), empty GPU, disk, Google Drive with the 936 / 935 runs, locked 937_T4.py (SHA-256 verified), fresh run folder"),
    ("TEST937","TEST937 engine (own OS processes, 937_T4.py unchanged) — supervisor → worker A (936 bank · routed panel · D0/D1 · growth) → sealed bank → worker B (fresh process · reuse · bank vs empty)"),
    ("VERIFY","Independent re-verification (read-only, host, CPU) — receipt SHA-256 of every file · the engine's own offline --recompute · every bank cartridge and tensor SHA-256 · physical comparisons"),
    ("FIGURES","Eight scientific figures (JPEG 300 dpi, layout QC) — architecture, renderer intervention, decision heat maps, logit margins, memory write, bank, reuse, contract"),
    ("RECORDS","Records — real-time engine output, engine result files, verification, manifests (direct downloads, no ZIP)")])
ENGINE_STAGES=("TEST937",)
MODE={"m":"LIVE"}                    # LIVE = RUN on this T4 · RECORDED = published GPU run re-verified from Drive (no GPU use)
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
DECIDES=[]                          # every DECIDE line of the engine (utc · worker · rid · surface · token / parse status · raw output)
LEDGER=OrderedDict()                # process ledger: one entry per engine session (pid, start, end, exit code, GPU)
GPU_SAMPLES=[]                      # nvidia-smi samples during the whole run (time, used MiB, compute apps)
MILESTONES=OrderedDict()            # first time each engine milestone line was received (UTC, epoch)

# ---------------------------------------------------------------------------------------------------------------------
# start-up helper: Google Drive (TEST937 reads the 936 / 935 runs from Drive and writes its results there)
# ---------------------------------------------------------------------------------------------------------------------
def drive_mount():
    """mounted once, in the main thread at start-up (the Colab permission dialog appears in this cell); never from the RUN thread"""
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
def stage_precheck():
    g=nvsmi("gpu=name,memory.total,memory.used,driver_version,compute_cap");rows=[x.split(", ") for x in g]
    LIVE["gpu"]=dict(count=len(rows),name=rows[0][0] if rows else None,total_mib=int(float(rows[0][1])) if rows else None,used_mib=int(float(rows[0][2])) if rows else None,
                     driver=rows[0][3] if rows else None,compute_cap=rows[0][4] if rows and len(rows[0])>4 else None,apps=nvsmi("compute-apps=pid,used_memory"))
    if SIM:LIVE["gpu"].update(count=1,name="SIMULATED Tesla T4",total_mib=15360,used_mib=0,compute_cap="7.5",apps=[])
    if not LIVE["gpu"]["count"]:raise RuntimeError("no NVIDIA GPU in this runtime — TEST937 needs one Tesla T4 (Runtime → Change runtime type → T4 GPU). Nothing was run.")
    if LIVE["gpu"]["count"]!=1 or "T4" not in str(LIVE["gpu"]["name"]) or str(LIVE["gpu"]["compute_cap"])!="7.5":
        raise RuntimeError(f"exactly one Tesla T4 (cc 7.5) required, found {LIVE['gpu']['count']} × {LIVE['gpu']['name']} cc {LIVE['gpu']['compute_cap']}")
    if (LIVE["gpu"]["used_mib"] or 0)>1024 or LIVE["gpu"]["apps"]:
        raise RuntimeError(f"the GPU is not empty ({LIVE['gpu']['used_mib']} MiB used, processes {LIVE['gpu']['apps']}) — restart the Colab runtime, then run the cell again")
    du=shutil.disk_usage(str(_CROOT));cache=_dir_bytes(model_cache_dir()) or 0
    LIVE["disk"]=dict(free_gib=round(du.free/2**30,1),model_cache_gib=round(cache/2**30,1),hf_home=str(hf_home()))
    need=6 if cache>15e9 else 26             # Qwen3-8B safetensors ≈ 16.4 GB + cartridges, run records and head-room
    LIVE["disk"]["needed_gib"]=need
    if du.free/2**30<need and not SIM:raise RuntimeError(f"not enough disk: {du.free/2**30:.0f} GiB free, about {need} GiB needed")
    if not SIM:
        if importlib.util.find_spec("bitsandbytes") is None:
            slog("PIP","bitsandbytes missing → pip install bitsandbytes>=0.43.0 (the same single install the TEST937 launcher makes; nothing else)")
            _pip("bitsandbytes>=0.43.0")
        LIVE["bitsandbytes"]="present" if importlib.util.find_spec("bitsandbytes") else "missing"
        if not (DRIVE_MOUNT/"MyDrive").is_dir():
            raise RuntimeError("Google Drive is not mounted — TEST937 reads the 936 / 935 runs from Drive and writes its results there. Run the cell again and approve Drive access.")
        miss=[str(d) for d in (SOURCE936_DIR,SOURCE935_DIR) if not d.is_dir()]
        if miss:raise RuntimeError(f"read-only sources of TEST937 not found on Drive: {miss}")
    _write_locked_sources()
    LIVE["precheck"]=dict(run_root=str(RUN_ROOT),locks={n:SOURCES[n]["lock"] for n in LOCKS},engine_obtained=SOURCES[ENGINE_NAME]["obtained"],utc=utc_now(),mode=MODE["m"])
    return (f"{LIVE['gpu']['name']} cc {LIVE['gpu']['compute_cap']} · used {LIVE['gpu']['used_mib']} MiB of {LIVE['gpu']['total_mib']} MiB · disk free {LIVE['disk']['free_gib']} GiB · "
            f"model cache {LIVE['disk']['model_cache_gib']} GiB · Drive {'(simulation)' if SIM else 'mounted, 936 / 935 runs present'} · "
            f"937_T4.py SHA-256 {ENGINE_SHA256[:12]}… ({SOURCES[ENGINE_NAME]['obtained']}) · run folder {RUN_ROOT.name}")
def recorded_source():
    """where the recorded run is read from: AKB937_RECORDED (a folder) or the published run on the owner's Drive"""
    p=os.environ.get("AKB937_RECORDED") or REFERENCE["drive_dir"];return Path(p)
def stage_precheck_recorded():
    """RECORDED mode: no GPU is used. The run folder is COPIED (read-only source, nothing on Drive is changed) into this session."""
    src=recorded_source()
    if not (src/"receipt.json").is_file() or not (src/"verdict.json").is_file():
        raise RuntimeError(f"no recorded TEST937 run at {src} (receipt.json + verdict.json expected) — mount Drive or set AKB937_RECORDED to the run folder")
    _write_locked_sources()
    rc=jload(src/"receipt.json",{}) or {};rid=rc.get("run_id") or src.name
    dst=RUN_ROOT/"recorded"/rid;t=time.perf_counter()
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns("*.zip","*.zip.sha256"))
    LIVE["precheck"]=dict(run_root=str(RUN_ROOT),locks={n:SOURCES[n]["lock"] for n in LOCKS},engine_obtained=SOURCES[ENGINE_NAME]["obtained"],utc=utc_now(),mode="RECORDED",
                          recorded_source=str(src),recorded_copy=str(dst),run_id=rid,copy_s=round(time.perf_counter()-t,1))
    ENG.update(root=str(dst))
    return (f"RECORDED mode (no GPU used) · run {rid} copied read-only from {src} in {LIVE['precheck']['copy_s']} s · "
            f"937_T4.py SHA-256 {ENGINE_SHA256[:12]}… ({SOURCES[ENGINE_NAME]['obtained']}) · run folder {RUN_ROOT.name}")

# ---------------------------------------------------------------------------------------------------------------------
# THE ENGINE PROCESS — 937_T4.py (locked) as its own OS process (it spawns worker A, then worker B); every line is received,
# time-stamped, written to ENGINE_OUTPUT_REALTIME.log and drives the stage display. Progress bars update ONE line (no flooding).
# 937_T4.py is run as a file: its G0 gate reads its own file (__file__), so the executed bytes = the locked file.
# ---------------------------------------------------------------------------------------------------------------------
PROGRESS={"line":"","t":0.0};PROC={"p":None};LAST_OUT={"t":time.time()}
ENG=dict(root=None,zip=None,start_t=None,drive=None)
PROG_RX=re.compile(r"\d+%\|?|it/s\]|s/it\]|B/s\]|\d+/\d+ \[")
MILESTONE_RX=OrderedDict([("SUPERVISOR",r"^TEST937_T4 v\S+ SUPERVISOR "),("DRIVE",r"^DRIVE ACTIVE"),("SOURCE936",r"^GATE S_SOURCE936_VERIFIED PASS"),
    ("PROTOCOL",r"^GATE S_PROTOCOL_SEALED PASS"),("SPAWN_A",r"^SPAWN worker A"),("A_SELFTEST",r"^\[A\] GATE G0_SELFTEST_937 PASS"),("A_MODEL",r"^\[A\] GATE G0_MODEL_ABI PASS"),
    ("A_BANK",r"^\[A\] GATE BANK936_IMPORTED PASS"),("A_DECIDE",r"^\[A\] DECIDE "),("A_D0",r"^\[A\] DECIDE BK/D0/03/"),("A_END",r"^\[A\] WORKER A END"),
    ("BANK_SEALED",r"^GATE S_BANK_SEALED PASS"),("SPAWN_B",r"^SPAWN worker B"),("B_MODEL",r"^\[B\] GATE G0_MODEL_ABI PASS"),("B_DECIDE",r"^\[B\] DECIDE "),
    ("B_END",r"^\[B\] WORKER B END"),("EVALUATOR",r"^GATE S_EVALUATOR "),("VERDICT",r"^VERDICT "),("DRIVE_TRANSFER",r"^=+ DRIVE TRANSFER"),("RUN_DIR",r"^RUN_DIR ")])
STEP_NOTE={"SUPERVISOR":"supervisor started (executed SHA-256 printed)","DRIVE":"Drive active — checkpoints and results go to Drive","SOURCE936":"936 run verified on Drive (read-only)",
    "PROTOCOL":"protocol sealed before any model is loaded","SPAWN_A":"worker A spawned (own OS process)","A_SELFTEST":"worker A: self-tests passed","A_MODEL":"worker A: Qwen3-8B loaded, model ABI checked",
    "A_BANK":"worker A: real 936 bank imported (6 cartridges)","A_DECIDE":"worker A: first native decision","A_D0":"worker A: D0 diagnostic (old renderer) third call",
    "A_END":"worker A finished","BANK_SEALED":"bank sealed (SHA-256) — worker A gone, GPU released","SPAWN_B":"worker B spawned (fresh process)","B_MODEL":"worker B: model loaded",
    "B_DECIDE":"worker B: first native decision","B_END":"worker B finished","EVALUATOR":"supervisor replay + evaluator gates","VERDICT":"verdict written",
    "DRIVE_TRANSFER":"results transferred to Drive (SHA-256 verified)","RUN_DIR":"run folder reported"}
GATE_RX=re.compile(r"^(?:\[([AB])\] )?GATE (\S+) (\S+)(?: (.*))?$")
DECIDE_RX=re.compile(r"^\[([AB])\] DECIDE (\S+)\s+PHYS (\S+)\s+tok=(\S+)\s+parse=(\S+)\s+'(.*)'\s*$")
def _on_line(line,stream,session):
    u=utc_now();LAST_OUT["t"]=time.time()
    with _LOG_LOCK:
        LINES.append((u,session,stream,line))
        new=not ENGINE_OUT.exists()
        with ENGINE_OUT.open("a",encoding="utf-8") as f:f.write(f"{u}\t{session}\t{stream}\t{line}\n")
        if new:_private(ENGINE_OUT)
    if PROG_RX.search(line) and not re.search(r"^(\[[AB]\] )?(GATE|DECIDE|TEST937|WORKER|SPAWN|VERDICT|RUN_DIR|DRIVE)",line):
        PROGRESS["line"]=short(line,160)
        if time.time()-PROGRESS["t"]>1.0:PROGRESS["t"]=time.time();_emit(f"{SNAME[session]} · {PROGRESS['line']}",progress=True)
        STATE["stages"][session]["note"]=f"{SNAME[session]} process: "+PROGRESS["line"];bump()
        return
    _emit(f"  {SNAME[session]:<8}| {line[:300]}")
    for key,rx in MILESTONE_RX.items():
        if key not in MILESTONES and re.search(rx,line):
            MILESTONES[key]=dict(utc=u,t=time.time(),line=line[:600]);STATE["stages"][session]["note"]=STEP_NOTE[key]+" · "+short(line,220);bump()
            slog("ENGINE_"+key,short(line,380))
    m=re.match(r"^RUN_DIR (\S+)",line)
    if m:ENG["root"]=m.group(1)
    m=re.match(r"^ZIP (\S+) sha256=([0-9a-f]{64})",line)
    if m:ENG["zip"]=m.group(1);ENG["zip_sha256"]=m.group(2)
    m=re.match(r"^DRIVE ACTIVE: .*-> (\S+)",line)
    if m:ENG["drive"]=m.group(1)
    m=GATE_RX.match(line)
    if m:CHECKS.append(dict(utc=u,session=session,process=m.group(1) or "S",name=m.group(2),status=m.group(3),passed=m.group(3)=="PASS",detail=(m.group(4) or "").strip()[:600]))
    m=DECIDE_RX.match(line)
    if m:DECIDES.append(dict(utc=u,worker=m.group(1),rid=m.group(2),surface=m.group(3),token=m.group(4),parse=m.group(5),raw=m.group(6)));bump()
    if re.match(r"^(STOP|TECHNICAL_STOP|Traceback|!!!!)",line) or (m is None and re.search(r"\bGATE \S+ FAIL\b",line)):slog("ENGINE_PROBLEM",f"{session} {line[:380]}")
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
        GPU_SAMPLES.append(dict(utc=utc_now(),t=time.time(),session=session,used_mib=used,total_mib=total,apps=apps))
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
    c=[sys.executable,"-u",str(RUN_ROOT/"locked_sources"/ENGINE_NAME)]
    if SIM:c+=["--simulate"]+json.loads(os.environ.get("AKB937_SIM_ARGS","[]"))       # the engine's own simulation mode (CPU tests)
    return c
def engine_env():
    env=dict(os.environ,PYTHONUNBUFFERED="1",MPLBACKEND="Agg")
    if SIM and os.environ.get("AKB937_SIM_ENV"):env.update(json.loads(os.environ["AKB937_SIM_ENV"]))
    return env
TECHNICAL_LABELS=("TECHNICAL_STOP","BUDGET_STOP","NDC937_INVALID")
def results_of(session="TEST937"):
    r=ENG.get("root");return (jload(Path(r)/"verdict.json",{}) or {}) if r else {}
def run_session(session):
    """starts the engine as its own OS process and follows it until it exits"""
    prev=[s for s in LEDGER.values() if s.get("end") is None]
    if prev:raise RuntimeError(f"a previous session is still running: {prev}")
    cmd=engine_cmd();env=engine_env();cwd=str(_CROOT)
    slog("SESSION_START",f"{SNAME[session]} · {' '.join(cmd)}",cwd=cwd,locked_sha256=ENGINE_SHA256)
    t0=time.time();ENG.update(root=None,zip=None,start_t=t0,drive=None);MILESTONES.clear()
    rec=LEDGER[session]=dict(session=session,cmd=cmd,user="root" if os.geteuid()==0 else str(os.geteuid()),uid=os.geteuid(),start=utc_now(),start_t=t0,end=None)
    p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=cwd,env=env,bufsize=0)
    PROC["p"]=p;rec["engine_pid"]=p.pid;stop=threading.Event()
    th=[threading.Thread(target=_reader,args=(p.stdout,"stdout",session),daemon=True),threading.Thread(target=_reader,args=(p.stderr,"stderr",session),daemon=True),
        threading.Thread(target=_sampler,args=(stop,session),daemon=True),threading.Thread(target=_heartbeat,args=(stop,session,p),daemon=True)]
    for t in th:t.start()
    rc=p.wait();th[0].join(60);th[1].join(60);stop.set()
    if PROG_OPEN["open"]:_emit("")
    v=results_of(session)
    rec.update(end=utc_now(),end_t=time.time(),seconds=round(time.time()-t0,1),exit_code=rc,label=v.get("LABEL"),run_integrity=v.get("RUN_INTEGRITY"),
               engine_root=ENG["root"],engine_zip=ENG.get("zip"),drive_dir=ENG.get("drive"))
    samp=[s for s in GPU_SAMPLES if s["session"]==session and s["used_mib"] is not None]
    rec["gpu_peak_used_mib"]=max([s["used_mib"] for s in samp],default=None)
    rec["gpu_release"]=gpu_release_check(session,rec.get("engine_pid"))
    GPU_SAMPLES.append(dict(utc=utc_now(),t=time.time(),session=session+"_released",used_mib=rec["gpu_release"].get("used_mib"),total_mib=rec["gpu_release"].get("total_mib"),apps=rec["gpu_release"].get("apps")))
    slog("SESSION_EXIT",f"{SNAME[session]} exit code {rc} · {rec['seconds']:.0f} s · LABEL {rec['label']} · GPU released {rec['gpu_release']['released']}",engine_root=ENG["root"])
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",LEDGER);dump_json(DATA_DIR/"GPU_SAMPLES.json",GPU_SAMPLES);dump_json(DATA_DIR/"ENGINE_MILESTONES.json",MILESTONES)
    if not v:
        failed=next((l for _,s,_,l in reversed(LINES) if s==session and re.match(r"^(STOP|TECHNICAL_STOP|Traceback)",l)),None)
        raise RuntimeError(f"{SNAME[session]} ended with exit code {rc} and no verdict.json: {failed or 'see the engine output'}")
    if v.get("LABEL") in TECHNICAL_LABELS:raise RuntimeError(f"{SNAME[session]} ended with LABEL {v.get('LABEL')} · ROOT_CAUSE {v.get('ROOT_CAUSE')}")
    if not rec["gpu_release"]["released"]:raise RuntimeError(f"GPU not released after {SNAME[session]}: {rec['gpu_release']}")
    return rec
def stage_session(session):
    rec=run_session(session);v=results_of(session)
    return (f"pid {rec.get('engine_pid')} · exit {rec['exit_code']} · {rec['seconds']/60:.1f} min · LABEL {v.get('LABEL')} · RUN_INTEGRITY {v.get('RUN_INTEGRITY')} · "
            f"not earned {v.get('NOT_EARNED')} · GPU after exit {rec['gpu_release'].get('used_mib')} MiB · records {ENG['root']}")
def stage_recorded(session):
    """RECORDED mode: the engine is NOT executed in this session — the copied GPU run is the engine record"""
    v=results_of(session)
    if not v:raise RuntimeError("the recorded run has no verdict.json")
    LEDGER[session]=dict(session=session,mode="RECORDED",engine_root=ENG["root"],recorded_source=(LIVE.get("precheck") or {}).get("recorded_source"),label=v.get("LABEL"),
                         run_id=v.get("run_id"),note="not executed in this session — recorded GPU run, copied read-only",start=None,end=utc_now())
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",LEDGER)
    return (f"NOT EXECUTED IN THIS SESSION — recorded GPU run {v.get('run_id')} · LABEL {v.get('LABEL')} · RUN_INTEGRITY {v.get('RUN_INTEGRITY')} · "
            f"executed SHA-256 {str(v.get('executed_sha256'))[:12]}… (= lock {'✓' if v.get('executed_sha256')==ENGINE_SHA256 else '✗'})")
EMBEDDED.update({                            # generated by the build — do not edit; checked against LOCKS before use
 "937_T4.py":(  # 384921 bytes · SHA-256 18ebc8aa486a7ed9d2ffc47ce7750ccdb659b640e630b22c92e0f546d78d8940
  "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"
 ),
 "LICENSE.md":(  # 4525 bytes · git blob 9aad4724d1072f9e56486650a9527380c867a53b
  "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"
 ),
})
_AKB937_PARTS={1}
# ===== END OF PART 1/3 =====
# ===== PART 2/3 — paste directly after PART 1 in the same cell =====
# =====================================================================================================================
# PART 2 / 3 — independent read-only verification of the engine's records and cartridge files, the figure toolkit
#              (SH782 layout QC + JPEG QC, unchanged) and the eight TEST937 figures. Every number comes from THIS RUN's
#              files; a missing output is drawn as missing — never replaced by values of another run.
# =====================================================================================================================
_RC={"key":None,"d":{}}
def _jlines(p):
    try:return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    except Exception:return []
def load_run(d):
    d=Path(d);D=dict(root=str(d),verdict=jload(d/"verdict.json",{}) or {},evaluation=jload(d/"evaluation.json",{}) or {},resources=jload(d/"resources.json",{}) or {},
                     technical=jload(d/"technical_checks.json",{}) or {},lineage=jload(d/"bank_lineage.json",{}) or {},receipt=jload(d/"receipt.json",{}) or {},
                     bank=(jload(d/"A"/"bank"/"bank_index.json",{}) or {}).get("entries",[]),process=jload(d/"process_manifest.json",{}) or {},
                     dec={},q={},wr={},env={},routes={},cidx={})
    for w in ("A","B"):
        D["dec"][w]=sorted((jload(d/w/"decisions.json",{}) or {}).get("records",[]),key=lambda x:(x.get("event_seq") or 0))
        D["q"][w]=jload(d/w/"questions.json",{}) or {};D["wr"][w]=jload(d/w/"worker_result.json",{}) or {}
        D["env"][w]=jload(d/w/"env_calls.json",[]) or [];D["routes"][w]=_jlines(d/w/"routes_dispatch.jsonl")
        D["cidx"][w]=(jload(d/w/"cartridge_index.json",{}) or {}).get("entries",[])
    return D
def R():
    r=ENG.get("root")
    if not r or not (Path(r)/"verdict.json").is_file():return {}
    key=(r,(Path(r)/"verdict.json").stat().st_mtime)
    if _RC["key"]!=key:_RC["d"]=load_run(r);_RC["key"]=key
    return _RC["d"]
def V_():return R().get("verdict") or {}
def EV():return R().get("evaluation") or {}
def run_id():return V_().get("run_id") or "—"
def arms_of(w):
    """arms in the order the engine ran them (event sequence) → list of decision records (post-terminal ones included)"""
    out=OrderedDict()
    for d in (R().get("dec") or {}).get(w,[]):out.setdefault(d["rid"].split("/")[1],[]).append(d)
    return out
def all_arms():return [("A",a,x) for a,x in arms_of("A").items()]+[("B",a,x) for a,x in arms_of("B").items()]
def ev_arm(a):return ((EV().get("arms") or {}).get(a)) or {}
APPRAISAL=("COMPARE","EVIDENCE_INIT","FINAL")
def cat(d):
    if d.get("token_status")!="VALID" or d.get("parse_status")!="VALID":return "INVALID"
    s=d.get("surface");return "APPR" if s in APPRAISAL else (s if s in FILL else "APPR")
CAT_TXT=OrderedDict([("ROUTE","ROUTE · catalog router — the model picks the next service"),("TROUTE","TROUTE · thought router (RESOLVE / ACQUIRE / STOP)"),
    ("PROUTE","PROUTE · post-terminal router (MEMORY / CLOSE)"),("RSCAN","RSCAN · is the device listed? BANK(PRESENT | ABSENT)"),("RCHECK","RCHECK · does record Hn match? SAME / DIFF"),
    ("RANSWER","RANSWER · final answer from the THOUGHT"),("RMEMORY","RMEMORY · keep the THOUGHT? STORE / SKIP"),
    ("APPR","appraisal callback · fixed order, values written by the model"),("INVALID","INVALID · output not in the listed menu")])
ARM_ROLE={"R42F":"known · CHECK listed first","R42R":"known · SCAN listed first","C31R":"936 failure state","C52N":"unseen · bank closed",
          "I31":"reading ≠ EXPECT","N95":"unseen · learns by ACQUIRE","D0":"diag. · OLD 936 renderer","D1":"diag. · NEW renderer",
          "R42":"reuse · sealed record","R17":"reuse · sealed record","R58":"reuse · sealed record","R17u":"reuse · sealed record","R84":"reuse · sealed record",
          "R63":"reuse · sealed record","R95":"reuse · written by N95","E95":"same task · EMPTY bank"}
def role(a):return ARM_ROLE.get(a) or str(ev_arm(a).get("group") or "")
def abbr(raw):
    s=str(raw)
    for a,b in (("REASON=",""),("VALUE=","V="),("SUFF=","S="),("GRADE=","G="),("EXPECT=","E="),("PROBE_A,","")):s=s.replace(a,b)
    return s
def tok_names():
    """first generated token id → command word, learned from this run's own decisions (no tokenizer needed)"""
    m={}
    for w in ("A","B"):
        for d in (R().get("dec") or {}).get(w,[]):
            if d.get("gen_ids"):m.setdefault(d["gen_ids"][0],str(d.get("raw","")).split("(")[0])
    return m
def runner_up(d):
    fl=d.get("first_logits") or {};t=fl.get("top_ids") or []
    if len(t)<2:return "—"
    return tok_names().get(t[1]) or f"token {t[1]}"
def margin(d):return float((d.get("first_logits") or {}).get("margin") or 0.0)

# ---------------------------------------------------------------------------------------------------------------------
# AKB cartridge reader (independent of the engine: no pickle, no torch) — MAGIC | u64 header length | JSON header | FP16 tensors
# ---------------------------------------------------------------------------------------------------------------------
AKB_MAGIC=b"AKB914T4"
def _a64(x):return (x+63)//64*64
def akb_read(p):
    raw=Path(p).read_bytes()
    if raw[:8]!=AKB_MAGIC:raise ValueError(f"{p}: magic")
    import struct
    hl=struct.unpack("<Q",raw[8:16])[0];hb=raw[16:16+hl];hdr=json.loads(hb);m=hdr["meta"];ds=_a64(16+hl);off=0;T=OrderedDict();bad=[]
    for t in hdr["tensors"]:
        shp=[1,m["n"],m["H"]] if t["name"]=="h" else [1,m["KVH"],m["n"],m["HD"]];nb=2*int(np.prod(shp));b=raw[ds+off:ds+off+nb]
        if sha_bytes(b)!=t["sha256"] or t["shape"]!=shp or t["dtype"]!="float16":bad.append(t["name"])
        T[t["name"]]=np.frombuffer(b,dtype="<f2").reshape(shp);off+=_a64(nb)
    return dict(sha256=sha_bytes(raw),bytes=len(raw),meta=m,tensor_sha256={t["name"]:t["sha256"] for t in hdr["tensors"]},bad_tensors=bad,trailing_ok=(ds+off==len(raw))),T
def rows_differ(Ta,Tb):
    rows=set()
    for k in Ta:
        a,b=Ta[k],Tb.get(k)
        if b is None or a.shape!=b.shape:return None
        d=(a.view(np.uint16)!=b.view(np.uint16))
        rows|=set(np.nonzero(d[0].any(axis=1))[0].tolist()) if k=="h" else set(np.nonzero(d[0].any(axis=(0,2)))[0].tolist())
    return sorted(rows)
def _h3_map(T,cbins=64):
    a=np.abs(T["h"][0].astype(np.float32));n,H=a.shape;cbins=min(cbins,H);cb=H//cbins
    return a[:,:cb*cbins].reshape(n,cbins,cb).mean(-1).T.astype(np.float32)
def _kv_rows(T):
    rows=[];lab=[]
    for i in range(4):
        for nm in ("k","v"):
            x=T[f"{nm}{i}"][0].astype(np.float32);rows.append(np.sqrt((x**2).sum(axis=(0,2))));lab.append(f"L{i} {nm.upper()}")
    return np.array(rows,np.float32),lab
def _diff(Ta,Tb):
    dh=np.abs(Ta["h"][0].astype(np.float32)-Tb["h"][0].astype(np.float32));n,H=dh.shape;nb=min(64,H);cb=H//nb
    dhm=dh[:,:nb*cb].reshape(n,nb,cb).mean(-1).T
    dkv=np.array([np.sqrt(((Ta[f"{nm}{i}"][0].astype(np.float32)-Tb[f"{nm}{i}"][0].astype(np.float32))**2).sum(axis=(0,2))) for i in range(4) for nm in ("k","v")],np.float32)
    return dhm.astype(np.float32),dkv
def thought_fields(arm="N95",w="A"):
    """token rows of the THOUGHT line that carry a field digit: (row, field, digit) — from bodies.json ids ('0'=15, '1'=16 in the
    Qwen byte-level vocabulary: printable ASCII ids = code − 33) and the field order of the model's own THOUGHT reply"""
    D=R();b=jload(Path(D["root"])/w/"bodies.json",{}) or {};key=next((k for k in b if f".{arm}." in k and k.endswith("THOUGHT")),None)
    raw=next((d["raw"] for d in arms_of(w).get(arm,[]) if d.get("surface")=="FINAL"),"")
    if not key:return [],raw
    ids=b[key]["ids"];names=re.findall(r"([A-Z]+)=(\d)",raw);P=int(((_find_cart(w,arm)[1] or {}).get("meta") or {}).get("p") or 0);out=[];k=0
    for i in range(1,len(ids)):
        if ids[i-1]==28 and ids[i] in (15,16) and k<len(names):out.append((P+i,names[k][0],str(ids[i]-15)));k+=1
    return out,raw
def _find_cart(w,arm,role_="THOUGHT"):
    for e in (R().get("cidx") or {}).get(w,[]):
        c=str(e.get("cid",""))
        if f".{arm}." in c and (e.get("meta") or {}).get("role")==role_:return Path(R()["root"])/w/e["file"],e
    return None,None

# ---------------------------------------------------------------------------------------------------------------------
# VERIFY — independent, read-only (host, CPU, after the engine process has ended)
# ---------------------------------------------------------------------------------------------------------------------
ANAT={}
def stage_verify():
    D=R();root=Path(ENG["root"]) if ENG.get("root") else None
    if not D or root is None:raise RuntimeError("no verdict.json of this RUN — nothing to verify (nothing is substituted)")
    allow_partial=os.environ.get("AKB937_ALLOW_PARTIAL_COPY")=="1"
    V=OrderedDict(root=str(root),mode=MODE["m"],run_id=run_id(),utc=utc_now(),problems=[],notes=[]);probs=V["problems"]
    rc=D["receipt"];files=rc.get("files") or {};rep=dict(listed=len(files),equal=0,missing=[],mismatch=[],grown_after_receipt=[])
    for rel,e in files.items():
        p=root/rel
        if not p.is_file():rep["missing"].append(rel);continue
        if sha_file(p)==e["sha256"]:rep["equal"]+=1;continue
        with open(p,"rb") as f:pre=f.read(int(e["bytes"]))
        if p.stat().st_size>int(e["bytes"]) and sha_bytes(pre)==e["sha256"]:rep["equal"]+=1;rep["grown_after_receipt"].append(rel)
        else:rep["mismatch"].append(rel)
    rep.update(files_sha256_ok=(sha_text(cjson(files))==rc.get("files_sha256")),label_equal=(rc.get("label")==D["verdict"].get("LABEL")),
               executed_equals_lock=(rc.get("executed_sha256")==ENGINE_SHA256==D["verdict"].get("executed_sha256")),
               executed_file_ok=((root/"937_executed.py").is_file() and sha_file(root/"937_executed.py")==ENGINE_SHA256))
    V["receipt"]=rep
    if rep["mismatch"]:probs.append(f"receipt mismatch {rep['mismatch'][:5]}")
    if rep["missing"]:
        (V["notes"] if (allow_partial or MODE["m"]=="RECORDED") else probs).append(f"{len(rep['missing'])} receipt files absent in this copy"+(" (recorded copy: Drive keeps a subset; every PRESENT file must be equal)" if MODE["m"]=="RECORDED" else (" (partial copy allowed by AKB937_ALLOW_PARTIAL_COPY)" if allow_partial else "")))
    for k in ("files_sha256_ok","label_equal","executed_equals_lock","executed_file_ok"):
        if not rep[k]:probs.append(f"receipt {k}")
    # the engine's own offline recomputation (no model, no GPU): ledgers, parses, route receipt chains, bank, evaluation, verdict
    t=time.perf_counter()
    r=subprocess.run([sys.executable,"-I",str(RUN_ROOT/"locked_sources"/ENGINE_NAME),"--recompute",str(root)],capture_output=True,text=True,timeout=1800,cwd=str(DATA_DIR))
    try:rec=json.loads(r.stdout[r.stdout.index("{"):])
    except Exception:rec=dict(ok=False,error=(r.stdout+r.stderr)[-600:])
    rec["seconds"]=round(time.perf_counter()-t,1);rec["exit_code"]=r.returncode;V["recompute"]=rec
    if not rec.get("ok"):probs.append("engine --recompute not ok")
    slog("RECOMPUTE",f"937_T4.py --recompute (offline, CPU): ok {rec.get('ok')} · evaluation equal {rec.get('evaluation_equal')} · verdict equal {rec.get('verdict_equal')}")
    # every cartridge of the sealed bank: file SHA-256, every tensor SHA-256, header — and the anatomy for the heat maps
    ANAT.clear();carts=OrderedDict();Ts=OrderedDict()
    for e in D["bank"]:
        p=root/"A"/e["file"];row=dict(cid=e["cid"],handle=e.get("handle"),present=p.is_file())
        if p.is_file():
            h,T=akb_read(p);ok=dict(file_sha_ok=(h["sha256"]==e["sha256"]),tensor_sha_ok=(h["tensor_sha256"]==e.get("tensor_sha256") and not h["bad_tensors"]),trailing_ok=h["trailing_ok"],
                                    meta_ok=(True if SIM else (h["meta"].get("model_id")==D["verdict"].get("model_id") and h["meta"].get("revision")==D["verdict"].get("model_revision"))))
            row.update(ok,bytes=h["bytes"],n=h["meta"]["n"],p=h["meta"]["p"],body=h["meta"]["body_tokens"],sha256=h["sha256"]);Ts[e["cid"]]=T
            ANAT[f"h3|{e['cid']}"]=_h3_map(T);ANAT[f"kv|{e['cid']}"]=_kv_rows(T)[0]
            for k,v in ok.items():
                if not v:probs.append(f"{e['cid']} {k}")
        else:probs.append(f"{e['cid']} file missing")
        carts[e["cid"]]=row
    V["cartridges"]=carts
    cids=list(Ts);n=len(cids);first=np.full((n,n),-1,np.int32)
    for i in range(n):
        for j in range(n):
            if i!=j:
                rd=rows_differ(Ts[cids[i]],Ts[cids[j]]);first[i,j]=(rd[0] if rd else -1) if rd is not None else -2
    ANAT["pair_first"]=first;ANAT["pair_cids"]=np.array(cids)
    V["pairwise_first_differing_row"]=dict(cids=cids,matrix=first.tolist(),note="-1 = bit-identical tensors; otherwise the first token row whose stored state differs")
    # physical comparison of THOUGHT cartridges: N95 (stored) vs I31 (skipped) in worker A, and N95 (worker A) vs E95 (worker B, empty bank)
    phys=OrderedDict();pa,ea=_find_cart("A","N95");pb,eb=_find_cart("A","I31");pc,ec=_find_cart("B","E95")
    if pa and pa.is_file():
        ha,Ta=akb_read(pa);phys["N95"]=dict(file=str(pa),sha256=ha["sha256"],sha_ok=(ha["sha256"]==ea.get("sha256")),p=ha["meta"]["p"],n=ha["meta"]["n"])
        ANAT["thought_h3_N95"]=_h3_map(Ta);ANAT["thought_kv_N95"]=_kv_rows(Ta)[0]
        if pb and pb.is_file():
            hb,Tb=akb_read(pb);rd=rows_differ(Ta,Tb);dh,dkv=_diff(Ta,Tb);ANAT["d_h3_N95_I31"]=dh;ANAT["d_kv_N95_I31"]=dkv
            phys["N95_vs_I31"]=dict(rows_differ=rd,first=(rd[0] if rd else None),sha_I31=hb["sha256"],sha_ok=(hb["sha256"]==eb.get("sha256")))
        if pc and pc.is_file():
            hc,Tc_=akb_read(pc);rd=rows_differ(Ta,Tc_);dh,dkv=_diff(Ta,Tc_);ANAT["d_h3_N95_E95"]=dh;ANAT["d_kv_N95_E95"]=dkv
            phys["N95_vs_E95"]=dict(rows_differ=rd,tensors_equal=(ha["tensor_sha256"]==hc["tensor_sha256"]),file_equal=(ha["sha256"]==hc["sha256"]),
                                   sha_E95=hc["sha256"],sha_ok=(hc["sha256"]==ec.get("sha256")))
    st=((EV().get("P1") or {}).get("stored") or [{}])[0];r95=(EV().get("P1") or {}).get("R95") or {}
    phys["reuse"]=dict(stored_sha=st.get("sha256"),reused_sha=r95.get("used_sha256"),equal=bool(st.get("sha256")) and st.get("sha256")==r95.get("used_sha256"),
                       in_bank=any(e["sha256"]==st.get("sha256") for e in D["bank"]))
    V["physical"]=phys
    for k,x in phys.items():
        if isinstance(x,dict) and x.get("sha_ok") is False:probs.append(f"physical {k} sha")
    np.savez_compressed(DATA_DIR/"CARTRIDGE_ANATOMY.npz",**{k.replace("|","__"):(v if isinstance(v,np.ndarray) else np.array(v)) for k,v in ANAT.items()});_private(DATA_DIR/"CARTRIDGE_ANATOMY.npz")
    Ts.clear();gc.collect()
    LIVE["verification"]=V;dump_json(VERIFY_FILE,V)
    nok=sum(1 for c in carts.values() if c.get("file_sha_ok") and c.get("tensor_sha_ok"))
    note=(f"receipt: {rep['equal']}/{rep['listed']} files equal ({len(rep['grown_after_receipt'])} log grown after the receipt, prefix equal)"+(f", {len(rep['missing'])} absent" if rep["missing"] else "")+
          f" · executed = locked 937_T4.py {okm(rep['executed_equals_lock'] and rep['executed_file_ok'])} · engine --recompute {okm(rec.get('ok'))} · "
          f"{nok}/{len(carts)} bank cartridges: file + every tensor SHA-256 equal · E95 THOUGHT (worker B) = N95 THOUGHT (worker A) bit for bit {okm((phys.get('N95_vs_E95') or {}).get('tensors_equal'))}")
    if probs:raise RuntimeError(note+" · PROBLEMS: "+", ".join(probs))
    return note
def anatomy():
    if ANAT:return ANAT
    try:
        z=np.load(DATA_DIR/"CARTRIDGE_ANATOMY.npz",allow_pickle=False);ANAT.update({k.replace("__","|"):z[k] for k in z.files});return ANAT
    except Exception:return {}

# ===== figures follow =====
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.linewidth":.9,"axes.edgecolor":NEU,"axes.labelcolor":INK,"xtick.color":NEU,"ytick.color":NEU,
                     "xtick.labelsize":8.5,"ytick.labelsize":8.5,"axes.labelsize":9.5,"axes.titlesize":10.5,"axes.titleweight":"bold","axes.titlelocation":"left",
                     "legend.fontsize":8.5,"legend.frameon":False})
FW,FH=13.333,7.5;OUT_DPI=300;MONO="DejaVu Sans Mono"
FIGURES=OrderedDict([
    ("F1",dict(n=1,title="The ROUTE ABI — a Frozen LLM Routes Its Own Memory Services",slug="ROUTE_ABI_ARCHITECTURE",tab="OVERVIEW")),
    ("F2",dict(n=2,title="The 936 → 937 Intervention — Same State, Two Renderings",slug="RENDERER_INTERVENTION_D0_D1",tab="DIAGNOSTICS")),
    ("F3",dict(n=3,title="Every Native Decision of the Run — Trajectory Heat Map",slug="DECISION_TRAJECTORY_HEATMAP",tab="DECISIONS")),
    ("F4",dict(n=4,title="How Decisive Was the Model? First-Token Logit Margins",slug="LOGIT_MARGIN_HEATMAP",tab="DECISIONS")),
    ("F5",dict(n=5,title="Evidence → THOUGHT → STORE or SKIP — the Model's Own Memory Write",slug="MEMORY_WRITE_I31_N95",tab="MEMORY")),
    ("F6",dict(n=6,title="The Physical Bank — Seven Sealed CUT3 Cartridges",slug="CARTRIDGE_BANK_ANATOMY",tab="MEMORY")),
    ("F7",dict(n=7,title="Written in Process A, Reused in a Fresh Process B — Bank vs Empty",slug="CROSS_PROCESS_REUSE_E1",tab="REUSE")),
    ("F8",dict(n=8,title="Acceptance Contract, Research Trajectory and Claims Ledger",slug="CONTRACT_TRAJECTORY_CLAIMS",tab="OVERVIEW"))])
BASE_FIGURES=OrderedDict(FIGURES)
FIG_FILES={};FIG_ERRORS={};PROVENANCE={}
BADGE_COL={"SCHEMATIC":NEU,"LIVE MEASUREMENT":OK_COL,"SEALED MEMORY":COL["ROUTE"],"OBSERVATIONAL":AMBER,"VERIFICATION RECORD":NEU,"NOT PRODUCED IN THIS RUN":RED}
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
def _modetag():return " · SIMULATION" if SIM else (" · recorded GPU run re-verified in this session" if MODE["m"]=="RECORDED" else "")
def fig_footer(fig,key,note):
    meta=FIGURES[key];hline(fig,.035,.965,.072,RULE,.7)
    T(fig,.035,.050,note,size=8.4,color=INK2,xmax=.965,minsize=6.0)
    T(fig,.035,.022,f"{APP_NAME} · {EXPERIMENT} · demo {CODE_VERSION} · {_date()} · 937_T4.py SHA-256 {ENGINE_SHA256[:12]} · {MODEL_ID} · run {run_id()} · session {SESSION_ID}{_modetag()} · Figure {meta['n']}/{len(BASE_FIGURES)}",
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
    stem=("SIMULATION_" if SIM else "")+f"TEST937_FIG{num:02d}_{meta['slug']}{suffix}";jpg=FIG_DIR/(stem+".jpg")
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
    fig_footer(fig,key,"Placeholder by design: TEST937 figures are drawn only from outputs of this RUN (no earlier run, no representative values).")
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
def fig1():
    k="F1";D=R();v=V_()
    if not v:return fig_missing(k,"The architecture is drawn with the values of this RUN's engine records.","The engine did not write its verdict in this RUN.")
    fig=fig_base(k,"One frozen model answers every question; Python only renders the menu, checks that the reply is listed and dispatches it — the memory is a bank of the model's own states","SCHEMATIC")
    steps=[("1 · ROUTE QUESTION","catalog router",["literal menu of listed commands","only the services in the menu","are described (937 renderer)","state as neutral fields:","BANK_STATUS · LAST_RESULT"],COL["ROUTE"]),
           ("2 · NATIVE DECISION","frozen Qwen3-8B",["greedy decoding, one command","NF4 weights frozen, FP16","no logit mask, bias or rerank","no retry, no prompt repair","first-token margin recorded"],COL["ENG"]),
           ("3 · PARSE + RECEIPT","mechanical, no semantics",["reply must be one LISTED","command, unchanged","not listed → INVALID, stop","hash-chained route receipt","dispatch = parsed command"],NEU),
           ("4 · SERVICES","each = a native question",["RSCAN → BANK(PRESENT|ABSENT)","RCHECK(Hn) → SAME | DIFF","ACQUIRE: INTENT sealed → ENV","appraisal → THOUGHT (T1)","RANSWER → FINISH(A|B,T1)"],COL["RSCAN"]),
           ("5 · THOUGHT ROUTER","TROUTE on [THOUGHT]",["the 930 NEXT question","mount = the sealed THOUGHT","RESOLVE → answer service","ACQUIRE → more evidence","STOP(INSUFFICIENT)"],COL["TROUTE"]),
           ("6 · MEMORY","PROUTE → RMEMORY",["after the terminal only:","MEMORY(T1) or CLOSE()","RMEMORY: STORE | SKIP","STORE → cartridge on disk","SHA-256 + lineage"],COL["RMEMORY"])]
    W=.1435;G=.0118;x0=.035;yb=.585;hb=.275
    for i,(t,sub,lines,c) in enumerate(steps):
        x=x0+i*(W+G);box(fig,x,yb,W,hb,ec=c,lw=1.6);rect(fig,x,yb+hb-.036,W,.036,c,z=2)
        Tc(fig,x+.004,x+W-.004,yb+hb-.018,t,size=9.0,weight="bold",color="white")
        Tc(fig,x+.004,x+W-.004,yb+hb-.058,sub,size=7.6,weight="bold",color=c)
        for j,l in enumerate(lines):Tc(fig,x+.005,x+W-.005,yb+hb-.098-j*.035,l,size=7.3,color=INK)
        if i<len(steps)-1:arrow(fig,x+W+.001,yb+hb/2,x+W+G-.001,yb+hb/2,col=NEU,lw=1.5,ms=10)
    xa=x0+3*(W+G)+W/2;xb=x0+W/2;yl=yb-.03
    fig.add_artist(Line2D([xa,xa,xb],[yb-.002,yl,yl],transform=fig.transFigure,color=COL["ROUTE"],lw=1.3,zorder=3));arrow(fig,xb,yl,xb,yb-.002,col=COL["ROUTE"],lw=1.3,ms=10)
    T(fig,(xa+xb)/2,yl-.022,"service result rendered back into the next ROUTE question (neutral fields, no hint which command to choose)",size=7.4,color=COL["ROUTE"],ha="center",weight="bold")
    # process boundary timeline (real times of this RUN)
    pm=(D.get("process") or {}).get("spawned") or {};wa,wb=D["wr"].get("A") or {},D["wr"].get("B") or {}
    T(fig,.035,.455,"Process boundary of this RUN (real spawn / exit times)",size=9.2,weight="bold",color=INK2)
    if pm.get("A") and pm.get("B"):
        t0=float(pm["A"]["spawn_unix"]);t1=float(pm["B"]["end_unix"]);X0,X1=.035,.62;sx=lambda t:X0+(X1-X0)*(float(t)-t0)/max(1.0,t1-t0)
        for y,w,c,lab in ((.405,"A",COL["A"],f"worker A · pid {pm['A'].get('pid')} · 936 bank ({(wa.get('imports') or {}).get('files','?')}) imported · {len(arms_of('A'))} arms · {(wa.get('budget') or {}).get('new_cartridges','?')} working cartridges written · bank +{len(D.get('bank') or [])-int((wa.get('imports') or {}).get('files') or 0)} · ENV {(wa.get('budget') or {}).get('env_calls','?')}"),
                          (.345,"B",COL["B"],f"worker B · pid {pm['B'].get('pid')} · fresh process · sealed bank ({(wb.get('imports') or {}).get('files','?')}) read-only · {len(arms_of('B'))} arms · ENV {(wb.get('budget') or {}).get('env_calls','?')}")):
            a,b=sx(pm[w]["spawn_unix"]),sx(pm[w]["end_unix"]);rect(fig,a,y-.018,b-a,.036,c,z=2)
            T(fig,a+.004,y,f"{w} · {float(pm[w]['end_unix'])-float(pm[w]['spawn_unix']):.0f} s",size=7.6,color="white",weight="bold",xmax=b-.003,minsize=6)
            T(fig,X0,y-.034,lab,size=7.2,color=c,xmax=(min(X1,sx(pm["A"]["end_unix"])-.004) if w=="A" else X1),minsize=5.6)
        sa=sx(pm["A"]["end_unix"]);sb=sx(pm["B"]["spawn_unix"]);vline(fig,(sa+sb)/2,.30,.43,col=COL["BANK"],lw=1.4,ls=":")
        T(fig,min((sa+sb)/2+.005,.47),.435,f"bank sealed · SHA-256 {k_sha(v.get('bank_sha256'),12)} · A gone, GPU released",size=7.2,color=COL["BANK"],weight="bold",xmax=.62)
    else:T(fig,.035,.38,"process manifest not available in this RUN",size=8,color=RED)
    # what the code does — and never does
    box(fig,.035,.095,.585,.17,ec=NEU,fc=PANEL,lw=1.2)
    T(fig,.045,.247,"What the Python harness does — and what it never does",size=9.0,weight="bold",xmax=.61)
    does=["renders the menu + state; parses; dispatches; ENV channel","asks the fixed appraisal questions after an ENV event","writes / seals / reads cartridges; SHA-256 everything"]
    never=["choose, filter, mask, bias or re-rank a command","retry, repair a prompt, replay tokens, use an oracle","train or touch weights; RAG text of a memory into a prompt"]
    for j,t in enumerate(does):T(fig,.045,.218-j*.026,"✓ "+t,size=7.2,color=OK_COL,xmax=.33)
    for j,t in enumerate(never):T(fig,.335,.218-j*.026,"✗ "+t,size=7.2,color=RED,xmax=.612)
    T(fig,.045,.126,"A memory record is mounted into the model's context as its own CUT3 state only after the model's CHECK returned SAME (gate BANK_MOUNT_ONLY_AFTER_SAME).",size=7.0,color=INK2,xmax=.612)
    # this RUN
    rs=D.get("resources") or {};bt=v.get("budget_total") or {};gc_=rs.get("global_caps") or {}
    box(fig,.645,.095,.32,.375,ec=COL["ROUTE"],lw=1.4)
    T(fig,.655,.448,"This RUN",size=9.4,weight="bold",color=COL["ROUTE"],xmax=.96)
    rows=[("model",f"{v.get('model_id')} · rev {str(v.get('model_revision'))[:8]} · NF4 · FP16 · CUT3"),("hardware",(lambda g:f"{g.get('gpu','—')} · cc {'.'.join(str(x) for x in (g.get('compute_capability') or []))} · {g.get('total_gib','—')} GiB · torch {g.get('torch','—')}")((wa.get('gates') or {}).get('G0_PREFLIGHT') or {})),
          ("engine",f"937_T4.py {ENGINE_SHA256[:12]}… executed {'= lock ✓' if v.get('executed_sha256')==ENGINE_SHA256 else '≠ lock ✗'}"),
          ("protocol",f"{k_sha(v.get('protocol_sha256'),24)} (sealed first)"),("label",f"{v.get('LABEL')} · integrity {v.get('RUN_INTEGRITY')}"),
          ("not earned",str(v.get("NOT_EARNED"))),("decisions",f"{sum(len(x) for x in D['dec'].values())} native · {bt.get('greedy_sequences')} / {gc_.get('sequences')} sequences"),
          ("tokens · ENV",f"{bt.get('generated_tokens')} / {gc_.get('generated_tokens')} generated · ENV {bt.get('env_calls')} / {gc_.get('env_calls')}"),
          ("peak GPU",f"A {wa.get('peak_gib')} GiB · B {wb.get('peak_gib')} GiB · load {wa.get('load_s')} / {wb.get('load_s')} s")]
    for j,(a,b) in enumerate(rows):
        y=.415-j*.034;T(fig,.655,y,a,size=7.4,weight="bold",color=MUTED);T(fig,.738,y,b,size=7.4,color=INK,xmax=.96,mono=(a in ("engine","protocol")))
    fig_footer(fig,k,"Values: verdict.json, worker_result.json (A, B), process_manifest.json and resources.json of this RUN. Steps 1–6 are the engine's fixed loop; every reply in it is the model's own greedy output.")
    return save_fig(fig,k,"SCHEMATIC",["verdict.json","A|B/worker_result.json","process_manifest.json","resources.json"])

def _q_lines(text,other,width=92):
    """question text → display lines; a sentence or line that the OTHER rendering does not contain is marked (diff, not a judgement)"""
    oth=set();body=[]
    def units(t):
        u=[];first,*rest=t.split("\n")
        u+=[s for s in re.split(r"(?<=[.])\s+(?=[A-Z])",first) if s.strip()];u+=[l for l in rest if l.strip()];return u
    ou=set(units(other))
    for s in units(text):
        mark=s not in ou
        for i,l in enumerate(textwrap.wrap(s,width,break_long_words=True) or [""]):body.append((("  " if i else "")+l,mark))
    return body
def fig2():
    k="F2";D=R();A_=arms_of("A")
    if "D0" not in A_ or "D1" not in A_:return fig_missing(k,"The D0 / D1 diagnostic pair is read from worker A's decision records.","D0 or D1 was not run in this RUN.")
    d0=A_["D0"][-1];d1=A_["D1"][-1];Q=D["q"]["A"];q0=(Q.get(d0["qkey"]) or {}).get("q","");q1=(Q.get(d1["qkey"]) or {}).get("q","")
    c31=A_.get("C31R",[]);same_q=[a for a,x in A_.items() if a not in ("D1",) and any(z.get("qkey")==d1["qkey"] for z in x)]
    fig=fig_base(k,"Worker A replays the 936 failure state twice: D0 with the old 936 question, D1 with the 937 question — same model, same bank, same menu, same two first calls","LIVE MEASUREMENT")
    for (x,d,q,o,title,col,tag) in ((.035,d0,q0,q1,"D0 · OLD 936 RENDERER (exact replay of the 936 question stream)",RED,"only in 936"),
                                    (.51,d1,q1,q0,"D1 · NEW 937 RENDERER (same state)",OK_COL,"only in 937")):
        w=.455;box(fig,x,.385,w,.48,ec=col,lw=1.5);rect(fig,x,.865-.034,w,.034,col,z=2)
        T(fig,x+.008,.848,title,size=8.8,weight="bold",color="white",xmax=x+w-.006)
        T(fig,x+.008,.815,f"third call · {d['rid']} · surface {d['surface']} · mount {d.get('mount') or '[]'} · question key {d.get('qkey')}",size=6.8,color=MUTED,mono=True,xmax=x+w-.006)
        lines=_q_lines(q,o);lh=min(.0178,.395/max(1,len(lines)))
        for j,(l,mark) in enumerate(lines):
            y=.79-j*lh
            if mark:rect(fig,x+.006,y-lh*.48,w-.012,lh*.96,("#FEE2E2" if col==RED else "#D1FAE5"),z=1.5)
            T(fig,x+.01,y,l,size=6.5,color=INK,mono=True,xmax=x+w-.006,minsize=5.2)
        rect(fig,x+w-.105,.392,.008,.012,("#FEE2E2" if col==RED else "#D1FAE5"),z=2);T(fig,x+w-.094,.398,tag,size=6.6,color=MUTED,xmax=x+w-.006)
        ok=d.get("parse_status")=="VALID";oc=OK_COL if ok else RED
        box(fig,x,.205,w,.165,ec=oc,lw=1.5,fc=("#F0FDF4" if ok else "#FEF2F2"))
        T(fig,x+.01,.348,"model output",size=8,weight="bold",color=MUTED);T(fig,x+.09,.348,d.get("raw"),size=12,weight="bold",color=oc,mono=True,xmax=x+w-.01)
        T(fig,x+.01,.315,f"token {d.get('token_status')} · parse {d.get('parse_status')} · {len(d.get('gen_ids') or [])} tokens {(d.get('gen_ids') if len(d.get('gen_ids') or [])<=3 else '')} · first-token margin {margin(d):.3f} over runner-up {runner_up(d)}",size=7.2,color=INK,xmax=x+w-.008)
        if ok:msg=f"a LISTED command → native terminal STOP without an answer, ENV 0 (end {ev_arm('D1').get('end_origin')})"
        else:msg=f"{d.get('raw')} is NOT among the listed COMMANDS → INVALID → the episode ends {ev_arm('D0').get('end_origin')} (no retry)"
        T(fig,x+.01,.285,msg,size=7.4,color=oc,weight="bold",xmax=x+w-.008)
        ch=" → ".join(ev_arm("D0" if not ok else "D1").get("chain") or [])
        T(fig,x+.01,.255,f"chain: {ch}",size=7.2,color=INK2,mono=True,xmax=x+w-.008)
        if not ok:
            e=(EV().get("D0") or {}).get("calls") or [];e3=e[-1] if e else {}
            T(fig,x+.01,.225,f"936 record: raw {e3.get('reference_raw')} · margin {e3.get('reference_margin')} → output equal {okm(e3.get('output_equal'))}, inputs equal {okm(all((e3.get('input_exact') or {}).values()) if e3 else None)} (D0 = {EV().get('D0',{}).get('label')})",size=7.0,color=INK2,xmax=x+w-.008)
        else:T(fig,x+.01,.225,f"the GO arm{'s' if len(same_q)!=1 else ''} {', '.join(same_q) or '—'} received the byte-identical question (same key) and also chose {c31[-1]['raw'] if c31 else '—'}",size=7.0,color=INK2,xmax=x+w-.008)
    box(fig,.035,.093,.93,.095,ec=NEU,fc=PANEL,lw=1.1)
    T(fig,.045,.168,"What changed between 936 and 937 — and what did not",size=8.8,weight="bold",xmax=.95)
    T(fig,.045,.142,"changed: the router question describes only the services present in its literal menu; the bank state is shown as neutral fields (BANK_STATUS: CLOSED · LAST_RESULT: NO_MATCH)",size=7.3,color=OK_COL,xmax=.955)
    T(fig,.045,.116,"unchanged: model, weights, decoding, menu, parser, engine, services, bank — no mask, no filter, no forced STOP; D0 / D1 are diagnostics, not GO conditions",size=7.3,color=INK2,xmax=.955)
    fig_footer(fig,k,"Questions: A/questions.json (exact texts sent to the model); outputs: A/decisions.json; D0 reference: evaluation.json D0 (936 record). Shaded lines are a text diff of the two renderings.")
    return save_fig(fig,k,"LIVE MEASUREMENT",["A/questions.json","A/decisions.json","evaluation.json (D0, arms)"])

def _grid():
    rows=all_arms();ncol=max([len(x) for _,_,x in rows]+[1]);return rows,ncol
def _row_labels(ax,rows):
    ax.set_yticks(range(len(rows)));ax.set_yticklabels([f"{a}  ·  {role(a)}" for _,a,_ in rows],fontsize=7.2)
    for tl,(w,_,_) in zip(ax.get_yticklabels(),rows):tl.set_color(COL["A"] if w=="A" else COL["B"])
def fig3():
    k="F3";rows,ncol=_grid()
    if not rows:return fig_missing(k,"The trajectory map is drawn from the decision records of workers A and B.","No decision record was written in this RUN.")
    fig=fig_base(k,"Each row is one episode, each cell one question answered by the frozen model (left → right); colour = which surface asked, text = the model's literal reply","LIVE MEASUREMENT")
    keys=list(CAT_TXT);M=np.full((len(rows),ncol),np.nan)
    for i,(_,_,x) in enumerate(rows):
        for j,d in enumerate(x):M[i,j]=keys.index(cat(d))
    AX=[.235,.19,.525,.655];ax=fig.add_axes(AX);cm=ListedColormap([FILL[c] for c in keys]);cm.set_bad("white")
    ax.imshow(np.ma.masked_invalid(M),aspect="auto",cmap=cm,vmin=-.5,vmax=len(keys)-.5,interpolation="nearest")
    for i,(_,_,x) in enumerate(rows):
        for j,d in enumerate(x):
            c=cat(d);s=abbr(d.get("raw",""));a,_,b=s.partition("(")
            ax.text(j,i-.17,a,ha="center",va="center",fontsize=5.6,weight="bold",color=COL.get(c,INK))
            ax.text(j,i+.2,("("+b) if b else "",ha="center",va="center",fontsize=5.0,color=INK,family=MONO)
            if str(d.get("raw","")).startswith("ACQUIRE"):ax.plot([j+.5-.13,j+.5,j+.5],[i-.5,i-.5,i-.5+.22],color=COL["ENV"],lw=0);ax.add_patch(plt.Polygon([[j+.5-.16,i-.5],[j+.5,i-.5],[j+.5,i-.5+.3]],color=COL["ENV"],zorder=3))
            if c=="INVALID":ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec=RED,lw=1.6,zorder=3))
    for i in range(len(rows)+1):ax.axhline(i-.5,color="white",lw=1.2)
    for j in range(ncol+1):ax.axvline(j-.5,color="white",lw=1.2)
    nA=sum(1 for w,_,_ in rows if w=="A");ax.axhline(nA-.5,color=INK,lw=1.6)
    ax.set_xticks(range(ncol));ax.set_xticklabels([str(j+1) for j in range(ncol)],fontsize=7.5);ax.set_xlabel("question number within the episode (post-terminal MEMORY steps included)",fontsize=7.8)
    _row_labels(ax,rows);ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    top=AX[1]+AX[3];hh=AX[3]/len(rows);yA=top-hh*nA/2;yB=AX[1]+hh*(len(rows)-nA)/2
    rect(fig,.035,top-hh*nA+.004,.004,hh*nA-.008,COL["A"],z=2);rect(fig,.035,AX[1]+.004,.004,hh*(len(rows)-nA)-.008,COL["B"],z=2)
    T(fig,.047,yA,"worker A · process 1\n936 bank, grows",size=7.2,weight="bold",color=COL["A"],rotation=90,ha="center",linespacing=1.1)
    T(fig,.047,yB,"worker B · fresh process 2\nsealed bank, read-only",size=7.2,weight="bold",color=COL["B"],rotation=90,ha="center",linespacing=1.1)
    # right summary columns
    xs=[(.775,"ENV"),(.81,"calls"),(.85,"gen tok"),(.905,"terminal")];y0=AX[1]
    for x,lab in xs:T(fig,x,top+.014,lab,size=7.2,weight="bold",color=MUTED,ha="center")
    for i,(w,a,_) in enumerate(rows):
        e=ev_arm(a);y=top-(i+.5)*hh;ok=e.get("ok")
        T(fig,.775,y,str(e.get("env_calls","—")),size=7.4,ha="center",color=(COL["ENV"] if e.get("env_calls") else INK2),weight=("bold" if e.get("env_calls") else "normal"))
        T(fig,.81,y,str(e.get("calls","—")),size=7.4,ha="center",color=INK2);T(fig,.85,y,str(e.get("generated_tokens","—")),size=7.4,ha="center",color=INK2)
        T(fig,.877,y,f"{okm(ok)} {abbr(e.get('terminal') or e.get('end_origin') or '—')}",size=6.9,color=(OK_COL if ok else (RED if e.get('diagnostic') is False or a=='D0' else AMBER)),weight="bold",xmax=.965)
    # legend
    lx=.035;ly=.122
    for j,c in enumerate(keys+["ENV"]):
        xx=lx+(j%4)*.2325;yy=ly-(j//4)*.019
        if c=="ENV":fig.add_artist(plt.Polygon([[xx,yy+.007],[xx+.012,yy+.007],[xx+.012,yy-.007]],transform=fig.transFigure,color=COL["ENV"]));T(fig,xx+.016,yy,"magenta corner · an ENV reading was taken (ACQUIRE)",size=6.4,color=COL["ENV"],xmax=xx+.23);continue
        rect(fig,xx,yy-.007,.012,.014,FILL[c],ec=COL.get(c,INK),lw=.8,z=2)
        T(fig,xx+.016,yy,CAT_TXT[c],size=6.4,color=INK2,xmax=xx+.23)
    fig_footer(fig,k,"Data: A/decisions.json + B/decisions.json (every greedy decision, parse status) and evaluation.json arms (ENV calls, calls, generated tokens, terminal). Abbreviations: E=EXPECT, V=VALUE, S=SUFF, G=GRADE.")
    return save_fig(fig,k,"LIVE MEASUREMENT",["A/decisions.json","B/decisions.json","evaluation.json arms"])

def fig4():
    k="F4";rows,ncol=_grid()
    if not rows:return fig_missing(k,"The margins are read from the decision records of workers A and B.","No decision record was written in this RUN.")
    fig=fig_base(k,"Margin = logit of the chosen first token minus the runner-up's, at the first decoding step (natural-log units); high = decisive, low = near-tie","LIVE MEASUREMENT")
    M=np.full((len(rows),ncol),np.nan)
    for i,(_,_,x) in enumerate(rows):
        for j,d in enumerate(x):M[i,j]=max(margin(d),1e-3)
    ax=fig.add_axes([.235,.145,.41,.70]);norm=LogNorm(vmin=.1,vmax=30);cm=plt.get_cmap("YlGnBu").copy();cm.set_bad("white")
    im=ax.imshow(np.ma.masked_invalid(M),aspect="auto",cmap=cm,norm=norm,interpolation="nearest")
    for i,(_,_,x) in enumerate(rows):
        for j,d in enumerate(x):
            m=margin(d);c=cat(d);ax.text(j,i-.15,f"{m:.2f}",ha="center",va="center",fontsize=5.8,weight="bold",color=("white" if m>6 else INK))
            ax.text(j,i+.24,d.get("surface","")[:7],ha="center",va="center",fontsize=4.6,color=("white" if m>6 else INK2))
            if c=="INVALID":ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec=RED,lw=1.8,zorder=3))
            if d.get("surface") in ("ROUTE","TROUTE","PROUTE"):ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,fill=False,ec=COL["ROUTE"],lw=.9,ls=(0,(2,1)),zorder=3))
    for i in range(len(rows)+1):ax.axhline(i-.5,color="white",lw=1.0)
    for j in range(ncol+1):ax.axvline(j-.5,color="white",lw=1.0)
    nA=sum(1 for w,_,_ in rows if w=="A");ax.axhline(nA-.5,color=INK,lw=1.6)
    ax.set_xticks(range(ncol));ax.set_xticklabels([str(j+1) for j in range(ncol)],fontsize=7.5);ax.set_xlabel("question number within the episode",fontsize=7.8)
    _row_labels(ax,rows);ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    cax=fig.add_axes([.655,.145,.008,.70]);cb=fig.colorbar(im,cax=cax);cb.ax.tick_params(labelsize=7);cb.set_label("first-token logit margin (log scale)",fontsize=7.5)
    # distribution by surface
    ax2=fig.add_axes([.775,.42,.19,.425]);groups=OrderedDict([("ROUTE",[]),("TROUTE",[]),("PROUTE",[]),("services",[]),("appraisal",[])])
    for _,_,x in rows:
        for d in x:
            s=d.get("surface");g=s if s in ("ROUTE","TROUTE","PROUTE") else ("appraisal" if s in APPRAISAL else "services");groups[g].append((margin(d),d))
    rng=np.random.default_rng(937)
    for gi,(g,vals) in enumerate(groups.items()):
        if not vals:continue
        ys=np.array([m for m,_ in vals]);xj=gi+rng.uniform(-.22,.22,len(ys));cols=[(RED if cat(d)=="INVALID" else COL.get(g,COL["RSCAN"] if g=="services" else COL["APPR"])) for _,d in vals]
        ax2.scatter(xj,np.maximum(ys,1e-2),s=14,c=cols,alpha=.85,edgecolors="white",linewidths=.4,zorder=3)
        ax2.plot([gi-.3,gi+.3],[np.median(ys)]*2,color=INK,lw=1.4,zorder=4);ax2.text(gi,40,f"n={len(ys)}\nmed {np.median(ys):.1f}",ha="center",va="bottom",fontsize=6.0,color=INK2)
    ax2.set_yscale("log");ax2.set_ylim(.1,90);ax2.set_xticks(range(len(groups)));ax2.set_xticklabels(list(groups),fontsize=7,rotation=0);_axstyle(ax2,7)
    ax2.set_ylabel("margin (log)",fontsize=7.5);ax2.set_title("by surface (line = median)",fontsize=8.2)
    # facts
    A_=arms_of("A");facts=[]
    if "D0" in A_ and "D1" in A_:
        d0=A_["D0"][-1];d1=A_["D1"][-1]
        facts.append(f"D0 third call: {d0['raw']} (unlisted) by {margin(d0):.2f} over {runner_up(d0)}")
        facts.append(f"D1 same state: {d1['raw']} by {margin(d1):.2f} over {runner_up(d1)}")
    if "R42F" in A_:d=A_["R42F"][0];facts.append(f"R42F first ROUTE: {d['raw']} by only {margin(d):.2f} over {runner_up(d)}")
    allm=[margin(d) for _,_,x in rows for d in x];rt=[margin(d) for _,_,x in rows for d in x if d.get("surface")=="ROUTE"]
    facts.append(f"ROUTE median {np.median(rt):.2f} · median of all {len(allm)} decisions {np.median(allm):.2f}")
    box(fig,.735,.145,.23,.215,ec=NEU,fc=PANEL,lw=1.1);T(fig,.745,.34,"Read-outs of this RUN",size=8.2,weight="bold",xmax=.96)
    for j,f in enumerate(facts):T(fig,.745,.31-j*.036,wrap(f,52,2),size=6.7,color=INK,va="center",linespacing=1.1,xmax=.962)
    T(fig,.745,.162,"a large margin means decisive, not correct",size=6.5,color=MUTED,xmax=.962)
    fig_footer(fig,k,"Data: first_logits.margin and top_ids of every record in A/B decisions.json; runner-up named by matching its token id with first tokens of this run's own replies. Dashed frame = router decision; red frame = INVALID.")
    return save_fig(fig,k,"LIVE MEASUREMENT",["A/decisions.json first_logits","B/decisions.json first_logits"])

def _chain_lane(fig,y,arm,x0=.035,x1=.965,col=COL["A"],h=.06):
    x=arms_of("A").get(arm) or arms_of("B").get(arm) or [];n=len(x)
    if not n:return
    W=(x1-x0)/n
    for j,d in enumerate(x):
        c=cat(d);xx=x0+j*W;box(fig,xx+.002,y,W-.004,h,ec=COL.get(c,INK),fc=FILL.get(c,"white"),lw=1.1)
        Tc(fig,xx+.004,xx+W-.004,y+h*.74,d.get("surface",""),size=6.2,color=COL.get(c,INK),weight="bold")
        a,_,b=abbr(d.get("raw","")).partition("(");Tc(fig,xx+.004,xx+W-.004,y+h*.42,a,size=7.0,weight="bold",color=INK)
        Tc(fig,xx+.004,xx+W-.004,y+h*.16,("("+b) if b else "",size=6.2,color=INK,mono=True)
def fig5():
    k="F5";Z=anatomy();ph=(LIVE.get("verification") or {}).get("physical") or {}
    if "I31" not in arms_of("A") or "N95" not in arms_of("A"):return fig_missing(k,"The memory-write comparison uses the I31 and N95 episodes of worker A.","I31 or N95 was not run in this RUN.")
    fig=fig_base(k,"Two unseen devices, one real ENV reading each: the model appraises the evidence, routes on its own THOUGHT and decides itself whether the THOUGHT is kept","LIVE MEASUREMENT")
    env={e.get("scope"):e for e in (R().get("env") or {}).get("A",[])}
    for y,arm,tt in ((.745,"I31","I31 · DEV-31/E1 · the reading contradicts the prediction"),(.585,"N95","N95 · DEV-95/E1 · the reading confirms the prediction")):
        e=ev_arm(arm);r=env.get(arm) or {}
        T(fig,.035,y+.083,tt,size=9.0,weight="bold",color=COL["A"])
        T(fig,.47,y+.083,f"ENV {r.get('channel','—')}: result {r.get('result','—')} · grade {r.get('grade','—')}   →   terminal {e.get('terminal')}   ·   memory: {e.get('post_outcome')}   ·   stored {okm(e.get('stored'))}",
          size=7.6,color=(OK_COL if e.get("stored") else AMBER),weight="bold",xmax=.965)
        _chain_lane(fig,y,arm)
    # physical difference of the two THOUGHT cartridges
    if "d_h3_N95_I31" in Z:
        dh=np.asarray(Z["d_h3_N95_I31"]);dkv=np.asarray(Z["d_kv_N95_I31"]);P=int((ph.get("N95") or {}).get("p") or 0);n=dh.shape[1]
        rd=(ph.get("N95_vs_I31") or {}).get("rows_differ") or [];f0=(rd[0] if rd else n);c0=max(0,P-6);l0=[int(x) for x in np.nonzero(dkv[0]>0)[0]]
        fN,rawN=thought_fields("N95");fI,rawI=thought_fields("I31");dig={r:(nm,dn) for r,nm,dn in fN};digI={r:dI for r,_,dI in fI}
        T(fig,.035,.515,f"The physical difference: THOUGHT cartridge N95 (stored) minus THOUGHT cartridge I31 (skipped), read from disk by the host · rows {c0}–{n-1} shown",size=8.8,weight="bold",color=INK,xmax=.965)
        ext=(c0-.5,n-.5,-.5,dh.shape[0]-.5)
        ax=fig.add_axes([.07,.30,.56,.18]);sub=dh[:,c0:];Dp=np.where(sub>0,sub,np.nan)
        ax.imshow(np.log10(Dp),aspect="auto",origin="lower",cmap="magma_r",interpolation="nearest",extent=ext)
        ax.imshow(np.where(sub==0,1.0,np.nan),aspect="auto",origin="lower",cmap=ListedColormap([EXACT_GREEN]),vmin=0,vmax=1,interpolation="nearest",extent=ext)
        ax.axvline(P-.5,color=NEU,lw=1.0,ls=":");ax.axvline(f0-.5,color=RED,lw=1.3,ls="--")
        ax.set_yticks([0,dh.shape[0]-1]);ax.set_yticklabels(["0","4095"]);ax.set_xticks([]);_axstyle(ax,7);ax.set_ylabel("H3 channel\n(64 bins)",fontsize=7)
        ax.set_title("|ΔH3| per token row × channel bin (log10) · green = exactly 0",fontsize=8.2)
        ax3=fig.add_axes([.07,.155,.56,.11]);sk=dkv[:,c0:];kp=np.where(sk>0,sk,np.nan);ext3=(c0-.5,n-.5,-.5,7.5)
        ax3.imshow(np.log10(kp),aspect="auto",origin="lower",cmap="magma_r",interpolation="nearest",extent=ext3)
        ax3.imshow(np.where(sk==0,1.0,np.nan),aspect="auto",origin="lower",cmap=ListedColormap([EXACT_GREEN]),vmin=0,vmax=1,interpolation="nearest",extent=ext3)
        ax3.axvline(P-.5,color=NEU,lw=1.0,ls=":");ax3.axvline(f0-.5,color=RED,lw=1.3,ls="--")
        ax3.set_yticks(range(8));ax3.set_yticklabels(["L0 K","L0 V","L1 K","L1 V","L2 K","L2 V","L3 K","L3 V"],fontsize=5.6)
        tks=sorted(set([c0,P,n-1]+list(dig)));ax3.set_xticks(tks)
        ax3.set_xticklabels([(f"{t}\n{dig[t][0]} {dig[t][1]}|{digI.get(t,'?')}" if t in dig else (f"{t}\nTHOUGHT" if t==P else str(t))) for t in tks],fontsize=5.8)
        _axstyle(ax3,5.8);ax3.set_xlim(c0-.5,n-.5);ax.set_xlim(c0-.5,n-.5)
        ax3.set_title("‖ΔK‖, ‖ΔV‖ per row, layers 0–3 · green = 0",fontsize=8.2)
        cax=fig.add_axes([.637,.30,.006,.18]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(np.nanmin(np.log10(Dp)),np.nanmax(np.log10(Dp))),cmap="magma_r"),cax=cax)
        cb.ax.tick_params(labelsize=5.5);cb.ax.set_title("log10",fontsize=5.5)
        box(fig,.665,.155,.30,.345,ec=COL["RMEMORY"],lw=1.4)
        T(fig,.675,.48,"What the heat maps show",size=8.8,weight="bold",color=COL["RMEMORY"],xmax=.96)
        tx=[(f"rows 0–{P-1}: shared prefix · rows {P}–{n-1}: the THOUGHT line",INK,False),(f"N95: {rawN}",OK_COL,True),(f"I31: {rawI}",AMBER,True),
            (f"rows 0–{f0-1}: bit-identical (green) — same tokens so far",INK,False),
            (f"layer-0 K/V differ only at rows {', '.join(str(x) for x in l0)}: the digits",INK,False),
            (f"({', '.join(f'{nm} {dn}|{digI.get(r,chr(63))}' for r,(nm,dn) in sorted(dig.items()))} · N95|I31)",INK2,False),
            (f"from layer 1 on, attention carries the change to every",INK,False),(f"later row ({len(rd)} rows differ in total)",INK,False),
            (f"N95 {k_sha((ph.get('N95') or {}).get('sha256'),14)} → STORED in the bank",OK_COL,True),
            (f"I31 {k_sha((ph.get('N95_vs_I31') or {}).get('sha_I31'),14)} → SKIP, not kept",AMBER,True)]
        for j,(t,c,mo) in enumerate(tx):T(fig,.675,.448-j*.029,t,size=6.9,color=c,mono=mo,xmax=.962,minsize=5.6)
    else:T(fig,.035,.35,"THOUGHT cartridges of I31 / N95 not available in this run folder — physical comparison not drawn",size=9,color=RED)
    fig_footer(fig,k,"Chains: A/decisions.json; ENV: A/env_calls.json; cartridges: A/cartridges/BK.N95.*.THOUGHT / BK.I31.*.THOUGHT (.akb, read by the host's own reader, tensor SHA-256 checked).")
    return save_fig(fig,k,"LIVE MEASUREMENT",["A/decisions.json","A/env_calls.json","A/cartridges/*THOUGHT*.akb","evaluation.json arms"])

def fig6():
    k="F6";Z=anatomy();D=R();V=(LIVE.get("verification") or {}).get("cartridges") or {}
    if not D.get("bank") or "pair_first" not in Z:return fig_missing(k,"The bank anatomy is measured by the host from the sealed bank files of this RUN.","The bank files were not produced or not verified in this RUN.")
    fig=fig_base(k,"The bank after worker A: six records carried over from earlier tests plus one written in this run — measured by the host from the .akb files (read-only, CPU)","SEALED MEMORY")
    lin={e.get("cid"):e for e in (D.get("lineage") or {}).get("entries",[])}
    bank=D["bank"];T(fig,.035,.858,"Sealed bank index (order = handle seen by worker B)",size=8.8,weight="bold",color=COL["BANK"])
    hdr=[(.035,"B handle"),(.085,"device / epoch"),(.17,"source test"),(.25,"written by"),(.37,"file SHA-256"),(.475,"host check")]
    for x,h in hdr:T(fig,x,.832,h,size=6.9,weight="bold",color=MUTED)
    for i,e in enumerate(bank):
        y=.805-i*.028;l=lin.get(e["cid"]) or {};v=V.get(e["cid"]) or {};new=str(e.get("source"))=="937"
        if new:rect(fig,.033,y-.012,.495,.024,"#ECFDF5",z=1)
        T(fig,.035,y,e.get("handle"),size=7.2,weight="bold",mono=True);T(fig,.085,y,l.get("label") or f"{e.get('device')}/E{e.get('epoch')}",size=7.2)
        T(fig,.17,y,("937 (this run)" if new else str(e.get("source")).split("/")[0]),size=7.2,color=(OK_COL if new else INK2),weight=("bold" if new else "normal"))
        T(fig,.25,y,(f"N95 · {short((e.get('lineage') or {}).get('memory_rid'),18)}" if new else short((e.get("lineage") or {}).get("memory_rid"),20)),size=6.6,mono=True,color=INK2,xmax=.365)
        T(fig,.37,y,k_sha(e.get("sha256"),12),size=6.8,mono=True,color=INK2);T(fig,.475,y,f"file {okm(v.get('file_sha_ok'))} tensors {okm(v.get('tensor_sha_ok'))}",size=6.6,color=(OK_COL if v.get("file_sha_ok") and v.get("tensor_sha_ok") else RED),xmax=.53)
    # pairwise matrix
    M=np.asarray(Z["pair_first"]);cids=[str(c) for c in Z["pair_cids"]];hmap={e["cid"]:e.get("handle") for e in bank};n=len(cids)
    ax=fig.add_axes([.60,.50,.17,.33]);P=int((bank[0].get("meta") or {}).get("p") or 0)
    vals=sorted({int(x) for x in M.flatten() if x>=0});cmap=ListedColormap([EXACT_GREEN]+["#FDBA74","#F87171","#B91C1C"][:max(1,len(vals))])
    idx=np.zeros_like(M);
    for i in range(n):
        for j in range(n):idx[i,j]=0 if (M[i,j]<0) else 1+vals.index(int(M[i,j]))
    np.fill_diagonal(idx,0);ax.imshow(idx,cmap=cmap,vmin=-.5,vmax=len(vals)+.5,interpolation="nearest")
    for i in range(n):
        for j in range(n):ax.text(j,i,("=" if (M[i,j]<0 or i==j) else str(int(M[i,j]))),ha="center",va="center",fontsize=6.4,color=INK,weight="bold")
    ax.set_xticks(range(n));ax.set_yticks(range(n));ax.set_xticklabels([hmap.get(c,"?") for c in cids],fontsize=6.6);ax.set_yticklabels([hmap.get(c,"?") for c in cids],fontsize=6.6);ax.tick_params(length=0)
    ax.set_title("first differing token row",fontsize=8.2)
    groups=[];seen=set()
    for i,c in enumerate(cids):
        if c in seen:continue
        g=[cids[j] for j in range(n) if j==i or M[i,j]<0];seen|=set(g);groups.append(g)
    box(fig,.79,.50,.175,.33,ec=NEU,fc=PANEL,lw=1.1);T(fig,.8,.81,"Physical content classes",size=7.8,weight="bold",xmax=.96)
    yy=.782;ncid=next((e["cid"] for e in bank if str(e.get("source"))=="937"),None);_,rawN=thought_fields("N95")
    for gi,g in enumerate(groups):
        T(fig,.8,yy,f"class {chr(65+gi)}: {', '.join(hmap.get(c,'?') for c in g)}",size=6.8,weight="bold",color=INK,xmax=.962);yy-=.022
        if ncid in g and rawN:T(fig,.808,yy,f"= {rawN}",size=5.9,color=OK_COL,mono=True,xmax=.962);yy-=.022
    fN,_=thought_fields("N95");rowname={r:nm for r,nm,_ in fN}
    for t in ([f"'=' : bit-identical tensors; a number:","the first row whose stored state differs"]+[f"row {r} = the {nm} digit of the THOUGHT" for r,nm in sorted(rowname.items()) if r in {int(x) for x in M.flatten()}]+
              ["same THOUGHT text → same physical state;","the device label lives in the sealed","catalog, not in the tensors"]):
        T(fig,.8,yy,t,size=6.4,color=INK2,xmax=.962);yy-=.021
    # anatomy of the new cartridge
    new=[e for e in bank if str(e.get("source"))=="937"];e0=(new or bank)[0];h3=np.asarray(Z.get(f"h3|{e0['cid']}"));kv=np.asarray(Z.get(f"kv|{e0['cid']}"))
    if h3.ndim==2:
        nn=h3.shape[1];ax2=fig.add_axes([.07,.30,.67,.19]);ax2.imshow(np.log10(h3+1e-6),aspect="auto",origin="lower",cmap="viridis",interpolation="nearest")
        ax2.axvline(P-.5,color="white",lw=1.2,ls="--");ax2.set_yticks([0,h3.shape[0]-1]);ax2.set_yticklabels(["0","4095"]);ax2.set_xticks([]);_axstyle(ax2,7)
        ax2.set_title(f"{e0['cid']} (handle {e0.get('handle')}) · |H3| per row × channel bin (log10)",fontsize=8.2);ax2.set_ylabel("H3 channel",fontsize=7)
        ax3=fig.add_axes([.07,.165,.67,.085]);ax3.set_title("log10 ‖K‖, ‖V‖ per row, layers 0–3",fontsize=8.2);ax3.imshow(np.log10(kv+1e-6),aspect="auto",origin="lower",cmap="viridis",interpolation="nearest");ax3.axvline(P-.5,color="white",lw=1.2,ls="--")
        ax3.set_yticks(range(8));ax3.set_yticklabels(["L0 K","L0 V","L1 K","L1 V","L2 K","L2 V","L3 K","L3 V"],fontsize=5.2);ax3.set_xticks([0,P,nn-1]);ax3.set_xticklabels(["0",str(P),str(nn-1)],fontsize=6.5);_axstyle(ax3,6.5)
        ax3.set_xlabel(f"token row (0–{P-1} shared prefix · {P}–{nn-1} THOUGHT line)",fontsize=7.2)
        box(fig,.765,.12,.20,.345,ec=COL["BANK"],lw=1.3);T(fig,.775,.445,"One cartridge, physically",size=8.2,weight="bold",color=COL["BANK"],xmax=.96)
        mm=e0.get("meta") or {};v=V.get(e0["cid"]) or {}
        for j,t in enumerate([f"{mm.get('n')} rows = {mm.get('p')} prefix + {mm.get('body_tokens')} body",f"H3: {mm.get('H')} channels / row",f"K, V: layers 0–{mm.get('cut')} · {mm.get('KVH')} heads × {mm.get('HD')}",
                              f"FP16 · {fmt_b(v.get('bytes'))} · role {mm.get('role')}",f"model {mm.get('model_id')}",f"rev {str(mm.get('revision'))[:12]}…",
                              "9 tensors, each SHA-256 sealed","no text, no score, no label inside","the model re-enters at layer 4","(CUT3) when it is mounted"]):
            T(fig,.775,.415-j*.0285,t,size=6.7,color=INK2,xmax=.962,minsize=5.5)
    fig_footer(fig,k,"Data: A/bank/bank_index.json, bank_lineage.json and the seven A/bank/*.akb files (host reader: magic, header, per-tensor SHA-256, FP16 rows). Matrix: earliest token row at which two cartridges' stored tensors differ.")
    return save_fig(fig,k,"SEALED MEMORY",["A/bank/*.akb","A/bank/bank_index.json","bank_lineage.json","CARTRIDGE_ANATOMY.npz"])

def fig7():
    k="F7";E=(EV().get("E1") or {});ph=(LIVE.get("verification") or {}).get("physical") or {}
    pair=next(((lab,x) for lab,x in E.items() if isinstance(x,dict) and "env_calls_bank" in x),None)
    if not pair or "R95" not in arms_of("B") or "E95" not in arms_of("B"):return fig_missing(k,"The reuse comparison uses the R95 / E95 pair of worker B.","The E1 pair was not measured in this RUN.")
    lab,x=pair;v=V_();pm=(R().get("process") or {}).get("spawned") or {}
    fig=fig_base(k,f"{lab}: the record N95 wrote in worker A is found and reused by a NEW process (R95); the same task with an EMPTY bank (E95) must take a new reading","LIVE MEASUREMENT")
    T(fig,.035,.858,f"worker A · pid {(pm.get('A') or {}).get('pid','—')}",size=8.4,weight="bold",color=COL["A"])
    n95=arms_of("A").get("N95") or [];st=[d for d in n95 if d.get("raw","").startswith("STORE")]
    box(fig,.035,.735,.17,.1,ec=COL["A"],lw=1.3);T(fig,.043,.812,"N95 (unseen DEV-95)",size=7.6,weight="bold",color=COL["A"],xmax=.2)
    T(fig,.043,.787,f"ACQUIRE → ENV 1 → THOUGHT",size=6.9,color=INK,xmax=.2);T(fig,.043,.765,f"{ev_arm('N95').get('terminal')} · {st[0]['raw'] if st else '—'}",size=6.9,color=OK_COL,weight="bold",xmax=.2)
    T(fig,.043,.745,f"cartridge {k_sha((ph.get('reuse') or {}).get('stored_sha'),10)}",size=6.6,mono=True,color=INK2,xmax=.2)
    arrow(fig,.207,.785,.245,.785,col=COL["BANK"],lw=1.6)
    box(fig,.247,.735,.13,.1,ec=COL["BANK"],lw=1.4,fc="#FFF7ED");T(fig,.255,.812,"bank sealed",size=7.6,weight="bold",color=COL["BANK"],xmax=.372)
    T(fig,.255,.787,f"{len(R().get('bank') or [])} cartridges",size=6.9,color=INK,xmax=.372);T(fig,.255,.765,f"SHA {k_sha(v.get('bank_sha256'),10)}",size=6.6,mono=True,color=INK2,xmax=.372)
    T(fig,.255,.745,"A exits · GPU released",size=6.6,color=INK2,xmax=.372)
    arrow(fig,.379,.785,.415,.785,col=COL["BANK"],lw=1.6)
    T(fig,.42,.858,f"worker B · pid {(pm.get('B') or {}).get('pid','—')} · fresh process, bank read-only",size=8.4,weight="bold",color=COL["B"])
    T(fig,.42,.825,f"R95 (bank): {' → '.join(abbr(c) for c in ev_arm('R95').get('chain') or [])}",size=7.0,color=INK,mono=True,xmax=.965)
    T(fig,.42,.800,f"   reused record {ev_arm('R95').get('used')} · SHA {k_sha(ev_arm('R95').get('used_sha256'),12)} = N95's stored SHA {okm((ph.get('reuse') or {}).get('equal'))}",size=7.0,color=OK_COL,weight="bold",xmax=.965)
    T(fig,.42,.770,f"E95 (empty): {' → '.join(abbr(c) for c in ev_arm('E95').get('chain') or [])}   (appraisal callbacks not listed)",size=7.0,color=INK,mono=True,xmax=.965)
    eq=(ph.get("N95_vs_E95") or {})
    T(fig,.42,.745,f"   E95's live THOUGHT (process B) vs N95's stored THOUGHT (process A): all tensors bit-identical {okm(eq.get('tensors_equal'))}",size=7.0,color=(OK_COL if eq.get("tensors_equal") else RED),weight="bold",xmax=.965)
    # E1 small multiples
    mets=[("ENV calls","env_calls"),("decode calls","calls"),("generated tokens","generated_tokens"),("input tokens","input_tokens"),("total tokens","total_tokens"),("seconds","seconds")]
    T(fig,.035,.69,"Paired measurement E1 — same task, model, decoding, router and channel; only bank access differs (both answers correct: "+okm(x.get("both_correct"))+")",size=8.8,weight="bold",color=INK,xmax=.965)
    for i,(nm,key) in enumerate(mets):
        b=x.get(f"{key}_bank");e=x.get(f"{key}_empty");ax=fig.add_axes([.06+i*.153,.355,.105,.27])
        if b is None or e is None:ax.set_axis_off();ax.text(.5,.5,"n/a",ha="center");continue
        ax.bar([0,1],[b,e],color=[COL["B"],"#9CA3AF"],width=.62)
        for xx,val in ((0,b),(1,e)):ax.text(xx,val,f"{val:g}",ha="center",va="bottom",fontsize=8,weight="bold",color=INK)
        ax.set_xticks([0,1]);ax.set_xticklabels(["bank\n(R95)","empty\n(E95)"],fontsize=7);ax.set_title(nm,fontsize=8.4);_axstyle(ax,7);ax.set_ylim(0,max(b,e)*1.25 if max(b,e)>0 else 1)
        d=b-e;ax.text(.5,-.36,(f"bank {d:+g}" if isinstance(d,int) or float(d).is_integer() else f"bank {d:+.2f}"),transform=ax.transAxes,ha="center",fontsize=7.4,weight="bold",color=(OK_COL if d<0 else (RED if d>0 else INK2)))
    box(fig,.035,.095,.93,.115,ec=NEU,fc=PANEL,lw=1.1)
    T(fig,.045,.19,"Reading E1 honestly",size=8.6,weight="bold",xmax=.95)
    T(fig,.045,.164,f"with the bank: no ENV reading ({x.get('env_calls_bank')} vs {x.get('env_calls_empty')}), {x.get('generated_tokens_empty',0)-x.get('generated_tokens_bank',0)} fewer generated tokens, less wall time in this single pair ({x.get('seconds_bank')} s vs {x.get('seconds_empty')} s);",size=7.3,color=OK_COL,xmax=.955)
    T(fig,.045,.139,f"but {x.get('input_tokens_bank',0)-x.get('input_tokens_empty',0)} more input tokens (input = question tokens + mounted state rows; the SCAN catalog and CHECK questions are long), so total tokens were higher ({x.get('total_tokens_bank')} vs {x.get('total_tokens_empty')}).",size=7.3,color=RED,xmax=.955)
    T(fig,.045,.114,"E1 PASS means the paired measurement is complete — an advantage is not required and whole-system savings are not claimed (cartridge I/O not costed).",size=7.3,color=INK2,xmax=.955)
    fig_footer(fig,k,"Data: evaluation.json E1 and arms (R95, E95, N95), process_manifest.json, verdict.json bank_sha256; host re-read of A/cartridges N95 THOUGHT and B/cartridges E95 THOUGHT (tensor SHA-256 compared).")
    return save_fig(fig,k,"LIVE MEASUREMENT",["evaluation.json E1, arms","process_manifest.json","A|B cartridges THOUGHT","verdict.json"])

GATE_MEANING=OrderedDict([("G0","sources intact: 935 / 936 runs read-only, old records' identity kept"),("R1","known records: SCAN / CHECK → SAME → RESOLVE → correct answer, no ENV"),
    ("M0","every router decision has a receipt and was dispatched exactly"),("M1","every required service chosen natively at least once"),
    ("M2","valid router decisions with replay-checked mounts (bank + live THOUGHTs)"),("N1","new evidence: native ACQUIRE → sealed THOUGHT → FINISH / STOP"),
    ("N2","no evidence: native STOP, ENV 0, no GUESS, no wrong STORE"),("P1","new record stored with lineage and reused in a fresh process"),
    ("S1","search economy: no CHECK before ACQUIRE for unseen devices"),("E1","paired bank-vs-empty measurement complete"),("R2","recovery after a wrong CHECK (not exercised)")])
def claims():
    v=V_();Vv=LIVE.get("verification") or {};ph=Vv.get("physical") or {}
    est=[("the frozen model chose every service itself from literal menus; Python only parsed, dispatched and recorded",str(v.get("M0","")).startswith("PASS") and str(v.get("M1","")).startswith("PASS")),
         ("the 936 failure is reproduced token for token by the old renderer (D0) and removed by the new one (D1, C31R)",str(v.get("D0","")).startswith("D0_REPRODUCED") and ev_arm("D1").get("ok") and ev_arm("C31R").get("ok")),
         ("closed bank, no evidence → native STOP(NO_EVIDENCE) with ENV 0 (C31R, C52N)",str(v.get("N2","")).startswith("PASS")),
         ("new evidence → THOUGHT → the model kept it (N95 STORE) or not (I31 SKIP) by its own decision",str(v.get("N1","")).startswith("PASS") and ev_arm("N95").get("stored") is True and ev_arm("I31").get("stored") is False),
         ("the written cartridge was found and reused by a fresh process (R95), ENV 0, same SHA-256",bool((ph.get("reuse") or {}).get("equal"))),
         ("the same evidence produced bit-identical THOUGHT states in two processes (N95 / E95)",bool((ph.get("N95_vs_E95") or {}).get("tensors_equal"))),
         ("run integrity: receipt, ledgers, route chains and verdict recomputed offline by the engine itself",bool((Vv.get("recompute") or {}).get("ok")) and v.get("RUN_INTEGRITY")=="PASS")]
    notyet=[f"{k.replace('_',' ').lower()}: {short(str(v.get(k)).split('(',1)[-1][:-1] if str(v.get(k)).endswith(')') else str(v.get(k)),170)}" for k in ("FULL_AUTONOMY","CAUSAL_MOUNT_EFFECT","PHYSICAL_IDENTITY_VERIFICATION","GENERALIZATION","SCALABILITY","MEMORY_TIMING_OWNERSHIP") if v.get(k)]
    return est,notyet,v
def fig8():
    k="F8";v=V_()
    if not v:return fig_missing(k,"The contract is read from this RUN's verdict.","The engine did not write its verdict in this RUN.")
    est,notyet,_=claims();bt=v.get("budget_total") or {};gc_=(R().get("resources") or {}).get("global_caps") or {}
    fig=fig_base(k,"The pre-registered GO contract (G0 R1 M0 M1 M2 N1 N2 P1 S1 PASS + E1 complete), where this run stands in the test series, and what it deliberately does not claim","VERIFICATION RECORD")
    T(fig,.035,.858,"GO contract",size=8.8,weight="bold",color=INK);T(fig,.284,.858,"936",size=7.6,weight="bold",color=MUTED,ha="center");T(fig,.334,.858,"937",size=7.6,weight="bold",color=MUTED,ha="center")
    for i,(g,mng) in enumerate(GATE_MEANING.items()):
        y=.83-i*.0315;T(fig,.035,y,g,size=7.8,weight="bold",mono=True);T(fig,.06,y,mng,size=6.3,color=INK2,xmax=.258,minsize=5.2)
        s6=GATES_936.get(g,"—");s7=str(v.get(g,"—"))
        _cell(fig,.262,y-.0125,.045,.025,_status_ok(s6),s6.split(" ")[0].replace("NOT_EXERCISED","NOT EXERC.")[:13],size=6.0);_cell(fig,.312,y-.0125,.045,.025,_status_ok(s7),s7.split(" ")[0].replace("NOT_EXERCISED","NOT EXERC.")[:13],size=6.0)
    y=.83-len(GATE_MEANING)*.0315
    T(fig,.035,y-.004,f"LABEL  936: NDC936_PARTIAL (N2)   →   937: {v.get('LABEL')}",size=8.2,weight="bold",color=(OK_COL if str(v.get("LABEL","")).endswith("_GO") else AMBER),xmax=.34)
    T(fig,.035,y-.032,f"D0 (diagnostic): {short(v.get('D0'),48)}",size=6.8,color=INK2,xmax=.34)
    # trajectory
    T(fig,.38,.858,"Where this run stands — the recent test series (labels from the repository logs NNN.log)",size=8.8,weight="bold",color=INK,xmax=.965)
    n=len(HISTORY);x0,x1=.395,.945;hline(fig,x0,x1,.775,RULE,2.0)
    for i,(tid,what,lab) in enumerate(HISTORY):
        lab2=str(v.get("LABEL") if tid=="937" else lab);x=x0+(x1-x0)*i/(n-1)
        word="GO" if lab2.endswith("_GO") else ("PASS" if "PASS" in lab2 else ("PARTIAL" if "PARTIAL" in lab2 else ("TECH. STOP" if "TECHNICAL" in lab2 else "FAIL")))
        c=OK_COL if word in ("GO","PASS") else (AMBER if word=="PARTIAL" else RED)
        fig.add_artist(plt.Circle((x,.775),.0085,transform=fig.transFigure,color=c,zorder=4));T(fig,x,.808,tid,size=8.2,weight="bold",ha="center",color=c)
        T(fig,x,.748,word,size=6.2,ha="center",color=c,weight="bold")
        T(fig,x,.70,wrap(what,16,4),size=5.6,ha="center",va="center",color=INK2,linespacing=1.05)
    # established / not claimed
    box(fig,.375,.25,.37,.395,ec=OK_COL,lw=1.5);rect(fig,.375,.645-.034,.37,.034,OK_COL,z=2);T(fig,.383,.628,"ESTABLISHED IN THIS RUN",size=8.8,weight="bold",color="white",xmax=.74)
    for j,(t,ok) in enumerate(est):
        y=.585-j*.0485;T(fig,.383,y,okm(ok),size=9,weight="bold",color=OK_COL if ok else RED);T(fig,.4,y,wrap(t,70,2),size=6.8,color=INK,va="center",linespacing=1.1,xmax=.742)
    box(fig,.76,.25,.205,.395,ec=AMBER,lw=1.5);rect(fig,.76,.645-.034,.205,.034,AMBER,z=2);T(fig,.768,.628,"NOT CLAIMED (verdict.json)",size=8.4,weight="bold",color="white",xmax=.962)
    for j,t in enumerate(notyet):
        y=.578-j*.0565;T(fig,.768,y,"•",size=8,weight="bold",color=AMBER);T(fig,.778,y,wrap(t,44,4),size=5.8,color=INK,va="center",linespacing=1.06,xmax=.963)
    # budget + identity
    box(fig,.035,.095,.93,.135,ec=NEU,fc=PANEL,lw=1.1)
    T(fig,.045,.212,"Budget used (hard caps sealed before the run)",size=8.2,weight="bold",xmax=.5)
    for j,(nm,a,b) in enumerate((("greedy sequences",bt.get("greedy_sequences"),gc_.get("sequences")),("generated tokens",bt.get("generated_tokens"),gc_.get("generated_tokens")),("ENV calls",bt.get("env_calls"),gc_.get("env_calls")))):
        y=.183-j*.03;T(fig,.045,y,nm,size=7,color=INK2);rect(fig,.14,y-.008,.2,.016,"#E5E7EB",z=2)
        if a is not None and b:rect(fig,.14,y-.008,.2*min(1,a/b),.016,COL["ROUTE"],z=3)
        T(fig,.345,y,f"{a} / {b}",size=7,color=INK,weight="bold")
    Vv=LIVE.get("verification") or {};rc=Vv.get("receipt") or {}
    for j,t in enumerate([f"engine 937_T4.py SHA-256 {ENGINE_SHA256}",f"protocol {v.get('protocol_sha256')}",f"bank {v.get('bank_sha256')}",
                          (f"receipt: {rc.get('equal','—')}/{rc.get('listed','—')} files equal" if not rc.get("missing") else f"receipt: all {rc.get('equal')} present files equal ({len(rc.get('missing'))} of {rc.get('listed')} not in this copy)")+f" · engine --recompute ok {okm((Vv.get('recompute') or {}).get('ok'))} · run {run_id()}"]):
        T(fig,.43,.205-j*.03,t,size=6.6,color=MUTED,mono=True,xmax=.958)
    fig_footer(fig,k,"Every ✓ is computed from verdict.json / evaluation.json and the host's re-verification of this RUN. 936 column and test series: repository logs (github.com/ceceli33/titan-cognitive-core-v4).")
    return save_fig(fig,k,"VERIFICATION RECORD",["verdict.json","evaluation.json","POST_RUN_VERIFICATION.json","repository NNN.log labels"])
FIG_FUNCS=OrderedDict([("F1",fig1),("F2",fig2),("F3",fig3),("F4",fig4),("F5",fig5),("F6",fig6),("F7",fig7),("F8",fig8)])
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
_AKB937_PARTS.add(2)
# ===== END OF PART 2/3 =====
# ===== PART 3/3 — paste directly after PART 2 in the same cell =====
# =====================================================================================================================
# PART 3 / 3 — records, the RUN pipeline and the Gradio interface (SH782 design, unchanged); it starts the program.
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
    L=[];a=L.append;v=V_();E=EV()
    a(f"{APP_NAME} — {APP_SUB}\n{EXPERIMENT} live demonstration · demo {CODE_VERSION} · RUN {SESSION_ID} · mode {MODE['m']} · written {local_now()}")
    if SIM:a("SIMULATION — NOTHING IN THIS FILE IS AN EXPERIMENTAL RESULT")
    if MODE["m"]=="RECORDED":a(f"RECORDED MODE — the engine was NOT executed in this session; recorded GPU run copied read-only from {(LIVE.get('precheck') or {}).get('recorded_source')}")
    a(f"RUN VERDICT {run_verdict()}\nengine: 937_T4.py SHA-256 {ENGINE_SHA256} (canonical {ENGINE_CANONICAL}) · engine records {ENG.get('root')}")
    a("\nSTAGES (times = this RUN)")
    for key,title in STAGES.items():
        s=STATE["stages"][key];a(f"  [{s['status'].upper():<4}] {key:<10} {('%.0f s'%s['seconds']) if s['seconds'] is not None else '':>8}  {title}\n             {s['note']}")
    a("\nPROCESS LEDGER")
    for s,x in LEDGER.items():a(f"  {SNAME[s]:<8} pid {x.get('engine_pid')} {x.get('start')} → {x.get('end')} exit {x.get('exit_code')} LABEL {x.get('label')} GPU after {(x.get('gpu_release') or {}).get('used_mib')} MiB {x.get('note') or ''}")
    if v:
        a(f"\nTEST937 LABEL {v.get('LABEL')} · RUN_INTEGRITY {v.get('RUN_INTEGRITY')} · NOT_EARNED {v.get('NOT_EARNED')} · ROOT_CAUSE {v.get('ROOT_CAUSE')}")
        for g in list(GATE_MEANING)+["D0"]:a(f"  {g:<4} {v.get(g)}")
        a("\nARMS (worker · arm · chain · terminal · ENV · calls · generated / input tokens · ok)")
        for w,arm,_ in all_arms():
            x=ev_arm(arm);a(f"  {w} {arm:<5} {' > '.join(x.get('chain') or [])}  ·  {x.get('terminal') or x.get('end_origin')} · ENV {x.get('env_calls')} · calls {x.get('calls')} · {x.get('generated_tokens')} / {x.get('input_tokens')} · ok {x.get('ok')}")
        try:
            est,notyet,_=claims();a("\nESTABLISHED IN THIS RUN");[a(f"  {okm(ok)} {t}") for t,ok in est];a("NOT CLAIMED");[a(f"  • {t}") for t in notyet]
        except Exception:pass
    a(f"\n{AUTHOR} · {ORG} · {LICENSE_NAME} · {COPYRIGHT} · {URL_LICENSE}")
    RUN_SUMMARY.write_text("\n".join(L)+"\n",encoding="utf-8");_private(RUN_SUMMARY)
ENGINE_FILES=("verdict.json","evaluation.json","technical_checks.json","resources.json","receipt.json","bank_lineage.json","bank_manifest.json","process_manifest.json",
              "937_sealed_protocol.json","937.log","events.jsonl","A/decisions.json","A/questions.json","A/env_calls.json","A/routes_dispatch.jsonl","A/bank/bank_index.json",
              "B/decisions.json","B/questions.json","B/env_calls.json","B/routes_dispatch.jsonl")
def engine_files():
    out=[];r=ENG.get("root")
    if r and Path(r).is_dir():
        for n in ENGINE_FILES:
            if (Path(r)/n).is_file():out.append(Path(r)/n)
        out+=sorted(Path(r).glob("traceback*.txt"))
    if ENG.get("zip") and Path(ENG["zip"]).is_file():out.append(Path(ENG["zip"]))
    return out
def download_items():
    items=[("Run summary",RUN_SUMMARY),("Engine output, real-time (UTC receipt · session · stream · line)",ENGINE_OUT),("Session log",SESSION_LOG),("Session events (JSONL)",SESSION_EVENTS),
           ("Process ledger",DATA_DIR/"PROCESS_LEDGER.json"),("GPU samples",DATA_DIR/"GPU_SAMPLES.json"),("Engine milestones",DATA_DIR/"ENGINE_MILESTONES.json"),
           ("Post-run verification",VERIFY_FILE),("Cartridge anatomy (heat-map data)",DATA_DIR/"CARTRIDGE_ANATOMY.npz"),
           ("Stage record",DATA_DIR/"STAGES.json"),("Engine gates of this RUN",DATA_DIR/"ENGINE_CHECKS.json"),("Engine decisions (live stream)",DATA_DIR/"ENGINE_DECIDES.json"),
           ("Figure manifest",SESSION_DIR/"FIGURES_MANIFEST.json"),("SHA-256 manifest",MANIFEST),("937_T4.py (locked, executed)",EVID_DIR/ENGINE_NAME)]
    out=[(l,str(p)) for l,p in items if Path(p).is_file()]
    out+=[(f"engine file · {p.name}",str(p)) for p in engine_files()]
    return out
def package_session():
    dump_json(DATA_DIR/"ENGINE_CHECKS.json",CHECKS);dump_json(DATA_DIR/"ENGINE_DECIDES.json",DECIDES);dump_json(DATA_DIR/"STAGES.json",dict(verdict=run_verdict(),mode=MODE["m"],stages=STATE["stages"],session=SESSION_ID))
    dump_json(DATA_DIR/"PROCESS_LEDGER.json",LEDGER);dump_json(DATA_DIR/"GPU_SAMPLES.json",GPU_SAMPLES);dump_json(DATA_DIR/"ENGINE_MILESTONES.json",MILESTONES)
    write_run_summary()
    files=[p for p in sorted(SESSION_DIR.rglob("*")) if p.is_file() and p!=MANIFEST and p.suffix!=".tmp" and RUN_ROOT not in p.parents]+engine_files()
    r=ENG.get("root");files+=sorted(Path(r).glob("A/bank/*.akb")) if r and Path(r).is_dir() else []
    man=OrderedDict((str(p),dict(sha256=sha_file(p),bytes=p.stat().st_size)) for p in files)
    dump_json(MANIFEST,dict(session=SESSION_ID,utc=utc_now(),simulation=SIM,mode=MODE["m"],note="SHA-256 of every file of this RUN (bank cartridges hashed, not offered for download — 1.4 MB each). No ZIP.",files=man))
    return str(MANIFEST)
def stage_records():
    package_session();return f"{len(FIG_FILES)} JPEG figures + {len(download_items())} records, each downloadable directly · SHA-256 manifest of {len(json.load(open(MANIFEST))['files'])} files (no ZIP)"

# ---------------------------------------------------------------------------------------------------------------------
# THE RUN PIPELINE (one button: RUN · second button: VISUALISE RECORDED RUN)
# ---------------------------------------------------------------------------------------------------------------------
RUNS_DONE=[]
def run_pipeline(mode="LIVE"):
    if RUNS_DONE:_session_paths(datetime.now().astimezone().strftime("SH937-%Y%m%d-%H%M%S")+f"-RUN{len(RUNS_DONE)+1}")
    MODE["m"]=mode;RUNS_DONE.append(SESSION_ID);LIVE.clear();LIVE.update(session=SESSION_ID,mode=mode);LINES.clear();CHECKS.clear();DECIDES.clear();FIG_FILES.clear();FIG_ERRORS.clear();PROVENANCE.clear()
    LEDGER.clear();GPU_SAMPLES.clear();MILESTONES.clear();ANAT.clear();_RC.update(key=None,d={});ENG.update(root=None,zip=None,start_t=None,drive=None)
    STATE.update(running=True,started=utc_now(),finished=None,current=None,elapsed=None);STATE["fig_version"]+=1
    for k in STAGES:STATE["stages"][k]=dict(status="wait",seconds=None,note="",t0=None)
    if mode=="RECORDED":banner(f"RUN {SESSION_ID} · {local_now()} · RECORDED MODE — the published GPU run is copied read-only, re-verified and drawn (no GPU, about 1 minute)")
    else:banner(f"RUN {SESSION_ID} · {local_now()} · one engine process tree (937_T4.py, unchanged) — about 12–20 minutes on a T4, model download included")
    def step(key,fn,ok_status="done"):
        STATE["current"]=key;stage_set(key,"run");_emit(f"── [{list(STAGES).index(key)+1}/{len(STAGES)}] {STAGES[key]}")
        try:
            note=fn();stage_set(key,ok_status,note);slog("STAGE_DONE",key,note=note);return True
        except Exception as ex:
            stage_set(key,"fail",f"{type(ex).__name__}: {ex}");slog("STAGE_FAILED",key,error=f"{type(ex).__name__}: {ex}",traceback=traceback.format_exc()[-3000:]);return False
    try:
        if mode=="RECORDED":
            ok=step("PRECHECK",stage_precheck_recorded)
            if ok:ok=step("TEST937",lambda:stage_recorded("TEST937"),"rec")
            else:stage_set("TEST937","skip","not loaded — the recorded run was not found")
        else:
            ok=step("PRECHECK",stage_precheck)
            if ok:ok=step("TEST937",lambda:stage_session("TEST937"))
            else:stage_set("TEST937","skip","not run — the pre-check did not pass")
        if R():step("VERIFY",stage_verify)
        else:stage_set("VERIFY","skip","no verdict.json in this RUN")
        step("FIGURES",stage_figures);step("RECORDS",stage_records)
    finally:
        STATE.update(running=False,finished=utc_now(),current=None);bump()
        try:package_session()
        except Exception:pass
        banner(f"RUN VERDICT: {run_verdict()}\nTEST937 LABEL: {V_().get('LABEL')}\nRUN {SESSION_ID} finished {local_now()} · "+" · ".join(f"{k}:{v['status']}" for k,v in STATE["stages"].items()))
RUN_THREAD={"t":None}
def start_run(mode="LIVE"):
    t=RUN_THREAD["t"]
    if t is not None and t.is_alive():return False
    RUN_THREAD["t"]=threading.Thread(target=run_pipeline,args=(mode,),daemon=True,name="SH937-RUN");RUN_THREAD["t"].start();return True
# =====================================================================================================================
# Gradio interface (Silicon Hippocampus 1.5 / SH745 design): ONE main button (RUN) + VISUALISE RECORDED RUN. The stages, the
# engine's own output, the decisions, the bank and the figures appear while they are produced. The page refreshes itself with
# short requests (gr.Timer) — a dropped connection never hides the figures; a reload shows all.
# =====================================================================================================================
LINEAGE=[("Research Record I — Qwen2.5-7B","https://doi.org/10.5281/zenodo.23381336"),
         ("Research Record II — Mistral-7B, Silicon Hippocampus v1.4","https://doi.org/10.5281/zenodo.23418927"),
         ("Research Record III — Qwen2.5-72B, Direct Internal-State Injection","https://doi.org/10.5281/zenodo.23434686"),
         ("TEST878 live demonstration — persistent native experience cartridges (Qwen2.5-72B)","https://github.com/ceceli33/titan-cognitive-core-v3/blob/main/TEST878_GRADIO_full.py")]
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
    tiles=[("ROUTE ABI","the model picks every service"),("SCAN · CHECK","bank lookup by native questions"),("ACQUIRE → THOUGHT","real ENV reading, appraised"),
           ("STORE / SKIP","the model decides what is kept"),("CUT3 .akb","H3 + K/V L0–3, SHA-256"),("A → B","written once, reused in a fresh process")]
    return (f'<div class="kz hero"><span class="rec">Live research demonstration · frozen Qwen3-8B · NF4 · FP16 · CUT3 · one Tesla T4 (16 GB)</span>'
            f'<div class="brand">{esc(APP_NAME)}</div><div class="title">{esc(APP_SUB)}</div>'
            '<div class="by">A frozen language model runs its own memory. A fixed loop asks it one question at a time; each question shows a literal menu of '
            'commands, and the model\'s greedy reply — SCAN the bank, CHECK a record, ACQUIRE a real reading, RESOLVE, STOP or FINISH — is the only thing that '
            'decides what happens next. A reading becomes a sealed THOUGHT; after the episode the model itself decides whether to STORE it. A stored THOUGHT is a '
            'physical cartridge of the model\'s own internal states (the layer-3 output H3 and the key/value tensors of layers 0–3), SHA-256 sealed on disk. '
            'TEST937 fixes the 936 failure by changing only how the router question is written, shows the old and new rendering on the same state, and lets a '
            'fresh process find and reuse what the first process wrote. No weights change, no logit mask, no retry, no oracle, and Python never picks a command.</div>'
            '<div class="tiles">'+"".join(f'<div class="tile"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a,b in tiles)+'</div>'
            f'<div class="by"><b>{esc(AUTHOR)}</b> · {esc(ORG)} · {esc(PLACE)} · {esc(LICENSE_NAME)} · {esc(COPYRIGHT)} · <a href="{REPO}" target="_blank" rel="noopener">{esc(REPO)}</a></div></div>')
def mode_html():
    st=STATE
    if SIM:kind,t="err","SIMULATION — code test of the author with the engine's own --simulate mode, NOT an experimental result"
    elif st.get("running"):
        el=(time.time()-datetime.fromisoformat(st["started"]).timestamp())/60 if st.get("started") else 0
        kind,t="info",f"{'RECORDED RUN' if MODE['m']=='RECORDED' else 'RUN'} IN PROGRESS · {el:.0f} min · stage {list(STAGES).index(st['current'])+1 if st.get('current') else '…'}/{len(STAGES)}: {STAGES.get(st.get('current'),'')}"
    elif st.get("finished"):
        ok=run_verdict().startswith("COMPLETE");kind,t=("on" if ok else "err"),f"RUN {SESSION_ID} — {run_verdict()}"
    else:kind,t="info","NOT STARTED — press RUN (TEST937 engine on this T4, about 12–20 minutes) or VISUALISE RECORDED RUN (the published GPU run from Drive, no GPU, about 1 minute)."
    return card(t,"Every value, table and figure on this page comes from THIS RUN (or, in recorded mode, from the recorded GPU run named on every figure). Reference run: "
                f"<a href='{URL_LOG}' target='_blank' rel='noopener'>937.log</a> · engine 937_T4.py SHA-256 <span class='mono'>{esc(ENGINE_SHA256[:16])}…</span> "
                f"(<a href='{URL_CODE}' target='_blank' rel='noopener'>launcher carrying it</a>).",kind)
def stages_html():
    out=[];n=len(STAGES);done=0
    for i,(k,title) in enumerate(STAGES.items(),1):
        s=STATE["stages"][k];stt=s["status"];mk={"done":"✓","run":"▶","fail":"✗","skip":"–","wait":"○","rec":"◆"}[stt]
        if stt in("done","skip","fail","rec"):done+=1
        tm=f" · {s['seconds']:.0f} s" if s.get("seconds") is not None else ""
        out.append(f"<div class='stg {stt}'>{mk} {i}/{n} · {esc(title)}{tm}"+(f"<span class='nt'>{esc(s['note'])}</span>" if s.get("note") else "")+"</div>")
    ms="".join(f"<div class='small'>✓ {esc(STEP_NOTE.get(k,k))} · <span class='mono'>{esc(m['utc'][11:19])} UTC</span></div>" for k,m in MILESTONES.items() if k in STEP_NOTE)
    pc=100*done/n
    bar=f'<div style="margin-top:6px;background:#e5e7eb;height:10px;border-radius:2px"><div style="width:{pc:.0f}%;height:10px;background:#6D28D9;border-radius:2px"></div></div>'
    head=f"RUN {SESSION_ID} · {MODE['m']} · {run_verdict()}"+(f" · started {STATE['started'][11:19]} UTC" if STATE.get("started") else "")+(f" · finished {STATE['finished'][11:19]} UTC" if STATE.get("finished") else "")
    return card(head,"".join(out)+(details("engine milestones received so far",ms,True) if ms else "")+bar,"m")
def console_text():
    with _LOG_LOCK:return "\n".join(list(CONSOLE)[-200:])

# ---------------------------------------------------------------------------------------------------------------------
# tab contents — read from THIS RUN's records, unedited
# ---------------------------------------------------------------------------------------------------------------------
def overview_html():
    v=V_()
    steps=[("Sources sealed before any model is loaded","protocol SHA-256, 936 / 935 runs verified read-only on Drive (G0)",_status_ok(v.get("G0")) if v else None),
           ("Worker A (own process): the real 936 bank + eight routed episodes","known records, closed bank, unseen devices with a real ENV reading, D0 / D1 renderer diagnostics",bool(arms_of("A")) or None),
           ("The model's own memory write","after the terminal: MEMORY(T1) → RMEMORY STORE or SKIP; a STORE becomes a sealed CUT3 cartridge",_status_ok(v.get("N1")) if v else None),
           ("Bank sealed; worker A exits and releases the GPU","bank SHA-256 fixed before worker B starts",bool(v.get("bank_sha256")) or None),
           ("Worker B (fresh process): reuse from the sealed bank, read-only","seven reuse episodes + the same task with an EMPTY bank (E1 pair)",_status_ok(v.get("P1")) if v else None),
           ("Supervisor replay + evaluator","route receipts, ledgers, mounts and parses re-checked; verdict from the pre-registered contract",v.get("RUN_INTEGRITY")=="PASS" if v else None),
           ("Host re-verification (this program)","receipt SHA-256, the engine's offline --recompute, every bank cartridge and tensor SHA-256",bool((LIVE.get("verification") or {}).get("recompute",{}).get("ok")) or None)]
    rows=[(Markup(f"<b>{i}. {esc(a)}</b><br><span class='small' style='opacity:.85'>{esc(b)}</span>"),Markup(ok_mark(x if x!="info" else None))) for i,(a,b,x) in enumerate(steps,1)]
    ver=""
    if v:ver=card(f"TEST937 verdict of this RUN — {v.get('LABEL')}",tbl([("run",v.get("run_id")),("integrity",v.get("RUN_INTEGRITY")),("not earned",json.dumps(v.get("NOT_EARNED"))),
                    ("root cause",v.get("ROOT_CAUSE")),("D0 diagnostic",v.get("D0")),("R2",v.get("R2")),("executed SHA-256",v.get("executed_sha256")),("statement",v.get("statement"))]+
                   [(g,str(v.get(g))) for g in GATE_MEANING if g not in ("R2",)]),"on" if str(v.get("LABEL","")).endswith("_GO") else "warn")
    arch=card("What the memory is — and what it is not",
        "<b>What is stored:</b> a THOUGHT line the model wrote after appraising real evidence, kept as the frozen Qwen3-8B's own internal states — the layer-3 output H3 "
        "and the K/V of layers 0–3 for every token row — in an .akb file, SHA-256 sealed per tensor.<br>"
        "<b>How it is used:</b> a record is mounted into the model's context (CUT3: the model re-enters at layer 4) only after the model's own CHECK returned SAME.<br>"
        "<b>Not RAG · not fine-tuning:</b> no text of a memory is put into a prompt; weights are frozen; no logit mask, bias, rerank, retry or oracle; Python never picks a command.<br>"
        "<b>Not claimed:</b> full autonomy (the loop and the appraisal order are fixed), that a mounted record's content causes a decision, generalisation beyond this toy ENV, scalability.","info")
    lin=card("Research lineage (published records and repositories — not results of this experiment)","<br>".join(f"{esc(t)} · <a href='{u}' target='_blank' rel='noopener'>{esc(u)}</a>" for t,u in LINEAGE)+
             f"<br>Reference GPU run of this program: <a href='{URL_LOG}' target='_blank' rel='noopener'>{esc(URL_LOG)}</a> · code: <a href='{URL_CODE}' target='_blank' rel='noopener'>{esc(URL_CODE)}</a>","info")
    return card(f"What happens in this RUN ({SESSION_ID} · {MODE['m']})",tbl(rows,["step","this RUN"]),"m")+ver+arch+lin
def diagnostics_html():
    A_=arms_of("A")
    if "D0" not in A_:
        live=[d for d in DECIDES if "/D0/" in d["rid"] or "/D1/" in d["rid"]]
        return card("D0 / D1 renderer diagnostics","Not available yet."+(tbl([(d["rid"],d["parse"],d["raw"]) for d in live],["decision","parse","raw"],mono_cols=(0,2)) if live else ""),"info")
    Q=R()["q"]["A"];out=""
    for arm in ("D0","D1"):
        x=A_.get(arm,[]);rows=[(d["rid"],d["surface"],d.get("parse_status"),f"{margin(d):.3f}",runner_up(d),d.get("raw")) for d in x]
        q=(Q.get(x[-1]["qkey"]) or {}).get("q","") if x else ""
        out+=card(f"{arm} — {role(arm)} · end {ev_arm(arm).get('end_origin')}",tbl(rows,["decision","surface","parse","margin","runner-up","raw"],mono_cols=(0,5))+details("exact question of the third call",pre(q,360)),
                  "err" if arm=="D0" else "on")
    d0=EV().get("D0") or {}
    out+=card("D0 compared with the 936 record (fresh greedy readout, no token replay)",pre(json.dumps(jsafe(d0),indent=1),320),"info")
    return out
def decisions_html():
    if not arms_of("A") and not DECIDES:return card("Decisions","Not available yet — the engine prints every decision while it runs.","info")
    if not arms_of("A"):
        return card(f"Live decision stream — {len(DECIDES)} so far",tbl([(d["utc"][11:19],d["worker"],d["rid"],d["surface"],d["token"],d["parse"],d["raw"]) for d in DECIDES[-80:]],
                    ["UTC","worker","decision","surface","token","parse","raw"],mono_cols=(2,6)),"m")
    out=""
    for w,arm,x in all_arms():
        e=ev_arm(arm);rows=[(d["rid"],d["surface"],d.get("parse_status"),f"{margin(d):.2f}",runner_up(d),d.get("raw")) for d in x]
        out+=details(f"{w} · {esc(arm)} · {esc(role(arm))} · {esc(e.get('terminal') or e.get('end_origin'))} · ENV {e.get('env_calls')} · ok {e.get('ok')}",
                     tbl(rows,["decision","surface","parse","margin","runner-up","raw"],mono_cols=(0,5)))
    return card("Every native decision of this RUN (worker A, then worker B)",out,"m")
def memory_html():
    D=R()
    if not D.get("bank"):return card("Physical bank","Not available yet — worker A seals the bank before worker B starts.","info")
    V=(LIVE.get("verification") or {}).get("cartridges") or {};lin={e.get("cid"):e for e in (D.get("lineage") or {}).get("entries",[])}
    rows=[(e.get("handle"),(lin.get(e["cid"]) or {}).get("label") or f"{e.get('device')}/E{e.get('epoch')}",e["cid"],str(e.get("source")),fmt_b(e.get("bytes")),e.get("sha256"),
           Markup(ok_mark((V.get(e["cid"]) or {}).get("file_sha_ok"))+" / "+ok_mark((V.get(e["cid"]) or {}).get("tensor_sha_ok")))) for e in D["bank"]]
    ph=(LIVE.get("verification") or {}).get("physical") or {}
    return (card(f"Sealed bank of this RUN — SHA-256 {V_().get('bank_sha256')}",tbl(rows,["B handle","device / epoch","cartridge","source","size","file SHA-256","host file / tensors"],mono_cols=(2,5)),"m")+
            card("Physical comparisons (host, read-only)",pre(json.dumps(jsafe(ph),indent=1),360) if ph else "after VERIFY","on" if ph else "info")+
            card("Bank lineage (engine record)",pre(json.dumps(jsafe(D.get("lineage")),indent=1),320),"info"))
def reuse_html():
    E=EV().get("E1") or {}
    if not E:return card("Reuse and the E1 pair","Not available yet.","info")
    pair=next(((k,x) for k,x in E.items() if isinstance(x,dict) and "env_calls_bank" in x),None)
    rows=[(k.replace("_bank","").replace("_"," "),pair[1].get(k),pair[1].get(k.replace("_bank","_empty"))) for k in pair[1] if k.endswith("_bank")] if pair else []
    return (card(f"E1 — {pair[0] if pair else ''}: bank (R95) vs empty (E95)",tbl(rows,["measure","bank","empty"])+f"<div class='small'>{esc(E.get('note',''))}</div>","m")+
            card("P1 — the record written by N95 and its reuse in worker B",pre(json.dumps(jsafe(EV().get("P1")),indent=1),320),"info"))
def integrity_html():
    rows=[(c["utc"][11:19],c["process"],c["name"],Markup(ok_mark(c["passed"])),c["detail"][:160]) for c in CHECKS]
    src=[(n,v["lock_kind"],v["lock"],v["sha256"],f"{v['bytes']:,}",v.get("obtained")) for n,v in SOURCES.items()];V=LIVE.get("verification") or {}
    tc=(R().get("technical") or {}).get("supervisor_gates") or {}
    return (card(f"Engine GATE lines of this RUN — {sum(1 for c in CHECKS if c['passed'])} PASS · {sum(1 for c in CHECKS if not c['passed'])} not PASS",
                 tbl(rows,["UTC","process","gate","result","detail"],mono_cols=(4,)) if rows else ("recorded mode — the gates are in technical_checks.json below" if MODE["m"]=="RECORDED" else "none yet"),
                 "on" if rows and all(c["passed"] for c in CHECKS) else "info")+
            card("Supervisor gates (technical_checks.json)",tbl([(k,(x or {}).get("status")) for k,x in tc.items()],["gate","status"]) if tc else "after the engine process","info")+
            card("Independent re-verification after the run (read-only, host)",pre(json.dumps(jsafe(V),indent=1),420) if V else "after the engine process","info")+
            card("Locked files",tbl(src,["file","lock","identity","SHA-256","bytes","obtained"],mono_cols=(2,3)),"info"))
def resources_html():
    L=LEDGER.get("TEST937");D=R()
    if not L:return card("Resources","after the engine process","info")
    rows=[(k,(m["utc"][11:19]),short(m["line"],160)) for k,m in MILESTONES.items()]
    wr=[(w,x.get("load_s"),x.get("total_s"),x.get("peak_gib"),x.get("free_after_load_gib"),json.dumps(x.get("budget"))) for w,x in (D.get("wr") or {}).items()] if D else []
    return (card("Process record",pre(json.dumps(jsafe({k:v for k,v in L.items() if k!="cmd"}),indent=1),320),"m")+
            card("Per-worker engine numbers",tbl(wr,["worker","load s","total s","torch peak GiB","free after load GiB","budget"]),"info")+
            card("Engine milestones (receipt time of each line)",tbl(rows,["milestone","UTC","line"],mono_cols=(2,)) if rows else "recorded mode — no live milestones","info"))

TABS=["OVERVIEW","DIAGNOSTICS","DECISIONS","MEMORY","REUSE","INTEGRITY","RESOURCES","SCIENTIFIC FIGURES"]
TAB_HTML={"OVERVIEW":overview_html,"DIAGNOSTICS":diagnostics_html,"DECISIONS":decisions_html,"MEMORY":memory_html,"REUSE":reuse_html,
          "INTEGRITY":integrity_html,"RESOURCES":resources_html}
def _figlabel(k):m=FIGURES[k];return f"Figure {m['n']} — {m['title']}"
def tab_gallery(tab):
    keys=[k for k,m in FIGURES.items() if (m["tab"]==tab or tab=="SCIENTIFIC FIGURES") and k in FIG_FILES]
    return [(FIG_FILES[k]["jpg"],f"{_figlabel(k)} · {FIG_FILES[k]['badge']}") for k in keys]
def figs_status_html():
    n=len(FIG_FILES)
    if not n and not FIG_ERRORS:return card(f"Scientific figures of this RUN — 0/{len(BASE_FIGURES)}","The eight figures are drawn from this RUN's outputs after the engine has ended (stage 4). They appear here, one below the other.","info")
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
        rec_b=gr.Button("VISUALISE RECORDED RUN — published GPU run "+REFERENCE["run_id"]+" from Drive (read-only copy, no GPU)",variant="secondary",elem_id="kz_rec")
        stg=gr.HTML(stages_html())
        con=_tb(lines=12,max_lines=20,label="Live engine output of this RUN — every line the TEST937 processes print; progress bars update one line; also ENGINE_OUTPUT_REALTIME.log",value=console_text(),interactive=False)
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
                f'<a href="{file_url(EVID_DIR/ENGINE_NAME)}" download="937_T4.py">937_T4.py (the locked copy executed here)</a> · <a href="{URL_LICENSE}" target="_blank" rel="noopener">LICENSE</a> · '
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
            port=int(re.search(r":(\d+)",str(local)).group(1));_co.serve_kernel_port_as_window(port,anchor_text="▶ Open the AKBASCORE TEST937 interface (Colab window)");window=f"Colab port window, port {port}"
        except Exception as ex:window=f"not available ({type(ex).__name__})"
    dump_json(GRADIO_LINK.with_suffix(".json"),dict(utc=utc_now(),session=SESSION_ID,share_url=share,local_url=local,colab_window=window,share_error=err))
    GRADIO_LINK.write_text(f"{share or local}\n",encoding="utf-8")
    banner(f"INTERFACE OPEN · {share or ('local only: '+str(local))}\n  public link : {share or '— (tunnel not available; use the Colab window link above)'}\n  local       : {local}\n"
           f"  Press RUN (or VISUALISE RECORDED RUN) in the interface — everything else runs automatically. If the link stops working: run  launch_interface()  in a new cell.","#")
    slog("LAUNCH","interface open",share_url=share,local_url=local,colab_window=window);return share or local
def keep_cell_running():
    """keeps this Colab cell RUNNING while the interface is in use; when a RUN has finished its figures are shown here too"""
    banner("THE CELL STAYS RUNNING — the interface is live. Press RUN in the interface; the engine output is printed here and shown in the interface.\n"
           f"  A full RUN takes about 12–20 minutes on a T4 (model download included); VISUALISE RECORDED RUN about 1 minute. Stop this cell (■) only when you have finished; the files stay in {DEMO_ROOT}","#")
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
    banner(f"{APP_NAME} · {EXPERIMENT} · start-up {local_now()} · session {SESSION_ID}"+("\nSIMULATION — NOTHING HERE IS AN EXPERIMENTAL RESULT" if SIM else ""))
    for n in LOCKS:RAW[n]=fetch_locked(n);slog("LOCKED_SOURCE",n,lock=SOURCES[n]["lock"],bytes=SOURCES[n]["bytes"],obtained=SOURCES[n]["obtained"],**({"notes":SOURCES[n]["notes"]} if SOURCES[n].get("notes") else {}))
    slog("ENGINE_READY","937_T4.py locked; it runs unchanged as its own OS process when RUN is pressed",sha256=ENGINE_SHA256)
    if not SIM and os.environ.get("AKB937_NO_DRIVE")!="1":
        st=drive_mount();LIVE["drive"]=st;slog("DRIVE",f"Google Drive: {st}"+("" if (DRIVE_MOUNT/"MyDrive").is_dir() else " — RUN needs Drive (TEST937 reads the 936 / 935 runs there); approve access and run the cell again"))
_missing=[n for n in (1,2) if n not in _AKB937_PARTS]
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
if os.environ.get("AKB937_NO_LAUNCH")!="1":launch_interface()
if os.environ.get("AKB937_NO_BLOCK")!="1" and os.environ.get("AKB937_NO_LAUNCH")!="1":keep_cell_running()
# ===== END OF PART 3/3 =====
