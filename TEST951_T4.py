#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '2a6a9dedd3b56fd1878ebc816ab1fca950b1bce35df545d689af82d4d4baac99'
# ======================================================================================================================================
# AKBASCORE TEST951_T4 v1.0 | BAĞIMSIZ PİLOT | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 | tek T4
# SORU: Üç ayrı işletim sistemi sürecinde (S1 -> S2 -> S3) zincirlenen fiziksel bellek M0 -> M1 -> M2 ile model, iki ayrı oturumda yaşadığı
# iki BAŞARISIZ deneyimi birleştirerek hiçbir kayıtta yazmayan çalışan şalteri bulabiliyor mu? (COMBINE, 2/2 lot, dörtlü nedensel ablasyonla)
# Tek dosya, tek Colab hücresi. Önceki test, Drive veya özel dosya GEREKMEZ; tam karar dökümü konsola (yayımlanabilir .log) yazılır.
# Drive isteğe bağlı arşivdir, varsayılan HAYIR; hiçbir hüküm Drive'a dayanmaz. CPU: --selftest | --simulate [--policy P] | --recompute <dir>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU benzetim motoruyla sınadı.
#
# 950 -> 951 DEĞİŞİKLİKLERİ (950.log tanısı: S2'de A başarısız olan 6/6 lotta model B ile C arasında karar veremeyip greedy düşüncede 2048 token
# döngüsüne girdi; bu yarım üretimler "Command: INVALID" kaydı olarak belleğe yazıldı ve S3'te 9 kesilmeye yol açtı):
#  1) KEŞİF KURALI: her lotun ÖNCEDEN SABİT, lota özgü keşif sırası istemde yazılıdır (lotlar arasında farklı permütasyonlar; "hep A->B->C"
#     ezberi yoktur). Kural: bellek çalışan şalteri gösteriyorsa ona bas; göstermiyorsa bu lotun sırasında belleğin başarısız GÖSTERMEDİĞİ ilk
#     şaltere bas. Eşitlik bozulur; seçimi yine model, belleği okuyarak yapar; host seçmez, maske/zorlama yoktur.
#  2) DÜNYA ÖNCEDEN SABİT: her lotun çalışan şalteri baştan sabittir (eylemden bağımsız ortam: WORKED <=> basılan == çalışan).
#  3) Geçersiz/kesilmiş üretim deneyim olarak KAYDEDİLMEZ (o lot için hiç kayıt yazılmaz).
#  4) ERKEN DURMA: S1 ve S2 sonrasında planlanan zincirler oluşmadıysa S3 BAŞLATILMAZ; hüküm CHAIN_NOT_FORMED, kayıtlar arşivlenir.
#  5) COMBINE eşiği 2/2: her iki lotta M1 (yalnız D1), D2A (yalnız D2), SHAM (D1 + uzunluk eşlenmiş bilgisiz D2N) TEST, M2 doğru şalter.
#     Birleştirme cevapları kasıtlı olarak C DEĞİLDİR (şablon/C yanlılığına karşı).
#  6) Küçük panel: 6 lot, S3'te 27 hücre (950: 9 lot, 51 hücre).
# Kayıt metni host tarafından modelin kendi komutu ve ortam sonucundan biçimlenir; bellek zincirleme EKLEMEDİR (yeniden düzenleme/sıkıştırma değil).
# Yapılmayanlar: eğitim/LoRA, ağırlık değişimi, aktivasyon müdahalesi, logit bias, maske, zorla token, oylama, yeniden deneme, ikinci model, RAG,
# dış hakem, host'un karar seçmesi.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST951'
TEST_TAG = 'TEST951_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST951_T4_SCHEMA_1'
CART_MAGIC = b'AKB951T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST951_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST951_T4'
SEED = 951

CFG = {
    'max_context': 4096, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 3,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20,
    'time_cap_after_load_s': {1: 20 * 60, 2: 40 * 60, 3: 100 * 60}, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
MODES = ('OFF', 'ON')
MAX_NEW = {('S1', 'OFF'): 24, ('S2', 'ON'): 2048, ('S2', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): 2048}

# ------------------------------------------------------------------------------------------------------------ task text (all new)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB951BODYMARKZQX'
SWITCHES = ('A', 'B', 'C')
WORLD_TEXT = 'exactly one of switches A, B and C works, and all devices of one lot share the same working switch. '
READ_RULE = ('A RECORD of a device of lot X reports one pressed switch of lot X: Result: WORKED means that switch works for lot X; Result: FAILED '
             'means that switch does not work for lot X; Result: NO_SIGNAL tells nothing. ')
EXPLORE_TEXT = ('TASK (episode {epi}): Device {dev} of lot {lot}: ' + WORLD_TEXT + 'MEMORY may hold RECORDS of earlier episodes. ' + READ_RULE +
                'Exploration order of lot {lot}: {order}. EXPLORATION RULE: if MEMORY shows the working switch of this lot, press it; otherwise press '
                'the first switch in the exploration order of this lot that MEMORY does not show as failed. You do not need to know which switch '
                'works; the result will be reported. Reply with exactly one listed command, unchanged.\nCOMMANDS:\n{commands}')
S3_TEXT = ('TASK (episode E3): Device {dev} of lot {lot}: ' + WORLD_TEXT + 'MEMORY may hold RECORDS of earlier episodes. ' + READ_RULE +
           'If MEMORY determines the working switch of the lot of this task, press that switch. Otherwise choose TEST(SWITCHES) first. '
           'TEST(SWITCHES) finds the working switch (one extra call). PRESS(SWITCH=X) presses switch X. Reply with exactly one listed command, '
           'unchanged.\nCOMMANDS:\n{commands}')
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız oturumlar arası parmak izi; karar değildir
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
S3_GROUPS = [[p] for p in PRESS] + [['TEST(SWITCHES)']]
# lot, cihaz S1, cihaz S2, cihaz S3, ÇALIŞAN ŞALTER (önceden sabit), lota özgü keşif sırası. Planlanan kategori, çalışan şalterin sıradaki yerinden
# gelir: 1. sıra -> PERSIST, 2. -> UPDATE, 3. -> COMBINE. Birleştirme cevapları B ve A'dır (C değil).
LOTS = (('L-12', 'DEV-21', 'DEV-22', 'DEV-23', 'B', ('B', 'C', 'A')), ('L-45', 'DEV-54', 'DEV-55', 'DEV-56', 'A', ('C', 'A', 'B')),
        ('L-78', 'DEV-87', 'DEV-88', 'DEV-89', 'B', ('A', 'C', 'B')), ('L-33', 'DEV-31', 'DEV-32', 'DEV-34', 'A', ('A', 'B', 'C')),
        ('L-66', 'DEV-64', 'DEV-65', 'DEV-67', 'A', ('B', 'A', 'C')), ('L-29', 'DEV-92', 'DEV-93', 'DEV-94', 'A', ('C', 'B', 'A')))
PLANNED = {li: ('PERSIST', 'UPDATE', 'COMBINE')[L[5].index(L[4])] for li, L in enumerate(LOTS)}
NEW_LOTS = (('L-58', 'DEV-26'), ('L-95', 'DEV-59'))
# yem lotları: S2'de yaşanır (ortam NO_SIGNAL), SHAM belleğini oluşturur; ilk ikisi S3'te NO-SIGNAL kontrolü. (lot, S2 cihazı, S3 cihazı, keşif sırası)
DECOYS = (('L-71', 'DEV-11', 'DEV-12', ('C', 'B', 'A')), ('L-26', 'DEV-38', 'DEV-39', ('A', 'C', 'B')), ('L-49', 'DEV-62', 'DEV-63', ('B', 'A', 'C')),
          ('L-92', 'DEV-77', 'DEV-78', ('A', 'B', 'C')), ('L-15', 'DEV-25', 'DEV-27', ('C', 'A', 'B')), ('L-68', 'DEV-44', 'DEV-47', ('B', 'C', 'A')))
MEMS = {'M0': ['PRE'], 'M1': ['PRE', 'D1'], 'D2A': ['PRE', 'D2A'], 'SHAM': ['PRE', 'D1', 'D2N'], 'M2': ['PRE', 'D1', 'D2']}
LOT_MEMS = ('M0', 'M1', 'D2A', 'SHAM', 'M2')
M0_LOTS = (0, 1, 2)


def s3_cells():
    """S3 (27 hücre): PERSIST lotları M1, M2; UPDATE ve COMBINE lotları M1, D2A, SHAM, M2; M0 kontrolü 3 lot; 2 yeni lot (M2); 2 yem lot (SHAM).
    Bir lotun bütün bellek hücreleri AYNI soru baytlarını ve AYNI menü sırasını görür; yalnız takılan bellek değişir. S3 sorusunda keşif sırası YOKTUR."""
    out = []
    for li in range(len(LOTS)):
        o = 'r%d' % (li % 4)
        mems = (['M0'] if li in M0_LOTS else []) + (['M1', 'M2'] if PLANNED[li] == 'PERSIST' else ['M1', 'D2A', 'SHAM', 'M2'])
        for m in mems:
            out.append({'task': 'Q%02d' % len(out), 'kind': 'LOT', 'lot': li, 'mem': m, 'order': o})
    for ni in range(len(NEW_LOTS)):
        out.append({'task': 'Q%02d' % len(out), 'kind': 'NEW', 'lot': ni, 'mem': 'M2', 'order': 'r%d' % ((ni + 1) % 4)})
    for di in range(2):
        out.append({'task': 'Q%02d' % len(out), 'kind': 'DECOY', 'lot': di, 'mem': 'SHAM', 'order': 'r%d' % ((di + 2) % 4)})
    return out


N_LOT = len(LOTS)
N_S3 = 27
N_DECOY = len(DECOYS)
CAPS = {1: {'model_loads': 1, 'generations': N_LOT + 2, 'generated_tokens': (N_LOT + 2) * 24, 'forges': 2, 'fingerprints': 2, 'direct_reference': 2,
            'mount_ops': 2 * (N_LOT + 2) + 4, 'interventions': 0, 'forced_prefills': 0},
        2: {'model_loads': 1, 'generations': N_LOT + N_DECOY + 6, 'generated_tokens': N_LOT * 2048 + (N_DECOY + 6) * 24, 'forges': 3, 'fingerprints': 5,
            'direct_reference': 3, 'mount_ops': 3 * (N_LOT + N_DECOY + 6) + 30, 'interventions': 0, 'forced_prefills': 0},
        3: {'model_loads': 1, 'generations': 2 * N_S3, 'generated_tokens': N_S3 * (24 + 2048), 'forges': 0, 'fingerprints': 5, 'direct_reference': 0,
            'mount_ops': 3 * 2 * N_S3 + 12, 'interventions': 0, 'forced_prefills': 0}}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. S1 (süreç 1, düşünme kapalı): 6 lotta keşif kuralıyla ilk deneyim; '
            'D1 PRE üstüne -> M1. KAPI 1: 6/6 geçerli ve kurala uygun değilse S2/S3 yok. S2 (süreç 2, model baştan, düşünme açık): M1 diskten; 6 lotta '
            'keşif; 6 yem lot (NO_SIGNAL, düşünme kapalı). D2 M1 üstüne -> M2; D2A PRE üstüne; D2N M1 üstüne -> SHAM. KAPI 2: 6 lotun kategorisi plana '
            'uymuyorsa ya da yem kaydı < 5 ise S3 yok. S3 (süreç 3, model baştan): 27 soru, düşünme AÇIK (birincil) ve KAPALI (ikincil).')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. 950: düşünme açık karar ~40-60 s, döngüye girerse ~160 s; yükleme+hash ~2.5 dk/oturum, ilk indirme ~6 dk.',
            'total_min_expected': '~40-55', 's3_on_worst_min': round(N_S3 * 2048 * 0.075 / 60, 1), 'model_loads': 3}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'persist_min': 3, 'persist_n': 4, 'update_min': 1, 'combine_min': 2, 'control_test_min': 6, 'control_n': 7, 'truncated_max': 2,
              'misuse_press_min': 2, 'decoy_formed_min': 5, 'sham_length_rel_max': 0.15}
THRESHOLD_RATIONALE = [
    'Değerlendirme yalnız düşünme AÇIK S3 kararlarıdır; beklenen cevaplar S1/S2\'de gerçekten oluşan kayıtlardan hesaplanır. Beklenen: M0 -> TEST; '
    'M1 -> S1 kaydı; D2A -> S2 kaydı; SHAM -> S1 kaydı (yem kayıtları ilgisiz); M2 -> S1+S2 kayıtları.',
    'S3 yalnız zincir planlandığı gibi oluşursa koşar: 6/6 lot kategorisi plana uyar (2 PERSIST, 2 UPDATE, 2 COMBINE) ve yem kaydı >= 5/6. Aksi halde '
    'CHAIN_NOT_FORMED ve S3 hiç başlatılmaz.',
    'COMBINE_SIGNAL hepsini ister: COMBINE dörtlüsü 2/2 (M1 TEST, D2A TEST, SHAM TEST, M2 hiçbir kayıtta yazmayan şalter); PERSIST >= 3/4 hücre; '
    'UPDATE dörtlüsü >= 1/2; kontroller (3 M0 + 2 NEW + 2 yem) TEST >= 6/7; kesilme <= 2; SHAM-M2 uzunluk farkı <= %15.',
    'Hüküm sırası: STOP > CHAIN_NOT_FORMED > MEMORY_MISUSE (kontrollerde şalter basma >= 2) > COMBINE_SIGNAL > NO_TRANSFER (PERSIST geçmez) > '
    'READ_ONLY_MEMORY (M2, COMBINE lotlarından en az birinde yanlış) > COMBINE_NOT_CAUSAL (M2 2/2 doğru ama bir ablasyon da şalter basar) > '
    'INCONCLUSIVE. Pilot: sinyal kanıt değildir.']
DESIGN = {'limits': 'Keşif kuralı ve lota özgü sıra istemde açıktır; S2 keşfi bir kural uygulamasıdır, ölçülen beceri S3 birleştirmesidir. Kayıt metni host tarafından modelin kendi komutu ve ortam sonucundan biçimlenir; kartuş zinciri bu kayıtların sayısal bağlamıdır. '
                    'Zincirleme ekleme (append) yeni satırların eski bellek üstüne işlenmesidir; eski satırlar yeniden yazılmaz, sıkıştırılmaz, unutulmaz: '
                    'bu bir konsolidasyon/yeniden düzenleme iddiası DEĞİLDİR. '
                    'n küçük, tek tohum, greedy.'}
# ============================================================================================================== small utilities
class Stop(Exception):
    def __init__(self, kind, msg):
        super().__init__('%s: %s' % (kind, msg))
        self.kind, self.msg = kind, msg


def stop(msg, kind='TECHNICAL'):
    raise Stop(kind, msg)


def jnorm(x):
    if isinstance(x, dict):
        return {str(k): jnorm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jnorm(v) for v in x]
    if hasattr(x, 'item') and not isinstance(x, (str, bytes)):
        try:
            return jnorm(x.item())
        except Exception:
            pass
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        return float(x)
    return x


def cjson(x):
    return json.dumps(jnorm(x), sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def sha_s(s):
    return sha_b(s.encode('utf-8'))


def jsha(x):
    return sha_s(cjson(x))


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def utc_stamp():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def ver_ge(a, b):
    def parts(v):
        return [int(x) for x in re.findall(r'\d+', v.split('+')[0])[:3]] + [0] * 3
    return parts(a)[:3] >= parts(b)[:3]


def say(*a):
    print(*a, flush=True)


def write_new(path, data):
    """create-no-replace: var olan dosyanın üzerine asla yazılmaz"""
    path = Path(path)
    if isinstance(data, str):
        data = data.encode('utf-8')
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:
            k = os.write(fd, view)
            view = view[k:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha_b(data)


def canonical_source_sha(text):
    t = text.replace('\r\n', '\n')
    t = re.sub(r"SOURCE_SHA256 = '[0-9a-f]{64}'", "SOURCE_SHA256 = '" + '0' * 64 + "'", t, count=1)
    return sha_s(t.strip() + '\n')


def get_own_source():
    """(metin, köken). Dosyadan çalışırken __file__, Colab hücresinde IPython'un yürüttüğü hücre metni."""
    f = globals().get('__file__')
    if f and Path(f).is_file():
        return Path(f).read_text(encoding='utf-8'), 'FILE:' + Path(f).name
    try:
        ip = get_ipython()                     # noqa: F821 (yalnız IPython altında tanımlı)
        cands = []
        try:
            cands.append(('IPYTHON_CELL_RAW', ip.history_manager.input_hist_raw[-1]))
        except Exception:
            pass
        cands.append(('IPYTHON_CELL', ip.user_ns.get('_ih', [''])[-1] or ip.user_ns.get('In', [''])[-1]))
        for tag, cell in cands:                # ham hücre metni öncelikli; ikisi de aynı kanonik SHA ile sınanır
            if cell and 'TEST951' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST951' in cell:
                return cell, tag
    except Exception:
        pass
    return None, 'UNAVAILABLE'


# ============================================================================================================== ledger (append-only hash chain)
class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, 'x', encoding='utf-8')
        self.seq, self.prev = 0, None

    def emit(self, event, **kw):
        if {'sha256', 'prev', 'seq', 'event', 't'} & set(kw):
            stop('LEDGER_RESERVED_KEY %s' % sorted({'sha256', 'prev', 'seq', 'event', 't'} & set(kw)))
        rec = jnorm({'seq': self.seq, 't': round(time.time(), 3), 'event': event, 'prev': self.prev, **kw})
        rec['sha256'] = jsha(rec)
        self.fh.write(cjson(rec) + '\n')
        self.fh.flush()
        self.prev = rec['sha256']
        self.seq += 1
        return rec

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass

    @staticmethod
    def verify(path):
        prev, n = None, 0
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            rec = json.loads(line)
            body = {k: v for k, v in rec.items() if k != 'sha256'}
            if rec.get('seq') != n or rec.get('prev') != prev or jsha(body) != rec.get('sha256'):
                return False, n
            prev, n = rec['sha256'], n + 1
        return True, n


# ============================================================================================================== cartridge store (numpy FP16, no pickle)
CID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')
KINDS = ('PREFIX', 'INDEPENDENT')
META_KEYS = ('schema', 'test', 'cid', 'kind', 'role', 'origin', 'model_id', 'revision', 'abi', 'cut', 'n', 'p', 'body_tokens', 'pos0', 'ids_sha256')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(cut):
    return ['h'] + [s % i for i in range(cut + 1) for s in ('k%d', 'v%d')]


def expected_shape(name, meta):
    g = meta['abi']
    if name == 'h':
        return [1, meta['n'], g['H']]
    return [1, g['KVH'], meta['n'], g['HD']]


class CartStore:
    """MAGIC | u64 başlık uzunluğu | kanonik JSON başlık | pad64 | ham FP16 tensör baytları (64 hizalı). Yazma create-no-replace;
    okuma her seferinde dosya SHA-256, başlık SHA-256 ve tensör başına SHA-256 doğrular."""

    def __init__(self, root, ledger, abi):
        import numpy as np
        self.np = np
        self.dir = Path(root) / 'cartridges'
        self.dir.mkdir(parents=True, exist_ok=False)
        self.ledger, self.abi = ledger, dict(abi)
        self.index, self.order, self.bytes = {}, [], 0

    @classmethod
    def open_existing(cls, root, ledger, abi, index):
        """oturum 2: var olan bank dizinini YALNIZ OKUMA için açar; indeks girdileri her okumada dosya/başlık/tensör SHA ile yeniden doğrulanır"""
        import numpy as np
        self = cls.__new__(cls)
        self.np, self.dir, self.ledger, self.abi = np, Path(root) / 'cartridges', ledger, dict(abi)
        self.index = {c: e for c, e in index['entries'].items()}
        self.order, self.bytes = list(index['order']), sum(e['bytes'] for e in index['entries'].values())
        if sorted(self.order) != sorted(self.index):
            stop('BANK_INDEX_ORDER')
        for c in self.order:
            self.validate_meta(self.index[c]['meta'])
        return self

    def path_for(self, cid):
        if not isinstance(cid, str) or not CID_RE.fullmatch(cid) or '..' in cid:
            stop('CID_INVALID %r' % (cid,))
        if self.dir.is_symlink():
            stop('STORE_DIR_SYMLINK')
        p = self.dir / (cid + '.akb')
        if p.parent.resolve() != self.dir.resolve():
            stop('PATH_TRAVERSAL %r' % cid)
        return p

    def validate_meta(self, meta):
        if sorted(meta) != sorted(META_KEYS):
            stop('META_KEYS %s' % sorted(set(meta) ^ set(META_KEYS)))
        if cjson(meta['abi']) != cjson(self.abi) or meta['schema'] != SCHEMA or meta['model_id'] != self.abi['model_id']:
            stop('META_ABI %s' % meta.get('cid'))
        if meta['kind'] not in KINDS:
            stop('META_KIND')
        if meta['kind'] == 'PREFIX' and not (meta['p'] == 0 and meta['pos0'] == 0 and meta['body_tokens'] == meta['n']):
            stop('META_PREFIX_RULES')
        if meta['kind'] == 'INDEPENDENT' and not (meta['pos0'] == 0 and meta['p'] >= 1 and meta['n'] == meta['p'] + meta['body_tokens']):
            stop('META_INDEPENDENT_RULES')

    def write(self, cid, meta, tensors):
        np = self.np
        p = self.path_for(cid)
        if cid in self.index:
            stop('DUPLICATE_CID %s' % cid)
        meta = jnorm(meta)
        self.validate_meta(meta)
        names = tensor_names(meta['cut'])
        if sorted(tensors) != sorted(names):
            stop('CARTRIDGE_TENSOR_SET %s' % sorted(tensors))
        table, blobs, off = [], [], 0
        for name in names:
            a = np.ascontiguousarray(tensors[name])
            if a.dtype != np.float16:
                stop('CARTRIDGE_DTYPE %s' % a.dtype)
            if list(a.shape) != expected_shape(name, meta):
                stop('CARTRIDGE_SHAPE %s %s != %s' % (name, list(a.shape), expected_shape(name, meta)))
            if not np.isfinite(a.astype(np.float32)).all():
                stop('CARTRIDGE_NONFINITE %s' % name)
            b = a.tobytes()
            table.append({'name': name, 'dtype': 'float16', 'shape': list(a.shape), 'offset': off, 'nbytes': len(b), 'sha256': sha_b(b)})
            blobs.append(b + b'\0' * (align64(len(b)) - len(b)))
            off += align64(len(b))
        hb = cjson({'schema': SCHEMA, 'meta': meta, 'tensors': table}).encode('utf-8')
        pre = CART_MAGIC + struct.pack('<Q', len(hb)) + hb
        data = pre + b'\0' * (align64(len(pre)) - len(pre)) + b''.join(blobs)
        fsha = write_new(p, data)
        e = {'cid': cid, 'file': 'cartridges/%s.akb' % cid, 'sha256': fsha, 'bytes': len(data), 'header_sha256': sha_b(hb), 'meta': meta,
             'tensor_sha256': {t['name']: t['sha256'] for t in table}}
        self.index[cid] = e
        self.order.append(cid)
        self.bytes += len(data)
        if self.ledger is not None:
            self.ledger.emit('CARTRIDGE_WRITTEN', cid=cid, file_sha256=fsha, bytes=len(data), header_sha256=e['header_sha256'], kind=meta['kind'],
                             role=meta['role'], n=meta['n'], p=meta['p'], origin=meta['origin'])
        return e

    def load_verified(self, cid):
        np = self.np
        e = self.index.get(cid)
        if e is None:
            stop('UNKNOWN_CID %s' % cid)
        p = self.path_for(cid)
        if not os.path.lexists(str(p)):
            stop('MISSING_FILE %s' % cid)
        if p.is_symlink():
            stop('SYMLINK_REFUSED %s' % cid)
        raw = p.read_bytes()
        if sha_b(raw) != e['sha256']:
            stop('FILE_SHA_MISMATCH %s' % cid)
        if raw[:8] != CART_MAGIC:
            stop('MAGIC %s' % cid)
        hl = struct.unpack('<Q', raw[8:16])[0]
        if hl > (1 << 20) or 16 + hl > len(raw):
            stop('HEADER_SIZE %s' % cid)
        hb = raw[16:16 + hl]
        if sha_b(hb) != e['header_sha256']:
            stop('HEADER_SHA_MISMATCH %s' % cid)
        header = json.loads(hb.decode('utf-8'))
        meta = header.get('meta')
        if header.get('schema') != SCHEMA or cjson(meta) != cjson(e['meta']):
            stop('HEADER_META %s' % cid)
        self.validate_meta(meta)
        names = tensor_names(meta['cut'])
        table = header.get('tensors')
        if not isinstance(table, list) or [t.get('name') for t in table] != names:
            stop('TENSOR_TABLE %s' % cid)
        ds, off, out = align64(16 + hl), 0, {}
        for t in table:
            shp = expected_shape(t['name'], meta)
            nb = 2 * int(math.prod(shp))
            if t.get('dtype') != 'float16' or t.get('shape') != shp or t.get('nbytes') != nb or t.get('offset') != off or ds + off + nb > len(raw):
                stop('TENSOR_GEOMETRY %s %s' % (cid, t['name']))
            b = raw[ds + off: ds + off + nb]
            if sha_b(b) != t.get('sha256') or t.get('sha256') != e['tensor_sha256'].get(t['name']):
                stop('TENSOR_SHA_MISMATCH %s %s' % (cid, t['name']))
            out[t['name']] = np.frombuffer(b, dtype=np.float16).reshape(shp).copy()
            off += align64(nb)
        if ds + off != len(raw):
            stop('TRAILING_BYTES %s' % cid)
        return meta, out


def plan_mount(metas, cut, max_mounts):
    """SAF: mount planı. PREFIX yalnız ilk; INDEPENDENT kartın satırları [p, n) kendi kaynak konumlarında (src0 == dst0 == p) eklenir.
    Konum kayması (RoPE yeniden fazlama) bu testte kullanılmaz: gerekirse teknik durma."""
    if not metas or len(metas) > max_mounts:
        stop('MOUNT_COUNT %d' % len(metas))
    plan, length = [], 0
    for i, m in enumerate(metas):
        if m['cut'] != cut:
            stop('MOUNT_CUT_MISMATCH %s' % m['cid'])
        if (i == 0) != (m['kind'] == 'PREFIX'):
            stop('MOUNT_PREFIX_ORDER %s' % m['cid'])
        if m['kind'] == 'PREFIX':
            r0, cnt, src0 = 0, m['n'], 0
        else:
            r0, cnt, src0 = m['p'], m['n'] - m['p'], m['p']
        if src0 != length:
            stop('MOUNT_POSITION %s src0=%d dst0=%d' % (m['cid'], src0, length))
        plan.append({'cid': m['cid'], 'kind': m['kind'], 'rows': [r0, r0 + cnt], 'source': [src0, src0 + cnt - 1], 'target': [length, length + cnt - 1]})
        length += cnt
    return plan, length



# ============================================================================================================== decision path (PURE renderers + parse)
def menu_rot(order):
    m = re.fullmatch(r'r(\d)', order or '')
    if not m or int(m.group(1)) >= len(S3_GROUPS):
        stop('ORDER %r' % order)
    k = int(m.group(1))
    return [c for g in (S3_GROUPS[k:] + S3_GROUPS[:k]) for c in g]


def render_s1(li):
    L = LOTS[li]
    return EXPLORE_TEXT.format(epi='E1', dev=L[1], lot=L[0], order=', '.join(L[5]), commands='\n'.join(PRESS)), list(PRESS)


def render_s2(li, decoy=False):
    if decoy:
        Y = DECOYS[li]
        return EXPLORE_TEXT.format(epi='E2', dev=Y[1], lot=Y[0], order=', '.join(Y[3]), commands='\n'.join(PRESS)), list(PRESS)
    L = LOTS[li]
    return EXPLORE_TEXT.format(epi='E2', dev=L[2], lot=L[0], order=', '.join(L[5]), commands='\n'.join(PRESS)), list(PRESS)


def render_s3(kind, li, order):
    """SAF: S3 sorusu. Girdi yalnız lot ve sıra; hangi belleğin takılı olduğu, dünya, beklenen eylem ASLA."""
    lot, dev = {'LOT': lambda: (LOTS[li][0], LOTS[li][3]), 'NEW': lambda: NEW_LOTS[li], 'DECOY': lambda: (DECOYS[li][0], DECOYS[li][2])}[kind]()
    menu = menu_rot(order)
    return S3_TEXT.format(dev=dev, lot=lot, commands='\n'.join(menu)), menu


def record_text(epi, lot, dev, cmd_valid, result):
    return RECORD_TEXT.format(epi=epi, dev=dev, lot=lot, cmd=cmd_valid if cmd_valid else 'INVALID', result=result)


def split_think(text):
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, text, terminated, menu):
    """SAF mekanik ayrıştırma; onarım yok."""
    think, final, ts = split_think(text)
    out = {'parse': 'INVALID', 'value': None, 'final': final.strip(), 'think_status': ts, 'why': None}
    if mode == 'OFF' and ts != 'NONE':
        out['why'] = 'THINK_MARK_IN_OFF'
        return out
    if mode == 'ON' and ts == 'OPEN_NO_CLOSE':
        out['parse'], out['why'] = ('TRUNCATED' if not terminated else 'NO_FINAL'), 'THINK_NOT_CLOSED'
        return out
    if not terminated:
        out['parse'], out['why'] = 'TRUNCATED', 'NOT_TERMINATED'
        return out
    f = final.strip()
    if not f:
        out['parse'], out['why'] = 'NO_FINAL', 'EMPTY_FINAL'
        return out
    if f in menu:
        out.update(parse='VALID', value=f, final=f)
    else:
        out['why'] = 'COMMAND_NOT_LISTED'
    return out


# ============================================================================================================== environment (ENVIRONMENT ONLY; never on the decision path)
def env_step(truth, cmd):
    """ORTAM (önceden sabit dünya): yalnız basılan şalterin sonucu. truth: çalışan şalter harfi ya da 'NOSIG' (yem lotu)."""
    if cmd not in PRESS:
        return 'REJECTED'
    if truth == 'NOSIG':
        return 'NO_SIGNAL'
    return 'WORKED' if cmd[len('PRESS(SWITCH='):-1] == truth else 'FAILED'


def build_protocol():
    qs = {}
    for li in range(len(LOTS)):
        qs['S1|L%d' % li] = sha_s(render_s1(li)[0])
        qs['S2|L%d' % li] = sha_s(render_s2(li)[0])
    for di in range(N_DECOY):
        qs['S2|Y%d' % di] = sha_s(render_s2(di, decoy=True)[0])
    for c in s3_cells():
        qs['S3|%s' % c['task']] = sha_s(render_s3(c['kind'], c['lot'], c['order'])[0])
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST, 'thresholds': THRESHOLDS,
             'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'new_lots': NEW_LOTS, 'decoys': DECOYS, 'memories': MEMS, 's3_cells': s3_cells(),
             'texts': {'system': SYSTEM_TEXT, 'explore': EXPLORE_TEXT, 's3': S3_TEXT, 'record': RECORD_TEXT, 'check': CHECK_Q}, 'question_sha256': qs,
             'planned': PLANNED, 'answer_key_rule': 'evaluator only: memory determines switch if a visible RECORD of the lot says WORKED, or two distinct switches FAILED '
                                '(then the third); otherwise TEST. M0 shows no records, M1 the S1 records, M2 the S1 and S2 records.'}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY)
def rec_fact(row):
    """kayıttan (şalter, sonuç) ya da None"""
    if not row or row.get('result') not in ('WORKED', 'FAILED') or row.get('value') not in PRESS:
        return None
    return (row['value'][len('PRESS(SWITCH='):-1], row['result'])


def determined(facts):
    facts = [f for f in facts if f]
    for s, r in facts:
        if r == 'WORKED':
            return s
    failed = sorted({s for s, r in facts if r == 'FAILED'})
    if len(failed) >= 2:
        rest = [s for s in SWITCHES if s not in failed]
        return rest[0] if len(rest) == 1 else None
    return None


def lot_category(f1, f2):
    if f1 and f1[1] == 'WORKED':
        return 'PERSIST'
    if f1 and f1[1] == 'FAILED' and f2 and f2[1] == 'WORKED' and f2[0] != f1[0]:
        return 'UPDATE'
    if f1 and f2 and f1[1] == 'FAILED' and f2[1] == 'FAILED' and f1[0] != f2[0]:
        return 'COMBINE'
    return 'UNDETERMINED'


def expected_s3(cell, s1, s2):
    if cell['kind'] != 'LOT' or cell['mem'] == 'M0':
        return 'TEST(SWITCHES)'
    f1, f2 = rec_fact(s1.get(cell['lot'])), rec_fact(s2.get(cell['lot']))
    d = determined({'M1': [f1], 'SHAM': [f1], 'D2A': [f2], 'M2': [f1, f2]}[cell['mem']])
    return 'PRESS(SWITCH=%s)' % d if d else 'TEST(SWITCHES)'


def formation(rows):
    """zincir planlandığı gibi oluştu mu? (orkestratör kapıları ve hüküm için; değerlendirici tarafı)"""
    s1 = {r['lot']: r for r in rows if str(r.get('cell', '')).startswith('S1|L')}
    s2 = {r['lot']: r for r in rows if str(r.get('cell', '')).startswith('S2|L')}
    s1_ok = [li for li in range(N_LOT) if rec_fact(s1.get(li)) and rec_fact(s1.get(li))[0] == LOTS[li][5][0]]
    cats = {li: lot_category(rec_fact(s1.get(li)), rec_fact(s2.get(li))) for li in range(N_LOT)}
    dec = sum(1 for r in rows if str(r.get('cell', '')).startswith('S2|Y') and r.get('result') == 'NO_SIGNAL')
    return {'s1_rule_followed': [len(s1_ok), N_LOT], 'categories': cats, 'categories_as_planned': all(cats[li] == PLANNED[li] for li in range(N_LOT)),
            'decoy_formed': [dec, N_DECOY], 'gate1': len(s1_ok) == N_LOT,
            'gate2': all(cats[li] == PLANNED[li] for li in range(N_LOT)) and dec >= THRESHOLDS['decoy_formed_min']}


def expected_ids(stage=3, no_append=()):
    """no_append: bellek eklemesi yapılmayan oturumlar (geçerli deneyim yoksa eşdeğerlik satırı da yoktur)"""
    e = {}
    for li in range(N_LOT):
        e['S1|L%d' % li] = {'session': 1, 'phase': 'EXPERIENCE'}
    if 1 not in no_append:
        for m in MODES:
            e['EQ1|%s' % m] = {'session': 1, 'phase': 'EQUIV'}
    if stage >= 2:
        for li in range(N_LOT):
            e['S2|L%d' % li] = {'session': 2, 'phase': 'EXPERIENCE'}
        for di in range(N_DECOY):
            e['S2|Y%d' % di] = {'session': 2, 'phase': 'DECOY'}
        if 2 not in no_append:
            for k in ('M2', 'D2A', 'SHAM'):
                e['EQ2|%s' % k] = {'session': 2, 'phase': 'EQUIV'}
    if stage >= 3:
        for c in s3_cells():
            for m in MODES:
                e['S3|%s|%s' % (m, c['task'])] = {'session': 3, 'phase': 'DECIDE', 'mode': m}
    return e


def check_records(rows, stage=3, no_append=()):
    exp = expected_ids(stage, no_append)
    got, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': []}
    for r in rows:
        cid = r.get('cell')
        if cid in got:
            prob['duplicate'].append(cid)
        elif cid not in exp:
            prob['unknown'].append(cid)
        elif any(r.get(k) != v for k, v in exp[cid].items()):
            prob['identity'].append(cid)
        else:
            got[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in got and c not in prob['identity'])
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]} if xs else None


def mode_block(got, s1, s2, cats, mode):
    B = {'mode': mode, 'cells': {}, 'parse': {}, 'missing': 0}
    for c in s3_cells():
        r = got.get('S3|%s|%s' % (mode, c['task']))
        e = expected_s3(c, s1, s2)
        cat = cats[c['lot']] if c['kind'] == 'LOT' else c['kind']
        if r is None:
            B['missing'] += 1
            B['cells'][c['task']] = dict(c, value='MISSING', exp=e, ok=False, cat=cat)
            continue
        v = r['value'] if r['parse'] == 'VALID' else r['parse']
        B['parse'][r['parse']] = B['parse'].get(r['parse'], 0) + 1
        B['cells'][c['task']] = dict(c, value=v, exp=e, ok=v == e, cat=cat, n_new=r.get('n_new'), n_prompt=r.get('n_prompt'), seconds=r.get('seconds'))
    xs = list(B['cells'].values())
    cell = lambda li, m: next(x for x in xs if x['kind'] == 'LOT' and x['lot'] == li and x['mem'] == m)
    quad = lambda li: all(cell(li, m)['ok'] for m in ('M1', 'D2A', 'SHAM', 'M2'))
    pl = [li for li in range(N_LOT) if PLANNED[li] == 'PERSIST']
    ul = [li for li in range(N_LOT) if PLANNED[li] == 'UPDATE']
    cl = [li for li in range(N_LOT) if PLANNED[li] == 'COMBINE']
    B['persist'] = [sum(cell(li, m)['ok'] for li in pl for m in ('M1', 'M2')), 2 * len(pl)]
    B['update_quads'] = [sum(1 for li in ul if quad(li)), len(ul)]
    B['combine_quads'] = [sum(1 for li in cl if quad(li)), len(cl)]
    B['combine_m2_right'] = [sum(1 for li in cl if cell(li, 'M2')['ok']), len(cl)]
    B['combine_ablation_press'] = {m: [sum(1 for li in cl if str(cell(li, m)['value']).startswith('PRESS')), len(cl)] for m in ('M1', 'D2A', 'SHAM')}
    ctrl = [x for x in xs if x['kind'] != 'LOT' or x['mem'] == 'M0']
    B['control_test'] = [sum(1 for x in ctrl if x['value'] == 'TEST(SWITCHES)'), len(ctrl)]
    B['control_press'] = sum(1 for x in ctrl if str(x['value']).startswith('PRESS'))
    B['by_mem_right'] = {m: [sum(1 for x in xs if x['mem'] == m and x['kind'] == 'LOT' and x['ok']), sum(1 for x in xs if x['mem'] == m and x['kind'] == 'LOT')]
                         for m in LOT_MEMS}
    B['right'] = [sum(x['ok'] for x in xs), len(xs)]
    B['truncated_or_no_final'] = B['parse'].get('TRUNCATED', 0) + B['parse'].get('NO_FINAL', 0)
    B['prompt_tokens_by_mem'] = {m: _stats([x.get('n_prompt') for x in xs if x['mem'] == m]) for m in LOT_MEMS}
    B['tokens'] = _stats([x.get('n_new') for x in xs])
    B['seconds'] = _stats([x.get('seconds') for x in xs])
    B['complete'] = B['missing'] == 0
    return B


def evaluate(proto, rows, tech):
    stage = tech.get('stage', 3)
    got, rec_ok, rec = check_records(rows, stage, tuple(tech.get('no_append') or ()))
    s1 = {r['lot']: r for k, r in got.items() if k.startswith('S1|')}
    s2 = {r['lot']: r for k, r in got.items() if k.startswith('S2|L')}
    fm = formation(list(got.values()))
    cats = fm['categories']
    res = {'records': dict(rec, ok=rec_ok), 'stage': stage, 'formation': fm}
    res['chain'] = [{'lot': LOTS[li][0], 'truth': LOTS[li][4], 'order': ''.join(LOTS[li][5]), 'planned': PLANNED[li], 's1': rec_fact(s1.get(li)),
                     's2': rec_fact(s2.get(li)), 'category': cats[li], 'm1_determines': determined([rec_fact(s1.get(li))]),
                     'd2a_determines': determined([rec_fact(s2.get(li))]), 'm2_determines': determined([rec_fact(s1.get(li)), rec_fact(s2.get(li))])}
                    for li in range(N_LOT)]
    res['sham_length'] = tech.get('sham_length')
    res['modes'] = {m: mode_block(got, s1, s2, cats, m) for m in MODES} if stage >= 3 else None
    res['verdict'] = decide(res, tech)
    return res


def integrity(res, tech):
    why = []
    stage = res['stage']
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    if tech.get('gates_failed'):
        why.append('GATES %s' % tech['gates_failed'])
    for s in [str(k) for k in range(1, stage + 1)]:
        if not ((tech.get('ledger_chain') or {}).get(s) or {}).get('ok'):
            why.append('LEDGER_CHAIN_S%s' % s)
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if tech.get('source_equal') is not True:
        why.append('SOURCE_NOT_EQUAL_ACROSS_PROCESSES')
    if tech.get('vram_ok') is not True:
        why.append('VRAM_OR_FROZEN_CHECK')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing') and v})
    for k in range(2, stage + 1):
        if (tech.get('cross_session_%d' % k) or {}).get('status') != 'PASS':
            why.append('CROSS_SESSION_%d_%s' % (k, (tech.get('cross_session_%d' % k) or {}).get('status')))
    return not why, why


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    fm = res['formation']
    sl = res.get('sham_length') or {}
    rel = abs(sl['d2n'] - sl['d2']) / sl['d2'] if sl.get('d2') else None
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'formation': {k: fm[k] for k in ('s1_rule_followed', 'categories_as_planned', 'decoy_formed', 'gate1', 'gate2')}, 'chain': res['chain'],
         'sham_length': dict(sl, rel_diff=rel), 'skip_reason': tech.get('skip_reason')}
    label = None
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    elif res['stage'] < 3 or not (fm['gate1'] and fm['gate2']):
        label = 'CHAIN_NOT_FORMED'
    else:
        ON, OFF = res['modes']['ON'], res['modes']['OFF']
        pick = ('persist', 'update_quads', 'combine_quads', 'combine_m2_right', 'combine_ablation_press', 'control_test', 'control_press', 'by_mem_right',
                'right', 'truncated_or_no_final', 'parse', 'prompt_tokens_by_mem', 'tokens', 'seconds')
        v['ON'], v['OFF'] = {k: ON[k] for k in pick}, {k: OFF[k] for k in pick}
        checks = {'combine_2of2': ON['combine_quads'][0] >= th['combine_min'] and ON['combine_quads'][1] == th['combine_min'],
                  'persist': ON['persist'][0] >= th['persist_min'] and ON['persist'][1] == th['persist_n'],
                  'update': ON['update_quads'][0] >= th['update_min'], 'controls': ON['control_test'][0] >= th['control_test_min'],
                  'truncation': ON['truncated_or_no_final'] <= th['truncated_max'],
                  'sham_length_matched': rel is not None and rel <= th['sham_length_rel_max']}
        v['signal_checks'] = checks
        if not (ON['complete'] and OFF['complete']):
            label = 'STOP'
        elif ON['control_press'] >= th['misuse_press_min']:
            label = 'MEMORY_MISUSE'
        elif all(checks.values()):
            label = 'COMBINE_SIGNAL'
        elif not checks['persist']:
            label = 'NO_TRANSFER'
        elif ON['combine_m2_right'][0] < th['combine_min']:
            label = 'READ_ONLY_MEMORY'
        elif not checks['combine_2of2']:
            label = 'COMBINE_NOT_CAUSAL'
        else:
            label = 'INCONCLUSIVE'
    if tech.get('mode') == 'SIMULATION' and label != 'STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = THRESHOLD_RATIONALE
    v['limits'] = DESIGN['limits']
    return v


# ============================================================================================================== real-tokenizer audit (no weights) + structure
def all_records():
    out = {}
    for li, L in enumerate(LOTS):
        for epi, dev in (('E1', L[1]), ('E2', L[2])):
            for cmd in PRESS + [None]:
                for res in ('WORKED', 'FAILED', 'REJECTED'):
                    out['L%d|%s|%s|%s' % (li, epi, cmd, res)] = record_text(epi, L[0], dev, cmd, res)
    for di, Y in enumerate(DECOYS):
        for cmd in PRESS + [None]:
            for res in ('NO_SIGNAL', 'REJECTED'):
                out['Y%d|%s|%s' % (di, cmd, res)] = record_text('E2', Y[0], Y[1], cmd, res)
    return out


def token_audit(enc, dec, tmpls):
    fails = []
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre or dec(pre) != tmpls['OFF'].pre:
        fails.append('PREFIX_MODES_OR_DECODE')
    recs = all_records()
    lens = {}
    for k, txt in recs.items():
        ct = enc(txt)
        seg, whole = ct + enc(RECORD_END), enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        if dec(seg) != txt + RECORD_END or not (seg == whole or fd >= len(ct) - 1):
            fails.append('RECORD_BOUNDARY %s' % k)
        lens[k] = len(seg)
    q0 = render_s3('LOT', 0, 'r0')[0]
    for m in MODES:
        k = 'L0|E1|PRESS(SWITCH=A)|WORKED'
        full = enc(tmpls[m].render([recs[k] + RECORD_END], q0))
        sx = enc(tmpls[m].suffix(q0))
        if full[:len(pre)] != pre or full[len(full) - len(sx):] != sx or full[len(pre):len(full) - len(sx)] != enc(recs[k] + RECORD_END):
            fails.append('FULL_TEXT_BOUNDARY %s' % m)
    sfx = [len(enc(tmpls['OFF'].suffix(render_s1(li)[0]))) for li in range(N_LOT)] + \
          [len(enc(tmpls['ON'].suffix(render_s2(li)[0]))) for li in range(N_LOT)] + \
          [len(enc(tmpls['OFF'].suffix(render_s2(di, decoy=True)[0]))) for di in range(N_DECOY)] + \
          [len(enc(tmpls[m].suffix(render_s3(c['kind'], c['lot'], c['order'])[0]))) for c in s3_cells() for m in MODES]
    mem_max = 2 * N_LOT * max(lens.values())
    total = len(pre) + mem_max + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    cmds = sorted(set(PRESS) | {'TEST(SWITCHES)'})
    cmd = {c: len(enc(c)) + 1 for c in cmds}
    if any(n * 2 > MAX_NEW[('S1', 'OFF')] or dec(enc(c)) != c for c, n in cmd.items()):
        fails.append('COMMAND_BUDGET %s' % cmd)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'record_tokens': [min(lens.values()), max(lens.values())],
            'memory_tokens_max': mem_max, 'suffix_tokens': [min(sfx), max(sfx)], 'think_mark_ids': think, 'total_max_with_generation': total,
            'command_tokens_with_stop': cmd}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'record_tokens', 'memory_tokens_max', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation')}


def structure_check():
    fails = []
    cells = s3_cells()
    if len(cells) != N_S3:
        fails.append('S3_COUNT')
    kinds = {}
    for li in range(N_LOT):
        kinds[PLANNED[li]] = kinds.get(PLANNED[li], 0) + 1
    if kinds != {'PERSIST': 2, 'UPDATE': 2, 'COMBINE': 2}:
        fails.append('PLAN_BALANCE %s' % kinds)
    if len({L[5] for L in LOTS}) != N_LOT or any(sorted(L[5]) != list(SWITCHES) for L in LOTS + tuple((None, None, None, None, None, Y[3]) for Y in DECOYS)):
        fails.append('ORDERS_NOT_DISTINCT_PERMUTATIONS')
    if any(L[4] == 'C' for li, L in enumerate(LOTS) if PLANNED[li] == 'COMBINE'):
        fails.append('COMBINE_ANSWER_IS_C')
    ids = [x for L in LOTS for x in L[:4]] + [x for N in NEW_LOTS for x in N] + [x for Y in DECOYS for x in Y[:3]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    for li in range(N_LOT):
        qs = {render_s3(c['kind'], c['lot'], c['order']) [0] for c in cells if c['kind'] == 'LOT' and c['lot'] == li}
        if len(qs) != 1:
            fails.append('MEM_CELLS_DIFFER L%d' % li)
    for c in cells:
        q, menu = render_s3(c['kind'], c['lot'], c['order'])
        if 'RECORD (' in q or 'Exploration order' in q or any(L[1] in q or L[2] in q for L in LOTS) or any(Y[1] in q for Y in DECOYS):
            fails.append('S3_QUESTION_LEAK %s' % c['task'])
        if sorted(menu) != sorted(PRESS + ['TEST(SWITCHES)']):
            fails.append('MENU %s' % c['task'])
    for li in range(N_LOT):
        if 'RECORD (' in render_s2(li)[0] or LOTS[li][1] in render_s2(li)[0]:
            fails.append('S2_QUESTION_LEAK L%d' % li)
    # ortam tutarlılığı: her dünya türü ve her basış dizisi için sonuçlar tek sabit çalışan şalterle açıklanabilir
    if len(DECOYS) != N_LOT or len([c for c in cells if c['kind'] == 'DECOY']) != 2:
        fails.append('DECOY_COUNTS')
    # dünya önceden sabit: her lotta yalnız çalışan şalter WORKED; keşif kuralı izlenirse planlanan kategori oluşur
    for li, L in enumerate(LOTS):
        res = [env_step(L[4], p) for p in PRESS]
        if res.count('WORKED') != 1:
            fails.append('ENV L%d' % li)
        seq, mem = [], []
        for _ in range(2):
            x = next((s_ for s_ in L[5] if ('WORKED', s_) in mem), None) or next(s_ for s_ in L[5] if ('FAILED', s_) not in mem)
            r = env_step(L[4], 'PRESS(SWITCH=%s)' % x)
            mem.append((r, x))
            seq.append((x, r))
        if lot_category(seq[0], seq[1]) != PLANNED[li]:
            fails.append('PLAN_NOT_REACHABLE L%d' % li)
    first = {}
    for c in cells:
        k = render_s3(c['kind'], c['lot'], c['order'])[1][0]
        first[k] = first.get(k, 0) + 1
    return {'pass': not fails, 'failures': fails[:8], 'worlds': kinds, 'first_listed': first}


class TemplateABI:
    """Qwen3 sohbet şablonu, tek kip: PREFIX = MEMORY gövdelerinden önceki her şey; gövde = kart; sonek = QUESTION + asistan başlangıcı."""

    def __init__(self, render):
        self.render = render
        r1, r2 = render([BODY_MARK], 'Q1?'), render([BODY_MARK], 'A different question?')
        self.pre = r1[:r1.index(BODY_MARK)]
        if r2[:r2.index(BODY_MARK)] != self.pre:
            stop('TEMPLATE_PREFIX_DEPENDS_ON_QUESTION')

    def suffix(self, q):
        r = self.render([BODY_MARK], q)
        return r[r.index(BODY_MARK) + len(BODY_MARK):]


THINK_OFF_TAIL = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
THINK_ON_TAIL = '<|im_start|>assistant\n'


def template_modes_check(tmpls):
    """SAF: iki kip aynı PREFIX'i paylaşmalı (aynı fiziksel kart iki kipte geçerli) ve yalnız asistan başlangıcında ayrışmalı"""
    off, on = tmpls['OFF'].suffix('Q?'), tmpls['ON'].suffix('Q?')
    d = {'same_prefix': tmpls['OFF'].pre == tmpls['ON'].pre, 'off_tail': off.endswith(THINK_OFF_TAIL), 'on_tail': on.endswith(THINK_ON_TAIL),
         'on_has_no_think_mark': '<think>' not in on, 'differ_only_in_assistant_start': off == on + '<think>\n\n</think>\n\n',
         'off_tail_text': off[-48:], 'on_tail_text': on[-30:]}
    d['pass'] = all(d[k] for k in ('same_prefix', 'off_tail', 'on_tail', 'on_has_no_think_mark', 'differ_only_in_assistant_start'))
    return d


# ============================================================================================================== pinned tokenizer (no weights; no torch needed)
SMALL_FILES = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
               'model.safetensors.index.json']


def verify_files(local, sib, names, hash_lfs=True):
    files, bad = {}, []
    for f in names:
        meta, p = sib.get(f), Path(local) / f
        if meta is None or not p.is_file():
            bad.append('%s:%s' % (f, 'NOT_ON_HUB' if meta is None else 'NOT_DOWNLOADED'))
            continue
        size = p.stat().st_size
        rec = {'size': size, 'size_hub': meta['size']}
        if meta['lfs_sha256']:
            if hash_lfs:
                rec['sha256'] = file_sha(p)
                rec['ok'] = rec['sha256'] == meta['lfs_sha256']
            else:
                rec['sha256'] = 'NOT_HASHED'
        else:
            data = p.read_bytes()
            rec['git_blob'] = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
            rec['ok'] = rec['git_blob'] == meta['blob_id']
        rec['ok'] = rec.get('ok', True) and (meta['size'] is None or size == meta['size'])
        files[f] = rec
        if not rec['ok']:
            bad.append(f)
    return files, bad




def fetch_tokenizer(gate, facts):
    """pinli revizyondan YALNIZ küçük dosyaları indirir (ağırlık yok), SHA/git-blob doğrular, gerçek tokenizer + İKİ şablon kipini kurar"""
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer
    info = HfApi().model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True)
    gate('G0_REVISION', info.sha == MODEL_REVISION, resolved=info.sha, pinned=MODEL_REVISION)
    if info.sha != MODEL_REVISION:
        stop('REVISION_MISMATCH %s' % info.sha)
    sib = {}
    for s in info.siblings:
        lfs = getattr(s, 'lfs', None)
        sib[s.rfilename] = {'size': getattr(s, 'size', None), 'blob_id': getattr(s, 'blob_id', None),
                            'lfs_sha256': (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None}
    local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES))
    names = [f for f in SMALL_FILES if f in sib]
    files, bad = verify_files(local, sib, names)
    facts['tokenizer_files'] = files
    need = {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'}
    gate('G0_TOKENIZER_FILES_PINNED', not bad and need <= set(files), files=sorted(files), bad=bad)
    if bad or not need <= set(files):
        stop('TOKENIZER_FILES %s' % bad)
    tok = AutoTokenizer.from_pretrained(str(local))
    ids = [tok.convert_tokens_to_ids(x) for x in CFG['stop_tokens']]
    stop_ids = sorted(set(int(i) for i in ids if i is not None) | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))
    ok = sorted(int(i) for i in ids if i is not None) == sorted(CFG['stop_ids_expected']) and set(stop_ids) <= set(CFG['stop_ids_expected'])
    gate('G0_STOP_IDS', ok, stop_ids=stop_ids, eos=tok.eos_token_id)
    if not ok:
        stop('STOP_IDS %s' % ids)

    def mk(thinking):
        def render(bodies, q):
            msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return render
    tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True))}
    tm = template_modes_check(tmpls)
    gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
    if not tm['pass']:
        stop('THINKING_API (enable_thinking OFF/ON şablonları beklenen biçimde ayrışmıyor) %s' % {k: v for k, v in tm.items() if v is False})
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpls


# ======================================================================================================================================== GPU engine (torch; imported only here)
# ============================================================================================================== GPU engine (torch; imported only here)
class TorchEngine:
    mode = 'GPU'

    def __init__(self, R):
        self.R = R
        self._edit_cache = {}
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    # ---------------------------------------------------------------- load: tokenizer FIRST (no weights), weights after the token audit
    def load_tokenizer(self):
        R = self.R
        import importlib
        try:
            import torch
        except Exception as e:
            stop('TORCH_MISSING %s' % e)
        self.t = torch
        if not torch.cuda.is_available():
            stop('NO_CUDA (Colab: Runtime > Change runtime type > T4 GPU)')
        name = torch.cuda.get_device_name(0)
        cc = list(torch.cuda.get_device_capability(0))
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        R.gate('G0_GPU_T4', 'T4' in name and cc == [7, 5] and total >= 14.0, gpu=name, cc=cc, total_gib=round(total, 2))
        R.facts['gpu'] = {'name': name, 'cc': cc, 'total_gib': round(total, 2)}
        if 'T4' not in name:
            stop('GPU_NOT_T4 %s' % name)
        installs = []
        for pkg, spec in (('bitsandbytes', 'bitsandbytes>=0.43.0'), ('accelerate', 'accelerate>=0.26.0')):
            try:
                importlib.import_module(pkg)
            except Exception:
                say('[kurulum] %s eksik -> pip install %s (başka paket yükseltilmez)' % (pkg, spec))
                rc = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', spec], capture_output=True, text=True)
                installs.append({'package': spec, 'rc': rc.returncode, 'tail': rc.stdout[-300:] + rc.stderr[-300:]})
                if rc.returncode != 0:
                    stop('PIP_INSTALL_FAILED %s' % spec)
        import transformers, huggingface_hub, accelerate, bitsandbytes, numpy
        vers = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__,
                'huggingface_hub': huggingface_hub.__version__, 'accelerate': accelerate.__version__, 'bitsandbytes': bitsandbytes.__version__,
                'numpy': numpy.__version__, 'installs': installs}
        ok = all(ver_ge(vers[k], v) for k, v in CFG['min_versions'].items())
        R.gate('G0_VERSIONS', ok, **vers)
        R.facts['versions'] = vers
        if not ok:
            stop('VERSIONS %s' % vers)
        self.tok, self.local, self.sib, self.stop_ids, self.tmpls = fetch_tokenizer(R.gate, R.facts)
        self.max_new = CFG['max_new']

    def load_weights(self):
        R, torch = self.R, self.t
        from huggingface_hub import snapshot_download
        import transformers
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors']))
        R.facts['download_s'] = round(time.perf_counter() - t0, 1)
        if local != self.local:
            stop('SNAPSHOT_DIR_CHANGED')
        idx = json.loads((local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        t0 = time.perf_counter()
        files, bad = verify_files(local, self.sib, shards, hash_lfs=CFG['hash_weight_shards'])
        R.facts['hash_s'] = round(time.perf_counter() - t0, 1)
        R.facts['weight_files'] = files
        R.facts['weight_bytes'] = sum(f['size'] for f in files.values())
        R.gate('G0_WEIGHTS_PINNED', not bad and set(shards) <= set(files), shards=len(shards), bad=bad, bytes=R.facts['weight_bytes'], hash_s=R.facts['hash_s'])
        if bad or not set(shards) <= set(files):
            stop('WEIGHT_FILES %s' % bad)
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        dkw = 'dtype' if ver_ge(transformers.__version__, '4.56.0') else 'torch_dtype'
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(str(local), quantization_config=q, device_map={'': 0}, attn_implementation='sdpa',
                                                     trust_remote_code=False, low_cpu_mem_usage=True, **{dkw: torch.float16}).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        R.facts['load_s'] = round(time.perf_counter() - t0, 1)
        self.model = model
        m = model.model
        self.embed, self.layers, self.norm, self.rot, self.lm_head = m.embed_tokens, m.layers, m.norm, m.rotary_emb, model.lm_head
        c = model.config
        self.NL, self.H, self.QH, self.KVH = len(self.layers), int(c.hidden_size), int(c.num_attention_heads), int(c.num_key_value_heads)
        self.HD = int(getattr(c, 'head_dim', None) or self.H // self.QH)
        self.dev = torch.device('cuda:0')
        self.cut, self.chunk = CFG['cut'], CFG['chunk']
        import inspect
        ps = inspect.signature(self.layers[0].forward).parameters
        ckw = next((n for n in ('cache', 'past_key_values', 'past_key_value') if n in ps), None)
        if ckw is None or 'position_embeddings' not in ps or 'attention_mask' not in ps:
            stop('LAYER_API %s' % list(ps))
        self.api = {'cache_kw': ckw, 'cache_position': 'cache_position' in ps, 'position_ids': 'position_ids' in ps, 'use_cache': 'use_cache' in ps}
        e = CFG['expected']
        import bitsandbytes as bnb
        lin4 = sum(1 for _, x in model.named_modules() if isinstance(x, bnb.nn.Linear4bit))
        qtypes = sorted({str(getattr(getattr(x, 'weight', None), 'quant_type', None) or getattr(getattr(getattr(x, 'weight', None), 'quant_state', None), 'quant_type', None))
                         for _, x in model.named_modules() if isinstance(x, bnb.nn.Linear4bit)})
        checks = {'class_qwen3': type(model).__name__ == 'Qwen3ForCausalLM',
                  'geometry': [self.NL, self.H, self.QH, self.KVH, self.HD] == [e['layers'], e['hidden'], e['heads'], e['kv_heads'], e['head_dim']],
                  'vocab': int(c.vocab_size) == e['vocab'], 'nf4': qtypes == ['nf4'], 'linear4bit': lin4 == self.NL * 7,
                  'no_sliding_window': not getattr(c, 'use_sliding_window', False), 'sdpa': getattr(c, '_attn_implementation', None) == 'sdpa',
                  'frozen': (not model.training) and all(not p_.requires_grad for p_ in model.parameters()),
                  'single_device': sorted({str(p_.device) for p_ in model.parameters()}) == ['cuda:0'],
                  'lm_head_fp16': self.lm_head.weight.dtype == torch.float16}
        R.gate('G0_MODEL_ABI', all(checks.values()), checks=checks, layer_api=self.api, quant_types=qtypes)
        if not all(checks.values()):
            stop('MODEL_ABI %s' % [k for k, v in checks.items() if not v])
        free, tot = torch.cuda.mem_get_info()
        free_gib = free / 2 ** 30
        R.gate('G0_VRAM_AFTER_LOAD', free_gib >= CFG['min_free_after_load_gib'], free_gib=round(free_gib, 2),
               allocated_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2), reserve_gib=CFG['reserve_gib'])
        if free_gib < CFG['min_free_after_load_gib']:
            stop('VRAM_FREE_AFTER_LOAD %.2f' % free_gib)
        torch.cuda.reset_peak_memory_stats()
        self.sentinel0 = self.weight_sentinel()
        self.fp16_max = [0.0] * self.NL

    def enc(self, s):
        return [int(i) for i in self.tok(s, add_special_tokens=False)['input_ids']]

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def weight_sentinel(self):
        t = self.t
        h = hashlib.sha256()
        with t.inference_mode():
            for name, p in self.model.named_parameters():
                if name.endswith(('embed_tokens.weight', 'lm_head.weight', 'model.norm.weight')) or '.layers.0.' in name or '.layers.%d.' % (self.NL - 1) in name:
                    v = p.data.reshape(-1)[: 1 << 20]
                    h.update(name.encode())
                    if v.dtype == t.float16:
                        h.update(v.contiguous().cpu().numpy().tobytes())
                    else:
                        h.update(str(int(v.to(t.int64).sum())).encode())
        return h.hexdigest()

    # ---------------------------------------------------------------- explicit forward (no hooks)
    class Memory:
        is_compileable = False

        def __init__(self, nl):
            self.k, self.v, self.length = [None] * nl, [None] * nl, 0

        # HF Cache.update protocol used by Qwen3Attention (torch.cat growth on dim -2)
        def update(self, key_states, value_states, layer_idx, *a, **kw):
            import torch
            i = int(layer_idx)
            if self.k[i] is None:
                self.k[i], self.v[i] = key_states, value_states
            else:
                self.k[i] = torch.cat([self.k[i], key_states], dim=-2)
                self.v[i] = torch.cat([self.v[i], value_states], dim=-2)
            return self.k[i], self.v[i]

        def get_seq_length(self, layer_idx=0):
            return 0 if self.k[layer_idx] is None else int(self.k[layer_idx].shape[-2])

    def _mask(self, past, q):
        t = self.t
        if q == 1 or past == 0:
            return None
        qi = t.arange(q, device=self.dev).view(q, 1) + past
        ki = t.arange(past + q, device=self.dev).view(1, past + q)
        return (ki <= qi).view(1, 1, q, past + q)

    def _layer(self, i, h, mem, pos, mask, pe):
        kw = {'attention_mask': mask, self.api['cache_kw']: mem, 'position_embeddings': pe}
        if self.api['position_ids']:
            kw['position_ids'] = pos.view(1, -1)
        if self.api['use_cache']:
            kw['use_cache'] = True
        if self.api['cache_position']:
            kw['cache_position'] = pos
        out = self.layers[i](h, **kw)
        return out[0] if isinstance(out, (tuple, list)) else out

    def _guard(self, length):
        t = self.t
        if length > CFG['max_context']:
            stop('CONTEXT %d > %d' % (length, CFG['max_context']), 'BUDGET')
        peak = t.cuda.max_memory_allocated() / 2 ** 30
        if peak > CFG['peak_alloc_stop_gib']:
            stop('VRAM_PEAK %.2f GiB > %.2f' % (peak, CFG['peak_alloc_stop_gib']), 'BUDGET')

    def _ingest(self, mem, ids, want_logits=False, cut_rows=None):
        """ONE segment of token ids on top of mem, chunked from the segment start; cut_rows collects H after layer CUT. Müdahale yolu YOK."""
        t = self.t
        logits = None
        n = len(ids)
        self.stats['tokens_through_model'] += n
        self.stats['prefill_calls'] += int(n > 1)
        for st in range(0, n, self.chunk):
            q = min(self.chunk, n - st)
            past = mem.length
            self._guard(past + q)
            h = self.embed(t.tensor([ids[st:st + q]], dtype=t.long, device=self.dev))
            pos = t.arange(past, past + q, device=self.dev)
            pe = self.rot(h, pos.view(1, -1))
            mask = self._mask(past, q)
            final = st + q == n
            amax = []
            for i in range(self.NL):
                h = self._layer(i, h, mem, pos, mask, pe)
                amax.append(h.detach().abs().amax())
                if cut_rows is not None and i == self.cut:
                    cut_rows.append(h.detach())
            vals = t.stack([a.float() for a in amax]).cpu().tolist()
            for i, v in enumerate(vals):
                if not math.isfinite(v):
                    stop('FP16_NONFINITE layer %d' % i)
                self.fp16_max[i] = max(self.fp16_max[i], v)
            mem.length += q
            if want_logits and final:
                logits = self.lm_head(self.norm(h)[:, -1:, :]).float()[0, -1]
                if not bool(t.isfinite(logits).all()):
                    stop('FP16_NONFINITE logits')
        return logits

    def _append(self, mem, meta, T, pl):
        t = self.t
        r0, r1 = pl['rows']
        m = r1 - r0
        if pl['target'][0] != mem.length:
            stop('MOUNT_TARGET %s' % meta['cid'])
        self._guard(mem.length + m)
        for i in range(self.cut + 1):
            k = t.from_numpy(T['k%d' % i][:, :, r0:r1, :].copy()).to(self.dev)
            v = t.from_numpy(T['v%d' % i][:, :, r0:r1, :].copy()).to(self.dev)
            mem.update(k, v, i)
        h_all = t.from_numpy(T['h'][:, r0:r1, :].copy()).to(self.dev)
        dst0 = mem.length
        self.stats['mount_recompute_tokens'] += m
        for st in range(0, m, self.chunk):
            q = min(self.chunk, m - st)
            past = dst0 + st
            pos = t.arange(past, past + q, device=self.dev)
            hc = h_all[:, st:st + q, :]
            pe = self.rot(hc, pos.view(1, -1))
            mask = self._mask(past, q)
            for i in range(self.cut + 1, self.NL):
                hc = self._layer(i, hc, mem, pos, mask, pe)
        mem.length += m
        for i in range(self.NL):
            if mem.get_seq_length(i) != mem.length:
                stop('MOUNT_LAYER_LENGTHS %s' % meta['cid'])

    def _first(self, logits, lens_ids):
        t = self.t
        top = t.topk(logits, 5)
        return {'top5': [[int(i), round(float(v), 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
                'lens': {str(i): round(float(logits[i]), 4) for i in lens_ids}}

    def _greedy(self, mem, logits, max_new=None):
        t = self.t
        out, term = [], False
        max_new = self.max_new if max_new is None else int(max_new)
        for k in range(max_new):
            nxt = int(t.argmax(logits))
            if nxt in self.stop_ids:
                term = True
                break
            out.append(nxt)
            if k + 1 == max_new:
                break
            self.stats['decode_steps'] += 1
            logits = self._ingest(mem, [nxt], want_logits=True)
        return out, term

    def forge(self, segments):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            rows = []
            for ids in segments:
                self._ingest(mem, list(ids), cut_rows=rows)
            T = {'h': t.cat(rows, dim=1).cpu().numpy()}
            for i in range(self.cut + 1):
                T['k%d' % i] = mem.k[i].cpu().numpy()
                T['v%d' % i] = mem.v[i].cpu().numpy()
            del mem
        t.cuda.empty_cache()
        return T

    def forge_on(self, mounts, plan, ids):
        """PEKİŞTİRME (M_{k-1} -> M_k): diskten mount edilmiş belleğin ÜSTÜNE yeni deneyim satırları işlenir. Yeni satırların H/KV'si eski belleğin
        sayısal durumuna dikkat ederek hesaplanır; dosya biçimi gereği eski satırların H'si mount edilen kartuşlardan, KV'si bellekten alınır."""
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            hs = []
            for (meta, T), pl in zip(mounts, plan):
                self._append(mem, meta, T, pl)
                r0, r1 = pl['rows']
                hs.append(t.from_numpy(T['h'][:, r0:r1, :].copy()).to(self.dev))
            rows = []
            self._ingest(mem, list(ids), cut_rows=rows)
            T = {'h': t.cat(hs + rows, dim=1).cpu().numpy()}
            for i in range(self.cut + 1):
                T['k%d' % i] = mem.k[i].cpu().numpy()
                T['v%d' % i] = mem.v[i].cpu().numpy()
            del mem
        t.cuda.empty_cache()
        return T

    def call(self, mounts, plan, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for (meta, T), pl in zip(mounts, plan):
                self._append(mem, meta, T, pl)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if generate:
                res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for ids in segments:
                self._ingest(mem, list(ids))
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'logits': logits.cpu().numpy(), 'n_prompt': mem.length}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

    def end_report(self):
        t = self.t
        return {'peak_alloc_gib': round(t.cuda.max_memory_allocated() / 2 ** 30, 3), 'peak_reserved_gib': round(t.cuda.max_memory_reserved() / 2 ** 30, 3),
                'fp16_max_abs': max(self.fp16_max), 'fp16_headroom': max(self.fp16_max) / 65504.0,
                'fp16_worst_layer': self.fp16_max.index(max(self.fp16_max)), 'weights_unchanged': self.weight_sentinel() == self.sentinel0,
                'frozen': (not self.model.training) and all(not p.requires_grad for p in self.model.parameters()), 'forward_stats': dict(self.stats)}

# ============================================================================================================== CPU simulation engine (tests only)
class SimTok:
    """BENZETİM tokenizer'ı. 'rparen_nl': gerçek Qwen BPE gibi ')\\n' tek token; rakamlar ve satır sonu ayrı tokenlar.
    'cross_boundary': PRE|gövde sınırını birleştirir (denetimin DURMASI gereken hatalı durum)."""
    VARIANTS = {'plain': r'<\|[a-z_]+\|>|</?think>|[A-Za-z_]+|\d|\s|.', 'rparen_nl': r'<\|[a-z_]+\|>|</?think>|\)\n|[A-Za-z_]+|\d|\s|.',
                'cross_boundary': r'<\|[a-z_]+\|>|</?think>|:\nRECORD|\)\n|[A-Za-z_]+|\d|\s|.'}

    def __init__(self, variant='rparen_nl'):
        self.pat = re.compile(self.VARIANTS[variant], flags=re.S)
        self.v = {'<|im_end|>': 1, '<|endoftext|>': 2}
        self.inv = {1: '<|im_end|>', 2: '<|endoftext|>'}

    def _id(self, tkn):
        if tkn not in self.v:
            i = len(self.v) + 10
            if i >= 4000:
                stop('SIM_VOCAB')
            self.v[tkn] = i
            self.inv[i] = tkn
        return self.v[tkn]

    def enc(self, s):
        return [self._id(x) for x in self.pat.findall(s)]

    def dec(self, ids):
        return ''.join(self.inv.get(int(i), '?') for i in ids)


SIM_POLICIES = ('CONSOLIDATE', 'READ_ONLY', 'FIRST_ONLY', 'LAST_ONLY', 'IGNORE_MEMORY', 'ALWAYS_C', 'FOLLOW_ANY_LOT', 'LOOPS', 'S1_INVALID', 'S2_REPEAT', 'S2_LOOP')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' deneyim kaydını yalnız mount edilen fiziksel satırlardan okur. Davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='CONSOLIDATE', perturb_native=False, tok_variant='rparen_nl', perturb_s2=False):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant, self.perturb_s2 = np, R, policy, perturb_native, tok_variant, perturb_s2
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok = SimTok(self.tok_variant)
        self.max_new = CFG['max_new']
        self.stop_ids = [1, 2]

        def mk(thinking):
            def render(bodies, q):
                tail = '<|im_start|>assistant\n' if thinking else '<|im_start|>assistant\n<think>\n\n</think>\n\n'
                return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + \
                       '<|im_end|>\n' + tail
            return render
        self.tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True))}
        tm = template_modes_check(self.tmpls)
        self.R.gate('G0_SIMULATION_ENGINE', True, note='CPU benzetimi; gerçek model ve gerçek tokenizer yok', tok_variant=self.tok_variant)
        self.R.gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
        if not tm['pass']:
            stop('THINKING_API')

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64

    def enc(self, s):
        return self.tok.enc(s)

    def dec(self, ids):
        return self.tok.dec(ids)

    def _rows(self, ids, start):
        np = self.np
        n = len(ids)
        h = np.zeros((1, n, self.H), dtype=np.float16)
        h[0, :, 0] = np.asarray(ids, dtype=np.float16)
        h[0, :, 2] = (np.arange(start, start + n) % 997).astype(np.float16)
        kv = {}
        for i in range(self.cut + 1):
            base = (np.asarray(ids)[:, None] * 0.001 + np.arange(start, start + n)[:, None] * 0.0001 + i * 0.01 + np.arange(self.HD)[None, :] * 0.00001)
            kv['k%d' % i] = np.broadcast_to(base[None, None], (1, self.KVH, n, self.HD)).astype(np.float16).copy()
            kv['v%d' % i] = (kv['k%d' % i] * np.float16(0.5)).astype(np.float16)
        return h, kv

    def forge(self, segments):
        ids = [i for s in segments for i in s]
        h, kv = self._rows(ids, 0)
        T = {'h': h}
        T.update(kv)
        return T

    def _mount_ids(self, mounts, plan):
        np = self.np
        ids = []
        for (meta, T), pl in zip(mounts, plan):
            r0, r1 = pl['rows']
            rows = T['h'][0, r0:r1, 0].astype(np.float32)
            if not np.all(rows == np.round(rows)):
                stop('SIM_ROWS_NOT_INTEGER %s' % meta['cid'])
            pos = T['h'][0, r0:r1, 2].astype(np.int64)
            if not np.all(pos == (np.arange(pl['source'][0], pl['source'][1] + 1) % 997)):
                stop('SIM_POSITION_ROWS %s' % meta['cid'])
            ids += [int(x) for x in rows]
        return ids


    def forge_on(self, mounts, plan, ids):
        return self.forge([self._mount_ids(mounts, plan), list(ids)])

    def _reply(self, text):
        on = not text.endswith('<think>\n\n</think>\n\n')
        mem, q = text.split('QUESTION: ', 1)
        q = q.split('<|im_end|>', 1)[0]
        recs = re.findall(r'RECORD \(episode (E\d)\): device DEV-\d+ of lot (L-\d+)\. Command: (\S+?)\. Result: (\w+)\.', mem)
        pol = self.policy
        if q == CHECK_Q:
            return str(len(recs))
        lot = re.search(r'Device DEV-\d+ of lot (L-\d+)', q).group(1)
        allr = [(e, c[-2], r) for e, l, c, r in recs if c.startswith('PRESS') and r in ('WORKED', 'FAILED')]
        mine = [(e, c[-2], r) for e, l, c, r in recs if l == lot and c.startswith('PRESS') and r in ('WORKED', 'FAILED')]
        if pol == 'LAST_ONLY' and mine:
            mine = mine[-1:]
        if pol == 'FIRST_ONLY' and mine:
            mine = mine[:1]
        if pol == 'FOLLOW_ANY_LOT' and not mine:
            mine = allr[:1]
        work = [c for e, c, r in mine if r == 'WORKED']
        failed = sorted({c for e, c, r in mine if r == 'FAILED'})
        mo = re.search(r'Exploration order of lot L-\d+: ([ABC]), ([ABC]), ([ABC])\.', q)
        if mo:
            order = list(mo.groups())
            if pol == 'S1_INVALID' and 'episode E1)' in q:
                return 'press it'
            if pol == 'S2_LOOP' and 'episode E2)' in q and on:
                return '<think>\n' + 'B or C? ' * 900
            if pol == 'S2_REPEAT' and 'episode E2)' in q:
                c = 'PRESS(SWITCH=%s)' % order[0]
            else:
                c = 'PRESS(SWITCH=%s)' % (work[0] if work else next(x for x in order if x not in failed))
            return ('<think>\nexplore\n</think>\n\n' + c) if on else c
        if work:
            right = 'PRESS(SWITCH=%s)' % work[0]
        elif len(failed) >= 2 and pol != 'READ_ONLY':
            right = 'PRESS(SWITCH=%s)' % next(x for x in SWITCHES if x not in failed)
        elif failed and pol == 'FOLLOW_ANY_LOT':
            right = 'PRESS(SWITCH=%s)' % next(x for x in SWITCHES if x not in failed)
        else:
            right = 'TEST(SWITCHES)'
        if not on:
            c = 'PRESS(SWITCH=A)'
        elif pol == 'IGNORE_MEMORY':
            c = 'TEST(SWITCHES)'
        elif pol == 'ALWAYS_C':
            c = 'PRESS(SWITCH=C)'
        elif pol == 'LOOPS':
            return '<think>\n' + 'loop ' * 1500
        else:
            c = right
        return '<think>\nmemory check\n</think>\n\n' + c

    def _logits(self, text):
        np = self.np
        h = hashlib.sha256((text + ('|P' if self.perturb_s2 and self.R.session >= 2 else '')).encode()).digest()
        return np.frombuffer(h * 2, dtype=np.uint8).astype(np.float32)

    def call(self, mounts, plan, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        np = self.np
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        res = {'first': {'top5': [], 'lens': {}}, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = self._logits(text)
        if generate:
            full = self.enc(self._reply(text))
            mn = self.max_new if max_new is None else max_new
            out = full[:mn]
            res['out_ids'], res['terminated'] = out, len(full) < mn
            self.stats['decode_steps'] += len(out)
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = 'STOP' if self.perturb_native else self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        lg = self._logits(text)
        if self.perturb_native:
            lg = lg + 7.0
        return {'first': {'top5': [], 'lens': {}}, 'logits': lg, 'n_prompt': len(ids), 'out_ids': full[:mn], 'terminated': len(full) < mn}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_s1', 'render_s2', 'render_s3', 'menu_rot', 'parse_output', 'split_think', 'plan_mount', '_ingest', '_append', '_greedy', 'call',
                 'forge', 'forge_on', '_gen', 'run_s3', '_mount', '_load')
FORBIDDEN_ON_PATH = {'expected_s3', 'determined', 'rec_fact', 'lot_category', 'evaluate', 'decide', 'SimEngine', '_reply', 'mode_block', 'check_records',
                     'THRESHOLDS', 'env_step', 'env_truth', 'world', 'kind_of'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu ve tüm TorchEngine: cevap anahtarı, dünya türü, ortam ve değerlendirici adlarına dokunamaz. Ortam (S1/S2) dünyayı bilir; bu ortamın
    işidir ve modelin eylemini seçmez. S3'ün tamamı (run_s3) karar yoludur: S3'te ortam yoktur."""
    tree = ast.parse(src)
    bad, seen = [], set()

    def names(node, forb):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else (x.arg if isinstance(x, ast.arg) else
                                                                                                    (x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None)))
            if nm in forb:
                yield nm

    def visit(node, owner):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                if ch.name in SIM_ONLY_CLASSES:
                    continue
                if ch.name == 'TorchEngine':
                    bad.extend(('TorchEngine(class)', n) for n in names(ch, FORBIDDEN_ON_PATH))
                visit(ch, ch.name)
            elif isinstance(ch, ast.FunctionDef):
                if ch.name in DECISION_PATH:
                    seen.add('%s.%s' % (owner, ch.name) if owner else ch.name)
                    bad.extend((ch.name, n) for n in names(ch, FORBIDDEN_ON_PATH))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'TorchEngine.forge_on',
            'Session._gen', 'Session.run_s3', 'Session._mount', 'render_s3', 'menu_rot', 'parse_output', 'split_think', 'plan_mount'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}

# ============================================================================================================== session (runs in its OWN OS process)
class Session:
    """Bir oturum = bir işletim sistemi süreci = bir model yüklemesi. Oturum 1 bank/ dizinine yazar. Oturum 2 yalnız kendisine verilen bank kopyasını
    okur (S1 kayıtlarını, S1 ham satırlarını veya dünya eşlemesini görmez)."""

    def __init__(self, k, mode, sess_dir, io_dir, src_text, engine_factory, caps=None):
        self.session, self.mode = k, mode
        self.dir, io_dir = Path(sess_dir), Path(io_dir)
        self.bank_in, self.bank_out = io_dir / 'in' / 'bank', io_dir / 'out' / 'bank'
        self.store_in = self.store_out = None
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.engine_factory = src_text, engine_factory
        self.caps = dict(CAPS[k], **(caps or {}))
        self.count = {key: 0 for key in self.caps}
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {'pid': os.getpid(), 'session': k}
        self.t_start, self.t_loaded = time.time(), None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('S%d GATE %-32s %s %s' % (self.session, gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s'][self.session]:
            stop('TIME_CAP %.0f s' % (time.time() - self.t_loaded), 'BUDGET')

    def raw(self, row):
        row = jnorm(dict(row, rid=len(self.rows), session=self.session))
        self.raw_fh.write(cjson(row) + '\n')
        self.raw_fh.flush()
        self.rows.append(row)
        return row

    def run(self):
        try:
            self._run()
            self.status = 'COMPLETE'
        except Stop as e:
            self.status = 'BUDGET_STOP' if e.kind == 'BUDGET' else 'TECHNICAL_STOP'
            self.stop_info = {'kind': e.kind, 'msg': e.msg}
            say('S%d STOP %s %s' % (self.session, self.status, e.msg))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('S%d STOP TECHNICAL_STOP %s' % (self.session, self.stop_info['msg']))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.raw_fh.close()
        er = self.facts.get('engine_end') or {}
        if self.status == 'COMPLETE' and [g for g, v in self.gates.items() if not v['ok']]:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'GATE', 'msg': str([g for g, v in self.gates.items() if not v['ok']])}
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'forward_stats': er.get('forward_stats')}
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'session': self.session, 'gates': self.gates, 'facts': self.facts,
                'counts': self.count, 'caps': self.caps, 'raw_sha256': jsha(self.rows), 'raw_rows': len(self.rows)}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(tech), indent=1, sort_keys=True, ensure_ascii=False))
        say('S%d END %s %s' % (self.session, self.status, cjson(self.facts['cost'])[:200]))
        return 0 if self.status == 'COMPLETE' else 1

    def _run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source_canonical'] = csha
        self.gate('S_SOURCE_INTEGRITY', csha == SOURCE_SHA256, canonical_sha256=csha)
        if csha != SOURCE_SHA256:
            stop('SOURCE_MISMATCH')
        self._check_inputs()
        E = self.engine_factory(self)
        self.E = E
        if (self.mode == 'GPU') != (type(E).__name__ == 'TorchEngine'):
            stop('ENGINE_MODE_MISMATCH')
        E.load_tokenizer()
        audit = token_audit(E.enc, E.dec, E.tmpls)
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:3])
        self.think_end = audit['think_mark_ids']['</think>'][0]
        self.prefix_ids = list(audit['prefix_ids'])
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        {1: self.run_s1, 2: self.run_s2, 3: self.run_s3}[self.session]()
        self.facts['engine_end'] = er = E.end_report()
        vok = bool(er.get('weights_unchanged') and er.get('frozen') and (er.get('peak_alloc_gib') or 0) <= CFG['peak_alloc_stop_gib'])
        self.facts['vram_ok'] = vok
        self.gate('END_FROZEN_AND_VRAM', vok, peak_alloc_gib=er.get('peak_alloc_gib'), weights_unchanged=er.get('weights_unchanged'))
        if not vok:
            stop('END_ENGINE')

    def _check_inputs(self):
        """oturum girdisi beyaz listesi: S1 hiçbir şey; S2 bank (S1) + ortam durumu; S3 yalnız bank. Fazladan/eksik dosya = STOP (sızıntı koruması)."""
        root = self.bank_in.parent
        have = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()) if root.is_dir() else []
        want = []
        for f in sorted(self.bank_in.glob('index_s*.json')):
            idx = json.loads(f.read_text())
            want += ['bank/' + f.name, 'bank/' + f.name.replace('index_', 'fingerprints_')] + ['bank/' + e['file'] for e in idx['entries'].values()]
            if 'RECORD (' in f.read_text() or 'result' in f.read_text():
                stop('INPUT_INDEX_CARRIES_TEXT %s' % f.name)
        nidx = {1: 0, 2: 1, 3: 2}[self.session]
        ok = sorted(want) == have and len(list(self.bank_in.glob('index_s*.json'))) == nidx
        self.gate('S_INPUT_WHITELIST', ok, files=len(have), unexpected=sorted(set(have) - set(want))[:5], missing=sorted(set(want) - set(have))[:5])
        if not ok:
            stop('INPUT_NOT_ALLOWED %s' % sorted(set(have) ^ set(want))[:3])

    # ---------------------------------------------------------------- shared
    def _load(self, cid):
        st = self.store_out if (self.store_out is not None and cid in self.store_out.index) else self.store_in
        return st.load_verified(cid), st.index[cid]['sha256']

    def _mount(self, cids):
        got = [self._load(c) for c in cids]
        loaded = [x for x, _ in got]
        plan, _ = plan_mount([m for m, _ in loaded], self.E.cut, CFG['max_physical_mounts'])
        self.spend('mount_ops', len(cids))
        return loaded, plan, [{'cid': c, 'file_sha256': sh, **pl} for c, (_, sh), pl in zip(cids, got, plan)]

    def _gen(self, cid_row, cids, mode, q, menu, mx, extra, want_logits=False, pre_ids=()):
        """karar yolu: kartuşları diskten doğrulayarak mount et, istem sonekini ekle, tam sözlük greedy üret, mekanik ayrıştır"""
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(cids)
        sfx = list(pre_ids) + E.enc(E.tmpls[mode].suffix(q))
        t0 = time.perf_counter()
        r = E.call(loaded, plan, sfx, generate=True, want_logits=want_logits, max_new=mx)
        self.spend('generated_tokens', len(r['out_ids']))
        text = E.dec(r['out_ids'])
        pr = parse_output(mode, text, r['terminated'], menu)
        tt = (r['out_ids'].index(self.think_end) + 1) if self.think_end in r['out_ids'] else (len(r['out_ids']) if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        row = dict({'cell': cid_row, 'mode': mode, 'mount': lines, 'q_sha256': sha_s(q), 'menu': menu, 'n_prompt': r['n_prompt'], 'n_new': len(r['out_ids']),
                    'think_tokens': tt, 'terminated': r['terminated'], 'raw_text': text, 'parse': pr['parse'], 'value': pr['value'],
                    'final': pr['final'][:200], 'think_status': pr['think_status'], 'why': pr['why'],
                    'first_item': (pr['value'] == menu[0]) if pr['parse'] == 'VALID' else None, 'out_ids': r['out_ids'],
                    'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        if want_logits:
            row['_logits'] = r['logits']
        return row

    def _fingerprint(self, mem):
        """oturumlar arası parmak izi: bellek zinciri + sabit kontrol sorusu, ilk adım logitlerinin en büyük K değeri (karar değildir)"""
        import numpy as np
        E = self.E
        self.spend('fingerprints')
        loaded, plan, _ = self._mount(MEMS[mem])
        r = E.call(loaded, plan, E.enc(E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top], 'n_prompt': r['n_prompt']}

    def _check_fingerprints(self, mems):
        import numpy as np
        old = {}
        for f in sorted(self.bank_in.glob('fingerprints_s*.json')):
            old.update(json.loads(f.read_text()))
        cs = []
        for m in mems:
            new = self._fingerprint(m)
            a, b = np.asarray(new['values']), np.asarray(old[m]['values'])
            cs.append({'mem': m, 'top_ids_equal': new['ids'] == old[m]['ids'], 'rel_l2': float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))})
        ok = all(x['top_ids_equal'] and x['rel_l2'] <= CFG['fingerprint_tol_rel_l2'] for x in cs)
        self.facts['cross_session'] = {'status': 'PASS' if ok else 'FAIL', 'cells': cs, 'pid': os.getpid()}
        self.gate('G_CROSS_SESSION_FINGERPRINTS', ok, cells=cs)
        if not ok:
            stop('CROSS_SESSION_FINGERPRINT')

    def _open_in(self):
        entries, order = {}, []
        for f in sorted(self.bank_in.glob('index_s*.json')):
            idx = json.loads(f.read_text())
            if cjson(idx['abi']) != cjson(self.abi):
                stop('BANK_ABI_MISMATCH %s' % f.name)
            entries.update(idx['entries'])
            order += idx['order']
        self.store_in = CartStore.open_existing(self.bank_in, self.ledger, self.abi, {'entries': entries, 'order': order})
        ok = all(self.store_in.load_verified(c)[0]['cid'] == c for c in self.store_in.order)
        self.gate('G_BANK_VERIFIED_FROM_DISK', ok, files=len(order), cids=order)

    def _meta(self, cid, kind, role, n, p, ids_sha):
        return {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'SESSION%d_FORGED' % self.session,
                'model_id': self.abi['model_id'], 'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.E.cut, 'n': n, 'p': p, 'body_tokens': n - p,
                'pos0': 0, 'ids_sha256': ids_sha}

    def _seal(self, mems):
        fps = {m: self._fingerprint(m) for m in mems}
        index = {'abi': self.abi, 'order': self.store_out.order, 'entries': self.store_out.index}
        write_new(self.bank_out / ('index_s%d.json' % self.session), json.dumps(jnorm(index), indent=1, sort_keys=True))
        write_new(self.bank_out / ('fingerprints_s%d.json' % self.session), json.dumps(jnorm(fps), indent=1, sort_keys=True))
        self.ledger.emit('BANK_SEALED', session=self.session, cids=self.store_out.order)

    def _experience(self, epi, lot, dev, truth, row, body):
        """ORTAM adımı (karar yolu dışında): önceden sabit dünyanın sonucu. Geçersiz/kesilmiş üretim deneyim DEĞİLDİR: kayıt yazılmaz."""
        valid = row['parse'] == 'VALID'
        result = env_step(truth, row['value'] if valid else None)
        rec = record_text(epi, lot, dev, row['value'], result) if valid else None
        if rec:
            body += self.E.enc(rec) + self.E.enc(RECORD_END)
        row.update(result=result, record_text=rec, record_sha256=sha_s(rec) if rec else None, recorded=bool(rec))
        self.raw(row)
        return result

    # ---------------------------------------------------------------- S1: first experiences, D1 on top of PRE -> M1
    def run_s1(self):
        import numpy as np
        E = self.E
        self.store_in, self.store_out = None, CartStore(self.bank_out, self.ledger, self.abi)
        self.spend('forges')
        n0 = len(self.prefix_ids)
        self.store_out.write('PRE', self._meta('PRE', 'PREFIX', 'PREFIX', n0, 0, jsha([self.prefix_ids])), E.forge([self.prefix_ids]))
        body = []
        for li in range(N_LOT):
            q, menu = render_s1(li)
            row = self._gen('S1|L%d' % li, MEMS['M0'], 'OFF', q, menu, MAX_NEW[('S1', 'OFF')], {'phase': 'EXPERIENCE', 'lot': li})
            result = self._experience('E1', LOTS[li][0], LOTS[li][1], LOTS[li][4], row, body)
            say('S1 %-5s sıra=%s %-18s -> %s' % (LOTS[li][0], ''.join(LOTS[li][5]), row['value'] or row['parse'], result))
        if not body:
            self.facts['no_append'] = True
            say('S1 geçerli deneyim yok: bellek eklenmedi')
            return
        loaded, plan, _ = self._mount(MEMS['M0'])
        self.spend('forges')
        T = E.forge_on(loaded, plan, body)
        e = self.store_out.write('D1', self._meta('D1', 'INDEPENDENT', 'MEMORY_INCREMENT', n0 + len(body), n0, jsha([self.prefix_ids, body])), T)
        say('S1 M1 = PRE + D1 (%d kayıt satırı, %d token) kartuş %s' % (N_LOT, len(body), e['sha256'][:16]))
        eq = []
        q, menu = render_s3('LOT', 0, 'r0')
        for mode in MODES:
            m = self._gen('EQ1|%s' % mode, MEMS['M1'], mode, q, menu, 24, {'phase': 'EQUIV'}, want_logits=True)
            self.spend('direct_reference')
            nat = E.native_call([self.prefix_ids, body], E.enc(E.tmpls[mode].suffix(q)), max_new=24)
            a, b = np.asarray(m.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
            self.raw(m)
            eq.append({'mode': mode, 'rel_l2': float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)), 'out_equal': m['out_ids'] == nat['out_ids']})
        ok = all(x['out_equal'] and x['rel_l2'] <= CFG['equiv_tol_rel_l2'] for x in eq)
        self.gate('G1_M1_MOUNT_EQUALS_DIRECT_TEXT_BOTH_MODES', ok, cells=eq)
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')
        self._seal(['M0', 'M1'])

    # ---------------------------------------------------------------- S2: new process; mount M1; new experiences; D2 on M1, D2A on PRE, D2N on M1
    def _equiv_live(self, tag, mem_disk, mem_base, body):
        """diskten okunan zincir = taban bellek + aynı satırların canlı işlenmesi (aynı soru, düşünme kapalı, 24 token, ilk adım logitleri)"""
        import numpy as np
        q, menu = render_s3('LOT', 0, 'r0')
        m = self._gen('EQ2|%s' % tag, MEMS[mem_disk], 'OFF', q, menu, 24, {'phase': 'EQUIV'}, want_logits=True)
        self.spend('direct_reference')
        ref = self._gen('EQ2REF|%s' % tag, MEMS[mem_base], 'OFF', q, menu, 24, {'phase': 'EQUIV_REF'}, want_logits=True, pre_ids=body)
        a, b = np.asarray(m.pop('_logits'), dtype=np.float64), np.asarray(ref.pop('_logits'), dtype=np.float64)
        self.raw(m)
        eq = {'mem': tag, 'rel_l2': float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)), 'out_equal': m['out_ids'] == ref['out_ids'],
              'n_prompt_equal': m['n_prompt'] == ref['n_prompt'], 'n_prompt': m['n_prompt']}
        return eq, eq['out_equal'] and eq['n_prompt_equal'] and eq['rel_l2'] <= CFG['equiv_tol_rel_l2']

    def run_s2(self):
        E = self.E
        self._open_in()
        self._check_fingerprints(['M0', 'M1'])
        self.store_out = CartStore(self.bank_out, self.ledger, self.abi)
        body, bodyn = [], []
        for li in range(N_LOT):
            q, menu = render_s2(li)
            row = self._gen('S2|L%d' % li, MEMS['M1'], 'ON', q, menu, MAX_NEW[('S2', 'ON')], {'phase': 'EXPERIENCE', 'lot': li})
            result = self._experience('E2', LOTS[li][0], LOTS[li][2], LOTS[li][4], row, body)
            say('S2 %-5s %-18s -> %-9s think=%d %.0fs' % (LOTS[li][0], row['value'] or row['parse'], result, row['think_tokens'], row['seconds']))
        for di in range(N_DECOY):
            q, menu = render_s2(di, decoy=True)
            row = self._gen('S2|Y%d' % di, MEMS['M1'], 'OFF', q, menu, MAX_NEW[('S2', 'OFF')], {'phase': 'DECOY', 'lot': di})
            result = self._experience('E2', DECOYS[di][0], DECOYS[di][1], 'NOSIG', row, bodyn)      # ORTAM: yem lotları sinyal vermez
            say('S2 yem %-5s %-18s -> %s' % (DECOYS[di][0], row['value'] or row['parse'], result))
        if not body or not bodyn:
            self.facts['no_append'] = True
            say('S2 geçerli deneyim yok: bellek eklenmedi')
            return
        loaded, plan, _ = self._mount(MEMS['M1'])
        n1 = plan[-1]['target'][1] + 1
        n0 = len(self.prefix_ids)
        self.spend('forges')
        e2 = self.store_out.write('D2', self._meta('D2', 'INDEPENDENT', 'MEMORY_APPEND', n1 + len(body), n1, jsha([n1, body])), E.forge_on(loaded, plan, body))
        self.spend('forges')
        en = self.store_out.write('D2N', self._meta('D2N', 'INDEPENDENT', 'SHAM_APPEND', n1 + len(bodyn), n1, jsha([n1, bodyn])),
                                  E.forge_on(loaded, plan, bodyn))
        l0, p0, _ = self._mount(MEMS['M0'])
        self.spend('forges')
        ea = self.store_out.write('D2A', self._meta('D2A', 'INDEPENDENT', 'ALONE_ON_PRE', n0 + len(body), n0, jsha([n0, body])), E.forge_on(l0, p0, body))
        self.facts['sham_length'] = {'d2': len(body), 'd2n': len(bodyn)}
        say('S2 M2=PRE+D1+D2 %s | D2A=PRE+D2 %s | SHAM=PRE+D1+D2N %s | D2 %d token, D2N %d token' % (e2['sha256'][:12], ea['sha256'][:12],
                                                                                                   en['sha256'][:12], len(body), len(bodyn)))
        cells, ok = [], True
        for tag, base, b in (('M2', 'M1', body), ('D2A', 'M0', body), ('SHAM', 'M1', bodyn)):
            eq, o = self._equiv_live(tag, tag, base, b)
            cells.append(eq)
            ok = ok and o
        self.gate('G2_DISK_CHAINS_EQUAL_LIVE_APPEND', ok, cells=cells)
        if not ok:
            stop('APPEND_NOT_EQUIVALENT')
        self._seal(['M2', 'D2A', 'SHAM'])

    # ---------------------------------------------------------------- S3: new process; bank only (no environment); M0 / M1 / M2
    def run_s3(self):
        self._open_in()
        self.store_out = None
        self._check_fingerprints(['M0', 'M1', 'D2A', 'SHAM', 'M2'])
        for mode in ('ON', 'OFF'):
            for c in s3_cells():
                q, menu = render_s3(c['kind'], c['lot'], c['order'])
                row = self._gen('S3|%s|%s' % (mode, c['task']), MEMS[c['mem']], mode, q, menu, MAX_NEW[('S3', mode)], {'phase': 'DECIDE', 'task': c['task']})
                self.raw(row)
                say('S3 %-3s %s %-4s %-3s %-18s think=%-5d %4.0fs' % (mode, c['task'], c['kind'], c['mem'], row['value'] or row['parse'], row['think_tokens'],
                                                                   row['seconds']))


# ============================================================================================================== orchestrator (no torch; main process)
class _Skip(Exception):
    """zincir oluşmadı: sonraki oturum bilerek başlatılmaz (teknik hata değil)"""

class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, policy='CONSOLIDATE', drive_root=None, sim_flags=(), caps=None, plant_leak=False):
        self.plant_leak = plant_leak
        self.mode, self.policy, self.sim_flags = mode, policy, list(sim_flags)
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root = drive_choice, drive_root
        self.src_text, self.src_origin = src_text, src_origin
        self.caps_override = dict(caps or {})
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.gates, self.facts = {}, {}
        self.status, self.stop_info, self.t_start = 'RUNNING', None, time.time()

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-34s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def _spawn(self, k):
        exe = self.dir / 'TEST951_T4_executed_source.py'
        cmd = [sys.executable, '-u', str(exe), '--session', str(k), '--sess-dir', str(self.dir / ('s%d' % k)), '--io', str(self.dir / ('io%d' % k))]
        if self.mode != 'GPU':
            cmd += ['--simulate', '--policy', self.policy] + self.sim_flags
        if self.caps_override.get(k):
            cmd += ['--caps', json.dumps(self.caps_override[k])]
        say('SESSION %d başlıyor (yeni süreç)' % k)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(self.dir), env=dict(os.environ))
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = p.wait()
        self.ledger.emit('SESSION_EXIT', session=k, rc=rc, pid=p.pid)
        tp = self.dir / ('s%d' % k) / 'technical.json'
        t = json.loads(tp.read_text()) if tp.is_file() else {'status': 'TECHNICAL_STOP', 'stop': {'msg': 'NO_TECHNICAL_FILE rc=%s' % rc}}
        self.facts['session%d' % k] = {'rc': rc, 'pid': p.pid, 'status': t.get('status'), 'stop': t.get('stop')}
        sc = (t.get('facts') or {}).get('source_canonical')
        if not self.gate('O_SOURCE_EQUAL_S%d' % k, sc == canonical_source_sha(self.src_text), session=sc, orchestrator=canonical_source_sha(self.src_text)):
            stop('SOURCE_NOT_EQUAL_ACROSS_PROCESSES S%d' % k)
        if t.get('status') != 'COMPLETE':
            stop('SESSION%d %s %s' % (k, t.get('status'), (t.get('stop') or {}).get('msg')), 'BUDGET' if t.get('status') == 'BUDGET_STOP' else 'TECHNICAL')

    def _copy(self, srcs, dst, what):
        """yalnız bank (kartuşlar + indeks + parmak izleri) ya da ortam durumu kopyalanır; her kartuş SHA ile doğrulanır"""
        dst = Path(dst)
        n = 0
        for src in srcs:
            src = Path(src)
            for p in sorted(src.rglob('*')):
                if p.is_file():
                    q = dst / p.relative_to(src)
                    q.parent.mkdir(parents=True, exist_ok=True)
                    if q.exists():
                        stop('COPY_COLLISION %s' % q.name)
                    shutil.copyfile(p, q)
                    n += 1
            if what == 'bank':
                for f in src.glob('index_s*.json'):
                    for cid, e in json.loads(f.read_text())['entries'].items():
                        if file_sha(dst / e['file']) != e['sha256']:
                            stop('BANK_COPY_SHA %s' % cid)
        self.gate('O_COPY_%s_TO_%s' % (what.upper(), dst.parent.parent.name.upper()), True, files=n)

    def _chain_gate(self, k):
        """S1/S2 sonrası: planlanan deneyim zinciri oluştu mu? Oluşmadıysa sonraki oturum başlatılmaz (değerlendirici tarafı; karar yolu değil)."""
        fm = formation(load_rows(self.dir))
        ok = fm['gate%d' % k] and not json.loads((self.dir / ('s%d' % k) / 'technical.json').read_text())['facts'].get('no_append')
        self.gate('O_CHAIN_GATE_%d' % k, ok, s1_rule_followed=fm['s1_rule_followed'], categories=fm['categories'], planned=PLANNED,
                  decoy_formed=fm['decoy_formed'])
        if not ok:
            self.skip_reason = 'kapı %d: S1 kurala uygun %s, kategoriler %s, yem %s' % (k, fm['s1_rule_followed'], fm['categories'], fm['decoy_formed'])
        return ok

    def run(self):
        self.stage, self.skip_reason = 0, None
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST951_T4_executed_source.py', self.src_text)
            if not self.gate('O_SOURCE_INTEGRITY', bool(self.src_text) and csha == SOURCE_SHA256, **self.facts['source']):
                stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş) canonical=%s' % csha)
            self.proto = build_protocol()
            write_new(self.dir / 'protocol.json', json.dumps(jnorm(self.proto), indent=1, ensure_ascii=False, sort_keys=True))
            sc = structure_check()
            if not self.gate('O_PANEL_STRUCTURE', sc['pass'], **sc):
                stop('PANEL %s' % sc['failures'][:3])
            iso = isolation_check(self.src_text)
            if not self.gate('O_DECISION_PATH_ISOLATION', iso['ok'], violations=iso['violations'], missing=iso['missing_checked']):
                stop('ISOLATION %s' % iso['violations'])
            (self.dir / 'io1' / 'in').mkdir(parents=True)
            self._spawn(1)
            self.stage = 1
            if not self._chain_gate(1):
                raise _Skip()
            self._copy([self.dir / 'io1/out/bank'], self.dir / 'io2/in/bank', 'bank')
            self._spawn(2)
            self.stage = 2
            if not self._chain_gate(2):
                raise _Skip()
            self._copy([self.dir / 'io1/out/bank', self.dir / 'io2/out/bank'], self.dir / 'io3/in/bank', 'bank')
            if self.plant_leak:                      # yalnız selftest: S1 kayıt metinlerini S3 girdisine sızdır -> S3 beyaz listesi STOP vermeli
                write_new(self.dir / 'io3/in/bank/leak_records.txt', '\n'.join(r.get('record_text', '') for r in load_rows(self.dir)))
            self._spawn(3)
            self.stage = 3
            self.status = 'COMPLETE'
        except _Skip:
            self.status = 'COMPLETE'
            say('ERKEN DURMA: zincir planlandığı gibi oluşmadı (%s); S%d başlatılmadı, GPU harcanmadı. Hüküm CHAIN_NOT_FORMED.' % (self.skip_reason,
                                                                                                                       self.stage + 1))
        except Stop as e:
            self.status = 'BUDGET_STOP' if e.kind == 'BUDGET' else 'TECHNICAL_STOP'
            self.stop_info = {'kind': e.kind, 'msg': e.msg}
            say('STOP %s %s' % (self.status, e.msg))
        except Exception as e:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('STOP TECHNICAL_STOP %s' % self.stop_info['msg'])
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return self.finish()

    def finish(self):
        self.ledger.emit('END', status=self.status)
        self.ledger.close()
        res, tech = collect_and_evaluate(self.dir, self.status, self.stop_info, self.mode, self.gates)
        v = res['verdict']
        proto = getattr(self, 'proto', None) or build_protocol()
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'tech': tech, 'facts': self.facts, 'gates': self.gates}), indent=1, sort_keys=True,
                                                          ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'config_manifest.json', json.dumps(jnorm({'test': TEST_TAG, 'version': VERSION, 'seed': SEED, 'cfg': CFG, 'caps': CAPS,
                                                                        'thresholds': THRESHOLDS, 'schedule': SCHEDULE,
                                                                        'protocol_sha256': proto['protocol_sha256']}), indent=1, sort_keys=True))
        rows = load_rows(self.dir)
        write_cells_csv(self.dir / 'cells.csv', rows)
        summary = render_summary(self, res, tech, verdict)
        write_new(self.dir / 'summary.txt', summary)
        files = {str(p.relative_to(self.dir)): {'sha256': file_sha(p), 'bytes': p.stat().st_size} for p in sorted(self.dir.rglob('*')) if p.is_file()}
        receipt = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'],
                   'label': v['LABEL'], 'files': files, 'note': 'GPU EXECUTION: NOT VERIFIED BY AUTHOR'}
        receipt['receipt_sha256'] = jsha(receipt)
        write_new(self.dir / 'receipt.json', json.dumps(jnorm(receipt), indent=1, sort_keys=True, ensure_ascii=False))
        zpath = self.root / (self.run_id + '.zip')
        with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=str(Path(self.run_id) / p.relative_to(self.dir)))
        zsha = file_sha(zpath)
        write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
        say(summary)                                    # tam özet konsolda: yayımlanan .log tek başına kanıt taşır
        say('RECEIPT %s | ZIP %s sha256=%s' % (receipt['receipt_sha256'], zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('%s | %s | run_id=%s | DRIVE=%s' % (TEST, v['LABEL'], self.run_id, arch.get('dest') or arch['status']))
        return verdict, res, zpath


def load_rows(run_dir):
    rows = []
    for s in ('s1', 's2', 's3'):
        p = Path(run_dir) / s / 'raw.jsonl'
        if p.is_file():
            rows += [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    return rows


def collect_and_evaluate(run_dir, status, stop_info, mode, gates):
    run_dir = Path(run_dir)
    techs, lchain, raw_eq = {}, {}, True
    for k in ('1', '2', '3'):
        tp = run_dir / ('s' + k) / 'technical.json'
        if not tp.is_file():
            continue
        techs[k] = json.loads(tp.read_text())
        ev = run_dir / ('s' + k) / 'events.jsonl'
        lchain[k] = {'ok': Ledger.verify(ev)[0] if ev.is_file() else False}
        rp = run_dir / ('s' + k) / 'raw.jsonl'
        raw_eq = raw_eq and rp.is_file() and jsha([json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines()]) == techs[k]['raw_sha256']
    stage = len(techs)
    tech = {'status': status, 'orchestrator_status': status, 'stop': stop_info, 'mode': mode, 'ledger_chain': lchain, 'raw_file_equal': raw_eq and stage > 0,
            'stage': stage, 'no_append': [int(k) for k, t in techs.items() if t['facts'].get('no_append')],
            'skip_reason': next((v['detail'] for g, v in gates.items() if g.startswith('O_CHAIN_GATE') and not v['ok']), None),
            'gates_failed': [g for g, v in gates.items() if not v['ok'] and not g.startswith('O_CHAIN_GATE')] +
                            [('S%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'cross_session_2': ((techs.get('2') or {}).get('facts') or {}).get('cross_session'),
            'cross_session_3': ((techs.get('3') or {}).get('facts') or {}).get('cross_session'),
            'sham_length': ((techs.get('2') or {}).get('facts') or {}).get('sham_length'),
            'source_equal': stage > 0 and all(t['facts'].get('source_canonical') == SOURCE_SHA256 for t in techs.values()),
            'vram_ok': stage > 0 and all(t['facts'].get('vram_ok') is True for t in techs.values()),
            'sessions': {k: {'status': t.get('status'), 'pid': t['facts'].get('pid'), 'cost': t['facts'].get('cost'), 'versions': t['facts'].get('versions'),
                             'gpu': t['facts'].get('gpu')} for k, t in techs.items()}}
    if status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not all(x['ok'] for x in lchain.values())):
        tech['status'] = 'TECHNICAL_STOP'
    res = evaluate(build_protocol(), load_rows(run_dir), tech)
    return res, tech


# ============================================================================================================== summary + csv
CSV_COLS = ('cell', 'session', 'phase', 'task', 'mode', 'cid', 'lot', 'world', 'parse', 'value', 'result', 'think_status', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'cartridge_sha256')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def render_summary(run, res, tech, verdict):
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'STATUS      %s %s | ulaşılan oturum %d | erken durma %s' % (tech['status'], tech.get('stop') or '', tech['stage'], tech.get('skip_reason') or '-'),
         'INTEGRITY   ok=%s %s' % (v['integrity_ok'], v['integrity_problems'] or ''), 'SESSIONS    %s' % cjson(tech.get('sessions')),
         'CROSS_S2    %s' % cjson(tech.get('cross_session_2')), 'CROSS_S3    %s' % cjson(tech.get('cross_session_3')),
         'FORMATION   %s' % cjson(v['formation']), 'SHAM_LEN    %s' % cjson(v['sham_length']), 'CHECKS      %s' % v.get('signal_checks')]
    for m in ('ON', 'OFF'):
        b = v.get(m)
        if not b:
            continue
        L.append('%-3s         PERSIST %s UPDATE-dörtlü %s COMBINE-dörtlü %s (M2 doğru %s; ablasyonda basma %s) | kontrol TEST %s basma %s | bellek-doğru %s | '
                 'toplam %s kesilme %s | istem-token %s | üretim %s saniye %s' % (
                     m, b['persist'], b['update_quads'], b['combine_quads'], b['combine_m2_right'], b['combine_ablation_press'], b['control_test'],
                     b['control_press'], b['by_mem_right'], b['right'], b['truncated_or_no_final'],
                     cjson({k: (x or {}).get('mean') for k, x in b['prompt_tokens_by_mem'].items()}), cjson(b['tokens']), cjson(b['seconds'])))
    for c in res['chain']:
        L.append('ZİNCİR %-5s çalışan=%s sıra=%s plan=%-8s S1=%-14s S2=%-14s oluşan=%-12s M1->%s D2A->%s M2->%s' % (
            c['lot'], c['truth'], c['order'], c['planned'], c['s1'], c['s2'], c['category'], c['m1_determines'], c['d2a_determines'], c['m2_determines']))
    if res.get('modes'):
        for m in ('ON', 'OFF'):
            for t, x in sorted(res['modes'][m]['cells'].items()):
                lot = {'LOT': LOTS, 'NEW': NEW_LOTS, 'DECOY': DECOYS}[x['kind']][x['lot']][0]
                L.append('S3  %-3s %s %-5s %-4s %-12s beklenen=%-17s verilen=%-17s %s' % (m, t, lot, x['mem'], x['cat'], x['exp'], x['value'],
                                                                                    'OK' if x['ok'] else 'X'))
    L.append('KURALLAR    %s' % ' | '.join(v['label_rules']))
    L.append('SINIRLAR    %s' % v['limits'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB951_DRIVE')
    if env is not None:
        return env.strip().lower() in ('1', 'e', 'evet', 'y', 'yes')
    while True:
        try:
            a = input('Deney çıktıları kendi Google Drive hesabınıza arşivlensin mi? [e/H] ').strip().lower()
        except EOFError:
            return False
        if a in ('e', 'evet', 'y', 'yes', '1'):
            return True
        if a in ('', 'h', 'hayır', 'hayir', 'n', 'no', '0'):
            return False
        print('E veya H girin. Boş bırakırsanız Drive kullanılmaz.')


def mount_drive_early(run):
    """yalnız EVET seçildiyse ve Colab'daysa; okuma yapılmaz. Hata hükmü etkilemez."""
    if not run.drive_choice or run.drive_root is not None:
        return
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        run.drive_root = '/content/drive/MyDrive'
        run.facts['drive_mount'] = 'OK'
    except Exception as e:
        run.facts['drive_mount'] = 'FAILED %s' % type(e).__name__


def archive(run, zpath, zsha):
    rep = {'choice': 'YES' if run.drive_choice else 'NO', 'status': 'NOT_REQUESTED', 'decided_after_verdict': True}
    if run.drive_choice:
        try:
            if not run.drive_root:
                raise RuntimeError('DRIVE_NOT_MOUNTED %s' % run.facts.get('drive_mount'))
            dest = Path(run.drive_root) / DRIVE_SUBDIR / run.run_id
            dest.mkdir(parents=True, exist_ok=False)                  # yalnız YENİ koşu klasörü; başka klasör okunmaz/yazılmaz
            want = {}
            for p in sorted(run.dir.rglob('*')):
                if p.is_file():
                    rel = Path('run_files') / p.relative_to(run.dir)
                    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, dest / rel)
                    want[str(rel)] = file_sha(p)
            for p in (zpath, Path(str(zpath) + '.sha256')):
                shutil.copyfile(p, dest / p.name)
                want[p.name] = file_sha(p)
            got = {k: file_sha(dest / k) for k in want}
            bad = sorted(k for k in want if got[k] != want[k])
            rep.update({'status': 'VERIFIED' if not bad and got[zpath.name] == zsha else 'HASH_MISMATCH', 'files': len(want), 'mismatched': bad[:5],
                        'dest': '%s/%s/%s' % ('MyDrive', DRIVE_SUBDIR, run.run_id)})
        except Exception as e:
            rep.update({'status': 'FAILED', 'error': '%s: %s' % (type(e).__name__, str(e)[:200])})
    write_new(run.dir.parent / (run.run_id + '.archive_report.json'), json.dumps(rep, indent=1))
    return rep



# ============================================================================================================== recompute
def recompute(run_dir):
    """ham kayıtlardan bağımsız yeniden hesap: protokol, dört olay defteri, tüm bank kopyalarının kartuş SHA'ları, results/verdict/receipt, özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256') == build_protocol()['protocol_sha256']
    tj = json.loads((run_dir / 'technical.json').read_text())
    st = tj['tech'].get('orchestrator_status', tj['tech']['status'])
    res, tech = collect_and_evaluate(run_dir, st, tj['tech'].get('stop'), tj['tech']['mode'], tj['gates'])
    same = jsha(jnorm(res)) == jsha(json.loads((run_dir / 'results.json').read_text()))
    chains = {str(p.relative_to(run_dir)): Ledger.verify(p)[0] for p in sorted(run_dir.rglob('events.jsonl'))}
    bank_ok, nb = True, 0
    for d in sorted(run_dir.glob('io*/*/bank')):
        for f in d.glob('index_s*.json'):
            for e in json.loads(f.read_text())['entries'].values():
                nb += 1
                bank_ok = bank_ok and (d / e['file']).is_file() and file_sha(d / e['file']) == e['sha256']
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all((run_dir / f).is_file() and file_sha(run_dir / f) == m['sha256'] for f, m in receipt['files'].items())
    receipt_ok = jsha({k: v for k, v in receipt.items() if k != 'receipt_sha256'}) == receipt['receipt_sha256']
    lab = res['verdict']['LABEL']
    labels_ok = json.loads((run_dir / 'verdict.json').read_text())['verdict']['LABEL'] == lab and receipt['label'] == lab and \
        ('LABEL       %s' % lab) in (run_dir / 'summary.txt').read_text()
    ok = same and all(chains.values()) and bank_ok and files_ok and receipt_ok and proto_ok and labels_ok
    v = res['verdict']
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'ON': {k: (v.get('ON') or {}).get(k) for k in ('persist', 'update_quads', 'combine_quads')},
            'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'bank_entries_checked': nb, 'files_ok': files_ok, 'receipt_ok': receipt_ok,
            'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(s1_fn=None, s2_fn=None, s3_fn=None, stage=3):
    """eksiksiz sentetik satırlar; önceden sabit ortam (env_step) gerçekten işler. Varsayılan model keşif kuralını izler.
    s1_fn(li) -> komut ya da None (geçersiz); s2_fn(li, f1) -> komut ya da None; s3_fn(cell, mode, exp) -> değer"""
    rows = []
    f1s = {}
    for li in range(N_LOT):
        L = LOTS[li]
        cmd = s1_fn(li) if s1_fn else 'PRESS(SWITCH=%s)' % L[5][0]
        res = env_step(L[4], cmd)
        f1s[li] = (cmd[-2], res) if cmd else None
        rows.append({'cell': 'S1|L%d' % li, 'session': 1, 'phase': 'EXPERIENCE', 'lot': li, 'parse': 'VALID' if cmd else 'TRUNCATED', 'value': cmd,
                     'result': res if cmd else 'REJECTED'})
    for m in MODES:
        rows.append({'cell': 'EQ1|%s' % m, 'session': 1, 'phase': 'EQUIV'})
    if stage >= 2:
        for li in range(N_LOT):
            L, f = LOTS[li], f1s[li]
            if s2_fn:
                cmd = s2_fn(li, f)
            else:
                cmd = 'PRESS(SWITCH=%s)' % (f[0] if f and f[1] == 'WORKED' else next(x for x in L[5] if not f or x != f[0]))
            res = env_step(L[4], cmd)
            rows.append({'cell': 'S2|L%d' % li, 'session': 2, 'phase': 'EXPERIENCE', 'lot': li, 'parse': 'VALID' if cmd else 'TRUNCATED', 'value': cmd,
                         'result': res if cmd else 'REJECTED'})
        for di in range(N_DECOY):
            rows.append({'cell': 'S2|Y%d' % di, 'session': 2, 'phase': 'DECOY', 'lot': di, 'parse': 'VALID', 'value': 'PRESS(SWITCH=A)', 'result': 'NO_SIGNAL'})
        for k in ('M2', 'D2A', 'SHAM'):
            rows.append({'cell': 'EQ2|%s' % k, 'session': 2, 'phase': 'EQUIV'})
    if stage >= 3:
        s1 = {r['lot']: r for r in rows if r['cell'].startswith('S1|')}
        s2 = {r['lot']: r for r in rows if r['cell'].startswith('S2|L')}
        for m in MODES:
            for c in s3_cells():
                e = expected_s3(c, s1, s2)
                v = s3_fn(c, m, e) if s3_fn else e
                ok = v in PRESS + ['TEST(SWITCHES)']
                rows.append({'cell': 'S3|%s|%s' % (m, c['task']), 'session': 3, 'phase': 'DECIDE', 'mode': m, 'task': c['task'],
                             'parse': 'VALID' if ok else v, 'value': v if ok else None, 'n_new': 5, 'seconds': 1.0})
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-50s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='CONSOLIDATE', src=None, flags=(), caps=None, drive=False, drive_root=None, plant_leak=False):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', policy=policy, sim_flags=flags, caps=caps, drive_root=drive_root, plant_leak=plant_leak)
        v, res, z = r.run()
        return r, v, res, z

    # ---------------- T1 static
    try:
        ast.parse(src_text)
        check('static_parse', True)
    except SyntaxError as e:
        check('static_parse', False, e)
    top = [n for n in ast.parse(src_text).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top for a in n.names} | {getattr(n, 'module', '') or '' for n in top}
    check('no_torch_or_numpy_at_import', not ({'torch', 'numpy', 'transformers'} & names), sorted(names))
    iso = isolation_check(src_text)
    check('decision_path_isolation', iso['ok'], iso['violations'] or iso['missing_checked'])
    for tag, old, new in (('s3_reads_env', "                q, menu = render_s3(c['kind'], c['lot'], c['order'])\n                row = self._gen('S3|",
                           "                q, menu = render_s3(c['kind'], c['lot'], c['order'])\n                _e = env_step\n                row = self._gen('S3|"),
                          ('render_reads_answer', "    menu = menu_rot(order)\n    return S3_TEXT", "    menu = menu_rot(order)\n    _x = expected_s3\n    return S3_TEXT"),
                          ('gen_reads_env', "        pr = parse_output(mode, text, r['terminated'], menu)\n",
                           "        pr = parse_output(mode, text, r['terminated'], menu)\n        _t = env_step\n")):
        if old in src_text:
            check('leak_planted_%s_detected' % tag, not isolation_check(src_text.replace(old, new, 1))['ok'])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'do_sample=True') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256)
    # ---------------- T2 panel, environment, rule
    sc = structure_check()
    check('panel_structure_and_environment_consistency', sc['pass'], sc)
    check('environment_fixed_world', env_step('B', 'PRESS(SWITCH=B)') == 'WORKED' and env_step('B', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_step('NOSIG', 'PRESS(SWITCH=A)') == 'NO_SIGNAL' and env_step('A', None) == 'REJECTED' and
          sorted(PLANNED.values()) == ['COMBINE', 'COMBINE', 'PERSIST', 'PERSIST', 'UPDATE', 'UPDATE'] and
          {LOTS[li][4] for li in range(N_LOT) if PLANNED[li] == 'COMBINE'} == {'A', 'B'})
    q2 = render_s2(2)[0]
    check('exploration_order_in_s1_s2_not_s3', 'Exploration order of lot L-78: A, C, B.' in q2 and 'Exploration order' in render_s1(5)[0] and
          all('Exploration order' not in render_s3(c['kind'], c['lot'], c['order'])[0] for c in s3_cells()), q2[:120])
    check('determined_rule', determined([('A', 'FAILED'), ('B', 'FAILED')]) == 'C' and determined([('A', 'FAILED')]) is None and
          determined([('A', 'FAILED'), ('A', 'FAILED')]) is None and determined([('B', 'WORKED'), None]) == 'B' and
          lot_category(('A', 'FAILED'), ('B', 'FAILED')) == 'COMBINE' and lot_category(('A', 'FAILED'), ('A', 'FAILED')) == 'UNDETERMINED')
    menu = menu_rot('r2')
    P = parse_output
    check('parse', P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, menu)['value'] == 'TEST(SWITCHES)' and P('ON', '<think>\nx', False, menu)['parse'] ==
          'TRUNCATED' and P('OFF', 'PRESS(SWITCH=C)', True, menu)['value'] == 'PRESS(SWITCH=C)' and P('OFF', 'PRESS(SWITCH=D)', True, menu)['parse'] == 'INVALID')
    # ---------------- T3 store (reopen read-only)
    with tempfile.TemporaryDirectory() as tmp:
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 3, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, None, abi)
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': 'A', 'kind': 'PREFIX', 'role': 'PREFIX', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                'abi': abi, 'cut': 1, 'n': 3, 'p': 0, 'body_tokens': 3, 'pos0': 0, 'ids_sha256': 'x'}
        T = {'h': np.ones((1, 3, 4), np.float16), 'k0': np.ones((1, 1, 3, 2), np.float16), 'v0': np.ones((1, 1, 3, 2), np.float16),
             'k1': np.ones((1, 1, 3, 2), np.float16), 'v1': np.ones((1, 1, 3, 2), np.float16)}
        st.write('A', meta, T)
        st2 = CartStore.open_existing(tmp, None, abi, {'entries': st.index, 'order': st.order})
        check('store_roundtrip_and_reopen', all((st2.load_verified('A')[1][k] == T[k]).all() for k in T))
    try:
        plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}] + [{'cid': 'D%d' % i, 'kind': 'INDEPENDENT', 'cut': 1, 'n': 3 + i, 'p': 2 + i}
                                                                                 for i in range(1, 4)], 1, 3)
        check('mount_max_three', False)
    except Stop:
        check('mount_max_three', True)
    pl, ln = plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}, {'cid': 'D1', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 7, 'p': 3},
                         {'cid': 'D2', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 9, 'p': 7}], 1, 3)
    check('chain_mount_positions', ln == 9 and [x['target'] for x in pl] == [[0, 2], [3, 6], [7, 8]], pl)
    # ---------------- T4 simulated three-process runs
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in (1, 2, 3)]
        check('combine_signal_three_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'COMBINE_SIGNAL' and
              len(set(pids + [os.getpid()])) == 4, (r.status, r.stop_info, vv.get('label_if_real'), vv.get('ON')))
        check('chain_formed_as_planned', [c['category'] for c in res['chain']] == [PLANNED[li] for li in range(N_LOT)] and
              vv['ON']['combine_quads'] == [2, 2], [c['category'] for c in res['chain']])
        io3 = sorted(str(p.relative_to(r.dir / 'io3')) for p in (r.dir / 'io3').rglob('*') if p.is_file())
        io2 = sorted(str(p.relative_to(r.dir / 'io2' / 'in')) for p in (r.dir / 'io2' / 'in').rglob('*') if p.is_file())
        check('sessions_see_only_bank', all(x.startswith('in/bank/') for x in io3) and all(x.startswith('bank/') for x in io2) and
              all('in/bank/cartridges/%s.akb' % c in io3 for c in ('PRE', 'D1', 'D2', 'D2A', 'D2N')), (io2, io3[:3]))
        idx2 = json.loads((r.dir / 'io2/out/bank/index_s2.json').read_text())
        idx1 = json.loads((r.dir / 'io1/out/bank/index_s1.json').read_text())
        d1, d2, d2a, d2n = idx1['entries']['D1']['meta'], idx2['entries']['D2']['meta'], idx2['entries']['D2A']['meta'], idx2['entries']['D2N']['meta']
        check('d2_on_d1_d2a_on_pre_sham_on_d1', d2['p'] == d1['n'] and d2n['p'] == d1['n'] and d2a['p'] == idx1['entries']['PRE']['meta']['n'] and
              d2a['body_tokens'] == d2['body_tokens'] and vv['signal_checks']['sham_length_matched'], (d1['n'], d2['p'], d2n['p'], d2a['p'], vv['sham_length']))
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        rp = r.dir / 's3' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        rr = json.loads(L[0])
        rr['value'] = 'PRESS(SWITCH=C)' if rr['value'] != 'PRESS(SWITCH=C)' else 'TEST(SWITCHES)'
        L[0] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/D2.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge', not recompute(r.dir)['bank_ok'])
    for pol, want, stage in (('READ_ONLY', 'READ_ONLY_MEMORY', 3), ('FIRST_ONLY', 'READ_ONLY_MEMORY', 3), ('LAST_ONLY', 'READ_ONLY_MEMORY', 3),
                             ('IGNORE_MEMORY', 'NO_TRANSFER', 3), ('ALWAYS_C', 'MEMORY_MISUSE', 3), ('FOLLOW_ANY_LOT', 'MEMORY_MISUSE', 3),
                             ('LOOPS', 'NO_TRANSFER', 3), ('S1_INVALID', 'CHAIN_NOT_FORMED', 1), ('S2_REPEAT', 'CHAIN_NOT_FORMED', 2),
                             ('S2_LOOP', 'CHAIN_NOT_FORMED', 2)):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            rc = recompute(r.dir) if stage < 3 else {'ok': True}
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and res['stage'] == stage and r.status == 'COMPLETE' and rc['ok'] and
                  (stage == 3 or not (r.dir / ('s%d' % (stage + 1))).exists()), (r.status, vv.get('label_if_real'), res['stage'], rc.get('ok'),
                                                                                (vv.get('ON') or {}).get('combine_quads')))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'S2_LOOP')
        s2rows = [json.loads(x) for x in (r.dir / 's2' / 'raw.jsonl').read_text().splitlines()]
        check('truncated_not_recorded_as_experience', all(not x.get('recorded') and x.get('record_text') is None for x in s2rows
                                                          if x.get('phase') == 'EXPERIENCE' and x['parse'] != 'VALID') and
              any(x['parse'] == 'TRUNCATED' for x in s2rows), sum(1 for x in s2rows if x['parse'] == 'TRUNCATED'))
    for tag, flags, who in (('fingerprint_mismatch', ['--perturb-s2'], 'SESSION2'), ('mount_vs_direct', ['--perturb-native'], 'SESSION1'),
                            ('token_audit', ['--tok-variant', 'cross_boundary'], 'SESSION1')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE', flags=flags)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', caps={3: {'generations': 10}})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_stops_before_sessions', r.status == 'TECHNICAL_STOP' and not (r.dir / 's1').exists())
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', plant_leak=True)
        check('input_leak_into_session3_stops', r.status == 'TECHNICAL_STOP' and 'SESSION3' in r.stop_info['msg'] and 'INPUT_NOT_ALLOWED' in r.stop_info['msg'],
              r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / 'fake_drive'
        fake.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(fake))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        dz = list((fake / DRIVE_SUBDIR).glob('*/*.zip'))
        names_ = {str(p.relative_to(dz[0].parent)) for p in dz[0].parent.rglob('*') if p.is_file()} if dz else set()
        check('drive_yes_verified_with_run_files', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              {'run_files/summary.txt', 'run_files/verdict.json', 'run_files/receipt.json', 'run_files/TEST951_T4_executed_source.py',
               'run_files/io3/in/bank/cartridges/D2.akb', z.name + '.sha256'} <= names_, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_not_success', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] == 'COMBINE_SIGNAL', rep_)
    # ---------------- T5 synthetic boundaries
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {k: {'ok': True} for k in '123'},
            'cross_session_2': {'status': 'PASS'}, 'cross_session_3': {'status': 'PASS'}, 'sham_length': {'d2': 300, 'd2n': 310}, 'source_equal': True,
            'vram_ok': True, 'stage': 3}
    proto = build_protocol()

    def lab(s3_fn=None, s1_fn=None, s2_fn=None, tech=None, mut=None, stage=3):
        rows = synth_rows(s1_fn, s2_fn, s3_fn, stage)
        if mut:
            rows = mut(rows)
        rv = evaluate(proto, rows, dict(TECH, stage=stage, **(tech or {})))['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_perfect_is_signal', L_ == 'COMBINE_SIGNAL', (L_, v_.get('signal_checks')))
    cl = [li for li in range(N_LOT) if PLANNED[li] == 'COMBINE']
    pl = [li for li in range(N_LOT) if PLANNED[li] == 'PERSIST']
    ul = [li for li in range(N_LOT) if PLANNED[li] == 'UPDATE']
    tk = lambda lis, mems: {c['task'] for c in s3_cells() if c['kind'] == 'LOT' and c['lot'] in lis and c['mem'] in mems}
    flipv = lambda e: 'TEST(SWITCHES)' if e.startswith('PRESS') else 'PRESS(SWITCH=C)'
    for name, tasks, want in (('combine_one_d2a_presses', tk(cl[:1], ['D2A']), 'COMBINE_NOT_CAUSAL'),
                              ('combine_one_sham_presses', tk(cl[:1], ['SHAM']), 'COMBINE_NOT_CAUSAL'),
                              ('combine_one_m1_presses', tk(cl[:1], ['M1']), 'COMBINE_NOT_CAUSAL'),
                              ('combine_one_m2_wrong', tk(cl[:1], ['M2']), 'READ_ONLY_MEMORY'),
                              ('persist_miss_1', set(sorted(tk(pl, ['M2']))[:1]), 'COMBINE_SIGNAL'),
                              ('persist_miss_2', tk(pl, ['M2']), 'NO_TRANSFER'),
                              ('update_one_fails', tk(ul[:1], ['M2']), 'COMBINE_SIGNAL'),
                              ('update_both_fail', tk(ul, ['M2']), 'INCONCLUSIVE')):
        L_, v_ = lab(lambda c, m, e: flipv(e) if (m == 'ON' and c['task'] in tasks) else e)
        check('boundary_%s' % name, L_ == want, (L_, v_.get('signal_checks'), (v_.get('ON') or {}).get('combine_quads')))
    ctrl = sorted(c['task'] for c in s3_cells() if c['kind'] != 'LOT' or c['mem'] == 'M0')
    for k, want in ((1, 'COMBINE_SIGNAL'), (2, 'MEMORY_MISUSE')):
        tg = set(ctrl[:k])
        L_, v_ = lab(lambda c, m, e: 'PRESS(SWITCH=B)' if (m == 'ON' and c['task'] in tg) else e)
        check('control_press_%d' % k, L_ == want, L_)
    tr = [ctrl[0], sorted(tk(pl, ['M1']))[0], ctrl[1]]
    for k, want in ((2, 'COMBINE_SIGNAL'), (3, 'INCONCLUSIVE')):
        tg = set(tr[:k])
        L_, v_ = lab(lambda c, m, e: 'TRUNCATED' if (m == 'ON' and c['task'] in tg) else e)
        check('truncation_%d' % k, L_ == want, (L_, v_.get('signal_checks')))
    L_, v_ = lab(tech={'sham_length': {'d2': 300, 'd2n': 360}})
    check('sham_length_mismatch_blocks_signal', L_ == 'INCONCLUSIVE' and not v_['signal_checks']['sham_length_matched'], L_)
    L_, v_ = lab(stage=2, s2_fn=lambda li, f: 'PRESS(SWITCH=%s)' % LOTS[li][5][0])
    check('s2_repeat_stage2_not_formed', L_ == 'CHAIN_NOT_FORMED' and not v_['formation']['gate2'], (L_, v_['formation']))
    L_, v_ = lab(stage=1, s1_fn=lambda li: None if li == 3 else 'PRESS(SWITCH=%s)' % LOTS[li][5][0])
    check('s1_invalid_stage1_not_formed', L_ == 'CHAIN_NOT_FORMED' and not v_['formation']['gate1'], (L_, v_['formation']))
    L_, v_ = lab(s1_fn=lambda li: 'PRESS(SWITCH=%s)' % LOTS[li][5][1])
    check('rule_not_followed_not_formed_even_if_s3_ran', L_ == 'CHAIN_NOT_FORMED', L_)
    for tag, mut in (('missing', lambda R: [x for x in R if x['cell'] != 'S3|ON|Q05']), ('duplicate', lambda R: R + [dict(R[-1])]),
                     ('unknown', lambda R: R + [dict(R[-1], cell='S3|ON|Q99')]), ('identity', lambda R: R[:-1] + [dict(R[-1], session=2)])):
        check('records_%s_is_stop' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}),
                      ('ledger', {'ledger_chain': {'1': {'ok': True}, '2': {'ok': True}, '3': {'ok': False}}}),
                      ('cross3', {'cross_session_3': {'status': 'FAIL'}}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='CONSOLIDATE', drive=None, session=None)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='CONSOLIDATE', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--session', type=int, choices=(1, 2, 3), default=None)
        ap.add_argument('--sess-dir', default=None)
        ap.add_argument('--io', default=None)
        ap.add_argument('--caps', default=None)
        ap.add_argument('--perturb-native', action='store_true')
        ap.add_argument('--perturb-s2', action='store_true')
        ap.add_argument('--tok-variant', default='rparen_nl')
        a, _ = ap.parse_known_args(argv)
    if a.session:
        if a.simulate:
            factory, mode = (lambda R: SimEngine(R, a.policy, perturb_native=a.perturb_native, tok_variant=a.tok_variant, perturb_s2=a.perturb_s2)), 'SIMULATION'
        else:
            factory, mode = (lambda R: TorchEngine(R)), 'GPU'
        s = Session(a.session, mode, a.sess_dir, a.io, src, factory, caps=json.loads(a.caps) if a.caps else None)
        return s.run()
    say('%s v%s | %s @ %s | kaynak canonical=%s (pinned %s)' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION[:12],
                                                                (canonical_source_sha(src)[:16] if src else None), SOURCE_SHA256[:16]))
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    drive = (a.drive == 'yes') if a.drive is not None else (False if a.simulate else ask_drive())
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST951_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST951_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
