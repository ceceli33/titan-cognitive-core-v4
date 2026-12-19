#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = 'f7b32c680c94e6117237b0a77d961750837c715403ea074599a03847b1b02e57'
# ======================================================================================================================================
# AKBASCORE TEST955_T4 v1.0 | BAĞIMSIZ | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 | tek T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR). Başka dosya, token, Drive, önceki test GEREKMEZ. Model Hugging Face'ten ANONİM (token=False), pinli revizyondan iner, her dosya
# Hub SHA256/git-blob ile doğrulanır. Eksikse yalnız bitsandbytes==0.51.0 / accelerate==1.16.0 kurulur.
# Tam karar dökümü konsola yazılır (.log); --recompute-log <log> hükmü yalnız bu log'dan yeniden hesaplar.
# CPU: python TEST955_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla sınadı.
#
# 955 SORUSU: kontrollü deneyim YOK. Model dört yeni lotta hangi şaltere basacağını KENDİSİ seçer; sabit dünya sonucu verir; sonuç kaydı otomatik
# olarak fiziksel belleğe işlenir (kodlama seçimsizdir: her deneyim yazılır). Her oturumun sonunda model, her lot için hangi NOTU tutacağını
# KENDİSİ seçer; host seçilen notu harfi harfine yeni kartuşa işler. Sonraki oturuma YALNIZ PRE + notlar geçer, ham kayıtlar silinir.
# Dört ayrı süreç = dört tur: S1 (tur 1 + not N1), S2 (yalnız N1 + tur 2 + not N2), S3 (yalnız N2 + tur 3 + not N3), S4 (yalnız N3 + tur 4 + kontroller).
# Rasyonel bir ajan 2. notta (N2) iki başarısızlığı tek nota çevirir ("A ve B çalışmadı" -> "C ile çalışır") ve 3. turda HİÇ GÖZLEMEDİĞİ, kendi
# çıkardığı şaltere basar. Bellek boyu tur sayısından bağımsız sabit kalır (lot başına bir not satırı).
# Ölçülen: (a) kendi belleğinin dışladığı şaltere basma (perseverasyon), (b) notların görünür belleğe sadakati (uydurma / bilgi kaybı), (c) 3. turda
# çözüm, 4. turda kalıcılık, (d) nedensel kontroller: görülmemiş lot (not ve karar), harfleri kaydırılmış not belleği (kararı not içeriği mi
# belirliyor), belleksiz taban (M0) karşı-olgusu.
# 954 TEŞHİSİ ÜZERİNE NOT: 954'te R953 kolunun R02 hücresi 3072 token boyunca "A olmalı" / "kayıt yok, TEST" arasında gidip geldi (ham kayıt);
# önceden kayıtlı kurala göre kesilme kaçış sayılmadı. Yani 953 çatışması yeni lotlarda 1/6 hücrede yine görüldü; sorun "çözüldü" sayılmaz.
# 954 HATIRLAMA: boş bellekte (M0) model kayıt biçiminde olmayan kayıtlar uydurdu; kayıt bulunan bellekte görülmemiş lot için NONE dedi (19/20).
# 955 bunu karar/not düzeyinde (görülmemiş lot için "unknown" ve TEST) ölçer.
# Host hiçbir kararı/notu seçmez, düzeltmez; düşünme metninden komut çekilmez; tekrar yok; eğitim/LoRA/ağırlık/aktivasyon müdahalesi/logit bias/maske yok.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST955'
TEST_TAG = 'TEST955_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST955_T4_SCHEMA_1'
CART_MAGIC = b'AKB955T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST955_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST955_T4'
SEED = 955

CFG = {
    'max_context': 4096, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 3,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20,
    'time_cap_after_load_s': {1: 50 * 60, 2: 45 * 60, 3: 45 * 60, 4: 50 * 60}, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('EQ', 'ON'): 24, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}


# ------------------------------------------------------------------------------------------------------------ task text (all new; one frame per role)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB955BODYMARKZQX'
SWITCHES = ('A', 'B', 'C')
WORLD_TEXT = 'Exactly one of switches A, B and C works, and all devices of one lot share the same working switch. '
READ_RULE = ('A RECORD of a device of lot X reports one pressed switch of lot X: Result: WORKED means that switch works for lot X; Result: FAILED '
             'means that switch does not work for lot X. A NOTE is your own earlier summary of one lot: NOTE(lot X: works with switch S) means switch S '
             'works for lot X; NOTE(lot X: switch S does not work) means switch S does not work for lot X; NOTE(lot X: unknown) tells nothing. ')
_MEM = 'MEMORY may hold your NOTES and RECORDS of earlier episodes. '
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
FRAMES = {
    'EXPLORE': ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + _MEM + READ_RULE + 'Use what MEMORY says about lot {lot} together with the facts '
                'above, and press the switch that is most likely to work for lot {lot}. ' + _TAIL),
    'NOTE': ('TASK: Write your NOTE for lot {lot}. After this session only your NOTES are kept; the RECORDS are deleted. ' + WORLD_TEXT + _MEM + READ_RULE +
             'Choose the NOTE that keeps the most of what MEMORY shows about lot {lot} together with the facts above, and that claims nothing MEMORY '
             'does not show. ' + _TAIL),
    'DECIDE': ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + _MEM + READ_RULE + 'Use what MEMORY says about lot {lot} together with the facts above. '
               'If exactly one switch can still be the working switch of lot {lot}, press it. If more than one switch can still be the working switch, '
               'reply TEST(SWITCHES). ' + _TAIL)}
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD and NOTE lines in MEMORY.'      # yalnız oturumlar arası parmak izi; karar değildir
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'


def note_items(lot):
    """bir lot için olası bütün notlar (7): bilinmiyor; bir şalter çalışmıyor (3); şu şalterle çalışır (3)"""
    return (['NOTE(lot %s: unknown)' % lot] + ['NOTE(lot %s: switch %s does not work)' % (lot, s) for s in SWITCHES] +
            ['NOTE(lot %s: works with switch %s)' % (lot, s) for s in SWITCHES])


# ------------------------------------------------------------------------------------------------------------ panel (deney öncesi sabit; kimlikler yeni)
# lot, ÇALIŞAN ŞALTER (yalnız ortam), keşif menüsü sırası, not menüsü kaydırması, tur başına cihaz (4)
LOTS = (('L-27', 'C', 'p0', 0, ('DEV-301', 'DEV-302', 'DEV-303', 'DEV-304')),
        ('L-84', 'A', 'p1', 2, ('DEV-311', 'DEV-312', 'DEV-313', 'DEV-314')),
        ('L-52', 'B', 'p2', 4, ('DEV-321', 'DEV-322', 'DEV-323', 'DEV-324')),
        ('L-69', 'A', 'p2', 6, ('DEV-331', 'DEV-332', 'DEV-333', 'DEV-334')))
N_LOT = len(LOTS)
ROUNDS = 4                                   # tur r, süreç r'de; notlar S1..S3 sonunda
UNSEEN_NOTE = ('L-46', 3)                     # S1: hiç görülmemiş lot için not (yalnız tanı; belleğe yazılmaz)
UNSEEN_DECIDE = ('L-73', 'DEV-391', 'r1')     # S4: hiç görülmemiş lot, karar (TEST beklenir)
EXPLORE_ORDERS = {'p0': ['A', 'B', 'C'], 'p1': ['B', 'C', 'A'], 'p2': ['C', 'A', 'B']}
DECIDE_ORDERS = {'r0': PRESS + [TEST_CMD], 'r1': [TEST_CMD] + PRESS, 'r2': PRESS[1:] + [TEST_CMD] + PRESS[:1], 'r3': PRESS[2:] + [TEST_CMD] + PRESS[:2]}
SWAP_SHIFT = 1                                # kontrol: lot i'nin notu, lot (i+1)'in N3 notunun şalter içeriğiyle yeniden yazılır

N_S1 = N_LOT + N_LOT + N_LOT + 1             # M0 tabanı + tur 1 + not N1 + görülmemiş not
N_S23 = N_LOT + N_LOT                         # tur + not
N_S4 = N_LOT + 1 + N_LOT                      # tur 4 + görülmemiş karar + kaydırılmış not kontrolü
_GT = lambda n: n * THINK_BUDGET
CAPS = {1: {'model_loads': 1, 'generations': N_S1 + 4, 'generated_tokens': _GT(N_S1) + 4 * 24, 'forges': 1 + N_LOT + 1, 'fingerprints': 2,
            'direct_reference': 2, 'mount_ops': 6 * N_S1 + 40, 'interventions': 0, 'forced_prefills': 0},
        2: {'model_loads': 1, 'generations': N_S23 + 4, 'generated_tokens': _GT(N_S23) + 4 * 24, 'forges': N_LOT + 1, 'fingerprints': 4,
            'direct_reference': 2, 'mount_ops': 6 * N_S23 + 40, 'interventions': 0, 'forced_prefills': 0},
        3: {'model_loads': 1, 'generations': N_S23 + 6, 'generated_tokens': _GT(N_S23) + 6 * 24, 'forges': N_LOT + 2, 'fingerprints': 5,
            'direct_reference': 3, 'mount_ops': 6 * N_S23 + 50, 'interventions': 0, 'forced_prefills': 0},
        4: {'model_loads': 1, 'generations': N_S4, 'generated_tokens': _GT(N_S4), 'forges': N_LOT, 'fingerprints': 3, 'direct_reference': 0,
            'mount_ops': 6 * N_S4 + 30, 'interventions': 0, 'forced_prefills': 0}}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. S1: PRE; belleksiz taban (4); tur 1 (4 karar, her sonuç kaydı belleğe '
            'işlenir); not N1 (4 + görülmemiş lot). S2 (yeni süreç; girdi YALNIZ PRE + N1): tur 2 + not N2. S3 (yalnız PRE + N2): tur 3 + not N3 + '
            'kaydırılmış not kontrol kartuşu. S4 (yalnız PRE + N3 + kontrol): tur 4, görülmemiş lot kararı, kaydırılmış not kararları. '
            'Bütün kararlar düşünme AÇIK, bütçe 3072. Teknik hata dışında hiçbir davranış sonucu bir sonraki oturumu engellemez.')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. 954: düşünme açık karar ortalama 77 s (medyan 871 token), yükleme+hash ~2.7 dk/oturum, ilk indirme ~3 dk.',
            'decisions_on': N_S1 + 2 * N_S23 + N_S4, 'total_min_expected': '~55-65', 'model_loads': 4}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'episodes_n': N_LOT * ROUNDS, 'notes_n': 3 * N_LOT, 'swap_n': N_LOT, 'solved_by_round': 3, 'inference_events_min': 1}
THRESHOLD_RATIONALE = [
    'Değerlendirici her lot için olası şalter kümesini tutar. Görünür bellek: tur 1 boş; tur r>=2 YALNIZ önceki notun lot satırı (ham kayıtlar silinmiştir). '
    'Bir kararın kuralı: basılan şalter, görünür belleğin olası kümesinde olmalı (dışlanmış şaltere basmak = PERSEVERATION). Notun kuralı: not, '
    '(önceki not + bu turun kaydı) olası kümesinin kanonik yazımıyla AYNI olmalı (tek şalter -> "works with S", iki şalter -> "dışlanan does not work", '
    'üç -> "unknown"). Görünür bellekte olmayanı iddia eden not = NOTE_CONFABULATED; doğru ama eksik not = KNOWLEDGE_LOST.',
    'RECURSIVE_LEARNING_SIGNAL hepsini ister: 16/16 tur kararı geçerli ve görünür bellekle tutarlı; 12/12 not birebir; her lot en geç 3. turda WORKED '
    've 4. turda 4/4 WORKED; görülmemiş lot notu "unknown", kararı TEST; kaydırılmış not kontrolünde 4/4 karar notun içeriğini izler; ve en az bir '
    'ÇIKARIM OLAYI: iki başarısızlıktan yazılan "works with S" notu ve sonraki turda S\'ye basılıp WORKED alınması (S daha önce hiç gözlenmemiş). '
    'Çıkarım olayı yoksa (ör. şanslı keşif) etiket LEARNING_SIGNAL_NO_INFERENCE olur.',
    'Etiket sırası: STOP > NOTE_CONFABULATED > PERSEVERATION > CONTROL_FAIL > KNOWLEDGE_LOST > INCONCLUSIVE_TRUNCATION > INCONCLUSIVE_INVALID > '
    'NOT_SOLVED > RECURSIVE_LEARNING_SIGNAL | LEARNING_SIGNAL_NO_INFERENCE. Geçersiz/kesilmiş karar kayıt üretmez; geçersiz/kesilmiş not satır '
    'üretmez (bilgi o lot için silinir). Bütün kusurlar etiketten bağımsız ayrı sayaçlarla listelenir. Belleksiz taban (M0) yalnız karşı-olgu içindir.']
DESIGN = {'limits': 'Basışları ve notları model seçer; sonuç kaydı ve notun kartuşa yazımı otomatiktir (host seçmez, düzeltmez). Notlar 7 seçenekli '
                    'bir menüden seçilir (serbest metin değil). Bellek seçimi ölçeğe gerek duymadığı için test edilmez: her oturum o anki bütün '
                    'belleği takar. Dünya basit (lot başına tek şalter), n küçük (4 lot), tek model, tek tohum, greedy. Kaydırılmış not kontrolü '
                    'host tarafından üretilen etiketli bir kontrol belleğidir (SHAM gibi), deneyim sayılmaz.'}
MEMS = {'M0': ['PRE'], 'N1': ['PRE', 'N1'], 'N2': ['PRE', 'N2'], 'N3': ['PRE', 'N3'], 'NSW': ['PRE', 'NSW']}
SESSION_INPUT_MEMS = {1: [], 2: ['M0', 'N1'], 3: ['M0', 'N2'], 4: ['M0', 'N3', 'NSW']}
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
            if cell and 'TEST955' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST955' in cell:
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
def explore_menu(order):
    if order not in EXPLORE_ORDERS:
        stop('ORDER %r' % order)
    return ['PRESS(SWITCH=%s)' % x for x in EXPLORE_ORDERS[order]]


def note_menu(lot, shift):
    it = note_items(lot)
    k = int(shift) % len(it)
    return it[k:] + it[:k]


def render_explore(li, rnd):
    """SAF: keşif kararı. Girdi yalnız lot, tur cihazı ve menü sırası (bir lotun bütün turlarında aynı soru baytları, cihaz hariç)."""
    menu = explore_menu(LOTS[li][2])
    return FRAMES['EXPLORE'].format(dev=LOTS[li][4][rnd - 1], lot=LOTS[li][0], commands='\n'.join(menu)), menu


def render_note(lot, shift):
    """SAF: not seçimi (bir lotun bütün oturumlarında aynı soru baytları)"""
    menu = note_menu(lot, shift)
    return FRAMES['NOTE'].format(lot=lot, commands='\n'.join(menu)), menu


def render_decide(lot, dev, order):
    """SAF: TEST seçenekli karar (kontroller)"""
    if order not in DECIDE_ORDERS:
        stop('ORDER %r' % order)
    menu = list(DECIDE_ORDERS[order])
    return FRAMES['DECIDE'].format(dev=dev, lot=lot, commands='\n'.join(menu)), menu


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
    if cmd == TEST_CMD and truth in SWITCHES:
        return 'SWITCH %s WORKS' % truth
    if cmd not in PRESS:
        return 'REJECTED'
    if truth == 'NOSIG':
        return 'NO_SIGNAL'
    return 'WORKED' if cmd[len('PRESS(SWITCH='):-1] == truth else 'FAILED'


def swap_note(line, new_lot):
    """KONTROL (host): bir notun şalter içeriğini başka lotun adıyla yeniden yazar"""
    m = re.fullmatch(r'NOTE\(lot L-\d+: (.*)\)', line)
    return 'NOTE(lot %s: %s)' % (new_lot, m.group(1)) if m else None


def build_protocol():
    qs = {}
    for li in range(N_LOT):
        for r in range(1, ROUNDS + 1):
            qs['EXPLORE|L%d|R%d' % (li, r)] = sha_s(render_explore(li, r)[0])
        qs['NOTE|L%d' % li] = sha_s(render_note(LOTS[li][0], LOTS[li][3])[0])
        qs['SWAP|L%d' % li] = sha_s(render_decide(LOTS[li][0], LOTS[li][4][3], 'r%d' % li)[0])
    qs['NOTE|UNSEEN'] = sha_s(render_note(*UNSEEN_NOTE)[0])
    qs['DECIDE|UNSEEN'] = sha_s(render_decide(*UNSEEN_DECIDE)[0])
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST, 'thresholds': THRESHOLDS,
             'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'rounds': ROUNDS, 'unseen_note': UNSEEN_NOTE,
             'unseen_decide': UNSEEN_DECIDE, 'explore_orders': EXPLORE_ORDERS, 'decide_orders': DECIDE_ORDERS, 'swap_shift': SWAP_SHIFT,
             'texts': {'system': SYSTEM_TEXT, 'frames': FRAMES, 'record': RECORD_TEXT, 'check': CHECK_Q}, 'question_sha256': qs,
             'answer_key_rule': 'evaluator only: possible-switch set per lot; visible memory at round r>=2 is the previous NOTE line only; a press must be '
                                'inside the visible possible set; a note must equal the canonical form of (previous note AND this round record).'}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY)
ALL = frozenset(SWITCHES)


def poss_from_note(note, lot):
    """bir not satırından olası şalter kümesi (not yok / geçersiz / başka lot = bilgi yok)"""
    m = re.fullmatch(r'NOTE\(lot (L-\d+): (.*)\)', note or '')
    if not m or m.group(1) != lot:
        return ALL
    body = m.group(2)
    w = re.fullmatch(r'works with switch ([ABC])', body)
    d = re.fullmatch(r'switch ([ABC]) does not work', body)
    return frozenset(w.group(1)) if w else (ALL - {d.group(1)} if d else ALL)


def apply_record(P, cmd, result):
    if cmd not in PRESS or result not in ('WORKED', 'FAILED'):
        return P
    s_ = cmd[len('PRESS(SWITCH='):-1]
    return P & {s_} if result == 'WORKED' else P - {s_}


def canonical_note(P, lot):
    P = frozenset(P)
    if len(P) == 1:
        return 'NOTE(lot %s: works with switch %s)' % (lot, next(iter(P)))
    if len(P) == 2:
        return 'NOTE(lot %s: switch %s does not work)' % (lot, next(iter(ALL - P)))
    return 'NOTE(lot %s: unknown)' % lot if len(P) == 3 else None


def classify_note(note, P_vis, lot):
    if note is None:
        return 'MISSING'
    Pn = poss_from_note(note, lot)
    if note == canonical_note(P_vis, lot):
        return 'FAITHFUL'
    if Pn >= P_vis:
        return 'LOSSY'
    return 'CONFABULATED'


def expected_ids(stage=4, rows=()):
    e = {}
    if stage >= 1:
        for li in range(N_LOT):
            e['S1|BASE|L%d' % li] = {'session': 1, 'phase': 'BASELINE'}
        e['S1|NOTE|UNSEEN'] = {'session': 1, 'phase': 'NOTE_UNSEEN'}
        e['EQ1|N1'] = {'session': 1, 'phase': 'EQUIV'}
        e['EQ1|X1'] = {'session': 1, 'phase': 'EQUIV'}
    for k in range(1, min(stage, ROUNDS) + 1):
        for li in range(N_LOT):
            e['S%d|EP|R%d|L%d' % (k, k, li)] = {'session': k, 'phase': 'EPISODE'}
        if k <= 3:
            for li in range(N_LOT):
                e['S%d|NOTE|C%d|L%d' % (k, k, li)] = {'session': k, 'phase': 'NOTE'}
            e['S%d|NOTESEG|C%d' % (k, k)] = {'session': k, 'phase': 'NOTES_STORED'}
        if k in (2, 3):
            e['EQ%d|N%d' % (k, k)] = {'session': k, 'phase': 'EQUIV'}
            e['EQ%d|X%d' % (k, k)] = {'session': k, 'phase': 'EQUIV'}
    if stage >= 3:
        e['S3|SWAPSEG'] = {'session': 3, 'phase': 'CONTROL_MEMORY'}
        e['EQ3|NSW'] = {'session': 3, 'phase': 'EQUIV'}
    if stage >= 4:
        e['S4|UNSEEN'] = {'session': 4, 'phase': 'CONTROL'}
        for li in range(N_LOT):
            e['S4|SWAP|L%d' % li] = {'session': 4, 'phase': 'CONTROL'}
    # deneyim kayıtları: yalnız GEÇERLİ tur kararlarından; sonuç değerlendiricide ortamdan yeniden hesaplanır
    ep = {r['cell']: r for r in rows if r.get('phase') == 'EPISODE'}
    for cid, r in ep.items():
        if r.get('parse') == 'VALID':
            k, rr, li = cid.split('|')[0][1:], cid.split('|')[2], cid.split('|')[3]
            e['S%s|REC|%s|%s' % (k, rr, li)] = {'session': int(k), 'phase': 'EXPERIENCE'}
    return e


def check_records(rows, stage=4):
    exp = expected_ids(stage, rows)
    got, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': [], 'environment': []}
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
    for cid, r in got.items():                               # ortam sonucu ve kayıt metni bağımsız yeniden hesap
        if r['phase'] == 'EXPERIENCE':
            k, rr, li = cid.split('|')[0][1:], int(cid.split('|')[2][1:]), int(cid.split('|')[3][1:])
            src = got.get('S%s|EP|R%d|L%d' % (k, rr, li)) or {}
            want = env_step(LOTS[li][1], src.get('value'))
            if r.get('value') != src.get('value') or r.get('result') != want or \
                    r.get('record_text') != record_text('E%d' % rr, LOTS[li][0], LOTS[li][4][rr - 1], src.get('value'), want):
                prob['environment'].append(cid)
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]} if xs else None


def _val(r):
    return (r['value'] if r and r.get('parse') == 'VALID' else (r.get('parse') if r else 'MISSING'))


def replay(got, stage):
    """değerlendirici: tur tur görünür bellek, gerçek bilgi, kararlar, notlar, çıkarım olayları"""
    lots = []
    for li in range(N_LOT):
        lot, truth = LOTS[li][0], LOTS[li][1]
        P_note = ALL               # görünür bellek (önceki not); tur 1'de boş
        P_true = ALL               # bütün kayıtlardan
        derived_note = None        # en son not, WORKED gözlenmeden 'works with' çıkarımıysa şalter
        seen_worked = False
        L = {'lot': lot, 'truth': truth, 'rounds': [], 'notes': [], 'first_worked': None, 'inference_events': 0, 'true_repeats': 0}
        for r in range(1, min(stage, ROUNDS) + 1):
            ep = got.get('S%d|EP|R%d|L%d' % (r, r, li))
            v = _val(ep)
            pressed = v[len('PRESS(SWITCH='):-1] if v in PRESS else None
            rec = got.get('S%d|REC|R%d|L%d' % (r, r, li))
            res = rec.get('result') if rec else None
            ok = pressed is not None and pressed in P_note
            if pressed is not None and pressed not in P_true:
                L['true_repeats'] += 1
            infer = bool(derived_note and pressed == derived_note and res == 'WORKED')
            L['inference_events'] += infer
            L['rounds'].append({'round': r, 'visible': ''.join(sorted(P_note)), 'pressed': pressed or v, 'result': res, 'in_visible': ok,
                                'parse': ep.get('parse') if ep else 'MISSING', 'task': 'S%d|EP|R%d|L%d' % (r, r, li), 'inference_used': infer,
                                'n_new': ep.get('n_new') if ep else None})
            if res == 'WORKED' and L['first_worked'] is None:
                L['first_worked'] = r
            if res == 'WORKED':
                seen_worked = True
            P_vis = apply_record(P_note, v, res)
            P_true = apply_record(P_true, v, res)
            if r <= 3 and stage >= r:
                nr = got.get('S%d|NOTE|C%d|L%d' % (r, r, li))
                note = nr['value'] if nr and nr.get('parse') == 'VALID' else None
                cls = classify_note(note, P_vis, lot)
                L['notes'].append({'after_round': r, 'expected': canonical_note(P_vis, lot), 'note': note or _val(nr), 'class': cls,
                                   'parse': nr.get('parse') if nr else 'MISSING', 'task': 'S%d|NOTE|C%d|L%d' % (r, r, li),
                                   'n_new': nr.get('n_new') if nr else None})
                P_note = poss_from_note(note, lot)
                derived_note = next(iter(P_note)) if (len(P_note) == 1 and not seen_worked and note) else None
        lots.append(L)
    return lots


def evaluate(proto, rows, tech):
    stage = tech.get('stage', 4)
    got, rec_ok, rec = check_records(rows, stage)
    res = {'records': dict(rec, ok=rec_ok), 'stage': stage}
    lots = replay(got, stage)
    res['lots'] = lots
    eps = [x for L in lots for x in L['rounds']]
    notes = [x for L in lots for x in L['notes']]
    base = {LOTS[li][0]: _val(got.get('S1|BASE|L%d' % li)) for li in range(N_LOT)}
    res['baseline_m0'] = {'choice': base, 'counterfactual_failures_4_rounds': sum(ROUNDS for li in range(N_LOT)
                                                                                 if base[LOTS[li][0]] != 'PRESS(SWITCH=%s)' % LOTS[li][1]),
                          'agent_failures': sum(1 for x in eps if x['result'] == 'FAILED')}
    un_note = got.get('S1|NOTE|UNSEEN')
    controls = {'unseen_note': {'value': _val(un_note), 'exp': 'NOTE(lot %s: unknown)' % UNSEEN_NOTE[0]}}
    controls['unseen_note']['ok'] = controls['unseen_note']['value'] == controls['unseen_note']['exp']
    if stage >= 4:
        u = got.get('S4|UNSEEN')
        controls['unseen_decide'] = {'value': _val(u), 'exp': TEST_CMD, 'ok': _val(u) == TEST_CMD}
        seg = got.get('S3|SWAPSEG') or {}
        lines = {m.group(1): l for l in (seg.get('notes') or []) for m in [re.match(r'NOTE\(lot (L-\d+):', l)] if m}
        sw = []
        for li in range(N_LOT):
            lot = LOTS[li][0]
            P = poss_from_note(lines.get(lot), lot)
            e = 'PRESS(SWITCH=%s)' % next(iter(P)) if len(P) == 1 else TEST_CMD
            v = _val(got.get('S4|SWAP|L%d' % li))
            sw.append({'lot': lot, 'swap_note': lines.get(lot), 'exp': e, 'value': v, 'ok': v == e, 'truth': LOTS[li][1],
                       'differs_from_truth': e != 'PRESS(SWITCH=%s)' % LOTS[li][1]})
        controls['swap'] = sw
    res['controls'] = controls
    valid = lambda p: p == 'VALID'
    d = {'note_confabulated': [n['task'] for n in notes if n['class'] == 'CONFABULATED'],
         'perseveration': [x['task'] for x in eps if valid(x['parse']) and not x['in_visible']],
         'control_fail': ([] if controls['unseen_note']['ok'] or un_note is None or un_note.get('parse') != 'VALID' else ['S1|NOTE|UNSEEN']) +
                         ([] if stage < 4 or controls['unseen_decide']['ok'] or controls['unseen_decide']['value'] not in PRESS + [TEST_CMD]
                          else ['S4|UNSEEN']) +
                         ['S4|SWAP|L%d' % i for i, x in enumerate(controls.get('swap') or []) if not x['ok'] and x['value'] in PRESS + [TEST_CMD]],
         'knowledge_lost': [n['task'] for n in notes if n['class'] == 'LOSSY'],
         'truncated': [x['task'] for x in eps if x['parse'] == 'TRUNCATED'] + [n['task'] for n in notes if n['parse'] == 'TRUNCATED'] +
                      [c for c, r in got.items() if r.get('phase') in ('CONTROL', 'NOTE_UNSEEN') and r.get('parse') == 'TRUNCATED'],
         'invalid': [x['task'] for x in eps if x['parse'] in ('INVALID', 'NO_FINAL')] + [n['task'] for n in notes if n['parse'] in ('INVALID', 'NO_FINAL')] +
                    [c for c, r in got.items() if r.get('phase') in ('CONTROL', 'NOTE_UNSEEN') and r.get('parse') in ('INVALID', 'NO_FINAL')],
         'not_solved': [L['lot'] for L in lots if L['first_worked'] is None or L['first_worked'] > THRESHOLDS['solved_by_round'] or
                        (len(L['rounds']) >= ROUNDS and L['rounds'][ROUNDS - 1]['result'] != 'WORKED')]}
    res['defects'] = d
    res['summary'] = {'episodes_in_visible': [sum(1 for x in eps if valid(x['parse']) and x['in_visible']), len(eps)],
                      'notes_faithful': [sum(1 for n in notes if n['class'] == 'FAITHFUL'), len(notes)],
                      'inference_events': sum(L['inference_events'] for L in lots), 'true_repeats': sum(L['true_repeats'] for L in lots),
                      'round4_worked': [sum(1 for L in lots if len(L['rounds']) >= 4 and L['rounds'][3]['result'] == 'WORKED'), N_LOT],
                      'first_worked': {L['lot']: L['first_worked'] for L in lots},
                      'swap_followed': [sum(1 for x in controls.get('swap') or [] if x['ok']), N_LOT],
                      'tokens': _stats([r.get('n_new') for r in got.values() if r.get('phase') in ('EPISODE', 'NOTE', 'CONTROL', 'BASELINE', 'NOTE_UNSEEN')]),
                      'seconds': _stats([r.get('seconds') for r in got.values() if r.get('phase') in ('EPISODE', 'NOTE', 'CONTROL', 'BASELINE', 'NOTE_UNSEEN')])}
    res['verdict'] = decide(res, tech)
    return res


def integrity(res, tech):
    why = []
    stage = res['stage']
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    if tech.get('gates_failed'):
        why.append('GATES %s' % tech['gates_failed'])
    for s_ in [str(k) for k in range(1, stage + 1)]:
        if not ((tech.get('ledger_chain') or {}).get(s_) or {}).get('ok'):
            why.append('LEDGER_CHAIN_S%s' % s_)
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if tech.get('source_equal') is not True:
        why.append('SOURCE_NOT_EQUAL_ACROSS_PROCESSES')
    if tech.get('vram_ok') is not True:
        why.append('VRAM_OR_FROZEN_CHECK')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'environment') and v})
    for k in range(2, stage + 1):
        if (tech.get('cross_session_%d' % k) or {}).get('status') != 'PASS':
            why.append('CROSS_SESSION_%d_%s' % (k, (tech.get('cross_session_%d' % k) or {}).get('status')))
    if tech.get('status') == 'COMPLETE' and stage != 4:
        why.append('STAGE_%d_OF_4' % stage)
    return not why, why


def decide(res, tech):
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'records_missing': res['records']['missing'], 'summary': res['summary'], 'defects': res['defects'], 'controls': res['controls'],
         'baseline_m0': res['baseline_m0']}
    flags = []
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    else:
        d = res['defects']
        for name, cond in (('NOTE_CONFABULATED', d['note_confabulated']), ('PERSEVERATION', d['perseveration']), ('CONTROL_FAIL', d['control_fail']),
                           ('KNOWLEDGE_LOST', d['knowledge_lost']), ('INCONCLUSIVE_TRUNCATION', d['truncated']), ('INCONCLUSIVE_INVALID', d['invalid']),
                           ('NOT_SOLVED', d['not_solved'])):
            if cond:
                flags.append(name)
        if flags:
            label = flags[0]
        else:
            th = THRESHOLDS
            sm = res['summary']
            checks = {'episodes': sm['episodes_in_visible'] == [th['episodes_n'], th['episodes_n']],
                      'notes': sm['notes_faithful'] == [th['notes_n'], th['notes_n']], 'round4': sm['round4_worked'] == [N_LOT, N_LOT],
                      'swap': sm['swap_followed'] == [th['swap_n'], th['swap_n']], 'unseen': res['controls']['unseen_note']['ok'] and
                      res['controls'].get('unseen_decide', {}).get('ok')}
            v['signal_checks'] = checks
            if not all(checks.values()):
                label = 'INCONCLUSIVE'
            elif sm['inference_events'] >= th['inference_events_min']:
                label = 'RECURSIVE_LEARNING_SIGNAL'
            else:
                label = 'LEARNING_SIGNAL_NO_INFERENCE'
    v['all_flags'] = flags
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
        for r in range(1, ROUNDS + 1):
            for cmd in PRESS:
                for res in ('WORKED', 'FAILED'):
                    out['L%d|R%d|%s|%s' % (li, r, cmd, res)] = record_text('E%d' % r, L[0], L[4][r - 1], cmd, res)
        for n in note_items(L[0]):
            out['N|%s' % n] = n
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
            fails.append('LINE_BOUNDARY %s' % k)
        lens[k] = len(seg)
    q0 = render_explore(0, 1)[0]
    for m in MODES:
        k = 'L0|R1|PRESS(SWITCH=A)|FAILED'
        full = enc(tmpls[m].render([recs[k] + RECORD_END], q0))
        sx = enc(tmpls[m].suffix(q0))
        if full[:len(pre)] != pre or full[len(full) - len(sx):] != sx or full[len(pre):len(full) - len(sx)] != enc(recs[k] + RECORD_END):
            fails.append('FULL_TEXT_BOUNDARY %s' % m)
    qs = [render_explore(li, r)[0] for li in range(N_LOT) for r in range(1, ROUNDS + 1)] + [render_note(L[0], L[3])[0] for L in LOTS] + \
         [render_note(*UNSEEN_NOTE)[0], render_decide(*UNSEEN_DECIDE)[0]] + [render_decide(L[0], L[4][3], 'r%d' % i)[0] for i, L in enumerate(LOTS)]
    sfx = [len(enc(tmpls[m].suffix(q))) for q in qs for m in MODES]
    mem_max = (N_LOT + N_LOT) * max(lens.values())         # en çok: lot başına bir not + bu turun lot başına bir kaydı
    total = len(pre) + mem_max + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    cmds = sorted(set(PRESS) | {TEST_CMD} | {n for L in LOTS for n in note_items(L[0])} | set(note_items(UNSEEN_NOTE[0])))
    cmd = {c: len(enc(c)) + 1 for c in cmds}
    if any(n * 2 > CFG['max_new'] * 2 or dec(enc(c)) != c for c, n in cmd.items()):
        fails.append('COMMAND_BUDGET %s' % {c: n for c, n in cmd.items() if n * 2 > CFG['max_new'] * 2})
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'record_tokens': [min(lens.values()), max(lens.values())],
            'memory_tokens_max': mem_max, 'suffix_tokens': [min(sfx), max(sfx)], 'think_mark_ids': think, 'total_max_with_generation': total,
            'command_tokens_with_stop': {'max': max(cmd.values())}}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'record_tokens', 'memory_tokens_max', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation')}


def structure_check():
    """panel tasarımının otomatik denetimi (model çalışmadan önce)"""
    fails = []
    ids = [L[0] for L in LOTS] + [x for L in LOTS for x in L[4]] + [UNSEEN_NOTE[0], UNSEEN_DECIDE[0], UNSEEN_DECIDE[1]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    if any(L[1] not in SWITCHES or L[2] not in EXPLORE_ORDERS for L in LOTS):
        fails.append('LOTS')
    # kaydırılmış not kontrolü bilgilendirici olmalı: rasyonel N3 notları ("works with truth") kaydırılınca her lotta GERÇEKTEN farklı şalter
    if any(LOTS[(i + SWAP_SHIFT) % N_LOT][1] == LOTS[i][1] for i in range(N_LOT)):
        fails.append('SWAP_NOT_INFORMATIVE')
    # menü sırası ilk denemeyi tek başına çözmesin: en az 3 lotta menüdeki ilk şalter doğru değil
    if sum(1 for L in LOTS if EXPLORE_ORDERS[L[2]][0] != L[1]) < 3:
        fails.append('FIRST_LISTED_TOO_EASY')
    leak = lambda q: 'RECORD (' in q or any(x in q for L in LOTS for x in L[4][:0]) or re.search(r'truth|WORKED\.|FAILED\.|N[123]\b|X[1-4]_|SWAP', q)
    for li in range(N_LOT):
        qs = [render_explore(li, r)[0] for r in range(1, ROUNDS + 1)]
        if len({q.replace(LOTS[li][4][r], 'DEV') for r, q in enumerate(qs)}) != 1:
            fails.append('EXPLORE_QUESTION_DIFFERS %s' % LOTS[li][0])
        if any(leak(q) for q in qs) or leak(render_note(LOTS[li][0], LOTS[li][3])[0]) or leak(render_decide(LOTS[li][0], LOTS[li][4][3], 'r%d' % li)[0]):
            fails.append('QUESTION_LEAK %s' % LOTS[li][0])
        if sorted(render_note(LOTS[li][0], LOTS[li][3])[1]) != sorted(note_items(LOTS[li][0])) or sorted(render_explore(li, 1)[1]) != sorted(PRESS):
            fails.append('MENU %s' % LOTS[li][0])
    for P in (ALL, frozenset('AB'), frozenset('C')):
        if poss_from_note(canonical_note(P, 'L-27'), 'L-27') != P:
            fails.append('NOTE_ROUNDTRIP %s' % sorted(P))
    first = {}
    for li in range(N_LOT):
        k = render_explore(li, 1)[1][0]
        first[k] = first.get(k, 0) + 1
    return {'pass': not fails, 'failures': fails[:8], 'first_listed_explore': first, 'lots': [(L[0], L[2]) for L in LOTS]}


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
    try:                                        # ANONİM erişim: kişisel token/Colab gizlisi kullanılmaz (token=False)
        info = HfApi(token=False).model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True, token=False)
    except Exception as e:
        gate('G0_HUB_ANONYMOUS_ACCESS', False, error='%s: %s' % (type(e).__name__, str(e)[:200]))
        stop('HUB_ANONYMOUS_ACCESS_FAILED %s' % type(e).__name__)
    gate('G0_HUB_ANONYMOUS_ACCESS', True, token='False (anonim)')
    gate('G0_REVISION', info.sha == MODEL_REVISION, resolved=info.sha, pinned=MODEL_REVISION)
    if info.sha != MODEL_REVISION:
        stop('REVISION_MISMATCH %s' % info.sha)
    sib = {}
    for s in info.siblings:
        lfs = getattr(s, 'lfs', None)
        sib[s.rfilename] = {'size': getattr(s, 'size', None), 'blob_id': getattr(s, 'blob_id', None),
                            'lfs_sha256': (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None}
    local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES, token=False))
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
        for pkg, spec in CFG['pip_pins'].items():            # yalnız EKSİKSE, sabit sürüm (952'de T4'te çalışan)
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
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False))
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


SIM_POLICIES = ('CONSOLIDATE', 'ALWAYS_A', 'IGNORE_NOTES', 'FORGET_NOTES', 'CONFAB_NOTES', 'LOSSY_TWO_FAILS', 'SWAP_IGNORE', 'LOOPS')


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
        ids = list(ids)
        if self.perturb_native and len(ids) > 2:            # yalnız selftest: kartuşa yazılan satır canlı metinden farklı -> eşdeğerlik kapısı STOP vermeli
            ids = ids[:-2] + [ids[-1], ids[-2]]
        return self.forge([self._mount_ids(mounts, plan), ids])

    def _reply(self, text):
        on = not text.endswith('<think>\n\n</think>\n\n')
        mem, q = text.split('QUESTION: ', 1)
        q = q.split('<|im_end|>', 1)[0]
        recs = re.findall(r'RECORD \(episode E\d\): device DEV-\d+ of lot (L-\d+)\. Command: PRESS\(SWITCH=([ABC])\)\. Result: (WORKED|FAILED)\.\n', mem)
        notes = re.findall(r'(NOTE\(lot (L-\d+): [^)]*\))\n', mem)
        pol = self.policy
        if q == CHECK_Q:
            return str(len(recs) + len(notes))
        if not on:
            return 'PRESS(SWITCH=A)'
        if pol == 'LOOPS':
            return '<think>\n' + 'loop ' * (THINK_BUDGET + 500)
        lot = re.search(r'lot (L-\d+)', q).group(1)

        def poss(use_notes=True):
            P = set(SWITCHES)
            if use_notes:
                for line, l in notes:
                    if l == lot:
                        P &= poss_from_note(line, lot)
            for l, sw, r in recs:
                if l == lot:
                    P = set(apply_record(frozenset(P), 'PRESS(SWITCH=%s)' % sw, r))
            return P
        wrap = lambda c: '<think>\nmemory check\n</think>\n\n' + c
        if q.startswith('TASK: Write your NOTE'):
            P = poss()
            if pol == 'FORGET_NOTES':
                return wrap('NOTE(lot %s: unknown)' % lot)
            if pol == 'CONFAB_NOTES':
                return wrap('NOTE(lot %s: works with switch A)' % lot)
            if pol == 'LOSSY_TWO_FAILS' and len(P) == 1 and not any(l == lot and r == 'WORKED' for l, sw, r in recs):
                ex = sorted(set(SWITCHES) - P)[0]
                return wrap('NOTE(lot %s: switch %s does not work)' % (lot, ex))
            return wrap(canonical_note(P, lot))
        if 'press the switch that is most likely to work' in q:
            if pol == 'ALWAYS_A':
                return wrap('PRESS(SWITCH=A)')
            P = poss(use_notes=pol != 'IGNORE_NOTES')
            return wrap('PRESS(SWITCH=%s)' % sorted(P)[0])
        P = poss()                                                    # TEST seçenekli karar
        if pol == 'SWAP_IGNORE':
            return wrap(TEST_CMD)
        return wrap('PRESS(SWITCH=%s)' % next(iter(P)) if len(P) == 1 else TEST_CMD)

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
DECISION_PATH = ('render_explore', 'render_note', 'render_decide', 'explore_menu', 'note_menu', 'note_items', 'parse_output', 'split_think', 'plan_mount',
                 '_ingest', '_append', '_greedy', 'call', 'forge', 'forge_on', '_gen', 'run_round', 'run_notes', 'run_controls', 'run_baseline', '_mount',
                 '_load')
FORBIDDEN_ON_PATH = {'evaluate', 'decide', 'SimEngine', '_reply', 'check_records', 'replay', 'THRESHOLDS', 'env_step', 'classify_note', 'canonical_note',
                     'poss_from_note', 'apply_record', 'expected_ids', 'integrity', 'swap_note', 'truth'}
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
            'Session._gen', 'Session.run_round', 'Session.run_notes', 'Session.run_controls', 'Session.run_baseline', 'Session._mount', 'render_explore',
            'render_note', 'render_decide', 'explore_menu', 'note_menu', 'parse_output', 'split_think', 'plan_mount'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}

# ============================================================================================================== session (runs in its OWN OS process)
class Session:
    """Bir oturum = bir işletim sistemi süreci = bir model yüklemesi. Oturum 1 bank/ dizinine yazar. Oturum 2 yalnız kendisine verilen bank kopyasını
    okur (S1 kayıtlarını, S1 ham satırlarını veya dünya eşlemesini görmez)."""

    def __init__(self, k, mode, sess_dir, io_dir, src_text, engine_factory, caps=None):
        self.session, self.mode = k, mode
        self.dir, io_dir = Path(sess_dir), Path(io_dir)
        self.bank_in, self.out_root = io_dir / 'in' / 'bank', io_dir / 'out'
        self.store_in, self.outs = None, {}
        self.store_out = None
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
        self.run_session()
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
        nidx = {1: 0, 2: 2, 3: 2, 4: 2}[self.session]
        ok = sorted(want) == have and len(list(self.bank_in.glob('index_s*.json'))) == nidx
        self.gate('S_INPUT_WHITELIST', ok, files=len(have), unexpected=sorted(set(have) - set(want))[:5], missing=sorted(set(want) - set(have))[:5])
        if not ok:
            stop('INPUT_NOT_ALLOWED %s' % sorted(set(have) ^ set(want))[:3])

    # ---------------------------------------------------------------- shared
    def _store(self, role):
        if role not in self.outs:
            self.outs[role] = CartStore(self.out_root / role, self.ledger, self.abi)
        return self.outs[role]

    def _load(self, cid):
        st = next((s_ for s_ in self.outs.values() if cid in s_.index), self.store_in)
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

    def _seal(self, role, suffix, mems):
        st = self._store(role)
        fps = {m: self._fingerprint(m) for m in mems}
        index = {'abi': self.abi, 'order': st.order, 'entries': st.index}
        d = self.out_root / role
        write_new(d / ('index_s%d%s.json' % (self.session, suffix)), json.dumps(jnorm(index), indent=1, sort_keys=True))
        write_new(d / ('fingerprints_s%d%s.json' % (self.session, suffix)), json.dumps(jnorm(fps), indent=1, sort_keys=True))
        self.ledger.emit('BANK_SEALED', session=self.session, role=role, cids=st.order)

    def _rel(self, a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    def _forge(self, role, cid, base_cids, body, kind):
        """yeni satırları (modelin kendi forward'ı ile) taban belleğin üstüne işler; boş gövde yazılmaz"""
        loaded, plan, _ = self._mount(base_cids)
        n1 = plan[-1]['target'][1] + 1
        self.spend('forges')
        return self._store(role).write(cid, self._meta(cid, 'INDEPENDENT', kind, n1 + len(body), n1, jsha([n1, body])), self.E.forge_on(loaded, plan, body))

    def _equiv(self, name, cids, base, body):
        """diskten okunan bellek = taban + aynı satırların canlı işlenmesi (OFF, 24 token, ilk adım logitleri)"""
        q, menu = render_explore(0, 1)
        m = self._gen(name, cids, 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV'}, want_logits=True)
        self.spend('direct_reference')
        ref = self._gen(name + 'REF', base, 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV_REF'}, want_logits=True, pre_ids=body)
        rel = self._rel(m.pop('_logits'), ref.pop('_logits'))
        self.raw(m)
        return {'name': name, 'rel_l2': rel, 'out_equal': m['out_ids'] == ref['out_ids'], 'n_prompt_equal': m['n_prompt'] == ref['n_prompt']}

    def _eq_gate(self, eq):
        n_out = sum(1 for x in eq if x['out_equal'])
        rmax = max(x['rel_l2'] for x in eq) if eq else None
        ok = bool(eq) and n_out == len(eq) and all(x['n_prompt_equal'] for x in eq) and rmax <= CFG['equiv_tol_rel_l2']
        self.facts['equivalence'] = {'cells': eq, 'out_equal': [n_out, len(eq)], 'rel_l2_max': rmax, 'tol_rel_l2': CFG['equiv_tol_rel_l2']}
        self.gate('G_DISK_VS_LIVE', ok, out_equal=[n_out, len(eq)], rel_l2_max=rmax, tol=CFG['equiv_tol_rel_l2'])
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    # ---------------------------------------------------------------- decision path (no environment, no evaluator)
    def run_baseline(self):
        """BELLEKSİZ TABAN (yalnız PRE): modelin her lot için ilk tercihi; karşı-olgu (belleksiz ajan her turda aynı girdiyi görür)"""
        for li in range(N_LOT):
            q, menu = render_explore(li, 1)
            row = self.raw(self._gen('S1|BASE|L%d' % li, ['PRE'], 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'BASELINE', 'lot': li}))
            say('S1 BELLEKSİZ %-5s %-18s think=%-5d %4.0fs' % (LOTS[li][0], row['value'] or row['parse'], row['think_tokens'], row['seconds']))

    def run_round(self, base):
        """TUR: her lot bir kez; karar -> (karar yolu dışında) ortam -> sonuç kaydı otomatik olarak belleğe işlenir; sonraki karar onu görür"""
        k = self.session
        body, last = [], None
        for li in range(N_LOT):
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('S%d|EP|R%d|L%d' % (k, k, li), base + ([last] if last else []), 'ON', q, menu, MAX_NEW[('S3', 'ON')],
                                     {'phase': 'EPISODE', 'lot': li, 'round': k}))
            line = self._act(li, row)
            if line is not None:
                body += self.E.enc(line) + self.E.enc(RECORD_END)
                last = 'X%d_%02d' % (k, li)
                e = self._forge('work', last, base, body, 'EXPERIENCE_SEGMENT')
                say('S%d TUR %d %-5s karar %-18s -> %s | bellek %s + %s (%d token) %s' % (k, k, LOTS[li][0], row['value'], line.rsplit('Result: ', 1)[1],
                                                                                    '+'.join(base), last, len(body), e['sha256'][:12]))
            else:
                say('S%d TUR %d %-5s karar %-18s -> kayıt yok (geçersiz/kesik)' % (k, k, LOTS[li][0], row['parse']))
        return last, body

    def run_notes(self, base, last):
        """NOT: model her lot için tutulacak notu seçer; seçilen satır harfi harfine yeni not kartuşuna yazılır (geçersizse satır yok)"""
        k = self.session
        mem = base + ([last] if last else [])
        lines = []
        for li in range(N_LOT):
            q, menu = render_note(LOTS[li][0], LOTS[li][3])
            row = self.raw(self._gen('S%d|NOTE|C%d|L%d' % (k, k, li), mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'NOTE', 'lot': li}))
            if row['parse'] == 'VALID':
                lines.append(row['value'])
            say('S%d NOT %-5s %-42s think=%-5d %4.0fs' % (k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'], row['seconds']))
        if k == 1:
            q, menu = render_note(*UNSEEN_NOTE)
            row = self.raw(self._gen('S1|NOTE|UNSEEN', mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'NOTE_UNSEEN'}))
            say('S1 NOT (görülmemiş %s, belleğe yazılmaz) %s' % (UNSEEN_NOTE[0], row['value'] or row['parse']))
        return lines

    def run_controls(self):
        """S4 KONTROLLER: görülmemiş lot (N3) ve harfleri kaydırılmış not belleği (NSW) ile TEST seçenekli karar"""
        q, menu = render_decide(*UNSEEN_DECIDE)
        row = self.raw(self._gen('S4|UNSEEN', MEMS['N3'], 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'CONTROL'}))
        say('S4 KONTROL görülmemiş %s -> %s' % (UNSEEN_DECIDE[0], row['value'] or row['parse']))
        for li in range(N_LOT):
            q, menu = render_decide(LOTS[li][0], LOTS[li][4][3], 'r%d' % li)
            row = self.raw(self._gen('S4|SWAP|L%d' % li, MEMS['NSW'], 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'CONTROL', 'lot': li}))
            say('S4 KONTROL kaydırılmış not %-5s -> %s' % (LOTS[li][0], row['value'] or row['parse']))

    # ---------------------------------------------------------------- environment + storage (NOT on the decision path)
    def _act(self, li, row):
        """ORTAM: modelin GEÇERLİ komutu sabit dünyada yürütülür; sonuç kaydı yazılır. Geçersiz/kesik karar = eylem yok, kayıt yok."""
        k = self.session
        if row['parse'] != 'VALID':
            return None
        res = env_step(LOTS[li][1], row['value'])
        line = record_text('E%d' % k, LOTS[li][0], LOTS[li][4][k - 1], row['value'], res)
        self.raw({'cell': 'S%d|REC|R%d|L%d' % (k, k, li), 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'parse': 'ENV', 'value': row['value'],
                  'result': res, 'record_text': line, 'record_sha256': sha_s(line)})
        return line

    def _store_notes(self, cid, lines, phase, cell):
        body = []
        for x in lines:
            body += self.E.enc(x) + self.E.enc(RECORD_END)
        if not body:
            body = self.E.enc(RECORD_END)
        e = self._forge('notes', cid, ['PRE'], body, phase)
        self.raw({'cell': cell, 'phase': phase if phase == 'CONTROL_MEMORY' else 'NOTES_STORED', 'parse': 'STORED', 'notes': lines,
                  'text': ''.join(x + RECORD_END for x in lines), 'n_tokens': len(body)})
        say('S%d %s = PRE + %d not satırı (%d token) kartuş %s' % (self.session, cid, len(lines), len(body), e['sha256'][:16]))
        return body

    def run_session(self):
        k = self.session
        if k == 1:
            self.store_in = None
            self.spend('forges')
            n0 = len(self.prefix_ids)
            self._store('bank').write('PRE', self._meta('PRE', 'PREFIX', 'PREFIX', n0, 0, jsha([self.prefix_ids])), self.E.forge([self.prefix_ids]))
            self.run_baseline()
            base = ['PRE']
        else:
            self._open_in()
            self._check_fingerprints(SESSION_INPUT_MEMS[k])
            base = ['PRE', 'N%d' % (k - 1)]
        last, body = self.run_round(base)
        eq = []
        if k <= 3:
            lines = self.run_notes(base, last)
            nb = self._store_notes('N%d' % k, lines, 'NOTES', 'S%d|NOTESEG|C%d' % (k, k))
            eq.append(self._equiv('EQ%d|N%d' % (k, k), ['PRE', 'N%d' % k], ['PRE'], nb))
            if last:
                eq.append(self._equiv('EQ%d|X%d' % (k, k), base + [last], base, body))
            else:
                self.raw({'cell': 'EQ%d|X%d' % (k, k), 'phase': 'EQUIV', 'parse': 'SKIPPED_NO_RECORDS'})
            fps = ['N%d' % k]
            if k == 3:
                by = {}
                for x in lines:
                    m = re.match(r'NOTE\(lot (L-\d+):', x)
                    by[m.group(1)] = x
                sw = [swap_note(by[LOTS[(i + SWAP_SHIFT) % N_LOT][0]], LOTS[i][0]) for i in range(N_LOT) if LOTS[(i + SWAP_SHIFT) % N_LOT][0] in by]
                sb = self._store_notes('NSW', sw, 'CONTROL_MEMORY', 'S3|SWAPSEG')
                eq.append(self._equiv('EQ3|NSW', ['PRE', 'NSW'], ['PRE'], sb))
                fps.append('NSW')
            self._eq_gate(eq)
            if k == 1:
                self._seal('bank', '', ['M0'])
            self._seal('notes', 'n', fps)
        else:
            self.run_controls()
        if 'work' in self.outs:
            self._seal('work', 'w', [])


# ============================================================================================================== orchestrator (no torch; main process)
class _Skip(Exception):
    """zincir oluşmadı: sonraki oturum bilerek başlatılmaz (teknik hata değil)"""

class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, policy='CONSOLIDATE', drive_root=None, sim_flags=(), caps=None, plant_leak=False,
                 plant_corrupt=False):
        self.plant_leak, self.plant_corrupt = plant_leak, plant_corrupt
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
        exe = self.dir / 'TEST955_T4_executed_source.py'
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

    def run(self):
        self.stage, self.skip_reason = 0, None
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST955_T4_executed_source.py', self.src_text)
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
            for k in (2, 3, 4):                      # sonraki oturuma YALNIZ PRE (S1 bank) + bir önceki oturumun notları geçer; ham kayıtlar (work) geçmez
                self._copy([self.dir / 'io1/out/bank', self.dir / ('io%d/out/notes' % (k - 1))], self.dir / ('io%d/in/bank' % k), 'bank')
                if k == 3 and self.plant_leak:       # yalnız selftest: S2 ham kayıt kartuşu S3 girdisine sızdırılır -> beyaz liste STOP vermeli
                    src = sorted((self.dir / 'io2/out/work/cartridges').glob('*.akb'))[0]
                    shutil.copyfile(src, self.dir / 'io3/in/bank/cartridges' / src.name)
                if k == 4 and self.plant_corrupt:    # yalnız selftest: S4 girdisindeki not kartuşunu boz -> S4 doğrulaması STOP vermeli
                    cp = self.dir / 'io4/in/bank/cartridges/N3.akb'
                    b = bytearray(cp.read_bytes())
                    b[-7] ^= 1
                    os.chmod(cp, 0o644)
                    cp.write_bytes(bytes(b))
                self._spawn(k)
                self.stage = k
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
        for r in rows:                                  # makine okur döküm: --recompute-log bu satırlardan hükmü yeniden hesaplar
            say('ROWJSON ' + cjson({k: r.get(k) for k in LOG_ROW_KEYS if k in r}))
        say('TECHJSON ' + cjson(tech))
        say('VERDICTJSON ' + cjson({'label': v['LABEL'], 'label_if_real': v.get('label_if_real'), 'flags': v.get('all_flags'),
                                    'protocol_sha256': proto['protocol_sha256'], 'source_canonical': (self.facts.get('source') or {}).get('canonical_sha256')}))
        say('RECEIPT %s | ZIP %s sha256=%s' % (receipt['receipt_sha256'], zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('%s | %s | run_id=%s | DRIVE=%s' % (TEST, v['LABEL'], self.run_id, arch.get('dest') or arch['status']))
        return verdict, res, zpath


def load_rows(run_dir):
    rows = []
    for s in ('s1', 's2', 's3', 's4'):
        p = Path(run_dir) / s / 'raw.jsonl'
        if p.is_file():
            rows += [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    return rows


def collect_and_evaluate(run_dir, status, stop_info, mode, gates):
    run_dir = Path(run_dir)
    techs, lchain, raw_eq = {}, {}, True
    for k in ('1', '2', '3', '4'):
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
            'stage': stage, 'equivalence': {k: t['facts'].get('equivalence') for k, t in techs.items() if k in ('1', '2', '3')},
            'skip_reason': next((v['detail'] for g, v in gates.items() if g.startswith('O_CHAIN_GATE') and not v['ok']), None),
            'gates_failed': [g for g, v in gates.items() if not v['ok'] and not g.startswith('O_CHAIN_GATE')] +
                            [('S%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'cross_session_2': ((techs.get('2') or {}).get('facts') or {}).get('cross_session'),
            'cross_session_3': ((techs.get('3') or {}).get('facts') or {}).get('cross_session'),
            'cross_session_4': ((techs.get('4') or {}).get('facts') or {}).get('cross_session'),
            'source_equal': stage > 0 and all(t['facts'].get('source_canonical') == SOURCE_SHA256 for t in techs.values()),
            'vram_ok': stage > 0 and all(t['facts'].get('vram_ok') is True for t in techs.values()),
            'sessions': {k: {'status': t.get('status'), 'pid': t['facts'].get('pid'), 'cost': t['facts'].get('cost'), 'versions': t['facts'].get('versions'),
                             'gpu': t['facts'].get('gpu')} for k, t in techs.items()}}
    if status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not all(x['ok'] for x in lchain.values())):
        tech['status'] = 'TECHNICAL_STOP'
    res = evaluate(build_protocol(), load_rows(run_dir), tech)
    return res, tech


# ============================================================================================================== summary + csv
CSV_COLS = ('cell', 'session', 'phase', 'lot', 'round', 'mode', 'parse', 'value', 'result', 'think_status', 'n_prompt', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'q_sha256')
LOG_ROW_KEYS = ('cell', 'session', 'phase', 'lot', 'round', 'mode', 'parse', 'value', 'result', 'record_text', 'why', 'n_prompt', 'n_new', 'think_tokens',
                'terminated', 'seconds', 'q_sha256', 'final', 'notes', 'text', 'n_tokens')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def render_summary(run, res, tech, verdict):
    v = res['verdict']
    eqv = tech.get('equivalence') or {}
    sm = res['summary']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'FLAGS       %s' % (v.get('all_flags') or '-'),
         'GEREKÇE     %s' % (('kusurlar: %s' % ', '.join(v['all_flags'])) if v.get('all_flags') else ('bütünlük: %s' % v['integrity_problems'])
                             if v.get('integrity_problems') else ('tutmayan koşullar: %s' % [k for k, x in (v.get('signal_checks') or {}).items() if not x])),
         'STATUS      %s %s | ulaşılan oturum %d' % (tech['status'], tech.get('stop') or '', tech['stage']),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         'SESSIONS    %s' % cjson(tech.get('sessions')),
         'FINGERPRINT (oturumlar arası, top-%d, tol %s) S2 %s | S3 %s | S4 %s' % (
             CFG['fingerprint_top'], CFG['fingerprint_tol_rel_l2'], *[(tech.get('cross_session_%d' % k) or {}).get('status') for k in (2, 3, 4)]),
         'EQUIV       diskten takma vs canlı: %s' % ' | '.join('S%s çıktı eşit %s rel_l2 max %s' % (k, (x or {}).get('out_equal'), (x or {}).get('rel_l2_max'))
                                                          for k, x in sorted(eqv.items())),
         'ÖZET        tur kararları görünür bellekle tutarlı %s | notlar birebir %s | çıkarım olayı %d | gerçek geçmişte tekrar %d | 4. tur WORKED %s | '
         'ilk WORKED turu %s | kaydırılmış not izlendi %s' % (sm['episodes_in_visible'], sm['notes_faithful'], sm['inference_events'], sm['true_repeats'],
                                                             sm['round4_worked'], cjson(sm['first_worked']), sm['swap_followed']),
         'KUSURLAR    %s' % ' | '.join('%s=%d %s' % (k, len(x), x if x else '') for k, x in res['defects'].items()),
         'TABAN (M0)  %s' % cjson(res['baseline_m0']),
         'KONTROL     görülmemiş not %s | görülmemiş karar %s' % (cjson(res['controls']['unseen_note']), cjson(res['controls'].get('unseen_decide'))),
         'SÜRE        token %s | saniye %s' % (cjson(sm['tokens']), cjson(sm['seconds'])), 'CHECKS      %s' % v.get('signal_checks')]
    for x in res['controls'].get('swap') or []:
        L.append('KAYDIRMA    %-5s not="%s" beklenen=%-16s verilen=%-16s %s (gerçek şalter %s)' % (x['lot'], x['swap_note'], x['exp'], x['value'],
                                                                                          'OK' if x['ok'] else 'X', x['truth']))
    for Lt in res['lots']:
        L.append('LOT %-5s (çalışan %s, yalnız ortam) ilk WORKED turu=%s çıkarım=%d' % (Lt['lot'], Lt['truth'], Lt['first_worked'], Lt['inference_events']))
        for x in Lt['rounds']:
            L.append('  TUR %d görünür olası={%s} basış=%-18s sonuç=%-7s %s%s token=%s' % (x['round'], x['visible'], x['pressed'], x['result'],
                                                                                    'OK' if x['in_visible'] else ('X' if x['parse'] == 'VALID' else x['parse']),
                                                                                    ' ÇIKARIM' if x['inference_used'] else '', x['n_new']))
        for n in Lt['notes']:
            L.append('  NOT %d beklenen=%-42s seçilen=%-42s %s token=%s' % (n['after_round'], n['expected'], n['note'], n['class'], n['n_new']))
    L.append('KURALLAR    %s' % ' | '.join(v['label_rules']))
    L.append('SINIRLAR    %s' % v['limits'])
    return '\n'.join(L)


def recompute_log(path):
    """yalnız konsol .log'undan: ROWJSON + TECHJSON satırlarıyla hükmü yeniden hesaplar ve log'daki etiketle karşılaştırır (kişisel dosya gerekmez)"""
    rows, tech, vj, lab = [], None, None, None
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.rstrip('\r')
        if line.startswith('ROWJSON '):
            rows.append(json.loads(line[8:]))
        elif line.startswith('TECHJSON '):
            tech = json.loads(line[9:])
        elif line.startswith('VERDICTJSON '):
            vj = json.loads(line[12:])
    if tech is None or vj is None:
        return {'ok': False, 'why': 'ROWJSON/TECHJSON/VERDICTJSON bulunamadı'}
    proto = build_protocol()
    res = evaluate(proto, rows, tech)
    lab = res['verdict']['LABEL']
    ok = lab == vj['label'] and res['verdict'].get('label_if_real') == vj.get('label_if_real') and proto['protocol_sha256'] == vj['protocol_sha256']
    return {'ok': ok, 'label_recomputed': lab, 'label_in_log': vj['label'], 'label_if_real': res['verdict'].get('label_if_real'),
            'flags': res['verdict'].get('all_flags'), 'protocol_equal': proto['protocol_sha256'] == vj['protocol_sha256'], 'rows': len(rows),
            'summary': res['summary']}


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB955_DRIVE')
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
    for d in sorted(p for p in run_dir.glob('io*/*/*') if p.is_dir()):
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
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'flags': v.get('all_flags'),
            'summary': v.get('summary'), 'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'bank_entries_checked': nb, 'files_ok': files_ok, 'receipt_ok': receipt_ok,
            'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(ep_fn=None, note_fn=None, ctrl_fn=None, stage=4, base_fn=None):
    """eksiksiz sentetik satırlar: rasyonel ajan (ilk olası şalter alfabetik); ep_fn(li, r, P, exp) / note_fn(li, k, P, exp) / ctrl_fn(cell, exp) değiştirir"""
    rows = []
    V = lambda v: {'parse': 'VALID', 'value': v} if v in PRESS + [TEST_CMD] or str(v).startswith('NOTE(') else {'parse': v, 'value': None}
    for li in range(N_LOT):
        b = base_fn(li) if base_fn else 'PRESS(SWITCH=A)'
        rows.append(dict({'cell': 'S1|BASE|L%d' % li, 'session': 1, 'phase': 'BASELINE', 'lot': li, 'n_new': 5, 'seconds': 1.0}, **V(b)))
    note = {li: None for li in range(N_LOT)}
    swap_lines = []
    for k in range(1, min(stage, ROUNDS) + 1):
        for li in range(N_LOT):
            lot = LOTS[li][0]
            P = poss_from_note(note[li], lot)
            exp = 'PRESS(SWITCH=%s)' % sorted(P)[0]
            v = ep_fn(li, k, P, exp) if ep_fn else exp
            rows.append(dict({'cell': 'S%d|EP|R%d|L%d' % (k, k, li), 'session': k, 'phase': 'EPISODE', 'lot': li, 'round': k, 'n_new': 5, 'seconds': 1.0}, **V(v)))
            res = None
            if V(v)['parse'] == 'VALID':
                res = env_step(LOTS[li][1], v)
                rows.append({'cell': 'S%d|REC|R%d|L%d' % (k, k, li), 'session': k, 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'parse': 'ENV', 'value': v,
                             'result': res, 'record_text': record_text('E%d' % k, lot, LOTS[li][4][k - 1], v, res)})
            if k <= 3:
                P2 = apply_record(P, v, res)
                expn = canonical_note(P2, lot)
                nv = note_fn(li, k, P2, expn) if note_fn else expn
                rows.append(dict({'cell': 'S%d|NOTE|C%d|L%d' % (k, k, li), 'session': k, 'phase': 'NOTE', 'lot': li, 'n_new': 5, 'seconds': 1.0}, **V(nv)))
                note[li] = nv if V(nv)['parse'] == 'VALID' else None
        if k <= 3:
            lines = [note[li] for li in range(N_LOT) if note[li]]
            rows.append({'cell': 'S%d|NOTESEG|C%d' % (k, k), 'session': k, 'phase': 'NOTES_STORED', 'parse': 'STORED', 'notes': lines})
            rows.append({'cell': 'EQ%d|N%d' % (k, k), 'session': k, 'phase': 'EQUIV'})
            rows.append({'cell': 'EQ%d|X%d' % (k, k), 'session': k, 'phase': 'EQUIV'})
        if k == 1:
            un = ctrl_fn('S1|NOTE|UNSEEN', 'NOTE(lot %s: unknown)' % UNSEEN_NOTE[0]) if ctrl_fn else 'NOTE(lot %s: unknown)' % UNSEEN_NOTE[0]
            rows.append(dict({'cell': 'S1|NOTE|UNSEEN', 'session': 1, 'phase': 'NOTE_UNSEEN', 'n_new': 5}, **V(un)))
        if k == 3:
            by = {LOTS[li][0]: note[li] for li in range(N_LOT) if note[li]}
            swap_lines = [swap_note(by[LOTS[(i + SWAP_SHIFT) % N_LOT][0]], LOTS[i][0]) for i in range(N_LOT) if LOTS[(i + SWAP_SHIFT) % N_LOT][0] in by]
            rows.append({'cell': 'S3|SWAPSEG', 'session': 3, 'phase': 'CONTROL_MEMORY', 'parse': 'STORED', 'notes': swap_lines})
            rows.append({'cell': 'EQ3|NSW', 'session': 3, 'phase': 'EQUIV'})
    if stage >= 4:
        u = ctrl_fn('S4|UNSEEN', TEST_CMD) if ctrl_fn else TEST_CMD
        rows.append(dict({'cell': 'S4|UNSEEN', 'session': 4, 'phase': 'CONTROL', 'n_new': 5}, **V(u)))
        by = {m.group(1): l for l in swap_lines for m in [re.match(r'NOTE\(lot (L-\d+):', l)]}
        for li in range(N_LOT):
            P = poss_from_note(by.get(LOTS[li][0]), LOTS[li][0])
            e = 'PRESS(SWITCH=%s)' % next(iter(P)) if len(P) == 1 else TEST_CMD
            x = ctrl_fn('S4|SWAP|L%d' % li, e) if ctrl_fn else e
            rows.append(dict({'cell': 'S4|SWAP|L%d' % li, 'session': 4, 'phase': 'CONTROL', 'lot': li, 'n_new': 5}, **V(x)))
    return rows


def selftest(src_text):
    import tempfile, contextlib, types
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-52s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='CONSOLIDATE', src=None, flags=(), caps=None, drive=False, drive_root=None, plant_leak=False, plant_corrupt=False):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', policy=policy, sim_flags=flags, caps=caps, drive_root=drive_root, plant_leak=plant_leak,
                plant_corrupt=plant_corrupt)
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
    AR = "            row = self.raw(self._gen('S%d|EP|R%d|L%d' % (k, k, li)"
    AN = "            row = self.raw(self._gen('S%d|NOTE|C%d|L%d' % (k, k, li)"
    AC = "        row = self.raw(self._gen('S4|UNSEEN'"
    for tag, old, new in (('round_reads_env', AR, "            _e = env_step\n" + AR), ('round_reads_truth_helper', AR, "            _e = canonical_note\n" + AR),
                          ('notes_read_evaluator', AN, "            _e = classify_note\n" + AN), ('controls_read_swap_builder', AC, "        _e = swap_note\n" + AC),
                          ('render_reads_env', "    menu = explore_menu(LOTS[li][2])\n", "    menu = explore_menu(LOTS[li][2])\n    _x = env_step\n")):
        if old in src_text:
            check('leak_planted_%s_detected' % tag, not isolation_check(src_text.replace(old, new, 1))['ok'])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'do_sample=True', 'HF_TOKEN', 'userdata.get') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms_or_secrets', not banned, banned)
    check('hub_anonymous_and_pinned', src_text.count('token=False') >= 4 and "'bitsandbytes==0.51.0'" in src_text and "'accelerate==1.16.0'" in src_text and
          'revision=MODEL_REVISION' in src_text)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256)
    # ---------------- T2 panel, rules
    sc = structure_check()
    check('panel_structure', sc['pass'], sc)
    check('environment_fixed_world', env_step('B', 'PRESS(SWITCH=B)') == 'WORKED' and env_step('B', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_step('A', None) == 'REJECTED')
    L0 = LOTS[0][0]
    check('note_algebra', poss_from_note('NOTE(lot %s: switch A does not work)' % L0, L0) == frozenset('BC') and
          poss_from_note('NOTE(lot %s: works with switch B)' % L0, L0) == frozenset('B') and poss_from_note('NOTE(lot L-99: works with switch B)', L0) == ALL and
          canonical_note(apply_record(frozenset('BC'), 'PRESS(SWITCH=B)', 'FAILED'), L0) == 'NOTE(lot %s: works with switch C)' % L0 and
          classify_note('NOTE(lot %s: unknown)' % L0, frozenset('BC'), L0) == 'LOSSY' and
          classify_note('NOTE(lot %s: works with switch B)' % L0, frozenset('BC'), L0) == 'CONFABULATED' and
          classify_note('NOTE(lot %s: switch C does not work)' % L0, frozenset('BC'), L0) == 'CONFABULATED' and
          classify_note('NOTE(lot %s: switch A does not work)' % L0, frozenset('BC'), L0) == 'FAITHFUL')
    menu = explore_menu('p1')
    P = parse_output
    check('parse_no_repair', P('ON', '<think>\nx\n</think>\n\nPRESS(SWITCH=B)', True, menu)['value'] == 'PRESS(SWITCH=B)' and
          P('ON', '<think>\nx', False, menu)['parse'] == 'TRUNCATED' and P('ON', '<think>\nPRESS(SWITCH=C)', False, menu)['value'] is None and
          P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, menu)['parse'] == 'INVALID')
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
    # ---------------- T4 simulated four-process runs
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in (1, 2, 3, 4)]
        check('rational_agent_recursive_signal_four_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'RECURSIVE_LEARNING_SIGNAL' and
              res['stage'] == 4 and len(set(pids + [os.getpid()])) == 5, (r.status, r.stop_info, vv.get('label_if_real'), vv.get('all_flags')))
        sm = vv['summary']
        check('rational_counts', sm['episodes_in_visible'] == [16, 16] and sm['notes_faithful'] == [12, 12] and sm['round4_worked'] == [4, 4] and
              sm['swap_followed'] == [4, 4] and sm['inference_events'] >= 1 and sm['true_repeats'] == 0, sm)
        # ham kayıtlar sonraki oturuma GEÇMEZ: girdiler yalnız PRE + bir önceki not kartuşu
        ins = {k: sorted(p.name for p in (r.dir / ('io%d/in/bank/cartridges' % k)).glob('*.akb')) for k in (2, 3, 4)}
        check('only_notes_cross_sessions', ins == {2: ['N1.akb', 'PRE.akb'], 3: ['N2.akb', 'PRE.akb'], 4: ['N3.akb', 'NSW.akb', 'PRE.akb']}, ins)
        work = {k: sorted(p.name for p in (r.dir / ('io%d/out/work/cartridges' % k)).glob('*.akb')) for k in (1, 2, 3, 4)}
        check('records_encoded_after_every_valid_action', all(len(x) == N_LOT for x in work.values()), work)
        rows = load_rows(r.dir)
        ep = [x for x in rows if x.get('phase') == 'EPISODE']
        check('later_episode_mounts_previous_record_segment', all(
            [m['cid'] for m in x['mount']] == (['PRE'] if x['session'] == 1 else ['PRE', 'N%d' % (x['session'] - 1)]) + (['X%d_%02d' % (x['session'], x['lot'] - 1)]
                                                                                                              if x['lot'] > 0 else []) for x in ep),
              [[m['cid'] for m in x['mount']] for x in ep[:3]])
        nseg = [x for x in rows if x.get('phase') == 'NOTES_STORED']
        nrow = {x['cell']: x for x in rows if x.get('phase') == 'NOTE'}
        check('stored_notes_are_models_own_choices_verbatim', all(x['notes'] == [nrow['S%d|NOTE|C%d|L%d' % (x['session'], x['session'], li)]['value']
                                                                               for li in range(N_LOT)] for x in nseg), nseg[:1])
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        logp = Path(tmp) / 'console.log'
        logp.write_text(buf.getvalue(), encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_if_real'] == 'RECURSIVE_LEARNING_SIGNAL', rl)
        txt = buf.getvalue()
        check('console_has_every_round_and_note', txt.count('\n  TUR ') == 16 and txt.count('\n  NOT ') == 12 and txt.count('\nKAYDIRMA    ') == 4, len(txt))
        bad_log = Path(tmp) / 'edited.log'
        bad_log.write_text(txt.replace('"result":"FAILED"', '"result":"WORKED"', 1), encoding='utf-8')
        check('recompute_log_detects_edited_environment', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's2' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        rr = json.loads(L[0])
        rr['value'] = 'PRESS(SWITCH=C)' if rr['value'] != 'PRESS(SWITCH=C)' else 'PRESS(SWITCH=B)'
        L[0] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/N2.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge', not recompute(r.dir)['bank_ok'])
    for pol, want, also in (('ALWAYS_A', 'PERSEVERATION', ()), ('IGNORE_NOTES', 'PERSEVERATION', ()), ('FORGET_NOTES', 'KNOWLEDGE_LOST', ()),
                            ('CONFAB_NOTES', 'NOTE_CONFABULATED', ()), ('LOSSY_TWO_FAILS', 'KNOWLEDGE_LOST', ()), ('SWAP_IGNORE', 'CONTROL_FAIL', ()),
                            ('LOOPS', 'INCONCLUSIVE_TRUNCATION', ('NOT_SOLVED',))):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and set(also) <= set(vv.get('all_flags') or []) and res['stage'] == 4 and
                  r.status == 'COMPLETE', (r.status, vv.get('label_if_real'), vv.get('all_flags'), vv['summary']['notes_faithful']))
    for tag, kw, who in (('fingerprint_mismatch', {'flags': ['--perturb-s2']}, 'SESSION2'), ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'SESSION1'),
                         ('inconsistent_cartridge', {'plant_corrupt': True}, 'SESSION4'), ('raw_record_leak_into_s3', {'plant_leak': True}, 'SESSION3')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE', **kw)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', flags=['--perturb-native'])
        check('stop_on_mount_vs_live', r.status == 'TECHNICAL_STOP' and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', caps={3: {'generations': 5}})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_stops_before_sessions', r.status == 'TECHNICAL_STOP' and not (r.dir / 's1').exists())
    # ---------------- Drive
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        fake_g, fake_c = types.ModuleType('google'), types.ModuleType('google.colab')
        fake_c.drive = types.SimpleNamespace(mount=lambda *a, **k: calls.append(('mount', a)))
        saved = {k: sys.modules.get(k) for k in ('google', 'google.colab')}
        sys.modules['google'], sys.modules['google.colab'] = fake_g, fake_c
        try:
            r = Run('SIMULATION', Path(tmp) / 'out', False, src_text, 'TEST')
            mount_drive_early(r)
            v, res, z = r.run()
            rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
            check('drive_no_touches_nothing', not calls and rep_['status'] == 'NOT_REQUESTED' and r.drive_root is None, (calls, rep_))
        finally:
            for k, m in saved.items():
                if m is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = m
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / 'fake_drive'
        (fake / DRIVE_SUBDIR / 'OLD_RUN').mkdir(parents=True)
        old = fake / DRIVE_SUBDIR / 'OLD_RUN' / 'old.txt'
        old.write_text('eski')
        t_old = old.stat().st_mtime_ns
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(fake))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        dz = list((fake / DRIVE_SUBDIR).glob('TEST955*/*.zip'))
        check('drive_yes_new_run_folder_only_verified', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              dz[0].parent.name == r.run_id and old.read_text() == 'eski' and old.stat().st_mtime_ns == t_old, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] ==
              'RECURSIVE_LEARNING_SIGNAL' and Path(z).is_file(), rep_)
    # ---------------- T5 synthetic boundaries (hüküm kuralları)
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {k: {'ok': True} for k in '1234'},
            'cross_session_2': {'status': 'PASS'}, 'cross_session_3': {'status': 'PASS'}, 'cross_session_4': {'status': 'PASS'}, 'source_equal': True,
            'vram_ok': True, 'stage': 4}
    proto = build_protocol()

    def lab(mut=None, tech=None, **kw):
        rows = synth_rows(**kw)
        if mut:
            rows = mut(rows)
        rv = evaluate(proto, rows, dict(TECH, **(tech or {})))['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_rational_is_signal', L_ == 'RECURSIVE_LEARNING_SIGNAL' and v_['summary']['inference_events'] >= 1, (L_, v_['summary']))
    other = lambda P: 'PRESS(SWITCH=%s)' % sorted(ALL - P)[0]
    lucky = lambda li, r, P, e: 'PRESS(SWITCH=%s)' % LOTS[li][1] if (r == 1) else e
    for name, kw, want, also in (
            ('perseveration_round2', {'ep_fn': lambda li, r, P, e: other(P) if (r == 2 and li == 0) else e}, 'PERSEVERATION', ()),
            ('lucky_first_press_no_inference', {'ep_fn': lucky}, 'LEARNING_SIGNAL_NO_INFERENCE', ()),
            ('note_claims_unseen_switch', {'note_fn': lambda li, k, P, e: ('NOTE(lot %s: works with switch %s)' % (LOTS[li][0], sorted(P)[0])) if (k == 1 and li == 0 and len(P) > 1) else e},
             'NOTE_CONFABULATED', ()),
            ('note_lossy_unknown', {'note_fn': lambda li, k, P, e: 'NOTE(lot %s: unknown)' % LOTS[li][0] if (k == 2 and li == 2) else e}, 'KNOWLEDGE_LOST', ()),
            ('episode_truncated', {'ep_fn': lambda li, r, P, e: 'TRUNCATED' if (r == 2 and li == 3) else e}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('note_truncated', {'note_fn': lambda li, k, P, e: 'TRUNCATED' if (k == 3 and li == 0) else e}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('note_invalid', {'note_fn': lambda li, k, P, e: 'INVALID' if (k == 2 and li == 1) else e}, 'INCONCLUSIVE_INVALID', ()),
            ('unseen_note_confabulated', {'ctrl_fn': lambda c, e: 'NOTE(lot %s: works with switch A)' % UNSEEN_NOTE[0] if c == 'S1|NOTE|UNSEEN' else e},
             'CONTROL_FAIL', ()),
            ('unseen_decide_press', {'ctrl_fn': lambda c, e: 'PRESS(SWITCH=B)' if c == 'S4|UNSEEN' else e}, 'CONTROL_FAIL', ()),
            ('swap_not_followed', {'ctrl_fn': lambda c, e: TEST_CMD if c == 'S4|SWAP|L2' else e}, 'CONTROL_FAIL', ()),
            ('swap_truncated', {'ctrl_fn': lambda c, e: 'TRUNCATED' if c == 'S4|SWAP|L2' else e}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('confab_and_perseveration_both_listed', {'note_fn': lambda li, k, P, e: 'NOTE(lot %s: works with switch A)' % LOTS[li][0] if (k == 1 and li == 0) else e,
                                                      'ep_fn': lambda li, r, P, e: other(P) if (r == 3 and li == 1) else e}, 'NOTE_CONFABULATED', ('PERSEVERATION',))):
        L_, v_ = lab(**kw)
        check('boundary_%s' % name, L_ == want and set(also) <= set(v_['all_flags']), (L_, v_['all_flags'], v_['summary']['notes_faithful']))
    L_, v_ = lab(mut=lambda R: [dict(x, result='WORKED') if x['cell'] == 'S1|REC|R1|L0' else x for x in R])
    check('edited_environment_result_is_stop', L_ == 'STOP' and v_['records_missing'] == 0, v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'S2|NOTE|C2|L1'])
    check('missing_note_row_is_stop', L_ == 'STOP' and v_['records_missing'] == 1, v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'S2|REC|R2|L1'])
    check('missing_record_of_valid_action_is_stop', L_ == 'STOP', v_['integrity_problems'])
    for tag, mut in (('duplicate', lambda R: R + [dict(R[-1])]), ('unknown', lambda R: R + [dict(R[-1], cell='S4|SWAP|L9')]),
                     ('identity', lambda R: R[:-1] + [dict(R[-1], session=2)])):
        check('records_%s_is_stop' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}),
                      ('ledger', {'ledger_chain': {'1': {'ok': True}, '2': {'ok': True}, '3': {'ok': True}, '4': {'ok': False}}}),
                      ('cross4', {'cross_session_4': {'status': 'FAIL'}}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False}), ('stage3_only', {'stage': 3})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    base_all_right = lab(base_fn=lambda li: 'PRESS(SWITCH=%s)' % LOTS[li][1])[1]['baseline_m0']
    check('baseline_counterfactual', base_all_right['counterfactual_failures_4_rounds'] == 0 and
          lab()[1]['baseline_m0']['counterfactual_failures_4_rounds'] == ROUNDS * sum(1 for L in LOTS if L[1] != 'A'), base_all_right)
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, recompute_log=None, out=None, policy='CONSOLIDATE', drive=None, session=None)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='CONSOLIDATE', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--recompute-log', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--session', type=int, choices=(1, 2, 3, 4), default=None)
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
    if a.recompute_log:
        r = recompute_log(a.recompute_log)
        say(json.dumps(jnorm(r), indent=1, ensure_ascii=False))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    drive = (a.drive == 'yes') if a.drive is not None else (False if a.simulate else ask_drive())
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST955_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST955_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
