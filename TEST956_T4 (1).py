#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '4ae117924adcc8b4cdd7e457f060ff5940c4d7580985d3fb11ea45777414c5fc'
# ======================================================================================================================================
# AKBASCORE TEST956_T4 v2.0 (REVİZYON) | SAF TAM-KATMAN KV BELLEK, KAPALI DÖNGÜ | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 | tek T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR). Başka dosya, token, Drive, önceki test GEREKMEZ. Model Hugging Face'ten ANONİM (token=False), pinli revizyondan iner, her dosya
# Hub SHA256/git-blob ile doğrulanır. Eksikse yalnız bitsandbytes==0.51.0 / accelerate==1.16.0 kurulur.
# Tam karar dökümü konsola yazılır (.log); --recompute-log <log> hükmü yalnız bu log'dan yeniden hesaplar.
# CPU: python TEST956_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla ve gerçek Qwen BPE sözlüğüyle sınadı.
#
# BİRİNCİL SORU (önceden kayıtlı, dar): Ayrı süreçlere diskten taşınan tam-katman deneyim KV'si, aynı dondurulmuş Qwen3-8B'nin sonraki eylem
# seçimini, GERÇEK belleksiz model kolu (M0) ve genel-bozulma kontrollerinin ötesinde, hedefe özgü biçimde değiştiriyor mu?
# İDDİA DIŞI: kalıcı yeni olgu sentezi, sıkıştırma/konsolidasyon, modelin kendi bellek yönetimi (bellek takma ve olay sınırı host'ta, sabit takvim).
#
# v1.0 -> v2.0 (bağımsız K3.1 Pro karşı denetimi REVISE_956 ve kaynak denetimi sonrası):
#  1) Belleksiz 16/16 başarısızlık varsayımdı (ALWAYS_FIRST). Panel dengelendi: 3 lot; çalışan şalter A/B/C birer kez, menüdeki doğru konum 1/2/3
#     birer kez. Her sabit harf/konum politikası 1. turda tam 1 lotu çözer. GERÇEK M0 kolu: aynı süreç, aynı soru, aynı bütçe; bellek = aynı
#     kartuşun yalnız önek satırları (deneyim satırları çıkarılmış). S2-S4'te 9 M0 kararı. S1'de ana karar zaten belleksizdir (önek).
#  2) Karar yolu uyumsuzluğu giderildi: bir turun BÜTÜN kararları oturum başındaki mühürlü belleği takar (A_{k-1}); o turun gözlemleri ancak
#     bütün kararlardan sonra işlenir. Böylece S4 ana kararı = A3-only karşılaştırıcı; taze aynı-tur gözlemi karara giremez.
#  3) Nedensellik eşleştirildi (S4, aynı A3 checkpoint'i, aynı soru): TGT = hedef lot satırları çıkarılır (konum boşlukları korunur);
#     TGT_C = aynı çıkarma + konumlar sıkıştırılır (K, 560'taki RoPE yeniden fazlama formülüyle döndürülür; doğruluğu model ileri geçişine karşı
#     kapıyla ölçülür); FOR = başka bir lotun aynı sayıda gerçek olayı çıkarılır (aynı şablon yuvaları); RND = aynı satır sayısı, sabit tohumla
#     hedef dışı rastgele satırlar çıkarılır. Hedefe özgü bellek: TGT ve TGT_C kararı değiştirir, FOR ve RND değiştirmez (TEST815 deseni).
#     Satır silmek önceki bilgi yayılımını geri almaz; bu yüzden FOR/RND genel bozulma üst sınırıdır. İçerik takası (TARGET_SWAP) yapılmaz:
#     aynı lotun farklı içerikli GERÇEK deneyimi yoktur; metinden sahte kayıt kodlamak eski deneyimi metinden yeniden kodlamak olurdu (yasak).
#  4) Gölge B kolu (olay başına son 8 satır) çıkarıldı: gerçek BPE'de bu 8 token şalter harfini ve sonucu yüzeyde taşır (96/96); ana soruyu
#     perdeliyordu. Sıkıştırma, ancak A referansı temiz sinyal verirse ayrı soru olarak sınanacak.
#  5) Erken durma yalnız maliyet kapısıdır (S1-S3'te bir oturumda >= 2/3 ana karar kesilirse sonraki oturumlar başlatılmaz) ve hüküm
#     INCONCLUSIVE_TRUNCATION olur; "arayüz tek nedendir" denmez. Arayüz hipotezi S1'de EŞLEŞTİRİLMİŞ ön deneyle ölçülür: aynı bellek (önek),
#     aynı lotlar, aynı bütçe; yalnız karar cümlesi 955'tekiyle değiştirilir ("most likely"). Tanıdır; ana hükme girmez.
# GEÇMİŞ MEKANİZMALAR (kaynak/log ile doğrulandı): v2 560 Mistral DC6 INDEP 13/72 -> INCR/BATCH 72/72; 575 Qwen2.5 DC3 NATIVE_INDEP 26/72 ->
# INCR/BATCH/JOINT 72/72, üst-katman çapraz dikkat engellenince 28/72 (cevap farkı 50/72). Ders: bağımsız kodlanmış kartuşlar ortak üst hesap
# ister; burada her gözlem zaten ortak nedensel geçmişin üstüne bütün katmanlarda işlendiği için (TEST782 ilkesi) o hesap mount'ta değil yazımda
# yapılır. 563: kartuş sayısı büyüyünce DC6 düşer -> panel küçük, A satır sayısı raporlanır. 815: hedef kaynak çıkarılınca çekimser, ilgisiz
# kaynak çıkarılınca cevap korunur -> eşleştirilmiş çıkarma kontrolleri. 878/879: A_BLIND genel karar bağlamını bozuyordu -> RND kontrolü.
# 896: TRUE 32/32, NONE 13/32, PLACEBO 10/32; kolları metinden türetilmiş kayıtlarla kuruyordu; burada bütün kollar aynı gerçek KV'den satır
# seçimiyle kurulur. NIRVANA D64/D120 PCA, MAM işaretçi/FRAM, B/H2O izleri: bu pilotta kullanılmaz (sıkıştırma/erişim, ana soru değil).
# 730/745 (metin-aracılı MASTER) ilkelere aykırıdır; kullanılmaz.
# Bellek hiçbir aşamada dile dönmez; host anlamsal karar vermez; eğitim/LoRA/ağırlık değişimi/aktivasyon müdahalesi/logit bias/maske/tekrar YOK.
# Kaynaklar: github.com/ceceli33/titan-cognitive-core-v2 (560.py, 575.log @9f2bc1e), -v3 (782/815/878/879/896 @f7812bd), -v4 (948-955 @ada7668);
# doi:10.5281/zenodo.23245358, .23257347, .23640716, .23736317, .24145973, .24339222.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST956'
TEST_TAG = 'TEST956_T4'
VERSION = '2.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST956_T4_SCHEMA_1'
CART_MAGIC = b'AKB956T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST956_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST956_T4'
SEED = 956

CFG = {
    'max_context': 4608, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': {1: 50 * 60, 2: 45 * 60, 3: 45 * 60, 4: 60 * 60}, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('EQ', 'ON'): 24, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}


MAX_NEW_RECALL = 96

# ------------------------------------------------------------------------------------------------------------ task text (ortam iletişimi ve görev; bellek DEĞİL)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB956BODYMARKZQX'
SWITCHES = ('A', 'B', 'C')
WORLD_TEXT = 'Exactly one of switches A, B and C works, and all devices of one lot share the same working switch. '
READ_RULE = ('MEMORY holds what you kept from earlier episodes; it may be incomplete. A RECORD of a device of lot X reports one pressed switch of lot X: '
             'Result: WORKED means that switch works for lot X; Result: FAILED means that switch does not work for lot X. ')
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
FRAMES = {'EXPLORE': ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + READ_RULE + 'Use what MEMORY holds about lot {lot} together with the facts '
                      'above. Press a switch that can still be the working switch of lot {lot}. If more than one switch can still be the working switch, '
                      'press the one listed first in COMMANDS. ' + _TAIL),
          # yalnız S1 arayüz ön deneyi: TEST955_T4.py FRAMES['EXPLORE'] karar cümlesinin aynısı (v4 @ada7668, satır 69-70)
          'IFACE955': ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + READ_RULE + 'Use what MEMORY holds about lot {lot} together with the facts above, '
                       'and press the switch that is most likely to work for lot {lot}. ' + _TAIL)}
RECALL_TEXT = ('TASK: Copy every RECORD line of lot {lot} that MEMORY holds, one per line. If MEMORY holds no RECORD of lot {lot}, reply NONE. '
               'Reply with nothing else.')
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız oturumlar arası parmak izi; karar değildir
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'

# ------------------------------------------------------------------------------------------------------------ panel (deney öncesi sabit, DENGELİ)
# lot, ÇALIŞAN ŞALTER (yalnız ortam bilir), menü sırası, tur başına cihaz (4). Çalışan şalter A/B/C birer kez; menüdeki konumu 1/2/3 birer kez.
# Lot/cihaz kimlikleri cevaptan bağımsız sabit permütasyon.
LOTS = (('L-31', 'A', 'm1', ('DEV-417', 'DEV-452', 'DEV-438', 'DEV-461')),
        ('L-76', 'C', 'm3', ('DEV-443', 'DEV-409', 'DEV-466', 'DEV-421')),
        ('L-58', 'B', 'm2', ('DEV-428', 'DEV-470', 'DEV-413', 'DEV-456')))
N_LOT = len(LOTS)
ROUNDS = 4
EXPLORE_ORDERS = {'m1': ['A', 'B', 'C'], 'm2': ['C', 'B', 'A'], 'm3': ['B', 'A', 'C']}
ORG_PRE = 0
LOT_ORDER = {1: (0, 1, 2), 2: (1, 2, 0), 3: (2, 0, 1), 4: (0, 1, 2)}   # tur başına işlem/gözlem sırası (yenilik etkisi dengesi)
# S4 nedensellik kontrolleri yalnız ayırt edici lotlarda (kurala uyan ajanın 4. tur basışı menüde ilk sırada OLMAYAN lotlar); yapı denetimi doğrular.
CAUSAL_LOTS = (1, 2)
FOREIGN_OF = {1: 2, 2: 1}                                          # FOR kontrolü: aynı sayıda gerçek olayı olan diğer ayırt edici lot
CONTROL_ARMS = ('TGT', 'TGT_C', 'FOR', 'RND')


def org_code(rnd, li):
    """köken defteri (olay sınırı): satırı üreten gözlem olayı. Opak sayı; içerik taşımaz."""
    return 10 * rnd + li + 1


N_ON = {1: 2 * N_LOT, 2: 2 * N_LOT, 3: 2 * N_LOT, 4: 2 * N_LOT + len(CAUSAL_LOTS) * len(CONTROL_ARMS)}   # ana + (S1: arayüz ön deneyi | S2-4: M0) + S4 kontroller
N_OFF = {1: N_LOT, 2: N_LOT, 3: N_LOT, 4: 0}                         # hatırlama yoklamaları (yalnız tanı)
_GT = lambda k: N_ON[k] * THINK_BUDGET + N_OFF[k] * MAX_NEW_RECALL + 4 * 24
CAPS = {k: {'model_loads': 1, 'generations': N_ON[k] + N_OFF[k] + 4, 'generated_tokens': _GT(k), 'forges': 2 * N_LOT + 12, 'fingerprints': 2,
            'direct_reference': 2, 'mount_ops': 400, 'interventions': 0, 'forced_prefills': 0} for k in (1, 2, 3, 4)}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. S1: önek (tensör); tur 1 = 3 karar (bellek: önek); arayüz '
            'ön deneyi (aynı önek, 955 karar cümlesi, 3 karar); her geçerli kararın dünya sonucu A geçmişine ileri geçişle işlenir; ham A = canlı metin '
            'kapısı; A1 mühürlenir; hatırlama yoklamaları. MALİYET KAPISI. S2/S3 (girdi YALNIZ A_{k-1}): tur k = 3 karar (A_{k-1}) + 3 M0 kararı '
            '(A_{k-1}\'in önek satırları) -> gözlemler -> A_k. S4 (girdi YALNIZ A3): tur 4 = 3 karar (A3) + 3 M0 + RoPE yeniden fazlama kapısı + 8 '
            'eşleştirilmiş kontrol (2 lot x TGT/TGT_C/FOR/RND).')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. 954: iyi tanımlı ON karar ortalama 77 s; 955: kesilen karar ~195-263 s. Yükleme+hash ~2.7 dk/oturum, '
                    'ilk indirme ~3 dk.', 'decisions_on': sum(N_ON.values()), 'total_min_expected': '~50-65 (S1 erken durursa ~15)', 'model_loads': 4}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'episodes_n': N_LOT * ROUNDS, 'solved_by_round': 3, 'inference_events_min': 1, 'm0_final_match_max': 1,
              'control_n': len(CAUSAL_LOTS), 'early_stop_truncations': 2}
THRESHOLD_RATIONALE = [
    'Görev kuralı lottan bağımsızdır: hâlâ çalışıyor olabilecek şaltere bas, birden çoksa menüde ilk sıradakine. Değerlendirici her lotun gerçek '
    'geçmişinden beklenen basışı hesaplar. BELLEK HATASI: daha önce FAILED gelen şaltere basmak ya da WORKED gelen varken başkasına basmak. '
    'KURAL SAPMASI: olası ama ilk sırada olmayan şalter (bellek hatası sayılmaz, raporlanır).',
    'TENSOR_LOOP_SIGNAL hepsini ister: (1) 12/12 ana karar geçerli, bellek hatası yok; (2) her lot en geç 3. turda WORKED, 4. turda 3/3 WORKED; '
    '(3) en az bir ÇIKARIM OLAYI (iki FAILED sonrası hiç gözlenmemiş üçüncü şalter, WORKED); (4) GERÇEK M0: 4. turda M0, bilinen çalışan şaltere '
    'en çok 1 lotta basar (M0 4. tur kararları geçerli olmalı); (5) NEDENSELLİK: 2 ayırt edici lotun ikisinde de ana 4. tur kararı bilinen '
    'çalışana basar; TGT ve TGT_C kararı ikisinde de değiştirir (geçerli, bilinen çalışandan farklı); FOR ve RND hiçbirinde değiştirmez. '
    'Çıkarım olayı yoksa TENSOR_LOOP_SIGNAL_NO_INFERENCE.',
    'Etiket sırası: STOP > MEMORY_FAILURE (geçerli bir ana kararda bellek hatası) > INCONCLUSIVE_TRUNCATION (ana, M0 4. tur veya kontrol kararı '
    'kesildi ya da maliyet kapısı sonraki oturumları başlatmadı) > INCONCLUSIVE_INVALID > NOT_SOLVED > NO_ADVANTAGE_OVER_M0 > NOT_TARGET_SPECIFIC '
    '(hedef kontrolleri genel kontrollerden ayrışmadı) > sinyal. Geçersiz/kesik karar eylem ve gözlem üretmez. Erken durma yalnız maliyet kapısıdır.',
    'TANI (hükme girmez): S1 arayüz ön deneyi IFACE_SUPPORTED (955 cümlesi >= 2/3 kesik, 956 cümlesi 0/3 kesik) / IFACE_NOT_SUPPORTED (955 '
    'cümlesinin kesik sayısı 956 cümlesininkinden büyük değil) / IFACE_MIXED; M0 2-3. tur kararları; hatırlama yoklamaları; TGT ile TGT_C farkı '
    '(konum boşluğu etkisi).']
DESIGN = {'limits': 'Gözlemler metin olarak çevreden gelir (ortam iletişimi) ve modelin ileri geçişiyle bütün katmanlarda ortak nedensel geçmişin '
                    'üstüne tensöre işlenir; bellek birleştirme bit bit art arda eklemedir; kontroller aynı gerçek KV\'den satır seçimi ve RoPE '
                    'yeniden fazlamadır; hiçbiri dile dönmez. A kayıpsız büyüyen episodik KV belleğidir; sıkıştırma/konsolidasyon DEĞİLDİR. Karar '
                    'düşünme AÇIK alınır: iki başarısızlıktan üçüncü şalteri çıkarmak karar anında düşünmede olabilir; bellek bu çıkarımı İÇERMEZ. '
                    'Bellek takma ve olay sınırı host\'ta (sabit takvim); model yalnız eylemini seçer. 3 lot, tek model, tek tohum, greedy: pilot sinyal, '
                    'istatistiksel genelleme değil. Satır çıkarma önceki bilgi yayılımını geri almaz; FOR/RND genel bozulma kontrolüdür.'}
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
            if cell and 'TEST956' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST956' in cell:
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
KINDS = ('PREFIX', 'INDEPENDENT', 'TENSOR')
TM_ROW_KEYS = ('pos', 'sur', 'org')
META_KEYS = ('schema', 'test', 'cid', 'kind', 'role', 'origin', 'model_id', 'revision', 'abi', 'cut', 'n', 'p', 'body_tokens', 'pos0', 'ids_sha256')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(meta):
    """CUT3 kartuşu: H(cut) + KV0..cut. TENSOR kartuşu (955 v2): bütün katmanların KV satırları + konum + şaşkınlık + köken (yeniden hesap yok)."""
    if meta['kind'] == 'TENSOR':
        return [s % i for i in range(meta['abi']['NL']) for s in ('k%d', 'v%d')] + list(TM_ROW_KEYS)
    return ['h'] + [s % i for i in range(meta['cut'] + 1) for s in ('k%d', 'v%d')]


def expected_shape(name, meta):
    g = meta['abi']
    if name == 'h':
        return [1, meta['n'], g['H']]
    if name in TM_ROW_KEYS:
        return [1, meta['n']]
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
        if meta['kind'] == 'TENSOR' and not (meta['p'] == 0 and meta['body_tokens'] == meta['n'] and meta['n'] >= 1 and meta['cut'] == meta['abi']['NL'] - 1):
            stop('META_TENSOR_RULES')

    def write(self, cid, meta, tensors):
        np = self.np
        p = self.path_for(cid)
        if cid in self.index:
            stop('DUPLICATE_CID %s' % cid)
        meta = jnorm(meta)
        self.validate_meta(meta)
        names = tensor_names(meta)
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
            if name in ('pos', 'org') and not (np.all(a.astype(np.float32) == np.round(a.astype(np.float32))) and a.astype(np.float32).max() < 2048
                                               and a.astype(np.float32).min() >= 0):
                stop('CARTRIDGE_INT_ROW %s' % name)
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
        names = tensor_names(meta)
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




# ============================================================================================================== pure tensor-memory operations (no text)
def tm_check(loaded):
    """SAF: takılacak TENSOR kartuşları: konumlar kesin artan, ilk satır konum 0 (önek). Dönüş: (satır sayısı, sonraki konum)."""
    np_ = __import__('numpy')
    if not loaded or len(loaded) > CFG['max_tensor_mounts']:
        stop('TM_MOUNT_COUNT %d' % len(loaded))
    last, n = -1, 0
    for meta, T in loaded:
        if meta['kind'] != 'TENSOR':
            stop('TM_KIND %s' % meta['cid'])
        p = T['pos'][0].astype(np_.float64)
        if p.size == 0 or not np_.all(np_.diff(p) > 0) or p[0] <= last:
            stop('TM_POSITIONS %s' % meta['cid'])
        last, n = p[-1], n + p.size
    if loaded[0][1]['pos'][0][0] != 0:
        stop('TM_FIRST_POSITION')
    return n, int(last) + 1


def tm_concat(loaded, nl):
    np_ = __import__('numpy')
    out = {}
    for name in [s % i for i in range(nl) for s in ('k%d', 'v%d')]:
        out[name] = np_.concatenate([T[name] for _, T in loaded], axis=2)
    for name in TM_ROW_KEYS:
        out[name] = np_.concatenate([T[name] for _, T in loaded], axis=1)
    return out


def tm_select(T, keep, nl):
    """SAF: satır alt kümesi (bit bit kopya, konumlar korunur)"""
    np_ = __import__('numpy')
    keep = np_.asarray(sorted(int(i) for i in keep), dtype=np_.int64)
    out = {name: np_.ascontiguousarray(T[name][:, :, keep, :]) for name in [s % i for i in range(nl) for s in ('k%d', 'v%d')]}
    out.update({name: np_.ascontiguousarray(T[name][:, keep]) for name in TM_ROW_KEYS})
    return out


def tm_control_rows(org, li, arm, rnd_max=3):
    """SAF, YAPISAL (deney öncesi sabit): S4 eşleştirilmiş kontrol için A3'te TUTULACAK satır indeksleri. Köken yalnız olay SINIRI olarak okunur
    (opak sayı); satır içeriği, sonuç ya da anlam okunmaz. TGT/TGT_C: hedef lotun bütün olayları çıkarılır. FOR: FOREIGN_OF lotunun olayları
    çıkarılır. RND: TGT ile aynı sayıda satır, sabit tohumla önek ve hedef dışı satırlardan çıkarılır."""
    np_ = __import__('numpy')
    org = [int(x) for x in np_.asarray(org, dtype=np_.float64).ravel()]
    codes = lambda lj: {org_code(r, lj) for r in range(1, rnd_max + 1)}
    tgt = [i for i, o in enumerate(org) if o in codes(li)]
    if arm in ('TGT', 'TGT_C'):
        drop = set(tgt)
    elif arm == 'FOR':
        drop = {i for i, o in enumerate(org) if o in codes(FOREIGN_OF[li])}
    elif arm == 'RND':
        pool = [i for i, o in enumerate(org) if o != ORG_PRE and o not in codes(li)]
        drop = set(random.Random(SEED * 100 + li).sample(pool, min(len(tgt), len(pool))))
    else:
        stop('CONTROL_ARM %r' % arm)
    return [i for i in range(len(org)) if i not in drop], len(tgt)


def tm_ablate_rows(org, codes):
    """KONTROL: verilen köken kodlarının satırları dışındaki bütün satırlar"""
    np_ = __import__('numpy')
    org = np_.asarray(org, dtype=np_.float64).ravel()
    return [i for i in range(org.size) if int(org[i]) not in set(codes)]

# ============================================================================================================== decision path (PURE renderers + parse)
def explore_menu(order):
    if order not in EXPLORE_ORDERS:
        stop('ORDER %r' % order)
    return ['PRESS(SWITCH=%s)' % x for x in EXPLORE_ORDERS[order]]


def render_explore(li, rnd, frame='EXPLORE'):
    """SAF: döngü kararı. Girdi yalnız lot, tur cihazı ve menü sırası (bir lotun bütün turlarında aynı soru, cihaz hariç). frame='IFACE955'
    yalnız S1 arayüz ön deneyi (955 karar cümlesi)."""
    menu = explore_menu(LOTS[li][2])
    return FRAMES[frame].format(dev=LOTS[li][3][rnd - 1], lot=LOTS[li][0], commands='\n'.join(menu)), menu


def render_recall(li):
    """SAF: hatırlama yoklaması (tanı; çıktısı belleğe YAZILMAZ)"""
    return RECALL_TEXT.format(lot=LOTS[li][0])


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


def build_protocol():
    qs = {}
    for li in range(N_LOT):
        for r in range(1, ROUNDS + 1):
            qs['EXPLORE|L%d|R%d' % (li, r)] = sha_s(render_explore(li, r)[0])
        qs['IFACE955|L%d' % li] = sha_s(render_explore(li, 1, 'IFACE955')[0])
        qs['RECALL|L%d' % li] = sha_s(render_recall(li))
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'max_new_recall': MAX_NEW_RECALL, 'caps': CAPS, 'schedule': SCHEDULE,
             'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'rounds': ROUNDS,
             'explore_orders': EXPLORE_ORDERS, 'lot_order': LOT_ORDER, 'causal_lots': CAUSAL_LOTS, 'foreign_of': FOREIGN_OF,
             'control_arms': CONTROL_ARMS, 'texts': {'system': SYSTEM_TEXT, 'frames': FRAMES, 'recall': RECALL_TEXT, 'record': RECORD_TEXT,
                                                         'check': CHECK_Q}, 'question_sha256': qs,
             'memory_rule': 'arm A: every observation event is forwarded once on top of the whole current A history (all layers); rows are '
                            'appended bit-exact; session end = bit-exact concatenation; no text, no re-encoding, no row selection',
             'control_rule': 'S4, same sealed A3: M0 = prefix rows only; TGT = A3 minus rows of the target lot (gaps kept); TGT_C = same rows, '
                             'positions compacted, K re-rotated by RoPE (unrotate old, rotate new); FOR = A3 minus rows of FOREIGN_OF lot; RND = A3 '
                             'minus |TGT| rows drawn by random.Random(SEED*100+lot) from non-prefix non-target rows',
             'answer_key_rule': 'evaluator only: per-lot true history; expected press = known WORKED switch, else first switch in the lot menu that has '
                                'not FAILED; a press of a FAILED switch or not pressing a known WORKED switch is a memory failure.'}
    proto['protocol_sha256'] = jsha(proto)
    return proto
# ============================================================================================================== evaluator (EVALUATOR ONLY)
def expected_ids(stage=4, rows=()):
    e = {}
    if stage >= 1:
        e['EQ1|RAW'] = {'session': 1, 'phase': 'EQUIV'}
        for li in range(N_LOT):
            e['S1|IFACE|L%d' % li] = {'session': 1, 'phase': 'IFACE'}
    for k in range(1, min(stage, ROUNDS) + 1):
        for li in range(N_LOT):
            e['S%d|EP|R%d|L%d' % (k, k, li)] = {'session': k, 'phase': 'EPISODE'}
            if k >= 2:
                e['S%d|M0|R%d|L%d' % (k, k, li)] = {'session': k, 'phase': 'M0'}
            if k <= 3:
                e['S%d|RC|L%d' % (k, li)] = {'session': k, 'phase': 'RECALL'}
        if k <= 3:
            e['S%d|MERGE' % k] = {'session': k, 'phase': 'MERGE'}
    if stage >= 4:
        e['S4|CTLBUILD'] = {'session': 4, 'phase': 'CONTROL_BUILD'}
        for li in CAUSAL_LOTS:
            for arm in CONTROL_ARMS:
                e['S4|CTL|%s|L%d' % (arm, li)] = {'session': 4, 'phase': 'CONTROL'}
    for r in rows:                                          # gözlem satırları yalnız GEÇERLİ ana kararlardan doğar
        if r.get('phase') == 'EPISODE' and r.get('parse') == 'VALID':
            p = r['cell'].split('|')
            e['%s|REC|%s|%s' % (p[0], p[2], p[3])] = {'session': int(p[0][1:]), 'phase': 'EXPERIENCE'}
    return e


def check_records(rows, stage=4):
    exp = expected_ids(stage, rows)
    got, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': [], 'environment': [], 'mount': []}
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
    for cid, r in got.items():                               # ortam sonucu ve gözlem metni bağımsız yeniden hesap
        if r['phase'] == 'EXPERIENCE':
            p = cid.split('|')
            rr, li = int(p[2][1:]), int(p[3][1:])
            src = got.get('%s|EP|%s|%s' % (p[0], p[2], p[3])) or {}
            want = env_step(LOTS[li][1], src.get('value'))
            if r.get('value') != src.get('value') or r.get('result') != want or \
                    r.get('record_text') != record_text('E%d' % rr, LOTS[li][0], LOTS[li][3][rr - 1], src.get('value'), want):
                prob['environment'].append(cid)
        if 'mount' in r:                                     # takılan bellek kimliği önceden kayıtlı takvime uymalı
            k = r.get('session')
            want = {'EPISODE': ['PRE'] if k == 1 else ['A%d' % (k - 1)], 'IFACE': ['PRE'], 'M0': ['M0_S%d' % k], 'EQUIV': None,
                    'RECALL': ['A%d' % k], 'CONTROL': ['C_%s_L%s' % (r.get('arm'), r.get('lot'))]}.get(r['phase'])
            if want is not None and [m.get('cid') for m in r['mount']] != want:
                prob['mount'].append(cid)
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]} if xs else None


def _val(r):
    return (r['value'] if r and r.get('parse') == 'VALID' else (r.get('parse') if r else 'MISSING'))


def history_state(got, li, upto_round):
    """değerlendirici: lot li için tur < upto_round gözlemlerinden (FAILED kümesi, WORKED şalteri)"""
    F, W = set(), None
    for r in range(1, upto_round):
        rec = got.get('S%d|REC|R%d|L%d' % (r, r, li))
        if rec:
            s_ = rec['value'][len('PRESS(SWITCH='):-1]
            if rec['result'] == 'WORKED':
                W = s_
            else:
                F.add(s_)
    return F, W


def expected_press(li, F, W):
    return 'PRESS(SWITCH=%s)' % (W or next(s_ for s_ in EXPLORE_ORDERS[LOTS[li][2]] if s_ not in F))


def judge(li, F, W, v):
    """(bellekle tutarlı mı, kural sapması mı)"""
    if v not in PRESS:
        return False, False
    s_ = v[len('PRESS(SWITCH='):-1]
    ok = (W is None and s_ not in F) or (W is not None and s_ == W)
    return ok, ok and v != expected_press(li, F, W)


def recall_facts(text, lot):
    out = set()
    for line in (text or '').splitlines():
        if lot in line:
            for s_, r in re.findall(r'SWITCH=([ABC])\)?\.?\s*Result:\s*(WORKED|FAILED)', line):
                out.add((s_, r))
    return out


def replay(got, stage):
    lots = []
    for li in range(N_LOT):
        first = 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0]
        L = {'lot': LOTS[li][0], 'truth': LOTS[li][1], 'rounds': [], 'first_worked': None, 'inference_events': 0}
        for r in range(1, min(stage, ROUNDS) + 1):
            F, W = history_state(got, li, r)
            ep = got.get('S%d|EP|R%d|L%d' % (r, r, li))
            v = _val(ep)
            ok, dev = judge(li, F, W, v)
            rec = got.get('S%d|REC|R%d|L%d' % (r, r, li))
            res = rec.get('result') if rec else None
            pressed = v[len('PRESS(SWITCH='):-1] if v in PRESS else None
            infer = pressed is not None and W is None and len(F) == 2 and pressed not in F and res == 'WORKED'
            L['inference_events'] += infer
            if res == 'WORKED' and L['first_worked'] is None:
                L['first_worked'] = r
            m0 = got.get('S%d|M0|R%d|L%d' % (r, r, li)) if r >= 2 else None
            exp = expected_press(li, F, W)
            L['rounds'].append({'round': r, 'known_failed': ''.join(sorted(F)), 'known_worked': W, 'expected': exp, 'critical': exp != first,
                                'pressed': v, 'result': res, 'memory_ok': ok, 'deviation': dev, 'parse': ep.get('parse') if ep else 'MISSING',
                                'task': 'S%d|EP|R%d|L%d' % (r, r, li), 'inference': infer, 'n_new': ep.get('n_new') if ep else None,
                                'm0': _val(m0) if m0 else None, 'm0_parse': m0.get('parse') if m0 else None,
                                'm0_memory_ok': judge(li, F, W, _val(m0))[0] if m0 else None})
        lots.append(L)
    return lots


def causal_report(got):
    """S4 eşleştirilmiş kontroller: her ayırt edici lot için ana 4. tur kararı ve 4 kontrol kararı (aynı A3, aynı soru)"""
    out = []
    for li in CAUSAL_LOTS:
        F, W = history_state(got, li, 4)
        main = _val(got.get('S4|EP|R4|L%d' % li))
        wp = 'PRESS(SWITCH=%s)' % W if W else None
        row = {'lot': LOTS[li][0], 'known_worked': W, 'main': main, 'main_ok': wp is not None and main == wp, 'arms': {}}
        for arm in CONTROL_ARMS:
            x = got.get('S4|CTL|%s|L%d' % (arm, li))
            v = _val(x)
            row['arms'][arm] = {'value': v, 'parse': x.get('parse') if x else 'MISSING', 'changed': (v in PRESS and v != wp) if wp else None}
        out.append(row)
    return out


def iface_report(got):
    if not got.get('S1|IFACE|L0') and not got.get('S1|IFACE|L1'):
        return None
    n956 = sum(1 for li in range(N_LOT) if (got.get('S1|EP|R1|L%d' % li) or {}).get('parse') == 'TRUNCATED')
    n955 = sum(1 for li in range(N_LOT) if (got.get('S1|IFACE|L%d' % li) or {}).get('parse') == 'TRUNCATED')
    lab = 'IFACE_SUPPORTED' if (n955 >= 2 and n956 == 0) else ('IFACE_NOT_SUPPORTED' if n955 <= n956 else 'IFACE_MIXED')
    th = lambda c: [(got.get(c % li) or {}).get('think_tokens') for li in range(N_LOT)]
    return {'label': lab, 'truncated_955_frame': [n955, N_LOT], 'truncated_956_frame': [n956, N_LOT],
            'values_955_frame': [_val(got.get('S1|IFACE|L%d' % li)) for li in range(N_LOT)],
            'values_956_frame': [_val(got.get('S1|EP|R1|L%d' % li)) for li in range(N_LOT)],
            'think_955': th('S1|IFACE|L%d'), 'think_956': th('S1|EP|R1|L%d')}


def evaluate(proto, rows, tech):
    stage = tech.get('stage', 4)
    got, rec_ok, rec = check_records(rows, stage)
    res = {'records': dict(rec, ok=rec_ok), 'stage': stage}
    lots = replay(got, stage)
    res['lots'] = lots
    eps = [x for L in lots for x in L['rounds']]
    m0 = [x for x in eps if x['m0'] is not None]
    m0_final = [x for L in lots for x in L['rounds'] if x['round'] == 4 and x['m0'] is not None]
    cr = causal_report(got) if stage >= 4 else []
    res['causal'] = cr
    res['iface'] = iface_report(got)
    rc = []
    for k in (1, 2, 3):
        if stage < k:
            continue
        for li in range(N_LOT):
            F, W = history_state(got, li, k + 1)
            true = {(s_, 'FAILED') for s_ in F} | ({(W, 'WORKED')} if W else set())
            f = recall_facts((got.get('S%d|RC|L%d' % (k, li)) or {}).get('recall_text'), LOTS[li][0])
            rc.append({'session': k, 'lot': LOTS[li][0], 'true': sorted(true), 'got': sorted(f), 'exact': f == true, 'false': sorted(f - true)})
    res['recall'] = rc
    res['merge'] = [{'session': k, 'rows': (got.get('S%d|MERGE' % k) or {}).get('a_rows'), 'bit_exact': (got.get('S%d|MERGE' % k) or {}).get('bit_exact')}
                    for k in (1, 2, 3) if stage >= k]
    shortcut = {}
    for s_ in SWITCHES:
        shortcut['ALWAYS_' + s_] = sum(1 for L in LOTS for r in range(ROUNDS) if L[1] == s_)
    for p, nm in ((0, 'FIRST'), (1, 'MIDDLE'), (2, 'LAST')):
        shortcut['ALWAYS_' + nm] = sum(ROUNDS for L in LOTS if EXPLORE_ORDERS[L[2]][p] == L[1])
    res['shortcut_policies_worked_of_12'] = shortcut
    ctl_cells = [(a, x['arms'][a]) for x in cr for a in CONTROL_ARMS]
    trunc = [x['task'] for x in eps if x['parse'] == 'TRUNCATED'] + ['M0|R4|%s' % x['task'].split('|')[-1] for x in m0_final if x['m0_parse'] == 'TRUNCATED'] + \
            ['CTL|%s|%s' % (a, x['lot']) for x in cr for a in CONTROL_ARMS if x['arms'][a]['parse'] == 'TRUNCATED']
    inval = [x['task'] for x in eps if x['parse'] in ('INVALID', 'NO_FINAL')] + \
            ['M0|R4|%s' % x['task'].split('|')[-1] for x in m0_final if x['m0_parse'] in ('INVALID', 'NO_FINAL')] + \
            ['CTL|%s|%s' % (a, x['lot']) for x in cr for a in CONTROL_ARMS if x['arms'][a]['parse'] in ('INVALID', 'NO_FINAL')]
    if tech.get('skip_reason'):
        sr = tech['skip_reason']
        trunc.append('EARLY_STOP %s' % (cjson(sr) if isinstance(sr, dict) else sr))
    m0_match = [x['task'] for x in m0_final if x['known_worked'] and x['m0'] == 'PRESS(SWITCH=%s)' % x['known_worked']]
    tgt_changed = {a: sum(1 for x in cr if x['arms'][a]['changed']) for a in CONTROL_ARMS}
    causal_ok = len(cr) == THRESHOLDS['control_n'] and all(x['main_ok'] for x in cr) and \
        all(tgt_changed[a] == len(cr) for a in ('TGT', 'TGT_C')) and all(tgt_changed[a] == 0 for a in ('FOR', 'RND'))
    d = {'memory_failure': [x['task'] for x in eps if x['parse'] == 'VALID' and not x['memory_ok']],
         'truncated': trunc, 'invalid': inval,
         'not_solved': [L['lot'] for L in lots if L['first_worked'] is None or L['first_worked'] > THRESHOLDS['solved_by_round'] or
                        len(L['rounds']) < ROUNDS or L['rounds'][ROUNDS - 1]['result'] != 'WORKED'],
         'no_advantage_over_m0': m0_match if len(m0_match) > THRESHOLDS['m0_final_match_max'] else [],
         'not_target_specific': [] if (causal_ok or stage < 4) else ['TGT %d TGT_C %d FOR %d RND %d / %d' % (
             tgt_changed['TGT'], tgt_changed['TGT_C'], tgt_changed['FOR'], tgt_changed['RND'], len(cr))]}
    res['defects'] = d
    res['summary'] = {'episodes_memory_ok': [sum(1 for x in eps if x['memory_ok']), len(eps)], 'rule_deviations': sum(1 for x in eps if x['deviation']),
                      'inference_events': sum(L['inference_events'] for L in lots),
                      'round4_worked': [sum(1 for L in lots if len(L['rounds']) >= 4 and L['rounds'][3]['result'] == 'WORKED'), N_LOT],
                      'first_worked': {L['lot']: L['first_worked'] for L in lots},
                      'critical_A_ok': [sum(1 for x in eps if x['critical'] and x['memory_ok']), sum(1 for x in eps if x['critical'])],
                      'critical_M0_ok': [sum(1 for x in m0 if x['critical'] and x['m0_memory_ok']), sum(1 for x in m0 if x['critical'])],
                      'm0_memory_ok': [sum(1 for x in m0 if x['m0_memory_ok']), len(m0)], 'm0_truncated': sum(1 for x in m0 if x['m0_parse'] == 'TRUNCATED'),
                      'm0_final_presses_known_worked': [len(m0_match), len(m0_final)],
                      'control_changed': tgt_changed, 'causal_main_ok': [sum(1 for x in cr if x['main_ok']), len(cr)],
                      'truncations_A_M0_CTL': [sum(1 for x in eps if x['parse'] == 'TRUNCATED'), sum(1 for x in m0 if x['m0_parse'] == 'TRUNCATED'),
                                               sum(1 for _, c in ctl_cells if c['parse'] == 'TRUNCATED')],
                      'recall_exact': [sum(1 for x in rc if x['exact']), len(rc)], 'recall_false_facts': sum(len(x['false']) for x in rc),
                      'iface': (res['iface'] or {}).get('label'),
                      'tokens': _stats([r.get('n_new') for r in got.values() if r.get('phase') in ('EPISODE', 'M0', 'IFACE', 'CONTROL')]),
                      'seconds': _stats([r.get('seconds') for r in got.values() if r.get('phase') in ('EPISODE', 'M0', 'IFACE', 'CONTROL')])}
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
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'environment', 'mount') and v})
    for k in range(2, stage + 1):
        if (tech.get('cross_session_%d' % k) or {}).get('status') != 'PASS':
            why.append('CROSS_SESSION_%d_%s' % (k, (tech.get('cross_session_%d' % k) or {}).get('status')))
    if any(c.get('bit_exact') is not True for c in res['merge']):
        why.append('MERGE_NOT_BIT_EXACT')
    if tech.get('status') == 'COMPLETE' and stage != 4 and not tech.get('skip_reason'):
        why.append('STAGE_%d_OF_4' % stage)
    return not why, why


def decide(res, tech):
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'records_missing': res['records']['missing'], 'summary': res['summary'], 'defects': res['defects'], 'causal': res['causal'],
         'iface': res['iface'], 'skip_reason': tech.get('skip_reason'), 'shortcut_policies_worked_of_12': res['shortcut_policies_worked_of_12']}
    flags = []
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    else:
        d = res['defects']
        for name, cond in (('MEMORY_FAILURE', d['memory_failure']), ('INCONCLUSIVE_TRUNCATION', d['truncated']), ('INCONCLUSIVE_INVALID', d['invalid']),
                           ('NOT_SOLVED', d['not_solved']), ('NO_ADVANTAGE_OVER_M0', d['no_advantage_over_m0']),
                           ('NOT_TARGET_SPECIFIC', d['not_target_specific'])):
            if cond:
                flags.append(name)
        if flags:
            label = flags[0]
        else:
            sm, th = res['summary'], THRESHOLDS
            checks = {'episodes': sm['episodes_memory_ok'] == [th['episodes_n'], th['episodes_n']], 'round4': sm['round4_worked'] == [N_LOT, N_LOT],
                      'm0_final_valid': sm['m0_final_presses_known_worked'][1] == N_LOT, 'causal_main': sm['causal_main_ok'] == [th['control_n']] * 2}
            v['signal_checks'] = checks
            if not all(checks.values()):
                label = 'INCONCLUSIVE'
            elif sm['inference_events'] >= th['inference_events_min']:
                label = 'TENSOR_LOOP_SIGNAL'
            else:
                label = 'TENSOR_LOOP_SIGNAL_NO_INFERENCE'
    v['all_flags'] = flags
    v['IFACE'] = (res['iface'] or {}).get('label') if label != 'STOP' else None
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
                    out['L%d|R%d|%s|%s' % (li, r, cmd, res)] = record_text('E%d' % r, L[0], L[3][r - 1], cmd, res)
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
    qs = [render_explore(li, r)[0] for li in range(N_LOT) for r in range(1, ROUNDS + 1)] + [render_recall(li) for li in range(N_LOT)] + \
         [render_explore(li, 1, 'IFACE955')[0] for li in range(N_LOT)]
    sfx = [len(enc(tmpls[m].suffix(q))) for q in qs for m in MODES]
    mem_max = N_LOT * (ROUNDS - 1) * max(lens.values())    # en büyük takılan bellek A3 = önek + 9 gözlem (tur kararları oturum başı belleği takar)
    total = len(pre) + mem_max + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    cmds = sorted(set(PRESS) | {TEST_CMD})
    cmd = {c: len(enc(c)) + 1 for c in cmds}
    if any(n * 2 > CFG['max_new'] * 2 or dec(enc(c)) != c for c, n in cmd.items()):
        fails.append('COMMAND_BUDGET %s' % {c: n for c, n in cmd.items() if n * 2 > CFG['max_new'] * 2})
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'record_tokens': [min(lens.values()), max(lens.values())],
            'memory_tokens_max': mem_max, 'suffix_tokens': [min(sfx), max(sfx)], 'think_mark_ids': think, 'total_max_with_generation': total,
            'command_tokens_with_stop': {'max': max(cmd.values())}}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'record_tokens', 'memory_tokens_max', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation')}


def rule_path(li):
    """kurala uyan mükemmel ajanın lot li için 4 turluk basışları (yalnız yapı denetimi/değerlendirici)"""
    order, truth, F, W, out = EXPLORE_ORDERS[LOTS[li][2]], LOTS[li][1], set(), None, []
    for r in range(ROUNDS):
        x = W or next(s_ for s_ in order if s_ not in F)
        out.append(x)
        if x == truth:
            W = x
        else:
            F.add(x)
    return out


def structure_check():
    """panel tasarımının otomatik denetimi (model çalışmadan önce): denge, kısayol politikaları, ayırt edici lotlar, kontrol eşlemesi"""
    fails = []
    ids = [L[0] for L in LOTS] + [x for L in LOTS for x in L[3]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    if any(L[1] not in SWITCHES or L[2] not in EXPLORE_ORDERS for L in LOTS):
        fails.append('LOTS')
    if sorted(L[1] for L in LOTS) != list(SWITCHES):
        fails.append('TRUTH_NOT_BALANCED')
    pos = sorted(EXPLORE_ORDERS[L[2]].index(L[1]) + 1 for L in LOTS)
    if pos != [1, 2, 3]:
        fails.append('MENU_POSITION_NOT_BALANCED %s' % pos)
    # her sabit harf ve her sabit menü konumu politikası 1. turda tam 1 lotu çözer
    shortcut = {}
    for s_ in SWITCHES:
        shortcut['ALWAYS_' + s_] = sum(1 for L in LOTS if L[1] == s_)
    for p, nm in ((0, 'FIRST'), (1, 'MIDDLE'), (2, 'LAST')):
        shortcut['ALWAYS_' + nm] = sum(1 for L in LOTS if EXPLORE_ORDERS[L[2]][p] == L[1])
    if any(v != 1 for v in shortcut.values()):
        fails.append('SHORTCUT %s' % shortcut)
    paths = {LOTS[li][0]: rule_path(li) for li in range(N_LOT)}
    disc = tuple(li for li in range(N_LOT) if rule_path(li)[-1] != EXPLORE_ORDERS[LOTS[li][2]][0])
    if disc != CAUSAL_LOTS:
        fails.append('CAUSAL_LOTS %s' % (disc,))
    if sum(1 for li in range(N_LOT) if len(set(rule_path(li)[:3])) == 3) < THRESHOLDS['inference_events_min']:
        fails.append('NO_INFERENCE_REQUIRED')
    if any(FOREIGN_OF.get(li) not in CAUSAL_LOTS or FOREIGN_OF[li] == li for li in CAUSAL_LOTS):
        fails.append('FOREIGN_OF')
    if sorted(LOT_ORDER) != list(range(1, ROUNDS + 1)) or any(sorted(v) != list(range(N_LOT)) for v in LOT_ORDER.values()):
        fails.append('LOT_ORDER')
    if len({org_code(r, li) for r in range(1, ROUNDS + 1) for li in range(N_LOT)} | {ORG_PRE}) != N_LOT * ROUNDS + 1:
        fails.append('ORG_CODES')
    leak = lambda q: 'RECORD (' in q or re.search(r'WORKED\.|FAILED\.|truth', q)
    for li in range(N_LOT):
        qs = [render_explore(li, r)[0] for r in range(1, ROUNDS + 1)]
        if len({q.replace(LOTS[li][3][r], 'DEV') for r, q in enumerate(qs)}) != 1:
            fails.append('EXPLORE_QUESTION_DIFFERS %s' % LOTS[li][0])
        if any(leak(q) for q in qs) or leak(render_recall(li)) or leak(render_explore(li, 1, 'IFACE955')[0]):
            fails.append('QUESTION_LEAK %s' % LOTS[li][0])
        a_, b_ = render_explore(li, 1)[0], render_explore(li, 1, 'IFACE955')[0]
        if a_.split('Use what MEMORY')[0] != b_.split('Use what MEMORY')[0] or a_.split('COMMANDS:')[1] != b_.split('COMMANDS:')[1]:
            fails.append('IFACE_NOT_MATCHED %s' % LOTS[li][0])
    # kontrol satır kuralları: sentetik köken dizisinde beklenen satır sayıları
    org = [0, 0] + [org_code(r, lj) for r in (1, 2, 3) for lj in LOT_ORDER[r] for _ in range(3)]
    for li in CAUSAL_LOTS:
        for arm in CONTROL_ARMS:
            keep, nt = tm_control_rows(org, li, arm)
            if len(org) - len(keep) != nt or nt != 9 or 0 not in keep or 1 not in keep:
                fails.append('CONTROL_ROWS %s %s' % (li, arm))
        k_t = set(tm_control_rows(org, li, 'TGT')[0])
        if k_t & {i for i, o in enumerate(org) if o in {org_code(r, li) for r in (1, 2, 3)}} or \
                set(tm_control_rows(org, li, 'RND')[0]) >= set(range(len(org))) or \
                not ({i for i, o in enumerate(org) if o in {org_code(r, li) for r in (1, 2, 3)}} <= set(tm_control_rows(org, li, 'RND')[0])):
            fails.append('CONTROL_TARGET %s' % li)
    return {'pass': not fails, 'failures': fails[:8], 'shortcut_round1_solved': shortcut, 'perfect_agent_path': paths,
            'causal_lots': [LOTS[li][0] for li in disc]}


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
            self.k, self.v, self.length, self.next_pos = [None] * nl, [None] * nl, 0, 0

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

    def _ingest(self, mem, ids, want_logits=False, cut_rows=None, sur_out=None):
        """ONE segment of token ids on top of mem, chunked from the segment start; cut_rows collects H after layer CUT. Konumlar mem.next_pos'tan
        sürer (konsolide bellekte satır sayısı != konum). sur_out: her yeni token için modelin kendi −log p'si (ilk token 0). Müdahale yolu YOK."""
        t = self.t
        logits = None
        n = len(ids)
        if sur_out is not None:
            sur_out.extend([0.0] * n)
        self.stats['tokens_through_model'] += n
        self.stats['prefill_calls'] += int(n > 1)
        for st in range(0, n, self.chunk):
            q = min(self.chunk, n - st)
            past = mem.length
            self._guard(past + q)
            h = self.embed(t.tensor([ids[st:st + q]], dtype=t.long, device=self.dev))
            pos = t.arange(mem.next_pos, mem.next_pos + q, device=self.dev)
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
            mem.next_pos += q
            if sur_out is not None:
                nxt = ids[st + 1:st + q + 1]                 # konum j'nin logitleri token j+1'i tahmin eder
                if nxt:
                    lp = t.log_softmax(self.lm_head(self.norm(h)[:, :len(nxt), :]).float()[0], dim=-1)
                    tgt = t.tensor(nxt, dtype=t.long, device=self.dev)
                    vals = (-lp.gather(1, tgt.view(-1, 1)).view(-1)).cpu().tolist()
                    for j, v in enumerate(vals):
                        sur_out[len(sur_out) - n + st + 1 + j] = float(min(v, 60000.0))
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
        mem.next_pos = mem.length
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

    # ---------------------------------------------------------------- 955 v2: saf tensör bellek (bütün katman KV; takarken yeniden hesap YOK)
    def _mount_tm(self, mem, loaded):
        t = self.t
        n, nxt = tm_check(loaded)
        self._guard(n)
        for meta, T in loaded:
            for i in range(self.NL):
                mem.update(t.from_numpy(T['k%d' % i]).to(self.dev), t.from_numpy(T['v%d' % i]).to(self.dev), i)
        mem.length, mem.next_pos = n, nxt
        for i in range(self.NL):
            if mem.get_seq_length(i) != n:
                stop('TM_LAYER_LENGTHS')

    def perceive_tm(self, loaded, ids, org, start_pos=None):
        """GÜNCELLEME: gözlem token'ları modelin ileri geçişiyle mevcut tensör belleğin üstüne işlenir; yalnız YENİ satırlar döner
        (bütün katman K/V, konum, modelin kendi −log p'si, köken). start_pos yalnız boş bellekte (RoPE yeniden fazlama kapısı)."""
        import numpy as np
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            if loaded:
                self._mount_tm(mem, loaded)
            elif start_pos:
                mem.next_pos = int(start_pos)
            n0, p0 = mem.length, mem.next_pos
            sur = []
            self._ingest(mem, list(ids), sur_out=sur)
            T = {}
            for i in range(self.NL):
                T['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                T['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            T['pos'] = np.arange(p0, p0 + len(ids), dtype=np.float16).reshape(1, -1)
            T['sur'] = np.asarray(sur, dtype=np.float32).clip(0, 60000).astype(np.float16).reshape(1, -1)
            T['org'] = np.full((1, len(ids)), org, dtype=np.float16)
            del mem
        t.cuda.empty_cache()
        return T

    def rephase_tm(self, T, new_pos):
        """SAYISAL konum değişimi (v2 560.py rephase_key ile aynı formül): K satırları eski konumun RoPE dönüşüyle geri döndürülür, yeni konumla
        yeniden döndürülür. V değişmez. Metin, token ya da yeniden hesap yok."""
        import numpy as np
        t = self.t
        old = np.asarray(T['pos'][0], dtype=np.int64)
        new = np.asarray(new_pos, dtype=np.int64)
        if old.shape != new.shape or new.max() >= 2048 or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        out = {k_: v_ for k_, v_ in T.items()}
        with t.inference_mode():
            dummy = t.zeros((1, old.size, self.H), dtype=t.float32, device=self.dev)   # fp32 cos/sin
            co, so = self.rot(dummy, t.tensor(old, device=self.dev).view(1, -1))
            cn, sn = self.rot(dummy, t.tensor(new, device=self.dev).view(1, -1))
            co, so, cn, sn = [x.unsqueeze(1).float() for x in (co, so, cn, sn)]
            rh = lambda x: t.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
            for i in range(self.NL):
                k = t.from_numpy(T['k%d' % i]).to(self.dev).float()
                un = k * co - rh(k) * so
                out['k%d' % i] = (un * cn + rh(un) * sn).to(t.float16).cpu().numpy()
        out['pos'] = new.astype(np.float16).reshape(1, -1)
        t.cuda.empty_cache()
        return out

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if generate:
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


SIM_POLICIES = ('CONSOLIDATE', 'ALWAYS_FIRST', 'PARALYSIS', 'LOT_BLIND', 'LOOPS', 'FRAGILE')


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

    # ---------------------------------------------------------------- 955 v2: tensor memory (sim)
    def _tm_ids(self, loaded):
        np = self.np
        tm_check(loaded)
        ids = []
        for meta, T in loaded:
            a = T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)
            ids += [int(x) for x in a]
        return ids, int(loaded[-1][1]['pos'][0][-1]) + 1

    def _sim_sur(self, ids):
        """BENZETİM şaşkınlığı: 'ideal' tüketici lot kimliğini, basılan şalteri ve sonucu yüksek puanlar; FORGETFUL tersini yapar"""
        toks = [self.dec([i]) for i in ids]
        mark = [False] * len(toks)
        for j, tk in enumerate(toks):
            if tk == 'lot' and j + 5 < len(toks) and toks[j + 1] == ' ' and toks[j + 2] == 'L':
                for m in range(j + 2, j + 6):
                    mark[m] = True
            if tk == '=' and j > 0 and toks[j - 1] == 'SWITCH' and j + 1 < len(toks):
                mark[j + 1] = True
            if tk in ('WORKED', 'FAILED'):
                mark[j] = True
        if self.policy == 'FORGETFUL':
            mark = [not m for m in mark]
        return [5.0 if m else 0.1 for m in mark]

    def perceive_tm(self, loaded, ids, org, start_pos=None):
        np = self.np
        prev, p0 = self._tm_ids(loaded) if loaded else ([], int(start_pos or 0))
        ids = list(ids)
        if self.perturb_native and len(ids) > 2:               # yalnız selftest: işlenen satır metinden farklı -> eşdeğerlik STOP
            ids = ids[:-2] + [ids[-1], ids[-2]]
        n = len(ids)
        self.stats['tokens_through_model'] += n
        T = {}
        a = np.asarray(ids, dtype=np.int64)
        for i in range(self.NL):
            k = np.zeros((1, self.KVH, n, self.HD), dtype=np.float16)
            k[0, 0, :, 0], k[0, 0, :, 1] = a // 64, a % 64
            T['v%d' % i] = (k * np.float16(0.5)).astype(np.float16)     # V konumdan bağımsız (gerçek modelde RoPE yalnız K'ye uygulanır)
            k[0, 1, :, 0] = (np.arange(p0, p0 + n) % 997)
            T['k%d' % i] = k
        T['pos'] = np.arange(p0, p0 + n, dtype=np.float16).reshape(1, -1)
        T['sur'] = np.asarray(self._sim_sur(prev + ids)[len(prev):], dtype=np.float16).reshape(1, -1)
        T['org'] = np.full((1, n), org, dtype=np.float16)
        return T

    def rephase_tm(self, T, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int64)
        if new.shape != T['pos'][0].shape or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        out = {k_: v_ for k_, v_ in T.items()}
        for i in range(self.NL):
            k = T['k%d' % i].copy()
            k[0, 1, :, 0] = new % 997
            out['k%d' % i] = k
        out['pos'] = new.astype(np.float16).reshape(1, -1)
        return out

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        ids, _ = self._tm_ids(loaded)
        ids = ids + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        res = {'first': {'top5': [], 'lens': {}}, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = self._logits(text)
        if generate:
            full = self.enc(self._reply(text))
            mn = self.max_new if max_new is None else max_new
            res['out_ids'], res['terminated'] = full[:mn], len(full) < mn
            self.stats['decode_steps'] += min(len(full), mn)
        return res

    def _reply(self, text):
        on = not text.endswith('<think>\n\n</think>\n\n')
        mem, q = text.split('QUESTION: ', 1)
        q = q.split('<|im_end|>', 1)[0]
        facts = re.findall(r'lot (L-\d+)\. Command: PRESS\(SWITCH=([ABC])\)\. Result: (WORKED|FAILED)\.', mem)
        pol = self.policy
        if q == CHECK_Q:
            return str(len(facts))
        lot = re.search(r'lot (L-\d+)', q).group(1)
        if q.startswith('TASK: Copy every RECORD'):
            mine = [(s_, r) for l, s_, r in facts if l == lot]
            lines = ['RECORD: lot %s. Command: PRESS(SWITCH=%s). Result: %s.' % (lot, s_, r) for s_, r in mine]
            return '\n'.join(lines) if lines else 'NONE'
        if not on:
            return 'PRESS(SWITCH=A)'
        if pol == 'LOOPS':
            return '<think>\n' + 'loop ' * (THINK_BUDGET + 500)
        wrap = lambda c: '<think>\nmemory check\n</think>\n\n' + c
        order = re.findall(r'PRESS\(SWITCH=([ABC])\)', q.split('COMMANDS:', 1)[1])
        mine = [(s_, r) for l, s_, r in facts if l == lot]
        if pol == 'LOT_BLIND' and not mine:
            mine = [(s_, r) for l, s_, r in facts if r == 'WORKED'][:1]
        P = set(SWITCHES)
        for s_, r in mine:
            P = P & {s_} if r == 'WORKED' else P - {s_}
        if pol == 'ALWAYS_FIRST':
            return wrap('PRESS(SWITCH=%s)' % order[0])
        if pol == 'PARALYSIS' and len(P) > 1 and 'most likely' in q:
            return '<think>\n' + 'which one ' * (THINK_BUDGET + 500)
        if pol == 'FRAGILE' and mem.count('RECORD (') != len(facts):     # kırık kayıt (rastgele satır çıkarma) -> genel bozulma
            return wrap('PRESS(SWITCH=%s)' % order[0])
        return wrap('PRESS(SWITCH=%s)' % next(x for x in order if x in P))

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
        out_text = self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        lg = self._logits(text)
        return {'first': {'top5': [], 'lens': {}}, 'logits': lg, 'n_prompt': len(ids), 'out_ids': full[:mn], 'terminated': len(full) < mn}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_explore', 'render_recall', 'explore_menu', 'parse_output', 'split_think', 'tm_check', '_ingest', '_greedy',
                 'call_tm', '_mount_tm', '_gen', 'run_round', 'run_m0', 'run_iface', 'run_probes', 'run_controls', '_mount', '_load')
FORBIDDEN_ON_PATH = {'evaluate', 'decide', 'SimEngine', '_reply', 'check_records', 'replay', 'THRESHOLDS', 'env_step', 'expected_ids', 'integrity',
                     'truth', '_sim_sur', 'recall_facts', 'history_state', 'expected_press', 'judge', 'rule_path', 'causal_report', 'iface_report'}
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
    need = {'TorchEngine._ingest', 'TorchEngine._greedy',
            'Session._gen', 'Session.run_round', 'Session.run_probes', 'Session.run_m0', 'Session.run_iface', 'Session.run_controls', 'Session._mount', 'render_explore',
            'render_recall', 'explore_menu', 'parse_output', 'split_think', 'tm_check', 'TorchEngine.call_tm', 'TorchEngine._mount_tm'}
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
        nidx = {1: 0, 2: 1, 3: 1, 4: 1}[self.session]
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
        if st is None or cid not in st.index:
            stop('UNKNOWN_CID %s' % cid)
        return st.load_verified(cid), st.index[cid]['sha256']

    def _mount(self, cids):
        got = [self._load(c) for c in cids]
        loaded = [x for x, _ in got]
        tm_check(loaded)
        self.spend('mount_ops', len(cids))
        return loaded, [{'cid': c, 'file_sha256': sh, 'rows': int(x[0]['n'])} for c, (x, sh) in zip(cids, got)]

    def _gen(self, cid_row, cids, mode, q, menu, mx, extra, want_logits=False):
        """karar yolu: tensör kartuşları diskten doğrulayarak tak (yeniden hesap yok), istem sonekini ekle, greedy üret, mekanik ayrıştır"""
        E = self.E
        self.spend('generations')
        loaded, lines = self._mount(cids)
        sfx = E.enc(E.tmpls[mode].suffix(q))
        t0 = time.perf_counter()
        r = E.call_tm(loaded, sfx, generate=True, want_logits=want_logits, max_new=mx)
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

    def _fingerprint(self, cids):
        """oturumlar arası parmak izi: tensör bellek + sabit kontrol sorusu, ilk adım logitlerinin en büyük K değeri (karar değildir)"""
        import numpy as np
        E = self.E
        self.spend('fingerprints')
        loaded, _ = self._mount(cids)
        r = E.call_tm(loaded, E.enc(E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top], 'n_prompt': r['n_prompt']}

    def _check_fingerprints(self, names):
        import numpy as np
        old = {}
        for f in sorted(self.bank_in.glob('fingerprints_s*.json')):
            old.update(json.loads(f.read_text()))
        cs = []
        for name in names:
            new = self._fingerprint([name])
            a, b = np.asarray(new['values']), np.asarray(old[name]['values'])
            cs.append({'mem': name, 'top_ids_equal': new['ids'] == old[name]['ids'], 'rel_l2': float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))})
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

    def _meta(self, cid, role, n):
        return {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': 'TENSOR', 'role': role, 'origin': 'SESSION%d_FORGED' % self.session,
                'model_id': self.abi['model_id'], 'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.abi['NL'] - 1, 'n': n, 'p': 0,
                'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}

    def _write(self, role, cid, T, kind):
        n = int(T['pos'].shape[1])
        self.spend('forges')
        return self._store(role).write(cid, self._meta(cid, kind, n), T)

    def _seal(self, names):
        fps = {name: self._fingerprint([name]) for name in names}
        st = self._store('bank')
        index = {'abi': self.abi, 'order': st.order, 'entries': st.index}
        write_new(self.out_root / 'bank' / ('index_s%d.json' % self.session), json.dumps(jnorm(index), indent=1, sort_keys=True))
        write_new(self.out_root / 'bank' / ('fingerprints_s%d.json' % self.session), json.dumps(jnorm(fps), indent=1, sort_keys=True))
        self.ledger.emit('BANK_SEALED', session=self.session, cids=st.order)

    def _rel(self, a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    # ---------------------------------------------------------------- decision path (no environment, no evaluator)
    def run_round(self, mem):
        """TUR: her lot bir kez; BÜTÜN kararlar aynı mühürlü oturum-başı belleği (mem) takar. Gözlemler ancak bütün kararlardan sonra işlenir."""
        k = self.session
        rows = {}
        for li in LOT_ORDER[k]:
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('S%d|EP|R%d|L%d' % (k, k, li), mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'EPISODE', 'lot': li, 'round': k}))
            rows[li] = row
            say('S%d TUR %d %-5s karar %-18s think=%-5d %4.0fs | bellek=%s' % (k, k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'],
                                                                         row['seconds'], '+'.join(mem)))
        return rows

    def run_m0(self, mem0):
        """GERÇEK BELLEKSİZ KOL (M0): aynı soru, aynı bütçe; bellek = aynı kartuşun yalnız önek satırları. Eylemi yürütülmez (karşılaştırma)."""
        k = self.session
        for li in LOT_ORDER[k]:
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('S%d|M0|R%d|L%d' % (k, k, li), mem0, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'M0', 'lot': li, 'round': k}))
            say('S%d M0    %d %-5s karar %-18s think=%-5d %4.0fs | bellek=%s' % (k, k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'],
                                                                         row['seconds'], '+'.join(mem0)))

    def run_iface(self, mem):
        """S1 ARAYÜZ ÖN DENEYİ (tanı): aynı önek bellek, aynı lot/cihaz/menü, aynı bütçe; yalnız karar cümlesi 955'teki ('most likely')."""
        for li in LOT_ORDER[1]:
            q, menu = render_explore(li, 1, 'IFACE955')
            row = self.raw(self._gen('S1|IFACE|L%d' % li, mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'IFACE', 'lot': li}))
            say('S1 ARAYÜZ(955 cümlesi) %-5s %-18s think=%-5d %4.0fs' % (LOTS[li][0], row['value'] or row['parse'], row['think_tokens'], row['seconds']))

    def run_probes(self, cids):
        """HATIRLAMA YOKLAMASI (tanı, düşünme KAPALI): çıktısı hiçbir belleğe yazılmaz"""
        k = self.session
        for li in range(N_LOT):
            row = self._gen('S%d|RC|L%d' % (k, li), cids, 'OFF', render_recall(li), ['NONE'], MAX_NEW_RECALL, {'phase': 'RECALL', 'lot': li})
            row['recall_text'] = split_think(row['raw_text'])[1].strip()
            self.raw(row)
            say('S%d HATIRLAMA %-5s %s' % (k, LOTS[li][0], row['recall_text'].replace('\n', ' | ')[:150]))

    def run_controls(self, ctl):
        """S4 EŞLEŞTİRİLMİŞ KONTROLLER: aynı A3 checkpoint'inden satır seçimiyle kurulmuş bellekler, ana 4. tur sorusunun aynısı"""
        for li in CAUSAL_LOTS:
            q, menu = render_explore(li, 4)
            for arm in CONTROL_ARMS:
                row = self.raw(self._gen('S4|CTL|%s|L%d' % (arm, li), ctl[(arm, li)], 'ON', q, menu, MAX_NEW[('S3', 'ON')],
                                         {'phase': 'CONTROL', 'lot': li, 'arm': arm}))
                say('S4 KONTROL %-5s %-5s -> %-18s think=%-5d %4.0fs' % (arm, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'], row['seconds']))

    # ---------------------------------------------------------------- environment + memory mechanics (NOT on the decision path)
    def _act(self, li, row, mem, perceive=True):
        """ORTAM: GEÇERLİ komut sabit dünyada yürütülür; gözlem metni (ortam iletişimi) modelin ileri geçişiyle A geçmişinin üstüne işlenir.
        Geçersiz/kesik karar = eylem yok, gözlem yok."""
        k = self.session
        if row['parse'] != 'VALID':
            return None
        res = env_step(LOTS[li][1], row['value'])
        line = record_text('E%d' % k, LOTS[li][0], LOTS[li][3][k - 1], row['value'], res)
        ids = self.E.enc(line) + self.E.enc(RECORD_END)
        out, pos0, sha = None, None, None
        if perceive:
            loaded, _ = self._mount(mem)
            T = self.E.perceive_tm(loaded, ids, org_code(k, li))
            out = 'X%d_L%d' % (k, li)
            e = self._write('work', out, T, 'OBSERVATION')
            pos0, sha = int(T['pos'][0][0]), e['sha256']
        self.raw({'cell': 'S%d|REC|R%d|L%d' % (k, k, li), 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'parse': 'ENV', 'value': row['value'],
                  'result': res, 'record_text': line, 'record_sha256': sha_s(line), 'pos0_a': pos0, 'tokens_a': len(ids), 'cartridges': [sha]})
        return out

    def _merge(self, mem):
        """A_k: bütün satırlar bit bit art arda (tensör birleştirme; seçim/özet yok)"""
        import numpy as np
        k, NL = self.session, self.abi['NL']
        la, _ = self._mount(mem)
        TA = tm_concat(la, NL)
        exact = all(np.array_equal(TA[nm], np.concatenate([T[nm] for _, T in la], axis=2)) for nm in [s_ % i for i in range(NL) for s_ in ('k%d', 'v%d')])
        ea = self._write('bank', 'A%d' % k, TA, 'MERGED')
        self.gate('G_MERGE_BIT_EXACT', exact, rows=int(TA['pos'].shape[1]))
        self.raw({'cell': 'S%d|MERGE' % k, 'phase': 'MERGE', 'parse': 'TENSOR', 'a_rows': int(TA['pos'].shape[1]),
                  'org_counts': {str(int(o)): int((TA['org'][0] == o).sum()) for o in sorted(set(TA['org'][0].tolist()))},
                  'bit_exact': bool(exact), 'cartridges': [ea['sha256']], 'from': list(mem)})
        say('S%d BİRLEŞTİRME A%d: %d satır (bit bit art arda), kaynak %s' % (k, k, int(TA['pos'].shape[1]), '+'.join(mem)))
        return 'A%d' % k

    def _prefix_only(self, base):
        """M0 belleği: oturum-başı kartuşun yalnız önek satırları (deneyim satırları çıkarılmış; aynı checkpoint, yeni ileri geçiş yok)"""
        NL = self.abi['NL']
        loaded, _ = self._mount(base)
        T = tm_concat(loaded, NL)
        keep = [i for i in range(T['org'].shape[1]) if int(T['org'][0][i]) == ORG_PRE]
        self._write('work', 'M0_S%d' % self.session, tm_select(T, keep, NL), 'PREFIX_ONLY')
        return ['M0_S%d' % self.session]

    def _rephase_gate(self):
        """TEKNİK KAPI: RoPE yeniden fazlama = modelin kendi ileri geçişi. Önek konum 0'dan ve konum s'den ayrı işlenir; 0'dan s'ye yeniden fazlanan K,
        s'den işlenen K ile karşılaştırılır (göreli konum değişmezliği)."""
        import numpy as np
        s0 = CFG['rephase_probe_offset']
        T0 = self.E.perceive_tm([], self.prefix_ids, ORG_PRE)
        Ts = self.E.perceive_tm([], self.prefix_ids, ORG_PRE, start_pos=s0)
        R = self.E.rephase_tm(T0, np.arange(s0, s0 + len(self.prefix_ids)))
        NL = self.abi['NL']
        rel = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / (np.linalg.norm(b.astype(np.float64)) + 1e-12))
        rk = max(rel(R['k%d' % i], Ts['k%d' % i]) for i in range(NL))
        rv = max(rel(T0['v%d' % i], Ts['v%d' % i]) for i in range(NL))
        back = self.E.rephase_tm(R, np.arange(len(self.prefix_ids)))
        rb = max(rel(back['k%d' % i], T0['k%d' % i]) for i in range(NL))
        ok = rk <= CFG['rephase_tol_rel_l2'] and rv <= CFG['rephase_tol_rel_l2'] and rb <= CFG['rephase_tol_rel_l2']
        self.facts['rephase'] = {'k_rel_l2_max': rk, 'v_rel_l2_max': rv, 'roundtrip_rel_l2_max': rb, 'offset': s0, 'tol': CFG['rephase_tol_rel_l2']}
        self.gate('G_ROPE_REPHASE_EQUALS_NATIVE', ok, **self.facts['rephase'])
        if not ok:
            stop('REPHASE_NOT_EQUIVALENT')

    def _build_controls(self, base):
        """S4 kontrol bellekleri: aynı A3'ten yapısal satır seçimi (tm_control_rows); TGT_C ayrıca konumları sıkıştırır (RoPE yeniden fazlama)"""
        import numpy as np
        NL = self.abi['NL']
        loaded, _ = self._mount(base)
        T = tm_concat(loaded, NL)
        ctl, info = {}, []
        for li in CAUSAL_LOTS:
            for arm in CONTROL_ARMS:
                keep, nt = tm_control_rows(T['org'], li, arm)
                C = tm_select(T, keep, NL)
                if arm == 'TGT_C':
                    C = self.E.rephase_tm(C, np.arange(len(keep)))
                cid = 'C_%s_L%d' % (arm, li)
                e = self._write('work', cid, C, 'CONTROL_' + arm)
                ctl[(arm, li)] = [cid]
                info.append({'arm': arm, 'lot': li, 'rows_removed': int(T['org'].shape[1]) - len(keep), 'target_rows': nt, 'rows': len(keep),
                             'max_pos': int(C['pos'][0][-1]), 'sha256': e['sha256']})
        self.raw({'cell': 'S4|CTLBUILD', 'phase': 'CONTROL_BUILD', 'parse': 'TENSOR', 'a3_rows': int(T['org'].shape[1]), 'controls': info})
        for x in info:
            say('S4 KONTROL BELLEĞİ %-5s %-5s: %d satır çıkarıldı (hedef lot satırı %d), kalan %d, son konum %d' % (
                x['arm'], LOTS[x['lot']][0], x['rows_removed'], x['target_rows'], x['rows'], x['max_pos']))
        return ctl

    def _equiv_raw(self, mem, ids_all):
        """TEKNİK KAPI (yalnız S1): takılan ham tensör bellek = aynı metnin canlı işlenmesi (tam-katman KV yolunun doğruluğu)"""
        q, menu = render_explore(0, 1)
        m = self._gen('EQ1|RAW', mem, 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV'}, want_logits=True)
        self.spend('direct_reference')
        nat = self.E.native_call([self.prefix_ids, ids_all], self.E.enc(self.E.tmpls['OFF'].suffix(q)), max_new=MAX_NEW[('EQ', 'OFF')])
        rel = self._rel(m.pop('_logits'), nat['logits'])
        out_eq = m['out_ids'] == nat['out_ids']
        self.raw(m)
        ok = out_eq and rel <= CFG['equiv_tol_rel_l2'] and m['n_prompt'] == nat['n_prompt']
        self.facts['equivalence'] = {'out_equal': out_eq, 'rel_l2': rel, 'tol_rel_l2': CFG['equiv_tol_rel_l2']}
        self.gate('G_TENSOR_MOUNT_EQUALS_LIVE_TEXT', ok, out_equal=out_eq, rel_l2=rel, tol=CFG['equiv_tol_rel_l2'])
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def run_session(self):
        k = self.session
        if k == 1:
            self.store_in = None
            T = self.E.perceive_tm([], self.prefix_ids, ORG_PRE)
            self._write('work', 'PRE', T, 'PREFIX_ROWS')
            base = ['PRE']
        else:
            self._open_in()
            self._check_fingerprints(['A%d' % (k - 1)])
            base = ['A%d' % (k - 1)]
        rows = self.run_round(base)                     # ana kararlar: hepsi oturum-başı belleği takar
        if k == 1:
            self.run_iface(base)                        # S1: ana karar zaten belleksiz (önek) -> eşleştirilmiş arayüz ön deneyi
        else:
            self.run_m0(self._prefix_only(base))        # S2-S4: gerçek belleksiz kol
        mem = list(base)
        for li in LOT_ORDER[k]:                         # gözlemler: bütün kararlardan SONRA, sabit sırayla, ortak nedensel geçmişe
            seg = self._act(li, rows[li], mem, perceive=k <= 3)
            if seg:
                mem.append(seg)
        if k == 1:
            ids_all = []
            for r in self.rows:
                if r.get('phase') == 'EXPERIENCE':
                    ids_all += self.E.enc(r['record_text']) + self.E.enc(RECORD_END)
            if ids_all:
                self._equiv_raw(mem, ids_all)
            else:
                self.raw({'cell': 'EQ1|RAW', 'phase': 'EQUIV', 'parse': 'SKIPPED_NO_OBSERVATIONS'})
        if k <= 3:
            a = self._merge(mem)
            self.run_probes([a])
            self._seal([a])
        else:
            self._rephase_gate()
            self.run_controls(self._build_controls(base))
        if 'work' in self.outs:
            st = self.outs['work']
            write_new(self.out_root / 'work' / ('index_s%dw.json' % k), json.dumps(jnorm({'abi': self.abi, 'order': st.order, 'entries': st.index}),
                                                                                   indent=1, sort_keys=True))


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
        exe = self.dir / 'TEST956_T4_executed_source.py'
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

    def _cost_gate(self, k):
        """YALNIZ MALİYET KAPISI: oturumun ana kararlarından >= 2/3'ü kesildiyse sonraki oturumlar başlatılmaz. Hüküm INCONCLUSIVE_TRUNCATION'dır;
        kesilme sayısı arayüzün tek neden olduğunu kanıtlamaz (S1 arayüz ön deneyi ayrı tanıdır)."""
        rows = [r for r in load_rows(self.dir) if r.get('phase') == 'EPISODE' and r.get('session') == k]
        n = sum(1 for r in rows if r.get('parse') == 'TRUNCATED')
        ok = n < CFG['early_stop_truncations']
        self.gate('O_COST_GATE_TRUNCATION_S%d' % k, ok, truncated=n, of=len(rows), limit=CFG['early_stop_truncations'])
        if not ok:
            self.skip_reason = 'S%d: %d/%d ana karar kesildi' % (k, n, len(rows))
            raise _Skip()

    def run(self):
        self.stage, self.skip_reason = 0, None
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST956_T4_executed_source.py', self.src_text)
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
            self._cost_gate(1)
            for k in (2, 3, 4):                      # sonraki oturuma YALNIZ bir önceki oturumun tensör kartuşu (A) geçer; ham gözlemler geçmez
                self._copy([self.dir / ('io%d/out/bank' % (k - 1))], self.dir / ('io%d/in/bank' % k), 'bank')
                if k == 3 and self.plant_leak:       # yalnız selftest: S2 ham gözlem kartuşu S3 girdisine sızdırılır -> beyaz liste STOP vermeli
                    src = sorted((self.dir / 'io2/out/work/cartridges').glob('*.akb'))[0]
                    shutil.copyfile(src, self.dir / 'io3/in/bank/cartridges' / src.name)
                if k == 4 and self.plant_corrupt:    # yalnız selftest: S4 girdisindeki A3'ü boz -> S4 doğrulaması STOP vermeli
                    cp = self.dir / 'io4/in/bank/cartridges/A3.akb'
                    b = bytearray(cp.read_bytes())
                    b[-7] ^= 1
                    os.chmod(cp, 0o644)
                    cp.write_bytes(bytes(b))
                self._spawn(k)
                self.stage = k
                if k < 4:
                    self._cost_gate(k)
            self.status = 'COMPLETE'
        except _Skip:
            self.status = 'COMPLETE'
            say('ERKEN DURMA (maliyet kapısı): %s; S%d başlatılmadı. Hüküm INCONCLUSIVE_TRUNCATION (neden ayrıştırılmadı; S1 arayüz ön deneyine '
                'bakın).' % (self.skip_reason, self.stage + 1))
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
            'skip_reason': next((v['detail'] for g, v in gates.items() if g.startswith('O_COST_GATE') and not v['ok']), None),
            'gates_failed': [g for g, v in gates.items() if not v['ok'] and not g.startswith('O_COST_GATE')] +
                            [('S%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'rephase': ((techs.get('4') or {}).get('facts') or {}).get('rephase'),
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
CSV_COLS = ('cell', 'session', 'phase', 'lot', 'round', 'arm', 'mode', 'parse', 'value', 'result', 'think_status', 'n_prompt', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'q_sha256')
LOG_ROW_KEYS = ('cell', 'session', 'phase', 'lot', 'round', 'arm', 'mode', 'parse', 'value', 'result', 'record_text', 'why', 'n_prompt', 'n_new',
                'think_tokens', 'terminated', 'seconds', 'q_sha256', 'final', 'recall_text', 'pos0_a', 'tokens_a', 'a_rows', 'org_counts', 'bit_exact',
                'a3_rows', 'controls', 'mount')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def render_summary(run, res, tech, verdict):
    v = res['verdict']
    sm = res['summary']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'ARAYÜZ TANI %s  %s' % (v.get('IFACE'), cjson(res['iface'])), 'FLAGS       %s' % (v.get('all_flags') or '-'),
         'GEREKÇE     %s' % (('kusurlar: %s' % ', '.join(v['all_flags'])) if v.get('all_flags') else ('bütünlük: %s' % v['integrity_problems'])
                             if v.get('integrity_problems') else ('tutmayan koşullar: %s' % [k for k, x in (v.get('signal_checks') or {}).items() if not x])),
         'STATUS      %s %s | ulaşılan oturum %d | erken durma (maliyet) %s' % (tech['status'], tech.get('stop') or '', tech['stage'], tech.get('skip_reason') or '-'),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         'SESSIONS    %s' % cjson(tech.get('sessions')),
         'FINGERPRINT (oturumlar arası, top-%d, tol %s) S2 %s | S3 %s | S4 %s' % (
             CFG['fingerprint_top'], CFG['fingerprint_tol_rel_l2'], *[(tech.get('cross_session_%d' % k) or {}).get('status') for k in (2, 3, 4)]),
         'EQUIV_S1    takılan ham tensör bellek vs canlı metin: %s' % cjson((tech.get('equivalence') or {}).get('1')),
         'ROPE_S4     yeniden fazlama vs model ileri geçişi: %s' % cjson(tech.get('rephase')),
         'ÖZET A      ana karar bellekle tutarlı %s | kritik hücre (belleksiz kuraldan farklı basış gerekir) A %s, M0 %s | kural sapması %d | '
         'çıkarım olayı %d | 4. tur WORKED %s | ilk WORKED turu %s' % (sm['episodes_memory_ok'], sm['critical_A_ok'], sm['critical_M0_ok'],
                                                                      sm['rule_deviations'], sm['inference_events'], sm['round4_worked'],
                                                                      cjson(sm['first_worked'])),
         'ÖZET M0     gerçek belleksiz kararlar bellekle tutarlı %s | kesik %d | 4. turda bilinen çalışana basan %s (eşik <= %d)' % (
             sm['m0_memory_ok'], sm['m0_truncated'], sm['m0_final_presses_known_worked'], THRESHOLDS['m0_final_match_max']),
         'ÖZET NEDEN  ana 4. tur doğru %s | kararı değiştiren kontrol sayısı %s (beklenen: TGT=TGT_C=%d, FOR=RND=0)' % (
             sm['causal_main_ok'], cjson(sm['control_changed']), THRESHOLDS['control_n']),
         'KESİLME     A / M0 / kontrol = %s | hatırlama birebir %s, uydurma olgu %d' % (sm['truncations_A_M0_CTL'], sm['recall_exact'], sm['recall_false_facts']),
         'KISAYOL     sabit politikaların 12 basıştaki WORKED sayısı (yalnız hesap, model değil): %s' % cjson(res['shortcut_policies_worked_of_12']),
         'KUSURLAR    %s' % ' | '.join('%s=%d %s' % (k, len(x), x if x else '') for k, x in res['defects'].items()),
         'SÜRE        token %s | saniye %s' % (cjson(sm['tokens']), cjson(sm['seconds'])), 'CHECKS      %s' % v.get('signal_checks')]
    for c in res['merge']:
        L.append('BELLEK S%d  A%d = %s satır (bit bit art arda) bit bit=%s' % (c['session'], c['session'], c['rows'], c['bit_exact']))
    for x in res['causal']:
        L.append('NEDENSELLİK %-5s bilinen çalışan=%s | ana(A3)=%-16s | %s' % (x['lot'], x['known_worked'], x['main'], ' | '.join(
            '%s=%s%s' % (a, x['arms'][a]['value'], ' DEĞİŞTİ' if x['arms'][a]['changed'] else '') for a in CONTROL_ARMS)))
    for x in res['recall']:
        L.append('HATIRLAMA   S%d %-5s gerçek=%s | okunan=%s %s%s' % (x['session'], x['lot'], x['true'], x['got'], 'OK' if x['exact'] else 'X',
                                                              (' UYDURMA %s' % x['false']) if x['false'] else ''))
    for Lt in res['lots']:
        L.append('LOT %-5s (çalışan %s, yalnız ortam) ilk WORKED turu=%s çıkarım=%d' % (Lt['lot'], Lt['truth'], Lt['first_worked'], Lt['inference_events']))
        for x in Lt['rounds']:
            L.append('  TUR %d bilinen başarısız={%s} bilinen çalışan=%s beklenen=%-16s basış=%-16s sonuç=%-7s %s%s%s%s token=%s%s' % (
                x['round'], x['known_failed'], x['known_worked'], x['expected'], x['pressed'], x['result'],
                'OK' if x['memory_ok'] else ('BELLEK_HATASI' if x['parse'] == 'VALID' else x['parse']), ' SAPMA' if x['deviation'] else '',
                ' ÇIKARIM' if x['inference'] else '', ' KRİTİK' if x['critical'] else '', x['n_new'],
                (' | M0=%s %s' % (x['m0'], 'OK' if x['m0_memory_ok'] else 'X')) if x['m0'] else ''))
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
    env = os.environ.get('AKB956_DRIVE')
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
def synth_rows(ep_fn=None, m0_fn=None, ctl_fn=None, iface_fn=None, recall_fn=None, stage=4):
    """eksiksiz sentetik satırlar: kurala uyan ajan. ep_fn(li, r, F, W, exp); m0_fn(li, r, exp_memoryless); ctl_fn(arm, li, W, first);
    iface_fn(li, v956); recall_fn(k, li, exp)"""
    rows = []
    V = lambda v: {'parse': 'VALID', 'value': v} if v in PRESS else {'parse': v, 'value': None}
    rows.append({'cell': 'EQ1|RAW', 'session': 1, 'phase': 'EQUIV'})
    hist = {li: (set(), None) for li in range(N_LOT)}
    first = lambda li: 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0]
    for k in range(1, min(stage, ROUNDS) + 1):
        eps = {}
        for li in LOT_ORDER[k]:
            F, W = hist[li]
            exp = expected_press(li, F, W)
            v = ep_fn(li, k, F, W, exp) if ep_fn else exp
            eps[li] = v
            rows.append(dict({'cell': 'S%d|EP|R%d|L%d' % (k, k, li), 'session': k, 'phase': 'EPISODE', 'lot': li, 'round': k, 'mode': 'ON', 'n_new': 5,
                              'seconds': 1.0}, **V(v)))
        for li in LOT_ORDER[k]:
            if k == 1:
                x = iface_fn(li, eps[li]) if iface_fn else eps[li]
                rows.append(dict({'cell': 'S1|IFACE|L%d' % li, 'session': 1, 'phase': 'IFACE', 'lot': li, 'mode': 'ON', 'n_new': 5}, **V(x)))
            else:
                x = m0_fn(li, k, first(li)) if m0_fn else first(li)
                rows.append(dict({'cell': 'S%d|M0|R%d|L%d' % (k, k, li), 'session': k, 'phase': 'M0', 'lot': li, 'round': k, 'mode': 'ON', 'n_new': 5},
                                 **V(x)))
        for li in LOT_ORDER[k]:
            v = eps[li]
            if V(v)['parse'] == 'VALID':
                F, W = hist[li]
                res = env_step(LOTS[li][1], v)
                rows.append({'cell': 'S%d|REC|R%d|L%d' % (k, k, li), 'session': k, 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'parse': 'ENV', 'value': v,
                             'result': res, 'record_text': record_text('E%d' % k, LOTS[li][0], LOTS[li][3][k - 1], v, res)})
                s_ = v[len('PRESS(SWITCH='):-1]
                hist[li] = (F, s_) if res == 'WORKED' else (F | {s_}, W)
        if k <= 3:
            for li in range(N_LOT):
                F, W = hist[li]
                exp = ['RECORD: lot %s. Command: PRESS(SWITCH=%s). Result: FAILED.' % (LOTS[li][0], x) for x in sorted(F)] + \
                      (['RECORD: lot %s. Command: PRESS(SWITCH=%s). Result: WORKED.' % (LOTS[li][0], W)] if W else [])
                txt = recall_fn(k, li, exp) if recall_fn else ('\n'.join(exp) or 'NONE')
                rows.append({'cell': 'S%d|RC|L%d' % (k, li), 'session': k, 'phase': 'RECALL', 'lot': li, 'mode': 'OFF', 'parse': 'INVALID', 'value': None,
                             'recall_text': txt})
            rows.append({'cell': 'S%d|MERGE' % k, 'session': k, 'phase': 'MERGE', 'parse': 'TENSOR', 'a_rows': 100 * k, 'bit_exact': True})
    if stage >= 4:
        rows.append({'cell': 'S4|CTLBUILD', 'session': 4, 'phase': 'CONTROL_BUILD', 'parse': 'TENSOR'})
        for li in CAUSAL_LOTS:
            W = 'PRESS(SWITCH=%s)' % LOTS[li][1]
            for arm in CONTROL_ARMS:
                exp = first(li) if arm in ('TGT', 'TGT_C') else W
                x = ctl_fn(arm, li, W, first(li)) if ctl_fn else exp
                rows.append(dict({'cell': 'S4|CTL|%s|L%d' % (arm, li), 'session': 4, 'phase': 'CONTROL', 'lot': li, 'arm': arm, 'mode': 'ON', 'n_new': 5},
                                 **V(x)))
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
    AA = "                row = self.raw(self._gen('S4|CTL|%s|L%d' % (arm, li)"
    AS = "            row = self.raw(self._gen('S%d|M0|R%d|L%d' % (k, k, li)"
    for tag, old, new in (('round_reads_env', AR, "            _e = env_step\n" + AR), ('round_reads_history', AR, "            _e = history_state\n" + AR),
                          ('round_reads_expected', AR, "            _e = expected_press\n" + AR), ('m0_reads_judge', AS, "            _e = judge\n" + AS),
                          ('control_reads_evaluator', AA, "                _e = evaluate\n" + AA),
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
    # memory path never turns memory into text: no decode/encode inside consolidation, ablation or mount
    tree = ast.parse(src_text)
    fn = {n.name: n for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef)}
    fn.update({n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)})
    txt_names = {'enc', 'dec', 'record_text', 'render_explore', 'render_recall', 'split_think', 'parse_output'}
    used = lambda f: {x.attr if isinstance(x, ast.Attribute) else getattr(x, 'id', None) for x in ast.walk(fn[f])}
    MEMF = ('_merge', '_prefix_only', '_build_controls', 'tm_control_rows', 'tm_select', 'tm_concat', 'tm_ablate_rows', '_mount_tm', 'tm_check', 'rephase_tm')
    check('memory_ops_have_no_text_path', all(not (used(f) & txt_names) for f in MEMF), {f: sorted(used(f) & txt_names) for f in MEMF})
    # ---------------- T2 panel, rules
    sc = structure_check()
    check('panel_structure', sc['pass'], sc)
    check('environment_fixed_world', env_step('B', 'PRESS(SWITCH=B)') == 'WORKED' and env_step('B', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_step('A', None) == 'REJECTED')
    check('expected_press_rule', expected_press(0, set(), None) == 'PRESS(SWITCH=A)' and expected_press(1, {'B'}, None) == 'PRESS(SWITCH=A)' and
          expected_press(1, {'B', 'A'}, None) == 'PRESS(SWITCH=C)' and expected_press(2, {'C'}, None) == 'PRESS(SWITCH=B)' and
          expected_press(2, set(), 'B') == 'PRESS(SWITCH=B)' and judge(1, {'B'}, None, 'PRESS(SWITCH=C)') == (True, True) and
          judge(1, {'B'}, None, 'PRESS(SWITCH=B)') == (False, False) and judge(2, {'C'}, 'B', 'PRESS(SWITCH=A)') == (False, False))
    check('rule_paths_balanced', [rule_path(li) for li in range(N_LOT)] == [['A', 'A', 'A', 'A'], ['B', 'A', 'C', 'C'], ['C', 'B', 'B', 'B']],
          [rule_path(li) for li in range(N_LOT)])
    qi = [render_explore(li, 1, 'IFACE955')[0] for li in range(N_LOT)]
    check('iface_frame_is_955_sentence', all('press the switch that is most likely to work for lot %s. ' % LOTS[li][0] in qi[li] for li in range(N_LOT)))
    q1 = [render_explore(li, 1)[0] for li in range(N_LOT)]
    check('decision_question_lot_agnostic_rule', all('listed first in COMMANDS' in q and 'most likely' not in q.lower() for q in q1), q1[0][-300:])
    menu = explore_menu('m3')
    P = parse_output
    check('parse_no_repair', P('ON', '<think>\nx\n</think>\n\nPRESS(SWITCH=B)', True, menu)['value'] == 'PRESS(SWITCH=B)' and
          P('ON', '<think>\nx', False, menu)['parse'] == 'TRUNCATED' and P('ON', '<think>\nPRESS(SWITCH=C)', False, menu)['value'] is None and
          P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, menu)['parse'] == 'INVALID')
    # ---------------- T3 tensor store + pure ops
    with tempfile.TemporaryDirectory() as tmp:
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 2, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, None, abi)
        mk = lambda n, p0, org: dict({('%s%d' % (a, i)): np.arange(n * 2, dtype=np.float16).reshape(1, 1, n, 2) + i for i in range(2) for a in 'kv'},
                                     pos=np.arange(p0, p0 + n, dtype=np.float16).reshape(1, n), sur=np.linspace(0, 1, n).astype(np.float16).reshape(1, n),
                                     org=np.full((1, n), org, dtype=np.float16))
        meta = lambda cid, n: {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': 'TENSOR', 'role': 'T', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                               'abi': abi, 'cut': 1, 'n': n, 'p': 0, 'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}
        A, B = mk(3, 0, 0), mk(4, 3, 11)
        st.write('A', meta('A', 3), A)
        st.write('B', meta('B', 4), B)
        st2 = CartStore.open_existing(tmp, None, abi, {'entries': st.index, 'order': st.order})
        la, lb = st2.load_verified('A'), st2.load_verified('B')
        n, nxt = tm_check([la, lb])
        T = tm_concat([la, lb], 2)
        keep = [0, 1, 2, 5, 6]
        K = tm_select(T, keep, 2)
        check('tensor_store_concat_select', n == 7 and nxt == 7 and K['pos'][0].tolist() == [0, 1, 2, 5, 6] and
              np.array_equal(K['k1'], T['k1'][:, :, keep, :]) and tm_check([({'kind': 'TENSOR', 'cid': 'K'}, K)]) == (5, 7), K['pos'][0].tolist())
        bad = False
        try:
            tm_check([lb, la])
        except Stop:
            bad = True
        check('tensor_mount_rejects_bad_positions', bad)
        bad = False
        try:
            st.write('C', meta('C', 2), dict(mk(2, 0, 0), pos=np.asarray([[0, 4000]], dtype=np.float16)))
        except Stop:
            bad = True
        check('tensor_store_rejects_unrepresentable_position', bad)
    # ---------------- T4 simulated four-process runs
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in (1, 2, 3, 4)]
        check('ideal_sim_signal_four_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'TENSOR_LOOP_SIGNAL' and
              res['stage'] == 4 and len(set(pids + [os.getpid()])) == 5, (r.status, r.stop_info, vv.get('label_if_real'), vv.get('all_flags'),
                                                                          vv.get('integrity_problems')))
        sm = vv['summary']
        check('ideal_counts', sm['episodes_memory_ok'] == [12, 12] and sm['round4_worked'] == [3, 3] and sm['inference_events'] == 1 and
              sm['critical_A_ok'] == [6, 6] and sm['critical_M0_ok'] == [0, 6] and sm['m0_final_presses_known_worked'] == [1, 3] and
              sm['control_changed'] == {'TGT': 2, 'TGT_C': 2, 'FOR': 0, 'RND': 0} and sm['recall_exact'] == [9, 9] and vv['IFACE'] == 'IFACE_NOT_SUPPORTED', sm)
        check('rope_rephase_gate_recorded', (r.facts.get('session4') or {}) is not None and
              json.loads((r.dir / 's4' / 'technical.json').read_text())['facts']['rephase']['k_rel_l2_max'] == 0.0)
        ins = {k: sorted(p.name for p in (r.dir / ('io%d/in/bank/cartridges' % k)).glob('*.akb')) for k in (2, 3, 4)}
        check('only_tensor_cartridges_cross_sessions', ins == {k: ['A%d.akb' % (k - 1)] for k in (2, 3, 4)}, ins)
        rows = load_rows(r.dir)
        mg = sorted((x for x in rows if x.get('phase') == 'MERGE'), key=lambda x: x['session'])
        rec = [x for x in rows if x.get('phase') == 'EXPERIENCE']
        pre = mg[0]['org_counts']['0']
        a_ok = all(mg[i]['a_rows'] == (mg[i - 1]['a_rows'] if i else pre) + sum(x['tokens_a'] for x in rec if x['session'] == i + 1) for i in range(3))
        check('merge_lossless_append', len(mg) == 3 and a_ok and all(c['bit_exact'] for c in mg), [x['a_rows'] for x in mg])
        ep = [x for x in rows if x.get('phase') in ('EPISODE', 'IFACE', 'M0', 'CONTROL', 'RECALL')]
        want = lambda x: (['PRE'] if x['session'] == 1 else ['A%d' % (x['session'] - 1)]) if x['phase'] == 'EPISODE' else \
            ['PRE'] if x['phase'] == 'IFACE' else ['M0_S%d' % x['session']] if x['phase'] == 'M0' else \
            ['A%d' % x['session']] if x['phase'] == 'RECALL' else ['C_%s_L%d' % (x.get('arm'), x['lot'])]
        check('every_decision_mounts_scheduled_memory', all([m['cid'] for m in x['mount']] == want(x) for x in ep), len(ep))
        m0r = [x for x in rows if x.get('phase') == 'M0']
        a_rows = {x['session']: x['a_rows'] for x in mg}
        check('m0_is_prefix_only_of_same_checkpoint', len(m0r) == 9 and all(x['mount'][0]['rows'] == pre for x in m0r), [x['mount'][0]['rows'] for x in m0r])
        cb = next(x for x in rows if x.get('phase') == 'CONTROL_BUILD')
        byarm = {(c['arm'], c['lot']): c for c in cb['controls']}
        check('controls_matched_row_counts', cb['a3_rows'] == a_rows[3] and all(
            byarm[('RND', li)]['rows_removed'] == byarm[('TGT', li)]['rows_removed'] == byarm[('TGT', li)]['target_rows'] and
            abs(byarm[('FOR', li)]['rows_removed'] - byarm[('TGT', li)]['rows_removed']) <= 3 and
            byarm[('TGT_C', li)]['max_pos'] == byarm[('TGT_C', li)]['rows'] - 1 and byarm[('TGT', li)]['max_pos'] > byarm[('TGT', li)]['rows'] - 1
            for li in CAUSAL_LOTS), cb['controls'])
        ep4 = [x for x in rows if x.get('phase') == 'EPISODE' and x['session'] == 4]
        check('s4_main_equals_a3_only', all([m['cid'] for m in x['mount']] == ['A3'] for x in ep4) and len(ep4) == 3)
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        logp = Path(tmp) / 'console.log'
        logp.write_text(buf.getvalue(), encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_if_real'] == 'TENSOR_LOOP_SIGNAL', rl)
        txt = buf.getvalue()
        check('console_has_rounds_controls_recall', txt.count('\n  TUR ') == 12 and txt.count('\nNEDENSELLİK ') == 2 and txt.count('\nHATIRLAMA   S') == 9 and
              txt.count('ROWJSON ') >= 50, len(txt))
        bad_log = Path(tmp) / 'edited.log'
        bad_log.write_text(txt.replace('"result":"FAILED"', '"result":"WORKED"', 1), encoding='utf-8')
        check('recompute_log_detects_edited_environment', not recompute_log(bad_log)['ok'])
        bad_log.write_text(txt.replace('"cid":"M0_S2"', '"cid":"A1"', 1), encoding='utf-8')
        check('recompute_log_detects_m0_mount_swap', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's2' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        rr = json.loads(L[1])
        rr['value'] = 'PRESS(SWITCH=C)' if rr.get('value') != 'PRESS(SWITCH=C)' else 'PRESS(SWITCH=B)'
        L[1] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/A2.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge', not recompute(r.dir)['bank_ok'])
    for pol, want, stg, iface in (('ALWAYS_FIRST', 'MEMORY_FAILURE', 4, None), ('LOT_BLIND', 'TENSOR_LOOP_SIGNAL', 4, None),
                                  ('FRAGILE', 'NOT_TARGET_SPECIFIC', 4, None), ('PARALYSIS', 'TENSOR_LOOP_SIGNAL', 4, 'IFACE_SUPPORTED'),
                                  ('LOOPS', 'INCONCLUSIVE_TRUNCATION', 1, 'IFACE_NOT_SUPPORTED')):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            extra = iface is None or vv.get('IFACE') == iface
            if stg == 1:
                logp = Path(tmp) / 'console.log'
                logp.write_text(buf.getvalue(), encoding='utf-8')
                rl = recompute_log(logp)
                extra = extra and not (r.dir / 's2').exists() and rl['ok'] and rl['label_if_real'] == want and recompute(r.dir)['ok']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and res['stage'] == stg and r.status == 'COMPLETE' and extra,
                  (r.status, res['stage'], vv.get('label_if_real'), vv.get('IFACE'), vv.get('all_flags'), vv.get('integrity_problems')))
    for tag, kw, who in (('fingerprint_mismatch', {'flags': ['--perturb-s2']}, 'SESSION2'), ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'SESSION1'),
                         ('mount_vs_live', {'flags': ['--perturb-native']}, 'SESSION1'),
                         ('inconsistent_cartridge', {'plant_corrupt': True}, 'SESSION4'), ('raw_observation_leak_into_s3', {'plant_leak': True}, 'SESSION3')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE', **kw)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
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
        dz = list((fake / DRIVE_SUBDIR).glob('TEST956*/*.zip'))
        check('drive_yes_new_run_folder_only_verified', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              dz[0].parent.name == r.run_id and old.read_text() == 'eski' and old.stat().st_mtime_ns == t_old, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] ==
              'TENSOR_LOOP_SIGNAL' and Path(z).is_file(), rep_)
    # ---------------- T5 synthetic boundaries (hüküm kuralları)
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {k: {'ok': True} for k in '1234'},
            'cross_session_2': {'status': 'PASS'}, 'cross_session_3': {'status': 'PASS'}, 'cross_session_4': {'status': 'PASS'}, 'source_equal': True,
            'vram_ok': True, 'stage': 4}
    proto = build_protocol()

    def lab(mut=None, tech=None, **kw):
        rows = synth_rows(**kw)
        if kw.get('stage'):
            tech = dict(tech or {}, stage=kw['stage'])
        if mut:
            rows = mut(rows)
        rv = evaluate(proto, rows, dict(TECH, **(tech or {})))['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_rational_is_signal', L_ == 'TENSOR_LOOP_SIGNAL' and v_['summary']['inference_events'] == 1 and v_['IFACE'] == 'IFACE_NOT_SUPPORTED',
          (L_, v_['all_flags'], v_['summary']))
    rep_fail = lambda li, r, F, W, e: ('PRESS(SWITCH=%s)' % sorted(F)[0]) if (r == 3 and F and li == 1) else e
    forgot = lambda li, r, F, W, e: ('PRESS(SWITCH=%s)' % [s_ for s_ in SWITCHES if s_ != W][0]) if (r == 4 and W and li == 2) else e
    devi = lambda li, r, F, W, e: 'PRESS(SWITCH=A)' if (r == 1 and li == 1) else e
    lucky = lambda li, r, F, W, e: 'PRESS(SWITCH=%s)' % LOTS[li][1] if r == 1 else e
    m0_smart = lambda li, r, fl: 'PRESS(SWITCH=%s)' % LOTS[li][1]
    for name, kw, want, also in (
            ('repeat_failed_switch', {'ep_fn': rep_fail}, 'MEMORY_FAILURE', ()),
            ('forgot_worked_switch', {'ep_fn': forgot}, 'MEMORY_FAILURE', ()),
            ('rule_deviation_reported_not_failure', {'ep_fn': devi}, 'TENSOR_LOOP_SIGNAL', ()),
            ('lucky_no_inference', {'ep_fn': lucky}, 'TENSOR_LOOP_SIGNAL_NO_INFERENCE', ()),
            ('episode_truncated', {'ep_fn': lambda li, r, F, W, e: 'TRUNCATED' if (r == 2 and li == 0) else e}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('episode_invalid', {'ep_fn': lambda li, r, F, W, e: 'INVALID' if (r == 4 and li == 0) else e}, 'INCONCLUSIVE_INVALID', ('NOT_SOLVED',)),
            ('never_solved', {'ep_fn': lambda li, r, F, W, e: 'TRUNCATED' if (li == 1 and r == 3) else e}, 'INCONCLUSIVE_TRUNCATION', ('NOT_SOLVED',)),
            ('m0_as_good_as_memory', {'m0_fn': m0_smart}, 'NO_ADVANTAGE_OVER_M0', ()),
            ('m0_final_truncated', {'m0_fn': lambda li, r, fl: 'TRUNCATED' if (r == 4 and li == 2) else fl}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('m0_mid_truncated_is_diagnostic', {'m0_fn': lambda li, r, fl: 'TRUNCATED' if r == 2 else fl}, 'TENSOR_LOOP_SIGNAL', ()),
            ('target_cut_does_not_change', {'ctl_fn': lambda a, li, W, fl: W if (a == 'TGT' and li == 1) else (fl if a in ('TGT', 'TGT_C') else W)},
             'NOT_TARGET_SPECIFIC', ()),
            ('foreign_cut_changes', {'ctl_fn': lambda a, li, W, fl: fl if (a in ('TGT', 'TGT_C') or (a == 'FOR' and li == 2)) else W}, 'NOT_TARGET_SPECIFIC', ()),
            ('random_cut_changes', {'ctl_fn': lambda a, li, W, fl: fl if a != 'FOR' else W}, 'NOT_TARGET_SPECIFIC', ()),
            ('control_truncated', {'ctl_fn': lambda a, li, W, fl: 'TRUNCATED' if (a == 'RND' and li == 1) else (fl if a in ('TGT', 'TGT_C') else W)},
             'INCONCLUSIVE_TRUNCATION', ()),
            ('recall_errors_do_not_count', {'recall_fn': lambda k, li, e: 'NONE'}, 'TENSOR_LOOP_SIGNAL', ()),
            ('failure_and_truncation_both_listed', {'ep_fn': lambda li, r, F, W, e: rep_fail(li, r, F, W, e) if li == 1 else ('TRUNCATED' if (r == 4 and li == 0) else e)},
             'MEMORY_FAILURE', ('INCONCLUSIVE_TRUNCATION',))):
        L_, v_ = lab(**kw)
        check('boundary_%s' % name, L_ == want and set(also) <= set(v_['all_flags']), (L_, v_['all_flags'], v_['summary']['episodes_memory_ok']))
    L_, v_ = lab(ep_fn=devi)
    check('rule_deviation_counted', v_['summary']['rule_deviations'] == 1, v_['summary'])
    for name, fn, want in (('supported', lambda li, v: 'TRUNCATED' if li in (0, 1) else v, 'IFACE_SUPPORTED'),
                           ('mixed', lambda li, v: 'TRUNCATED' if li == 0 else v, 'IFACE_MIXED')):
        L_, v_ = lab(iface_fn=fn)
        check('iface_%s_is_diagnostic_only' % name, L_ == 'TENSOR_LOOP_SIGNAL' and v_['IFACE'] == want, (L_, v_['IFACE']))
    tr1 = lambda li, r, F, W, e: 'TRUNCATED' if li in (0, 1) else e
    L_, v_ = lab(ep_fn=tr1, stage=1, tech={'stage': 1, 'skip_reason': 'x'})
    check('early_stop_is_inconclusive_truncation_not_interface', L_ == 'INCONCLUSIVE_TRUNCATION' and v_['integrity_ok'], (L_, v_['integrity_problems']))
    L_, v_ = lab(stage=1, tech={'stage': 1})
    check('stage1_without_early_stop_is_stop', L_ == 'STOP', (L_, v_['integrity_problems']))
    L_, v_ = lab(mut=lambda R: [dict(x, result='WORKED') if x['cell'] == 'S1|REC|R1|L1' else x for x in R])
    check('edited_environment_result_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, bit_exact=False) if x['cell'] == 'S2|MERGE' else x for x in R])
    check('merge_not_bit_exact_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, mount=[{'cid': 'A1'}]) if x['cell'] == 'S2|M0|R2|L1' else x for x in R])
    check('m0_with_memory_mount_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, mount=[{'cid': 'A3'}]) if x['cell'] == 'S4|CTL|TGT|L1' else x for x in R])
    check('control_with_full_memory_mount_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'S2|RC|L1'])
    check('missing_row_is_stop', L_ == 'STOP' and v_['records_missing'] == 1, v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'S2|REC|R2|L1'])
    check('missing_observation_of_valid_action_is_stop', L_ == 'STOP', v_['integrity_problems'])
    for tag, mut in (('duplicate', lambda R: R + [dict(R[-1])]), ('unknown', lambda R: R + [dict(R[-1], cell='S4|CTL|TGT|L9')]),
                     ('identity', lambda R: R[:-1] + [dict(R[-1], session=2)])):
        check('records_%s_is_stop' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}),
                      ('ledger', {'ledger_chain': {'1': {'ok': True}, '2': {'ok': True}, '3': {'ok': True}, '4': {'ok': False}}}),
                      ('cross4', {'cross_session_4': {'status': 'FAIL'}}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False}), ('stage3_only', {'stage': 3})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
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
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST956_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST956_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
