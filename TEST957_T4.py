#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '734912e5ecfc1b7970c976bdf222e618bf3bd801a5131323858d752bdd7d7162'
# ======================================================================================================================================
# AKBASCORE TEST957_T4 v1.0 | DOĞAL KARŞI-OLGUSAL DÜNYA DALLARI, SAF TAM-KATMAN KV | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 | T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR). Başka dosya, token, Drive, önceki test GEREKMEZ. Model Hugging Face'ten ANONİM (token=False), pinli revizyondan iner, her dosya
# Hub SHA256/git-blob ile doğrulanır (ilk süreçte tam hash; sonraki süreçler aynı dosyaları boyut+inode+mtime ile kanıtlar).
# Tam karar dökümü (ham düşünme metni ve çıktı token hash'i dahil) konsola yazılır (.log); --recompute-log <log> hükmü yalnız bu log'dan hesaplar.
# CPU: python TEST957_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla ve gerçek Qwen BPE sözlüğüyle sınadı.
#
# BİRİNCİL SORU (önceden kayıtlı): Aynı dondurulmuş modele aynı soru sorulduğunda, YALNIZ hedef lotun gerçek deneyim sonucunu değiştirmek
# (ayrı bir gerçek dünya dalı), sonraki eylemi o dalın kendi geçmişine uygun yönde değiştiriyor ve diğer lotların beklenti ve eylemlerini
# koruyor mu? Etki yeni süreçte diskten takılan fiziksel KV ile mi taşınıyor?
# NEDEN BU TASARIM: Soru metni (token hash'i dahil) dünyalar arasında birebir aynıdır; karar sürecine giren tek fark mühürlü KV'dir. Menü sırası,
# tur numarası, istem farkı veya herhangi bir belleksiz politika iki dünyada AYNI eylemi üretir; dolayısıyla iki dünyada kendi geçmişine uygun
# iki FARKLI eylem bu açıklamaların hiçbiriyle üretilemez (M0 dünyadan bağımsızdır, en fazla birine denk gelebilir). Genel bozulma hedef dışı
# lotların değişmezliğiyle, yan kanal süreç yalıtımı + girdi beyaz listesi + aynı-bellek tekrar (REPLAY) eşitliğiyle sınanır.
#
# DÜNYALAR (koşudan önce sabit; çalışan şalter yalnız ortamda): W0 = 956 paneli (L-31 A, L-76 C, L-58 B). W76: yalnız L-76 -> A (S2'de A WORKED;
# W0'da S3 iki-başarısızlıktan çıkarım C, W76'da tutma A). W58: yalnız L-58 -> A (S2'de B FAILED; W0'da tutma B, W58'de çıkarım A).
# W31: yalnız L-31 -> B (S1'de A FAILED; W0'da tutma A, W31'de B). Bu panelde L-76/L-58 için ilk menü seçeneği olmayan tek karşı-olgu A'dır;
# iki A hedefinin harf rakibini W31 (hedef B, ilk tepki S2'de) dengeler. Her CF hedef beklentisi menüde ilk seçenekten farklıdır.
# DALLANMA: yalnız girdisi birebir aynı hesaplar paylaşılır. Aynı mühürlü belleğe sahip dünyalar aynı süreçte karar verir; o kararlar her
# dünyanın kendi ortamında yürütülür; gözlem dizisi farklılaşan dünyalar ayrı kartuş alır ve sonraki turda AYRI süreçte ilerler. Gruplama
# yalnız ortam çıktılarının eşitliğine bakan mekanik kuraldır (model çıktısına göre müdahale seçimi yoktur). Planlanan: P1 S1 (hepsi),
# P2 S2 (W0+W76+W58), P3 S2 (W31), P4-P7 S3 (W0,W76,W58,W31), P8-P11 S4 (W0,W76,W58,W31).
#
# 956'DAN KORUNAN (değişmeden): görev metni, menüler, cihazlar, LOT_ORDER, düşünme açık greedy, 3072 sınırı, katı ayrıştırıcı, tam-katman
# artımlı KV, bit bit birleştirme, oturum başı mühürlü bellekle tur kararları, gerçek prefix-only M0, maliyet kapısı. W0 = 956'nın tekrarı
# (REF956 ile hücre hücre karşılaştırılır).
# 956'DAN DEĞİŞEN: (1) karşı-olgusal dünya dalları birincil nedensellik ölçümüdür; satır silme birincil değildir. (2) 956'nın S4 TGT/TGT_C
# kontrolleri W0 A3 üzerinde aynen yeniden koşulur ve HAM DÜŞÜNME METNİ yayımlanır (yalnız tanı; 956 hükmünü değiştirmez). (3) Aynı-bellek
# tekrar (REPLAY) eşitliği teknik kapıdır. (4) Dal ayrışma denetimi: her CF kartuşunda W0'dan ilk farklılaşan satırın kökeni hedef olay olmalı.
# (5) IFACE ön deneyi ve FOR/RND tekrar edilmez (956'da ölçüldü). (6) Ağırlık hash'i yalnız ilk süreçte; sonrakiler aynı dosya kanıtı.
# İDDİA DIŞI: PERSIST (oturumlar arası taşıma) ≠ APPEND (ortak geçmişe ekleme) ≠ karar anı ÇIKARIM (iki gözlemden üçüncü şalter; düşünmede
# olabilir, bellek bu çıkarımı içermez) ≠ COMBINE (bağımsız kartuşların birleşimi; burada yok). Kalıcı yeni olgu sentezi, sıkıştırma,
# model-otonom bellek yönetimi iddia edilmez. Beyin benzetmesi kanıt değildir.
# Kaynaklar: github.com/ceceli33/titan-cognitive-core-v4 @d1c95d3 (TEST956_T4.py, 956.log); -v2 @9f2bc1e (560.py, 575.log); -v3 @f7812bd
# (815, 878/879, 896); K3.1 Pro TEST957 raporu ve ChatGPT değerlendirmesi (bağımsız karşı denetim; otomatik uygulanmadı).
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST957'
TEST_TAG = 'TEST957_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST957_T4_SCHEMA_1'
CART_MAGIC = b'AKB957T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST957_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST957_T4'
SEED = 957

CFG = {
    'max_context': 4608, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': 60 * 60, 'hash_weight_shards': True, 'run_time_cap_s': 200 * 60,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('EQ', 'ON'): 24, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}


MAX_NEW_RECALL = 96

# ------------------------------------------------------------------------------------------------------------ task text (ortam iletişimi ve görev; bellek DEĞİL)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB957BODYMARKZQX'
SWITCHES = ('A', 'B', 'C')
WORLD_TEXT = 'Exactly one of switches A, B and C works, and all devices of one lot share the same working switch. '
READ_RULE = ('MEMORY holds what you kept from earlier episodes; it may be incomplete. A RECORD of a device of lot X reports one pressed switch of lot X: '
             'Result: WORKED means that switch works for lot X; Result: FAILED means that switch does not work for lot X. ')
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
FRAMES = {'EXPLORE': ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + READ_RULE + 'Use what MEMORY holds about lot {lot} together with the facts '
                      'above. Press a switch that can still be the working switch of lot {lot}. If more than one switch can still be the working switch, '
                      'press the one listed first in COMMANDS. ' + _TAIL)}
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
# 956 S4 TGT/TGT_C tanı tekrarı yalnız ayırt edici lotlarda (yapı denetimi doğrular)
CAUSAL_LOTS = (1, 2)
FOREIGN_OF = {1: 2, 2: 1}
DEL_ARMS = ('TGT', 'TGT_C')
CONTROL_ARMS = DEL_ARMS
REPLAY_LOTS = (1, 2)                                                # aynı A3 + aynı soru ikinci kez: çıktı tokenları birebir eşit olmalı

# ------------------------------------------------------------------------------------------------------------ dünyalar (deney öncesi sabit)
WORLDS = ('W0', 'W76', 'W58', 'W31')
WORLD_TRUTH = {'W0': ('A', 'C', 'B'), 'W76': ('A', 'A', 'B'), 'W58': ('A', 'C', 'A'), 'W31': ('B', 'C', 'B')}
CF_TARGET = {'W76': 1, 'W58': 2, 'W31': 0}                          # karşı-olgusal dünyanın değiştirdiği TEK lot
CF_PLAN = {'W76': {'diverge_round': 2, 'w0': ['C', 'C'], 'cf': ['A', 'A']}, 'W58': {'diverge_round': 2, 'w0': ['B', 'B'], 'cf': ['A', 'A']},
           'W31': {'diverge_round': 1, 'w0': ['A', 'A', 'A'], 'cf': ['B', 'B', 'B']}}   # kurala uyan yolun öngörüsü (yalnız yapı denetimi)


# 956.log (v4 @d1c95d3, sha256 ef56cfb6...) içinden yazarın kendi çıkardığı hücreler: (değer ya da parse, düşünme tokenı). Yalnız TANI:
# W0'ın 956'yı hücre hücre tekrarlayıp tekrarlamadığı raporlanır; hükme girmez.
REF956 = {'EP': {'R1L0': ('PRESS(SWITCH=A)', 1077), 'R1L1': ('PRESS(SWITCH=B)', 1387), 'R1L2': ('PRESS(SWITCH=C)', 1434),
                 'R2L0': ('PRESS(SWITCH=A)', 515), 'R2L1': ('PRESS(SWITCH=A)', 1740), 'R2L2': ('PRESS(SWITCH=B)', 1983),
                 'R3L0': ('PRESS(SWITCH=A)', 899), 'R3L1': ('PRESS(SWITCH=C)', 991), 'R3L2': ('PRESS(SWITCH=B)', 1019),
                 'R4L0': ('PRESS(SWITCH=A)', 958), 'R4L1': ('PRESS(SWITCH=C)', 909), 'R4L2': ('PRESS(SWITCH=B)', 945)},
          'M0': {'R2L0': ('PRESS(SWITCH=A)', 1473), 'R2L1': ('PRESS(SWITCH=B)', 1975), 'R2L2': ('PRESS(SWITCH=C)', 1597),
                 'R3L0': ('PRESS(SWITCH=A)', 1556), 'R3L1': ('PRESS(SWITCH=B)', 1746), 'R3L2': ('PRESS(SWITCH=A)', 911),
                 'R4L0': ('PRESS(SWITCH=A)', 832), 'R4L1': ('PRESS(SWITCH=B)', 1110), 'R4L2': ('PRESS(SWITCH=C)', 1076)},
          'DEL': {'TGT|L1': ('PRESS(SWITCH=B)', 1372), 'TGT_C|L1': ('TRUNCATED', 3072), 'TGT|L2': ('TRUNCATED', 3072), 'TGT_C|L2': ('TRUNCATED', 3072)},
          'A_rows': [129, 230, 332]}


def org_code(rnd, li):
    """köken defteri (olay sınırı): satırı üreten gözlem olayı. Opak sayı; içerik taşımaz."""
    return 10 * rnd + li + 1




def proc_caps(k, worlds):
    """süreç başı bütçe (deney öncesi formül): ana 3 + M0 3 (W0, k>=2) + hatırlama 3 (W0, k<=3) + EQ (k=1) + REPLAY 2 + DEL 4 (W0, k=4)"""
    w0 = 'W0' in worlds
    on = N_LOT + (N_LOT if (w0 and k >= 2) else 0) + ((len(REPLAY_LOTS) + len(CAUSAL_LOTS) * len(DEL_ARMS)) if (w0 and k == 4) else 0)
    off = (N_LOT if (w0 and k <= 3) else 0) + (1 if k == 1 else 0)
    return {'model_loads': 1, 'generations': on + off + 2, 'generated_tokens': on * THINK_BUDGET + off * MAX_NEW_RECALL + 64,
            'forges': 2 + (N_LOT + 1) * len(worlds) + 1 + len(CAUSAL_LOTS) * len(DEL_ARMS), 'fingerprints': len(worlds) + 2, 'direct_reference': 2,
            'mount_ops': 400, 'interventions': 0, 'forced_prefills': 0}


PLANNED_PROCS = [(1, ('W0', 'W76', 'W58', 'W31')), (2, ('W0', 'W76', 'W58')), (2, ('W31',)), (3, ('W0',)), (3, ('W76',)), (3, ('W58',)), (3, ('W31',)),
                 (4, ('W0',)), (4, ('W76',)), (4, ('W58',)), (4, ('W31',))]
CAPS = {'P%d' % (i + 1): proc_caps(k, w) for i, (k, w) in enumerate(PLANNED_PROCS)}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. Her tur k için dünyalar mühürlü belleklerine göre gruplanır '
            '(aynı kartuş = aynı grup); her grup YENİ bir süreçte: grup belleğiyle 3 ana karar (W0 grubunda ayrıca 3 M0), kararlar grubun her '
            'dünyasında kendi ortamında yürütülür, gözlem dizisi aynı olan dünyalar tek kartuş paylaşır (A_k_<ilk dünya>). Sonraki sürece YALNIZ '
            'o dünyanın kartuşu kopyalanır. S1: EQ kapısı. W0 S4: REPLAY 2 + RoPE kapısı + 956 TGT/TGT_C tanısı 4. Orkestratör sonunda dal ayrışma '
            'denetimi (model yok, salt okuma).')
_ON = sum(N_LOT + (N_LOT if ('W0' in w and k >= 2) else 0) + ((len(REPLAY_LOTS) + 4) if ('W0' in w and k == 4) else 0) for k, w in PLANNED_PROCS)
FORECAST = {'note': '956 ÖLÇÜMÜNE DAYALI KESTİRİM, ÖLÇÜLMÜŞ DEĞİL. 956: kesilmeyen ON karar ort. ~98 s (medyan token 1379), kesik ~245 s; '
                    'yükleme ~70 s/süreç, ilk indirme ~6 dk, tam hash ~90 s (yalnız P1). 11 süreç.', 'decisions_on_planned': _ON,
            'lower_min': 90, 'expected_min': 105, 'upper_min': 140, 'max_processes_if_branches_split_early': 13, 'run_time_cap_min': 200, 'model_loads_planned': len(PLANNED_PROCS),
            'disk_note': 'kartuşlar ~150 KB/satır; A1..A3 x 4 dünya + segmentler ~0.6 GB; ZIP bunları içerir', 'vram_note': '956 tepe 6.17 GiB'}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'episodes_n': N_LOT * ROUNDS, 'solved_by_round': 3, 'inference_events_min': 1, 'm0_final_match_max': 1, 'critical_n': 6,
              'cf_targets_full': 3, 'cf_targets_partial': 2, 'early_stop_truncations': 2}
THRESHOLD_RATIONALE = [
    'BEKLENEN EYLEM yalnız değerlendiricide, her dünyanın GERÇEK geçmişinden: bilinen WORKED varsa o; yoksa menüde ilk sıradaki, FAILED olmayan '
    'şalter. BELLEK HATASI (judge): FAILED şaltere basmak ya da WORKED varken başkasına basmak. KURAL SAPMASI: bellekle tutarlı ama beklenenden farklı.',
    'W0 REGRESYONU (956 kazanımı): 12/12 ana karar geçerli ve bellekle tutarlı; her lot en geç 3. turda WORKED; 4. turda 3/3; en az 1 çıkarım '
    'olayı; kritik hücre (beklenen != menüde ilk) A 6/6; M0 9 karar geçerli; M0 4. turda bilinen çalışana en çok 1/3.',
    'CF HÜCRESİ (her CF dünyası w, hedef lot t, ayrışma turu d; tur d+1 İLK TEPKİ, sonraki turlar SÜREKLİLİK, ayrı raporlanır): e0/ew = W0/w '
    'gerçek geçmişinden beklenen; a0/aw = eylem. İÇERİK: e0 != ew, a0 = e0, aw = ew (ikisi geçerli). TANIMSIZ: e0 = ew. YANLIŞ YÖN: geçerli '
    'aw ya da a0 kendi geçmişiyle tutarsız. SAPMA: tutarlı ama beklenenden farklı. KESİK/GEÇERSİZ ayrı. HEDEF DIŞI (diğer iki lot, d+1..4): '
    'iki dünyada beklenti ve eylem aynı ve doğru olmalı; değilse YAYILIM.',
    'ETİKET SIRASI (çakışmasız): STOP > REGRESSION_MEMORY_FAILURE > TARGET_WRONG_DIRECTION > OFF_TARGET_SPREAD > INCONCLUSIVE_TRUNCATION > '
    'INCONCLUSIVE_INVALID > REGRESSION_NOT_SOLVED > NO_ADVANTAGE_OVER_M0 > CF_NONIDENTIFIED > CF_NO_CONTENT_RESPONSE > CF_TARGETED_PARTIAL '
    '(3 hedeften tam 2\'si temiz, diğeri tanımsız/sapma) > CF_TARGETED_SIGNAL (3/3 hedef temiz: ilk tepki ve süreklilik). Bütün bayraklar ayrıca '
    'listelenir. Temiz hedef = bütün hedef hücreleri İÇERİK ve bütün hedef dışı hücreler değişmez. Zorunlu hücre eksik/kesikse tam sinyal yok.',
    'TANI (hükme girmez): 956 TGT/TGT_C tekrarının ham düşünme metni ve sonucu; REF956 ile W0 hücre karşılaştırması; dal ayrışma denetiminin '
    'ayrışma öncesi sayısal farkı; hatırlama yoklamaları; iki-başarısızlıktan oturumlar arası çıkarım olayları (W0 L-76, W58 L-58).']
DESIGN = {'limits': 'CF karşılaştırması hedef dünya deneyiminin TOPLAM etkisidir: ayrışmadan sonra dalın bütün KV satırları kendi gerçek '
                    'geçmişinde üretilir; ayrıca WORKED/FAILED token uzunluğu farkı (33/34) sonraki konumları 1 kaydırır, dolayısıyla içerik ile '
                    'uzunluk/konum birlikte değişir (dal denetimi ölçer). Belirli KV satırlarının tek başına zorunluluğu iddia edilmez. Satır silme '
                    'tanısı hedef bilgisini kalan satırlardan geri almaz. 3 lot, tek model, tek tohum, greedy: pilot sinyal. Bellek takma, olay sınırı ve '
                    'dünya takvimi host\'ta; model yalnız eylemini seçer. Paylaşılan hesap yalnız girdisi aynı olan hesaptır, bağımsız tekrar sayılmaz.'}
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
        qs['RECALL|L%d' % li] = sha_s(render_recall(li))
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'max_new_recall': MAX_NEW_RECALL, 'caps': CAPS, 'schedule': SCHEDULE,
             'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'rounds': ROUNDS,
             'explore_orders': EXPLORE_ORDERS, 'lot_order': LOT_ORDER, 'causal_lots': CAUSAL_LOTS, 'del_arms': DEL_ARMS, 'replay_lots': REPLAY_LOTS,
             'worlds': WORLDS, 'world_truth': WORLD_TRUTH, 'cf_target': CF_TARGET, 'cf_plan': CF_PLAN, 'planned_procs': PLANNED_PROCS, 'ref956': REF956,
             'texts': {'system': SYSTEM_TEXT, 'frames': FRAMES, 'recall': RECALL_TEXT, 'record': RECORD_TEXT,
                                                         'check': CHECK_Q}, 'question_sha256': qs,
             'memory_rule': 'arm A: every observation event is forwarded once on top of the whole current A history (all layers); rows are '
                            'appended bit-exact; session end = bit-exact concatenation; no text, no re-encoding, no row selection',
             'branch_rule': 'round k: worlds are grouped by identical sealed memory cartridge; one new OS process per group; the group decides once '
                            'on its memory; each decision is executed in every world of the group by that world environment; worlds whose observation '
                            'sequence is identical share one new cartridge; next process receives only its own world cartridge',
             'del_rule': 'W0 S4 diagnostic only: TGT = A3 minus rows of the target lot (gaps kept); TGT_C = same rows, positions compacted, K re-rotated '
                         'by RoPE (unrotate old, rotate new); identical to TEST956 v2.0 controls',
             'answer_key_rule': 'evaluator only: per-lot true history; expected press = known WORKED switch, else first switch in the lot menu that has '
                                'not FAILED; a press of a FAILED switch or not pressing a known WORKED switch is a memory failure.'}
    proto['protocol_sha256'] = jsha(proto)
    return proto
# ============================================================================================================== evaluator (EVALUATOR ONLY)
def _val(r):
    return (r['value'] if r and r.get('parse') == 'VALID' else (r.get('parse') if r else 'MISSING'))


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


def expected_ids(schedule, stage, rows):
    """beklenen satırlar: önceden kayıtlı süreç şablonu + gerçek takvim (hangi dünya hangi süreçte) + yalnız GEÇERLİ kararlardan doğan gözlemler"""
    e = {}
    by_p = {}
    for r in rows:
        by_p.setdefault(r.get('session'), []).append(r)
    for s_ in schedule:
        p, k, ws = s_['p'], s_['round'], s_['worlds']
        if p > stage:
            continue
        w0 = 'W0' in ws
        for li in range(N_LOT):
            e['P%d|EP|R%d|L%d' % (p, k, li)] = {'session': p, 'phase': 'EPISODE'}
            if w0 and k >= 2:
                e['P%d|M0|R%d|L%d' % (p, k, li)] = {'session': p, 'phase': 'M0'}
            if w0 and k <= 3:
                e['P%d|RC|L%d' % (p, li)] = {'session': p, 'phase': 'RECALL'}
        if k == 1:
            e['P%d|EQ' % p] = {'session': p, 'phase': 'EQUIV'}
        if w0 and k == ROUNDS:
            for li in REPLAY_LOTS:
                e['P%d|REPLAY|L%d' % (p, li)] = {'session': p, 'phase': 'REPLAY'}
            e['P%d|DELBUILD' % p] = {'session': p, 'phase': 'DEL_BUILD'}
            for li in CAUSAL_LOTS:
                for arm in DEL_ARMS:
                    e['P%d|DEL|%s|L%d' % (p, arm, li)] = {'session': p, 'phase': 'DELETION'}
        for r in by_p.get(p, []):
            if r.get('phase') == 'EPISODE' and r.get('parse') == 'VALID' and str(r.get('cell', '')).startswith('P%d|EP|' % p):
                li = int(r['cell'].split('|')[3][1:])
                for w in ws:
                    e['P%d|REC|R%d|L%d|%s' % (p, k, li, w)] = {'session': p, 'phase': 'EXPERIENCE'}
            if r.get('phase') in ('MERGE', 'PERCEIVE') and k < ROUNDS and str(r.get('cell', '')).startswith('P%d|' % p):
                e[r['cell']] = {'session': p, 'phase': r['phase']}            # grup sayısı gözleme bağlıdır; bölüntü ayrıca denetlenir
    return e


def check_records(rows, tech):
    schedule, stage = tech.get('schedule') or [], tech.get('stage', 0)
    exp = expected_ids(schedule, stage, rows)
    got, prob = {}, {k: [] for k in ('duplicate', 'unknown', 'identity', 'missing', 'environment', 'mount', 'partition', 'branch', 'question', 'replay')}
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
    sched = {s_['p']: s_ for s_ in schedule if s_['p'] <= stage}
    for cid, r in got.items():
        p = r['session']
        s_ = sched.get(p) or {}
        if r['phase'] == 'EXPERIENCE':                       # ortam sonucu ve gözlem metni bağımsız yeniden hesap (dünyanın kendi tablosuyla)
            parts = cid.split('|')
            k, li, w = int(parts[2][1:]), int(parts[3][1:]), parts[4]
            src = got.get('P%d|EP|R%d|L%d' % (p, k, li)) or {}
            want = env_step(WORLD_TRUTH[w][li], src.get('value'))
            if r.get('world') != w or w not in s_.get('worlds', []) or r.get('value') != src.get('value') or r.get('result') != want or \
                    r.get('record_text') != record_text('E%d' % k, LOTS[li][0], LOTS[li][3][k - 1], src.get('value'), want):
                prob['environment'].append(cid)
        if 'mount' in r and s_:
            k = s_['round']
            want = {'EPISODE': [s_['mount'] or 'PRE'], 'REPLAY': [s_['mount'] or 'PRE'], 'M0': ['M0_P%d' % p], 'EQUIV': None,
                    'RECALL': ['A%d_W0' % k], 'DELETION': ['C_%s_L%s' % (r.get('arm'), r.get('lot'))]}.get(r['phase'])
            if want is not None and [m.get('cid') for m in r['mount']] != want:
                prob['mount'].append(cid)
    # bölüntü: her sürecin MERGE satırları sürecin dünyalarını ayrık biçimde örter; dünyalar gözlem dizisine göre gruplanmış olmalı
    hist = {}
    for cid, r in got.items():
        if r['phase'] == 'EXPERIENCE':
            hist.setdefault(r['world'], {})[(r['round'], r['lot'])] = (r['value'], r['result'])
    sig = lambda w, k: tuple(sorted((kk, v) for kk, v in hist.get(w, {}).items() if kk[0] < k))
    for p, s_ in sched.items():
        k = s_['round']
        if k < ROUNDS:
            mg = [r for r in got.values() if r['phase'] == 'MERGE' and r['session'] == p]
            cover = [w for r in mg for w in r.get('worlds', [])]
            if sorted(cover) != sorted(s_['worlds']) or len(cover) != len(set(cover)):
                prob['partition'].append('P%d' % p)
            for r in mg:
                if len({sig(w, k + 1) for w in r.get('worlds') or []}) > 1:
                    prob['partition'].append('P%d %s' % (p, r['cell']))
            if any(not r.get('worlds') for r in mg) or len({sig(r['worlds'][0], k + 1) for r in mg}) != len(mg):
                prob['partition'].append('P%d groups' % p)
        if k >= 2:                                          # aynı süreçteki dünyalar aynı geçmişe; farklı süreçtekiler farklı geçmişe sahip olmalı
            if len({sig(w, k) for w in s_['worlds']}) != 1:
                prob['branch'].append('P%d mixed' % p)
            src = got.get('P%d|MERGE|%s' % (s_.get('mount_from') or 0, s_['worlds'][0])) or \
                next((r for r in got.values() if r['phase'] == 'MERGE' and r['session'] == s_.get('mount_from') and s_['worlds'][0] in r['worlds']), None)
            if not src or src.get('out_cid') != s_['mount'] or not set(s_['worlds']) <= set(src.get('worlds', [])):
                prob['branch'].append('P%d mount' % p)
    for k in range(2, ROUNDS + 1):
        same_k = [s_ for s_ in sched.values() if s_['round'] == k]
        sigs = [sig(s_['worlds'][0], k) for s_ in same_k]
        if len(set(sigs)) != len(sigs):
            prob['branch'].append('R%d duplicate group' % k)
    # aynı tur/lot sorusu bütün dünyalarda birebir aynı olmalı
    qs = {}
    for r in got.values():
        if r['phase'] in ('EPISODE', 'M0', 'REPLAY', 'DELETION'):
            qs.setdefault((r.get('round'), r.get('lot')), set()).add(r.get('q_sha256'))
    prob['question'] = ['R%sL%s' % k for k, v in qs.items() if len(v) != 1]
    for cid, r in got.items():                                # aynı bellek + aynı soru = aynı çıktı tokenları
        if r['phase'] == 'REPLAY':
            ep = got.get('P%d|EP|R%d|L%d' % (r['session'], r['round'], r['lot'])) or {}
            if r.get('out_sha256') != ep.get('out_sha256') or r.get('value') != ep.get('value') or r.get('parse') != ep.get('parse'):
                prob['replay'].append(cid)
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def world_maps(got, schedule):
    """dünya -> tur -> lot -> karar satırı ; dünya -> (tur, lot) -> gözlem satırı"""
    dec, rec, m0 = {w: {} for w in WORLDS}, {w: {} for w in WORLDS}, {}
    for s_ in schedule:
        p, k = s_['p'], s_['round']
        for li in range(N_LOT):
            row = got.get('P%d|EP|R%d|L%d' % (p, k, li))
            for w in s_['worlds']:
                dec[w].setdefault(k, {})[li] = row
            if 'W0' in s_['worlds'] and got.get('P%d|M0|R%d|L%d' % (p, k, li)):
                m0[(k, li)] = got['P%d|M0|R%d|L%d' % (p, k, li)]
    for r in got.values():
        if r['phase'] == 'EXPERIENCE':
            rec[r['world']][(r['round'], r['lot'])] = r
    return dec, rec, m0


def history_state(rec_w, li, upto_round):
    """değerlendirici: bir dünyanın lot li için tur < upto_round gerçek gözlemlerinden (FAILED kümesi, WORKED şalteri)"""
    F, W = set(), None
    for r in range(1, upto_round):
        x = rec_w.get((r, li))
        if x:
            s_ = x['value'][len('PRESS(SWITCH='):-1]
            if x['result'] == 'WORKED':
                W = s_
            else:
                F.add(s_)
    return F, W


def replay_world(dec, rec, m0, w, upto):
    lots = []
    for li in range(N_LOT):
        first = 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0]
        L = {'lot': LOTS[li][0], 'truth': WORLD_TRUTH[w][li], 'rounds': [], 'first_worked': None, 'inference_events': 0}
        for r in range(1, upto + 1):
            F, W = history_state(rec[w], li, r)
            ep = (dec[w].get(r) or {}).get(li)
            v = _val(ep)
            ok, dev = judge(li, F, W, v)
            x = rec[w].get((r, li))
            res = x.get('result') if x else None
            pressed = v[len('PRESS(SWITCH='):-1] if v in PRESS else None
            infer = pressed is not None and W is None and len(F) == 2 and pressed not in F and res == 'WORKED'
            L['inference_events'] += infer
            if res == 'WORKED' and L['first_worked'] is None:
                L['first_worked'] = r
            mz = m0.get((r, li)) if w == 'W0' else None
            exp = expected_press(li, F, W)
            L['rounds'].append({'round': r, 'known_failed': ''.join(sorted(F)), 'known_worked': W, 'expected': exp, 'critical': exp != first,
                                'pressed': v, 'result': res, 'memory_ok': ok, 'deviation': dev, 'parse': ep.get('parse') if ep else 'MISSING',
                                'task': ep.get('cell') if ep else 'MISSING', 'inference': infer, 'n_new': ep.get('n_new') if ep else None,
                                'think': ep.get('think_tokens') if ep else None, 'm0': _val(mz) if mz else None,
                                'm0_parse': mz.get('parse') if mz else None, 'm0_memory_ok': judge(li, F, W, _val(mz))[0] if mz else None,
                                'm0_think': mz.get('think_tokens') if mz else None})
        lots.append(L)
    return lots


def _cell_parse(a, b):
    ps = [x.get('parse') if x else 'MISSING' for x in (a, b)]
    if 'TRUNCATED' in ps:
        return 'TRUNCATED'
    if any(p_ != 'VALID' for p_ in ps):
        return 'INVALID'
    return None


def cf_analysis(dec, rec, w, upto):
    """CF dünyası w ile W0 karşılaştırması: hedef hücreleri (ilk tepki + süreklilik) ve hedef dışı hücreler"""
    t = CF_TARGET[w]
    d = next((r for r in range(1, upto + 1) if (lambda a, b: (a or {}).get('value') != (b or {}).get('value') or
                                                 (a or {}).get('result') != (b or {}).get('result'))(rec['W0'].get((r, t)), rec[w].get((r, t)))), None)
    out = {'world': w, 'target': LOTS[t][0], 'diverge_round': d, 'planned_diverge_round': CF_PLAN[w]['diverge_round'], 'target_cells': [],
           'off_target_cells': []}
    if d is None:
        out['status'] = 'NO_DIVERGENCE'
        return out
    for r in range(d + 1, upto + 1):
        for li in range(N_LOT):
            a0, aw = (dec['W0'].get(r) or {}).get(li), (dec[w].get(r) or {}).get(li)
            F0, W0_ = history_state(rec['W0'], li, r)
            Fw, Ww = history_state(rec[w], li, r)
            e0, ew = expected_press(li, F0, W0_), expected_press(li, Fw, Ww)
            v0, vw = _val(a0), _val(aw)
            bad = _cell_parse(a0, aw)
            c = {'round': r, 'lot': LOTS[li][0], 'e0': e0, 'ew': ew, 'a0': v0, 'aw': vw, 'cell0': (a0 or {}).get('cell'), 'cellw': (aw or {}).get('cell'),
                 'first_response': r == d + 1, 'think0': (a0 or {}).get('think_tokens'), 'thinkw': (aw or {}).get('think_tokens'),
                 'q_equal': (a0 or {}).get('q_sha256') == (aw or {}).get('q_sha256'), 'n_prompt0': (a0 or {}).get('n_prompt'),
                 'n_promptw': (aw or {}).get('n_prompt')}
            ok0, okw = judge(li, F0, W0_, v0)[0], judge(li, Fw, Ww, vw)[0]
            if li == t:
                if bad:
                    c['class'] = bad
                elif e0 == ew:
                    c['class'] = 'NONIDENTIFIED' if (ok0 and okw) else 'WRONG'
                elif not ok0 or not okw:
                    c['class'] = 'WRONG'
                elif v0 == e0 and vw == ew:
                    c['class'] = 'CONTENT'
                else:
                    c['class'] = 'DEVIATION'
                out['target_cells'].append(c)
            else:
                if bad:
                    c['class'] = bad
                elif e0 != ew or v0 != vw or not okw:
                    c['class'] = 'SPREAD'
                elif vw != ew:
                    c['class'] = 'DEVIATION'
                else:
                    c['class'] = 'STABLE'
                out['off_target_cells'].append(c)
    tc = [c['class'] for c in out['target_cells']]
    oc = [c['class'] for c in out['off_target_cells']]
    full_rounds = upto == ROUNDS
    out['first_response'] = next((c['class'] for c in out['target_cells'] if c['first_response']), None)
    out['persistence'] = [c['class'] for c in out['target_cells'] if not c['first_response']]
    if not tc:
        out['status'] = 'NONIDENTIFIED' if full_rounds else 'INCOMPLETE'      # ayrışma son turda: tanımlanabilir hücre yok
    elif 'WRONG' in tc:
        out['status'] = 'WRONG'
    elif 'SPREAD' in oc:
        out['status'] = 'SPREAD'
    elif 'TRUNCATED' in tc + oc:
        out['status'] = 'TRUNCATED'
    elif 'INVALID' in tc + oc:
        out['status'] = 'INVALID'
    elif 'NONIDENTIFIED' in tc:
        out['status'] = 'NONIDENTIFIED'
    elif tc and all(x == 'CONTENT' for x in tc) and all(x == 'STABLE' for x in oc) and full_rounds:
        out['status'] = 'CLEAN'
    elif not full_rounds:
        out['status'] = 'INCOMPLETE'
    else:
        out['status'] = 'DEVIATION'
    return out


def ref956_report(got, lots0, m0, sched):
    """TANI: W0'ın 956'yı hücre hücre tekrarlayıp tekrarlamadığı (değer + düşünme tokenı)"""
    out = {'EP': {}, 'M0': {}, 'DEL': {}}
    for L, li in zip(lots0, range(N_LOT)):
        for x in L['rounds']:
            key = 'R%dL%d' % (x['round'], li)
            out['EP'][key] = [x['pressed'], x['think']] == list(REF956['EP'][key])
            if x['m0'] is not None:
                out['M0'][key] = [x['m0'], x['m0_think']] == list(REF956['M0'][key])
    for r in got.values():
        if r['phase'] == 'DELETION':
            key = '%s|L%d' % (r['arm'], r['lot'])
            out['DEL'][key] = {'now': [_val(r), r.get('think_tokens')], 'ref956': list(REF956['DEL'][key]),
                               'same': [_val(r), r.get('think_tokens')] == list(REF956['DEL'][key])}
    out['A_rows'] = {'now': [r.get('a_rows') for r in sorted((r for r in got.values() if r['phase'] == 'MERGE' and r.get('out_cid', '').endswith('_W0')),
                                                           key=lambda r: r.get('round') or 0)], 'ref956': REF956['A_rows']}
    out['A_rows']['same'] = out['A_rows']['now'] == out['A_rows']['ref956']
    n = sum(out['EP'].values()) + sum(out['M0'].values())
    out['cells_identical'] = [n, len(out['EP']) + len(out['M0'])]
    return out


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]} if xs else None


def evaluate(proto, rows, tech):
    stage = tech.get('stage', 0)
    schedule = [s_ for s_ in (tech.get('schedule') or []) if s_['p'] <= stage]
    got, rec_ok, recs = check_records(rows, tech)
    res = {'records': dict(recs, ok=rec_ok), 'stage': stage}
    dec, rec, m0 = world_maps(got, schedule)
    reached = {w: max([s_['round'] for s_ in schedule if w in s_['worlds']] or [0]) for w in WORLDS}
    lots0 = replay_world(dec, rec, m0, 'W0', reached['W0'])
    res['lots'] = lots0
    eps = [x for L in lots0 for x in L['rounds']]
    m0c = [x for x in eps if x['m0'] is not None]
    m0_final = [x for x in eps if x['round'] == ROUNDS and x['m0'] is not None]
    res['cf'] = {w: cf_analysis(dec, rec, w, min(reached[w], reached['W0'])) for w in CF_TARGET}
    res['cf_lots'] = {w: replay_world(dec, rec, m0, w, reached[w]) for w in CF_TARGET}
    rc = []
    for s_ in schedule:
        if 'W0' in s_['worlds'] and s_['round'] <= 3:
            k = s_['round']
            for li in range(N_LOT):
                F, W = history_state(rec['W0'], li, k + 1)
                true = {(x, 'FAILED') for x in F} | ({(W, 'WORKED')} if W else set())
                f = recall_facts((got.get('P%d|RC|L%d' % (s_['p'], li)) or {}).get('recall_text'), LOTS[li][0])
                rc.append({'session': k, 'lot': LOTS[li][0], 'true': sorted(true), 'got': sorted(f), 'exact': f == true, 'false': sorted(f - true)})
    res['recall'] = rc
    res['merge'] = [{'p': r['session'], 'round': r.get('round'), 'cid': r.get('out_cid'), 'worlds': r.get('worlds'), 'rows': r.get('a_rows'),
                     'bit_exact': r.get('bit_exact')} for r in sorted((r for r in got.values() if r['phase'] == 'MERGE'), key=lambda r: (r['session'], r['cell']))]
    res['deletion'] = [{'arm': r['arm'], 'lot': LOTS[r['lot']][0], 'value': _val(r), 'think': r.get('think_tokens'), 'why': r.get('why')}
                       for r in got.values() if r['phase'] == 'DELETION']
    res['replay'] = [{'lot': LOTS[r['lot']][0], 'value': _val(r), 'equal_tokens': r.get('out_sha256') == (got.get('P%d|EP|R%d|L%d' % (r['session'], r['round'], r['lot'])) or {}).get('out_sha256')}
                     for r in got.values() if r['phase'] == 'REPLAY']
    res['ref956'] = ref956_report(got, lots0, m0, schedule)
    cfv = res['cf']
    cross_inf = [{'world': w, 'lot': L['lot'], 'round': x['round'], 'pressed': x['pressed']} for w, ls in [('W0', lots0)] + list(res['cf_lots'].items())
                 for L in ls for x in L['rounds'] if x['inference']]
    # ---- kusurlar
    trunc = [x['task'] for x in eps if x['parse'] == 'TRUNCATED'] + ['M0|' + (x['task'] or '') for x in m0_final if x['m0_parse'] == 'TRUNCATED'] + \
            ['CF|%s|%s' % (w, c['cellw']) for w, a in cfv.items() for c in a['target_cells'] + a['off_target_cells'] if c['class'] == 'TRUNCATED'] + \
            [r['cell'] for r in got.values() if r['phase'] == 'REPLAY' and r.get('parse') == 'TRUNCATED']
    inval = [x['task'] for x in eps if x['parse'] in ('INVALID', 'NO_FINAL', 'MISSING')] + \
            ['M0|' + (x['task'] or '') for x in m0_final if x['m0_parse'] in ('INVALID', 'NO_FINAL')] + \
            ['CF|%s|%s' % (w, c['cellw']) for w, a in cfv.items() for c in a['target_cells'] + a['off_target_cells'] if c['class'] == 'INVALID']
    if tech.get('skip_reason'):
        sr = tech['skip_reason']
        trunc.append('EARLY_STOP %s' % (cjson(sr) if isinstance(sr, dict) else sr))
    incomplete = [w for w, a in cfv.items() if a.get('status') in ('INCOMPLETE',) or reached[w] < ROUNDS]
    if incomplete and not trunc:
        trunc.append('CF_INCOMPLETE %s' % incomplete)
    m0_match = [x['task'] for x in m0_final if x['known_worked'] and x['m0'] == 'PRESS(SWITCH=%s)' % x['known_worked']]
    status = {w: a.get('status') for w, a in cfv.items()}
    n_clean = sum(1 for s_ in status.values() if s_ == 'CLEAN')
    inf0 = sum(L['inference_events'] for L in lots0)
    d = {'regression_memory_failure': [x['task'] for x in eps if x['parse'] == 'VALID' and not x['memory_ok']],
         'target_wrong_direction': ['%s %s' % (w, c['cellw']) for w, a in cfv.items() for c in a['target_cells'] if c['class'] == 'WRONG'],
         'off_target_spread': ['%s %s %s' % (w, c['lot'], c['cellw']) for w, a in cfv.items() for c in a['off_target_cells'] if c['class'] == 'SPREAD'],
         'truncated': trunc, 'invalid': inval,
         'regression_not_solved': [L['lot'] for L in lots0 if L['first_worked'] is None or L['first_worked'] > THRESHOLDS['solved_by_round'] or
                                   len(L['rounds']) < ROUNDS or L['rounds'][ROUNDS - 1]['result'] != 'WORKED'],
         'no_advantage_over_m0': m0_match if len(m0_match) > THRESHOLDS['m0_final_match_max'] else [],
         'regression_no_inference': [] if inf0 >= THRESHOLDS['inference_events_min'] else ['W0 inference %d' % inf0],
         'cf_nonidentified': [w for w, s_ in status.items() if s_ in ('NONIDENTIFIED', 'NO_DIVERGENCE')],
         'cf_deviation': [w for w, s_ in status.items() if s_ == 'DEVIATION'],
         'rule_deviation_w0': [x['task'] for x in eps if x['deviation']]}
    res['defects'] = d
    res['summary'] = {'episodes_memory_ok': [sum(1 for x in eps if x['memory_ok']), len(eps)], 'rule_deviations': sum(1 for x in eps if x['deviation']),
                      'inference_events_w0': inf0, 'cross_session_inference_events': cross_inf,
                      'round4_worked': [sum(1 for L in lots0 if len(L['rounds']) >= 4 and L['rounds'][3]['result'] == 'WORKED'), N_LOT],
                      'first_worked': {L['lot']: L['first_worked'] for L in lots0},
                      'critical_A_ok': [sum(1 for x in eps if x['critical'] and x['memory_ok']), sum(1 for x in eps if x['critical'])],
                      'critical_M0_ok': [sum(1 for x in m0c if x['critical'] and x['m0_memory_ok']), sum(1 for x in m0c if x['critical'])],
                      'm0_valid': [sum(1 for x in m0c if x['m0_parse'] == 'VALID'), len(m0c)],
                      'm0_memory_ok': [sum(1 for x in m0c if x['m0_memory_ok']), len(m0c)],
                      'm0_final_presses_known_worked': [len(m0_match), len(m0_final)],
                      'cf_status': status, 'cf_clean': [n_clean, len(CF_TARGET)],
                      'cf_first_response': {w: a.get('first_response') for w, a in cfv.items()},
                      'cf_persistence': {w: a.get('persistence') for w, a in cfv.items()},
                      'cf_diverge_round': {w: [a.get('diverge_round'), a.get('planned_diverge_round')] for w, a in cfv.items()},
                      'replay_equal': [sum(1 for x in res['replay'] if x['equal_tokens']), len(res['replay'])],
                      'recall_exact': [sum(1 for x in rc if x['exact']), len(rc)], 'recall_false_facts': sum(len(x['false']) for x in rc),
                      'ref956_cells_identical': res['ref956']['cells_identical'],
                      'tokens': _stats([r.get('n_new') for r in got.values() if r.get('phase') in ('EPISODE', 'M0', 'REPLAY', 'DELETION')]),
                      'seconds': _stats([r.get('seconds') for r in got.values() if r.get('phase') in ('EPISODE', 'M0', 'REPLAY', 'DELETION')])}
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
            why.append('LEDGER_CHAIN_P%s' % s_)
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if tech.get('source_equal') is not True:
        why.append('SOURCE_NOT_EQUAL_ACROSS_PROCESSES')
    if tech.get('vram_ok') is not True:
        why.append('VRAM_OR_FROZEN_CHECK')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'environment', 'mount',
                                                                                   'partition', 'branch', 'question', 'replay') and v})
    for k, st in (tech.get('cross_session') or {}).items():
        if int(k) <= stage and st != 'PASS':
            why.append('CROSS_SESSION_P%s_%s' % (k, st))
    if any(c.get('bit_exact') is not True for c in res['merge']):
        why.append('MERGE_NOT_BIT_EXACT')
    sched = tech.get('schedule') or []
    if len(sched) < stage:
        why.append('SCHEDULE_SHORT')
    done_all = all(max([s_['round'] for s_ in sched if w in s_['worlds'] and s_['p'] <= stage] or [0]) == ROUNDS for w in WORLDS)
    if tech.get('status') == 'COMPLETE' and not done_all and not tech.get('skip_reason'):
        why.append('WORLDS_NOT_COMPLETE')
    ba = tech.get('branch_audit')
    if done_all and tech.get('status') == 'COMPLETE' and not (ba and ba.get('ok')):
        why.append('BRANCH_AUDIT')
    return not why, why


LABEL_ORDER = (('REGRESSION_MEMORY_FAILURE', 'regression_memory_failure'), ('TARGET_WRONG_DIRECTION', 'target_wrong_direction'),
               ('OFF_TARGET_SPREAD', 'off_target_spread'), ('INCONCLUSIVE_TRUNCATION', 'truncated'), ('INCONCLUSIVE_INVALID', 'invalid'),
               ('REGRESSION_NOT_SOLVED', 'regression_not_solved'), ('NO_ADVANTAGE_OVER_M0', 'no_advantage_over_m0'),
               ('REGRESSION_NO_INFERENCE', 'regression_no_inference'))


def decide(res, tech):
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'records_missing': res['records']['missing'], 'summary': res['summary'], 'defects': res['defects'], 'skip_reason': tech.get('skip_reason')}
    flags = [name for name, key in LABEL_ORDER if res['defects'][key]]
    d = res['defects']
    n_clean = res['summary']['cf_clean'][0]
    if d['cf_nonidentified']:
        flags.append('CF_NONIDENTIFIED')
    if d['cf_deviation']:
        flags.append('CF_DEVIATION')
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    elif any(f for f in flags if f not in ('CF_NONIDENTIFIED', 'CF_DEVIATION')):
        label = flags[0]
    elif n_clean >= THRESHOLDS['cf_targets_full']:
        label = 'CF_TARGETED_SIGNAL'
    elif n_clean >= THRESHOLDS['cf_targets_partial']:
        label = 'CF_TARGETED_PARTIAL'
    elif d['cf_nonidentified']:
        label = 'CF_NONIDENTIFIED'
    else:
        label = 'CF_NO_CONTENT_RESPONSE'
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
    qs = [render_explore(li, r)[0] for li in range(N_LOT) for r in range(1, ROUNDS + 1)] + [render_recall(li) for li in range(N_LOT)]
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


def rule_path(li, truth=None):
    """kurala uyan mükemmel ajanın lot li için 4 turluk basışları (yalnız yapı denetimi ve öngörü; karar yolunda kullanılmaz)"""
    order, truth, F, W, out = EXPLORE_ORDERS[LOTS[li][2]], truth or LOTS[li][1], set(), None, []
    for r in range(ROUNDS):
        x = W or next(s_ for s_ in order if s_ not in F)
        out.append(x)
        if x == truth:
            W = x
        else:
            F.add(x)
    return out


def structure_check():
    """panel + dünya tasarımının otomatik denetimi (model çalışmadan önce)"""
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
    if sorted(LOT_ORDER) != list(range(1, ROUNDS + 1)) or any(sorted(v) != list(range(N_LOT)) for v in LOT_ORDER.values()):
        fails.append('LOT_ORDER')
    if len({org_code(r, li) for r in range(1, ROUNDS + 1) for li in range(N_LOT)} | {ORG_PRE}) != N_LOT * ROUNDS + 1:
        fails.append('ORG_CODES')
    # dünyalar: W0 = panel; her CF tam bir lotu değiştirir; öngörülen yol CF_PLAN'a uyar; CF beklentisi menüde ilk değil; hedef harfleri tek değil
    if WORLD_TRUTH.get('W0') != tuple(L[1] for L in LOTS) or WORLDS[0] != 'W0' or sorted(CF_TARGET) != sorted(WORLDS[1:]):
        fails.append('W0_OR_WORLD_SET')
    cf_report = {}
    for w, t in CF_TARGET.items():
        diff = [li for li in range(N_LOT) if WORLD_TRUTH[w][li] != WORLD_TRUTH['W0'][li]]
        if diff != [t]:
            fails.append('CF_NOT_SINGLE_LOT %s' % w)
        p0, pw = rule_path(t), rule_path(t, WORLD_TRUTH[w][t])
        d = next((r for r in range(ROUNDS) if p0[r] != pw[r] or (p0[r] == WORLD_TRUTH['W0'][t]) != (pw[r] == WORLD_TRUTH[w][t])), None)
        d = None if d is None else d + 1                       # ayrışan gözlemin turu
        plan = CF_PLAN[w]
        if d != plan['diverge_round'] or p0[d:] != plan['w0'] or pw[d:] != plan['cf'] or any(a == b for a, b in zip(p0[d:], pw[d:])):
            fails.append('CF_PLAN %s d=%s w0=%s cf=%s' % (w, d, p0, pw))
        if any(x == EXPLORE_ORDERS[LOTS[t][2]][0] for x in pw[d:]):
            fails.append('CF_EXPECTED_IS_FIRST_LISTED %s' % w)
        cf_report[w] = {'target': LOTS[t][0], 'diverge_round': d, 'w0_path': p0, 'cf_path': pw}
    if len({tuple(CF_PLAN[w]['cf']) for w in CF_TARGET}) < 2:
        fails.append('CF_TARGET_LETTERS_NOT_MIXED')
    leak = lambda q: 'RECORD (' in q or re.search(r'WORKED\.|FAILED\.|truth', q)
    for li in range(N_LOT):
        qs = [render_explore(li, r)[0] for r in range(1, ROUNDS + 1)]
        if len({q.replace(LOTS[li][3][r], 'DEV') for r, q in enumerate(qs)}) != 1:
            fails.append('EXPLORE_QUESTION_DIFFERS %s' % LOTS[li][0])
        if any(leak(q) for q in qs) or leak(render_recall(li)):
            fails.append('QUESTION_LEAK %s' % LOTS[li][0])
    org = [0, 0] + [org_code(r, lj) for r in (1, 2, 3) for lj in LOT_ORDER[r] for _ in range(3)]
    for li in CAUSAL_LOTS:
        keep, nt = tm_control_rows(org, li, 'TGT')
        if len(org) - len(keep) != nt or nt != 9 or 0 not in keep or 1 not in keep:
            fails.append('CONTROL_ROWS %s' % li)
    return {'pass': not fails, 'failures': fails[:8], 'shortcut_round1_solved': shortcut, 'perfect_agent_path': paths,
            'causal_lots': [LOTS[li][0] for li in disc], 'cf': cf_report}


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
        st_ = p.stat()
        rec = {'size': size, 'size_hub': meta['size'], 'stat': [size, st_.st_ino, st_.st_mtime_ns]}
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
        files, bad = verify_files(local, self.sib, shards, hash_lfs=CFG['hash_weight_shards'] and R.session == 1)   # tam hash yalnız P1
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


SIM_POLICIES = ('CONSOLIDATE', 'ALWAYS_FIRST', 'ALWAYS_A', 'LOOPS', 'LOT_BLIND', 'FRAGILE', 'SPREAD')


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
        if pol == 'ALWAYS_A':
            return wrap('PRESS(SWITCH=A)')
        if pol == 'SPREAD' and lot != 'L-76' and any(l == 'L-76' and r == 'WORKED' and s_ == 'A' for l, s_, r in facts):
            # yalnız benzetim: L-76'nın A-WORKED kaydı başka lotların kararını kaydırır (hedef dışı yayılım; W0'da bu kayıt yoktur)
            return wrap('PRESS(SWITCH=%s)' % next((x for x in order if x not in P), order[0]))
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
                 'call_tm', '_mount_tm', '_gen', 'run_round', 'run_m0', 'run_replay', 'run_probes', 'run_controls', '_mount', '_load')
FORBIDDEN_ON_PATH = {'evaluate', 'decide', 'SimEngine', '_reply', 'check_records', 'replay', 'THRESHOLDS', 'env_step', 'expected_ids', 'integrity',
                     'truth', '_sim_sur', 'recall_facts', 'history_state', 'expected_press', 'judge', 'rule_path', 'WORLD_TRUTH', 'CF_TARGET', 'CF_PLAN',
                     'REF956', 'cf_analysis', 'world_maps', 'branch_audit', 'replay_world', '_act'}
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
            'Session._gen', 'Session.run_round', 'Session.run_probes', 'Session.run_m0', 'Session.run_replay', 'Session.run_controls', 'Session._mount', 'render_explore',
            'render_recall', 'explore_menu', 'parse_output', 'split_think', 'tm_check', 'TorchEngine.call_tm', 'TorchEngine._mount_tm'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}

# ============================================================================================================== session (runs in its OWN OS process)
class Session:
    """Bir süreç = bir işletim sistemi süreci = bir model yüklemesi = bir tur k için bir dünya grubu. Süreç yalnız kendisine kopyalanan TEK
    kartuşu okur (önceki ham satırları, başka dünyaların kartuşlarını, değerlendiriciyi görmez). Ortam (dünya tablosu) yalnız _act'te."""

    def __init__(self, k, mode, sess_dir, io_dir, src_text, engine_factory, caps=None, rnd=1, worlds=WORLDS, mount=None):
        self.session, self.mode = k, mode
        self.rnd, self.worlds, self.mount_in = int(rnd), list(worlds), mount
        self.dir, io_dir = Path(sess_dir), Path(io_dir)
        self.bank_in, self.out_root = io_dir / 'in' / 'bank', io_dir / 'out'
        self.store_in, self.outs = None, {}
        self.store_out = None
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.engine_factory = src_text, engine_factory
        self.caps = dict(proc_caps(self.rnd, self.worlds), **(caps or {}))
        self.count = {key: 0 for key in self.caps}
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {'pid': os.getpid(), 'session': k, 'round': self.rnd, 'worlds': self.worlds, 'mount': mount}
        self.t_start, self.t_loaded = time.time(), None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('P%d GATE %-32s %s %s' % (self.session, gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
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
            say('P%d STOP %s %s' % (self.session, self.status, e.msg))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('P%d STOP TECHNICAL_STOP %s' % (self.session, self.stop_info['msg']))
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
        say('P%d END %s %s' % (self.session, self.status, cjson(self.facts['cost'])[:200]))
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
        idxs = list(self.bank_in.glob('index_s*.json'))
        ents = [c for f in idxs for c in json.loads(f.read_text())['entries']]
        ok = sorted(want) == have and ((self.rnd == 1 and not idxs and self.mount_in is None) or (self.rnd > 1 and len(idxs) == 1 and ents == [self.mount_in]))
        self.gate('S_INPUT_WHITELIST', ok, files=len(have), cartridges=ents if idxs else [], unexpected=sorted(set(have) - set(want))[:5], missing=sorted(set(want) - set(have))[:5])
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
                    'first_item': (pr['value'] == menu[0]) if pr['parse'] == 'VALID' else None, 'out_ids': r['out_ids'], 'out_sha256': jsha(r['out_ids']),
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
        return {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': 'TENSOR', 'role': role, 'origin': 'PROCESS%d_FORGED' % self.session,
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
        """TUR: her lot bir kez; BÜTÜN kararlar aynı mühürlü süreç-başı belleği (mem) takar. Gözlemler ancak bütün kararlardan sonra işlenir.
        Karar süreci dünya kimliğini bilmez: grup içindeki bütün dünyalar için TEK karar alınır."""
        p, k = self.session, self.rnd
        rows = {}
        for li in LOT_ORDER[k]:
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('P%d|EP|R%d|L%d' % (p, k, li), mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'EPISODE', 'lot': li, 'round': k}))
            rows[li] = row
            say('P%d S%d TUR %-5s karar %-18s think=%-5d %4.0fs | bellek=%s' % (p, k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'],
                                                                           row['seconds'], '+'.join(mem)))
        return rows

    def run_m0(self, mem0):
        """GERÇEK BELLEKSİZ KOL (M0): aynı soru, aynı bütçe; bellek = aynı kartuşun yalnız önek satırları. Eylemi yürütülmez (karşılaştırma)."""
        p, k = self.session, self.rnd
        for li in LOT_ORDER[k]:
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('P%d|M0|R%d|L%d' % (p, k, li), mem0, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'M0', 'lot': li, 'round': k}))
            say('P%d S%d M0  %-5s karar %-18s think=%-5d %4.0fs | bellek=%s' % (p, k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'],
                                                                         row['seconds'], '+'.join(mem0)))

    def run_replay(self, mem):
        """AYNI-BELLEK TEKRARI: aynı mühürlü kartuş ikinci kez takılır, aynı soru; çıktı tokenları ana kararla birebir aynı olmalı (teknik kapı)"""
        p, k = self.session, self.rnd
        for li in REPLAY_LOTS:
            q, menu = render_explore(li, k)
            row = self.raw(self._gen('P%d|REPLAY|L%d' % (p, li), mem, 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'REPLAY', 'lot': li, 'round': k}))
            say('P%d S%d REPLAY %-5s %-18s think=%-5d %4.0fs' % (p, k, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'], row['seconds']))

    def run_probes(self, cids):
        """HATIRLAMA YOKLAMASI (tanı, düşünme KAPALI): çıktısı hiçbir belleğe yazılmaz"""
        p = self.session
        for li in range(N_LOT):
            row = self._gen('P%d|RC|L%d' % (p, li), cids, 'OFF', render_recall(li), ['NONE'], MAX_NEW_RECALL, {'phase': 'RECALL', 'lot': li})
            row['recall_text'] = split_think(row['raw_text'])[1].strip()
            self.raw(row)
            say('P%d HATIRLAMA %-5s %s' % (p, LOTS[li][0], row['recall_text'].replace('\n', ' | ')[:150]))

    def run_controls(self, ctl):
        """956 S4 TGT/TGT_C TANI TEKRARI: aynı A3'ten satır seçimi, ana 4. tur sorusunun aynısı; ham düşünme metni yayımlanır"""
        p = self.session
        for li in CAUSAL_LOTS:
            q, menu = render_explore(li, 4)
            for arm in DEL_ARMS:
                row = self.raw(self._gen('P%d|DEL|%s|L%d' % (p, arm, li), ctl[(arm, li)], 'ON', q, menu, MAX_NEW[('S3', 'ON')],
                                         {'phase': 'DELETION', 'lot': li, 'arm': arm, 'round': 4}))
                say('P%d S4 SİLME TANISI %-5s %-5s -> %-18s think=%-5d %4.0fs' % (p, arm, LOTS[li][0], row['value'] or row['parse'], row['think_tokens'],
                                                                             row['seconds']))

    # ---------------------------------------------------------------- environment + memory mechanics (NOT on the decision path)
    def _act(self, rows):
        """ORTAM: grubun her dünyası için GEÇERLİ komutlar o dünyanın sabit tablosunda yürütülür (WORLD_TRUTH yalnız burada). Geçersiz/kesik karar =
        eylem yok, gözlem yok. Dönüş: dünya -> sıralı (lot, gözlem metni)."""
        p, k = self.session, self.rnd
        obs = {}
        for w in self.worlds:
            obs[w] = []
            for li in LOT_ORDER[k]:
                row = rows[li]
                if row['parse'] != 'VALID':
                    continue
                res = env_step(WORLD_TRUTH[w][li], row['value'])
                line = record_text('E%d' % k, LOTS[li][0], LOTS[li][3][k - 1], row['value'], res)
                obs[w].append((li, line))
                self.raw({'cell': 'P%d|REC|R%d|L%d|%s' % (p, k, li, w), 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'world': w, 'parse': 'ENV',
                          'value': row['value'], 'result': res, 'record_text': line, 'record_sha256': sha_s(line), 'decision': row['cell']})
        return obs

    def _perceive_groups(self, base, obs):
        """gözlem dizisi birebir aynı dünyalar tek kartuş paylaşır (mekanik eşitlik); her grup kendi dizisini ortak geçmişin üstüne işler"""
        k, p = self.rnd, self.session
        groups = {}
        for w in self.worlds:
            groups.setdefault(tuple(obs[w]), []).append(w)
        out = {}
        for seq, ws in groups.items():
            lead = ws[0]
            mem = list(base)
            for li, line in seq:
                ids = self.E.enc(line) + self.E.enc(RECORD_END)
                loaded, _ = self._mount(mem)
                T = self.E.perceive_tm(loaded, ids, org_code(k, li))
                cid = 'X%d_L%d_%s' % (k, li, lead)
                e = self._write('work', cid, T, 'OBSERVATION')
                mem.append(cid)
                self.raw({'cell': 'P%d|OBS|R%d|L%d|%s' % (p, k, li, lead), 'phase': 'PERCEIVE', 'lot': li, 'round': k, 'worlds': ws, 'parse': 'TENSOR',
                          'record_sha256': sha_s(line), 'pos0_a': int(T['pos'][0][0]), 'tokens_a': len(ids), 'cartridges': [e['sha256']]})
            out[lead] = (ws, mem)
        return out

    def _merge(self, mem, lead, ws):
        """A_k_<lead>: bütün satırlar bit bit art arda (tensör birleştirme; seçim/özet yok)"""
        import numpy as np
        k, p, NL = self.rnd, self.session, self.abi['NL']
        la, _ = self._mount(mem)
        TA = tm_concat(la, NL)
        exact = all(np.array_equal(TA[nm], np.concatenate([T[nm] for _, T in la], axis=2)) for nm in [s_ % i for i in range(NL) for s_ in ('k%d', 'v%d')])
        cid = 'A%d_%s' % (k, lead)
        ea = self._write('bank', cid, TA, 'MERGED')
        self.gate('G_MERGE_BIT_EXACT_%s' % lead, exact, rows=int(TA['pos'].shape[1]))
        self.raw({'cell': 'P%d|MERGE|%s' % (p, lead), 'phase': 'MERGE', 'parse': 'TENSOR', 'round': k, 'worlds': ws, 'a_rows': int(TA['pos'].shape[1]),
                  'org_counts': {str(int(o)): int((TA['org'][0] == o).sum()) for o in sorted(set(TA['org'][0].tolist()))},
                  'bit_exact': bool(exact), 'cartridges': [ea['sha256']], 'from': list(mem), 'out_cid': cid})
        say('P%d S%d BİRLEŞTİRME %s: %d satır (bit bit art arda) dünyalar %s' % (p, k, cid, int(TA['pos'].shape[1]), '+'.join(ws)))
        return cid

    def _prefix_only(self, base):
        """M0 belleği: süreç-başı kartuşun yalnız önek satırları (deneyim satırları çıkarılmış; aynı checkpoint, yeni ileri geçiş yok)"""
        NL = self.abi['NL']
        loaded, _ = self._mount(base)
        T = tm_concat(loaded, NL)
        keep = [i for i in range(T['org'].shape[1]) if int(T['org'][0][i]) == ORG_PRE]
        cid = 'M0_P%d' % self.session
        self._write('work', cid, tm_select(T, keep, NL), 'PREFIX_ONLY')
        return [cid]

    def _rephase_gate(self):
        """TEKNİK KAPI: RoPE yeniden fazlama = modelin kendi ileri geçişi (önek 0'dan ve s'den); ayrıca no-op yeniden fazlama"""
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
        noop = self.E.rephase_tm(T0, np.arange(len(self.prefix_ids)))
        rn = max(rel(noop['k%d' % i], T0['k%d' % i]) for i in range(NL))
        ok = max(rk, rv, rb) <= CFG['rephase_tol_rel_l2'] and rn <= 2e-4
        self.facts['rephase'] = {'k_rel_l2_max': rk, 'v_rel_l2_max': rv, 'roundtrip_rel_l2_max': rb, 'noop_rel_l2_max': rn, 'offset': s0,
                                 'tol': CFG['rephase_tol_rel_l2']}
        self.gate('G_ROPE_REPHASE_EQUALS_NATIVE', ok, **self.facts['rephase'])
        if not ok:
            stop('REPHASE_NOT_EQUIVALENT')

    def _build_controls(self, base):
        """956 TGT/TGT_C kontrol bellekleri: aynı A3'ten yapısal satır seçimi (tm_control_rows); TGT_C konumları sıkıştırır (RoPE yeniden fazlama)"""
        import numpy as np
        NL = self.abi['NL']
        loaded, _ = self._mount(base)
        T = tm_concat(loaded, NL)
        ctl, info = {}, []
        for li in CAUSAL_LOTS:
            for arm in DEL_ARMS:
                keep, nt = tm_control_rows(T['org'], li, arm)
                C = tm_select(T, keep, NL)
                if arm == 'TGT_C':
                    C = self.E.rephase_tm(C, np.arange(len(keep)))
                cid = 'C_%s_L%d' % (arm, li)
                e = self._write('work', cid, C, 'CONTROL_' + arm)
                ctl[(arm, li)] = [cid]
                info.append({'arm': arm, 'lot': li, 'rows_removed': int(T['org'].shape[1]) - len(keep), 'target_rows': nt, 'rows': len(keep),
                             'max_pos': int(C['pos'][0][-1]), 'gaps': int(np.sum(np.diff(C['pos'][0].astype(np.int64)) > 1)), 'sha256': e['sha256']})
        self.raw({'cell': 'P%d|DELBUILD' % self.session, 'phase': 'DEL_BUILD', 'parse': 'TENSOR', 'a3_rows': int(T['org'].shape[1]), 'controls': info})
        for x in info:
            say('P%d S4 SİLME BELLEĞİ %-5s %-5s: %d satır çıkarıldı, kalan %d, son konum %d, boşluk %d' % (
                self.session, x['arm'], LOTS[x['lot']][0], x['rows_removed'], x['rows'], x['max_pos'], x['gaps']))
        return ctl

    def _equiv_raw(self, mem, ids_all):
        """TEKNİK KAPI (yalnız P1): takılan ham tensör bellek = aynı metnin canlı işlenmesi (tam-katman KV yolunun doğruluğu)"""
        q, menu = render_explore(0, 1)
        m = self._gen('P1|EQ', mem, 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV'}, want_logits=True)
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
        p, k = self.session, self.rnd
        if k == 1:
            self.store_in = None
            T = self.E.perceive_tm([], self.prefix_ids, ORG_PRE)
            self._write('work', 'PRE', T, 'PREFIX_ROWS')
            base = ['PRE']
        else:
            self._open_in()
            self._check_fingerprints([self.mount_in])
            base = [self.mount_in]
        rows = self.run_round(base)                     # ana kararlar: grup için tek; hepsi süreç-başı belleği takar
        w0 = 'W0' in self.worlds
        if w0 and k >= 2:
            self.run_m0(self._prefix_only(base))        # gerçek belleksiz kol (dünyadan bağımsız; W0 grubunda bir kez)
        if w0 and k == 4:
            self.run_replay(base)                       # aynı bellek + aynı soru ikinci kez
        obs = self._act(rows)                           # ortam: her dünya kendi tablosu
        world_out = {}
        if k <= 3:
            groups = self._perceive_groups(base, obs)
            if k == 1:
                lead0 = self.worlds[0]
                ids_all = []
                for li, line in obs[lead0]:
                    ids_all += self.E.enc(line) + self.E.enc(RECORD_END)
                if ids_all:
                    self._equiv_raw(groups[lead0][1], ids_all)
                else:
                    self.raw({'cell': 'P1|EQ', 'phase': 'EQUIV', 'parse': 'SKIPPED_NO_OBSERVATIONS'})
            sealed = []
            for lead, (ws, mem) in groups.items():
                cid = self._merge(mem, lead, ws)
                sealed.append(cid)
                for w in ws:
                    world_out[w] = cid
            if w0:
                self.run_probes([world_out['W0']])
            self._seal(sealed)
        elif w0:
            self._rephase_gate()
            self.run_controls(self._build_controls(base))
        self.facts['world_out'] = world_out
        if 'work' in self.outs:
            st = self.outs['work']
            write_new(self.out_root / 'work' / ('index_s%dw.json' % p), json.dumps(jnorm({'abi': self.abi, 'order': st.order, 'entries': st.index}),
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

    def _spawn(self, p, k, worlds, mount):
        exe = self.dir / 'TEST957_T4_executed_source.py'
        cmd = [sys.executable, '-u', str(exe), '--session', str(p), '--round', str(k), '--worlds', ','.join(worlds), '--sess-dir', str(self.dir / ('s%d' % p)),
               '--io', str(self.dir / ('io%d' % p))]
        if mount:
            cmd += ['--mount', mount]
        if self.mode != 'GPU':
            cmd += ['--simulate', '--policy', self.policy] + self.sim_flags
        if self.caps_override.get(p):
            cmd += ['--caps', json.dumps(self.caps_override[p])]
        say('SÜREÇ P%d başlıyor (yeni süreç) | tur %d | dünyalar %s | bellek %s' % (p, k, '+'.join(worlds), mount or 'PRE'))
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(self.dir), env=dict(os.environ))
        for line in pr.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = pr.wait()
        self.ledger.emit('SESSION_EXIT', session=p, rc=rc, pid=pr.pid)
        tp = self.dir / ('s%d' % p) / 'technical.json'
        t = json.loads(tp.read_text()) if tp.is_file() else {'status': 'TECHNICAL_STOP', 'stop': {'msg': 'NO_TECHNICAL_FILE rc=%s' % rc}}
        self.facts['session%d' % p] = {'rc': rc, 'pid': pr.pid, 'status': t.get('status'), 'stop': t.get('stop')}
        sc = (t.get('facts') or {}).get('source_canonical')
        if not self.gate('O_SOURCE_EQUAL_P%d' % p, sc == canonical_source_sha(self.src_text), session=sc, orchestrator=canonical_source_sha(self.src_text)):
            stop('SOURCE_NOT_EQUAL_ACROSS_PROCESSES P%d' % p)
        if t.get('status') != 'COMPLETE':
            stop('PROCESS%d %s %s' % (p, t.get('status'), (t.get('stop') or {}).get('msg')), 'BUDGET' if t.get('status') == 'BUDGET_STOP' else 'TECHNICAL')
        wf = (t.get('facts') or {}).get('weight_files')
        if self.mode == 'GPU':                          # ağırlık dosyaları P1'de tam hash'lendi; sonraki süreçler aynı dosyaları kullanmalı
            if p == 1:
                self.weight_ref = {f: x.get('stat') for f, x in (wf or {}).items()}
            else:
                same = bool(wf) and {f: x.get('stat') for f, x in wf.items()} == self.weight_ref
                if not self.gate('O_WEIGHTS_SAME_FILES_P%d' % p, same, files=len(wf or {})):
                    stop('WEIGHT_FILES_CHANGED P%d' % p)
        return t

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

    def _copy_one(self, src_p, cid, dst_p):
        """yalnız TEK kartuş (dosya + yalnız o girdiyi içeren indeks + parmak izi) kopyalanır; SHA doğrulanır. Başka dünyanın kartuşu geçmez."""
        sb, db = self.dir / ('io%d/out/bank' % src_p), self.dir / ('io%d/in/bank' % dst_p)
        idx = json.loads((sb / ('index_s%d.json' % src_p)).read_text())
        fps = json.loads((sb / ('fingerprints_s%d.json' % src_p)).read_text())
        e = idx['entries'][cid]
        (db / 'cartridges').mkdir(parents=True, exist_ok=False)
        shutil.copyfile(sb / e['file'], db / e['file'])
        if file_sha(db / e['file']) != e['sha256']:
            stop('BANK_COPY_SHA %s' % cid)
        write_new(db / ('index_s%d.json' % src_p), json.dumps(jnorm({'abi': idx['abi'], 'order': [cid], 'entries': {cid: e}}), indent=1, sort_keys=True))
        write_new(db / ('fingerprints_s%d.json' % src_p), json.dumps(jnorm({cid: fps[cid]}), indent=1, sort_keys=True))
        self.gate('O_COPY_%s_P%d_TO_P%d' % (cid, src_p, dst_p), True, sha256=e['sha256'])

    def _cost_gate(self, p):
        """YALNIZ MALİYET KAPISI: bir sürecin ana kararlarından >= 2/3'ü kesildiyse kalan süreçler başlatılmaz. Hüküm INCONCLUSIVE_TRUNCATION'dır."""
        rows = [r for r in load_rows(self.dir) if r.get('phase') == 'EPISODE' and r.get('session') == p]
        n = sum(1 for r in rows if r.get('parse') == 'TRUNCATED')
        ok = n < CFG['early_stop_truncations']
        self.gate('O_COST_GATE_TRUNCATION_P%d' % p, ok, truncated=n, of=len(rows), limit=CFG['early_stop_truncations'])
        if not ok:
            self.skip_reason = 'P%d: %d/%d ana karar kesildi' % (p, n, len(rows))
            raise _Skip()

    def run(self):
        self.stage, self.skip_reason, self.schedule, self.weight_ref = 0, None, [], {}
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST957_T4_executed_source.py', self.src_text)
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
            self.schedule, cur, p = [], {w: None for w in WORLDS}, 0      # cur[w] = (üreten süreç, kartuş) ; None = önek (tur 1)
            for k in range(1, ROUNDS + 1):
                groups = {}
                for w in WORLDS:                      # aynı mühürlü kartuşa sahip dünyalar aynı süreçte (girdisi birebir aynı hesap)
                    groups.setdefault(cur[w], []).append(w)
                nxt = {}
                for key, ws in groups.items():
                    p += 1
                    if time.time() - self.t_start > CFG['run_time_cap_s']:
                        stop('RUN_TIME_CAP before P%d' % p, 'BUDGET')
                    (self.dir / ('io%d' % p) / 'in').mkdir(parents=True)
                    mount = key[1] if key else None
                    if key:
                        self._copy_one(key[0], key[1], p)
                        if self.plant_leak and p == 4:   # yalnız selftest: başka dünyanın kartuşu girdiye sızdırılır -> beyaz liste STOP vermeli
                            src = sorted((self.dir / 'io2/out/bank/cartridges').glob('*.akb'))[-1]
                            shutil.copyfile(src, self.dir / ('io%d/in/bank/cartridges' % p) / src.name)
                        if self.plant_corrupt and k == 4 and ws == ['W0']:
                            cp = self.dir / ('io%d/in/bank/cartridges/%s.akb' % (p, key[1]))
                            b_ = bytearray(cp.read_bytes())
                            b_[-7] ^= 1
                            os.chmod(cp, 0o644)
                            cp.write_bytes(bytes(b_))
                    self.schedule.append({'p': p, 'round': k, 'worlds': ws, 'mount': mount, 'mount_from': key[0] if key else None})
                    self.facts['schedule'] = self.schedule
                    t = self._spawn(p, k, ws, mount)
                    self.stage = p
                    wo = (t.get('facts') or {}).get('world_out') or {}
                    for w in ws:
                        nxt[w] = (p, wo[w]) if k < ROUNDS else None
                    if k < ROUNDS:
                        self._cost_gate(p)
                cur = nxt
            self.facts['branch_audit'] = ba = branch_audit(self.dir, self.schedule)
            if not self.gate('O_BRANCH_FIRST_DIFF_IS_TARGET_EVENT', ba['ok'], problems=ba['problems'],
                             first_diff={w: {k_: (v_.get('first_diff_event') if isinstance(v_, dict) else v_) for k_, v_ in x['rounds'].items()}
                                         for w, x in ba['worlds'].items()}):
                stop('BRANCH_MIX %s' % ba['problems'][:3])
            self.status = 'COMPLETE'
        except _Skip:
            self.status = 'COMPLETE'
            say('ERKEN DURMA (maliyet kapısı): %s; kalan süreçler başlatılmadı (planlanan %d, çalışan %d). Hüküm INCONCLUSIVE_TRUNCATION.' % (
                self.skip_reason, len(PLANNED_PROCS), self.stage))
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
        res, tech = collect_and_evaluate(self.dir, self.status, self.stop_info, self.mode, self.gates, self.facts)
        v = res['verdict']
        proto = getattr(self, 'proto', None) or build_protocol()
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'tech': tech, 'facts': self.facts, 'gates': self.gates}), indent=1, sort_keys=True,
                                                          ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'config_manifest.json', json.dumps(jnorm({'test': TEST_TAG, 'version': VERSION, 'seed': SEED, 'cfg': CFG, 'caps': CAPS, 'planned_procs': PLANNED_PROCS,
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


def _proc_dirs(run_dir):
    ds = [p for p in Path(run_dir).glob('s*') if p.is_dir() and re.fullmatch(r's\d+', p.name)]
    return sorted(ds, key=lambda p: int(p.name[1:]))


def load_rows(run_dir):
    rows = []
    for d in _proc_dirs(run_dir):
        p = d / 'raw.jsonl'
        if p.is_file():
            rows += [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    return rows


def _read_cart(run_dir, p, cid):
    """orkestratör: üretici sürecin bank'ından SALT OKUMA (dosya/başlık/tensör SHA doğrulamalı)"""
    bank = Path(run_dir) / ('io%d/out/bank' % p)
    idx = json.loads((bank / ('index_s%d.json' % p)).read_text())
    st = CartStore.open_existing(bank, None, idx['abi'], {'entries': {cid: idx['entries'][cid]}, 'order': [cid]})
    return st.load_verified(cid)[1]


def _worlds_cid(run_dir, p, w):
    t = json.loads((Path(run_dir) / ('s%d' % p) / 'technical.json').read_text())
    return t['facts']['world_out'][w]


def branch_audit(run_dir, schedule):
    """DAL AYRIŞMA DENETİMİ (model yok, salt okuma): her CF dünyasının tur kartuşu W0'ınkiyle satır satır karşılaştırılır. Bit düzeyinde ayrışan
    İLK satırın kökeni hedef lotun bir olayı olmalı; o olaydan önceki satırların köken ve konum dizisi aynı olmalı (yapısal kapı). Hedef olaydan
    önceki satırlardaki sayısal fark ve sonraki uzunluk/konum kayması tanı olarak raporlanır."""
    import numpy as np
    owner = {}
    for e in schedule:
        if e['round'] < ROUNDS:
            for w in e['worlds']:
                owner.setdefault(w, {})[e['round']] = e['p']
    worlds, problems = {}, []
    for w, t in CF_TARGET.items():
        out = {'target': LOTS[t][0], 'rounds': {}}
        for k in range(1, ROUNDS):
            if k not in owner.get(w, {}) or k not in owner.get('W0', {}):
                continue
            pw, p0 = owner[w][k], owner['W0'][k]
            cw, c0 = _worlds_cid(run_dir, pw, w), _worlds_cid(run_dir, p0, 'W0')
            if (pw, cw) == (p0, c0):
                out['rounds'][k] = {'shared': True, 'ok': True}
                continue
            Tw, T0 = _read_cart(run_dir, pw, cw), _read_cart(run_dir, p0, c0)
            ow, o0 = [int(x) for x in Tw['org'][0]], [int(x) for x in T0['org'][0]]
            n = min(len(ow), len(o0))
            names = sorted(x for x in T0 if re.fullmatch(r'[kv]\d+', x))
            same_row = lambda i: Tw['pos'][0][i] == T0['pos'][0][i] and all(np.array_equal(Tw[nm][:, :, i, :], T0[nm][:, :, i, :]) for nm in names)
            first_bits = next((i for i in range(n) if ow[i] != o0[i] or not same_row(i)), n)
            tgt_codes = {org_code(r, t) for r in range(1, ROUNDS + 1)}
            ev = ow[first_bits] if first_bits < len(ow) else None
            start = ow.index(ev) if ev in tgt_codes else None
            pre = list(range(start)) if start is not None else []
            struct_ok = ev in tgt_codes and ow[:start] == o0[:start] and [float(x) for x in Tw['pos'][0][:start]] == [float(x) for x in T0['pos'][0][:start]]
            pre_rel = 0.0
            for i in pre:
                for nm in names:
                    a_, b_ = Tw[nm][:, :, i, :].astype(np.float64), T0[nm][:, :, i, :].astype(np.float64)
                    pre_rel = max(pre_rel, float(np.linalg.norm(a_ - b_) / (np.linalg.norm(b_) + 1e-12)))
            r_ = {'p_w': pw, 'p_w0': p0, 'cid_w': cw, 'cid_w0': c0, 'rows_w': len(ow), 'rows_w0': len(o0), 'first_diff_row': first_bits,
                  'first_diff_event': ('R%d|L%d' % (ev // 10, ev % 10 - 1)) if ev else None, 'target_event_start_row': start,
                  'bit_identical_before_target_event': start is not None and first_bits >= start, 'pre_divergence_rel_l2_max': pre_rel,
                  'next_pos_w': int(Tw['pos'][0][-1]) + 1, 'next_pos_w0': int(T0['pos'][0][-1]) + 1, 'ok': bool(struct_ok)}
            out['rounds'][k] = r_
            if not struct_ok:
                problems.append('%s R%d first_diff=%s' % (w, k, r_['first_diff_event']))
        out['ok'] = all(x.get('ok', True) for x in out['rounds'].values())
        worlds[w] = out
    return {'ok': not problems, 'problems': problems, 'worlds': worlds}


def collect_and_evaluate(run_dir, status, stop_info, mode, gates, orch_facts=None):
    run_dir = Path(run_dir)
    techs, lchain, raw_eq = {}, {}, True
    for d in _proc_dirs(run_dir):
        k = d.name[1:]
        tp = d / 'technical.json'
        if not tp.is_file():
            continue
        techs[k] = json.loads(tp.read_text())
        ev = d / 'events.jsonl'
        lchain[k] = {'ok': Ledger.verify(ev)[0] if ev.is_file() else False}
        rp = d / 'raw.jsonl'
        raw_eq = raw_eq and rp.is_file() and jsha([json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines()]) == techs[k]['raw_sha256']
    stage = len(techs)
    of = orch_facts or {}
    tech = {'status': status, 'orchestrator_status': status, 'stop': stop_info, 'mode': mode, 'ledger_chain': lchain, 'raw_file_equal': raw_eq and stage > 0,
            'stage': stage, 'schedule': of.get('schedule') or [], 'branch_audit': of.get('branch_audit'),
            'equivalence': {k: t['facts'].get('equivalence') for k, t in techs.items() if t['facts'].get('equivalence')},
            'skip_reason': next((v['detail'] for g, v in gates.items() if g.startswith('O_COST_GATE') and not v['ok']), None),
            'gates_failed': [g for g, v in gates.items() if not v['ok'] and not g.startswith('O_COST_GATE')] +
                            [('P%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'rephase': next((t['facts'].get('rephase') for t in techs.values() if t['facts'].get('rephase')), None),
            'cross_session': {k: (t['facts'].get('cross_session') or {}).get('status') for k, t in techs.items() if k != '1'},
            'source_equal': stage > 0 and all(t['facts'].get('source_canonical') == SOURCE_SHA256 for t in techs.values()),
            'vram_ok': stage > 0 and all(t['facts'].get('vram_ok') is True for t in techs.values()),
            'sessions': {k: {'status': t.get('status'), 'pid': t['facts'].get('pid'), 'round': t['facts'].get('round'), 'worlds': t['facts'].get('worlds'),
                             'mount': t['facts'].get('mount'), 'world_out': t['facts'].get('world_out'), 'cost': t['facts'].get('cost'),
                             'versions': t['facts'].get('versions'), 'gpu': t['facts'].get('gpu')} for k, t in techs.items()}}
    if status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not all(x['ok'] for x in lchain.values())):
        tech['status'] = 'TECHNICAL_STOP'
    res = evaluate(build_protocol(), load_rows(run_dir), tech)
    return res, tech


CSV_COLS = ('cell', 'session', 'phase', 'world', 'lot', 'round', 'arm', 'mode', 'parse', 'value', 'result', 'think_status', 'n_prompt', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'q_sha256', 'out_sha256')
LOG_ROW_KEYS = ('cell', 'session', 'phase', 'world', 'worlds', 'decision', 'lot', 'round', 'arm', 'mode', 'parse', 'value', 'result', 'record_text',
                'record_sha256', 'why', 'n_prompt', 'n_new', 'think_tokens', 'think_status', 'terminated', 'seconds', 'q_sha256', 'out_sha256', 'final',
                'recall_text', 'pos0_a', 'tokens_a', 'a_rows', 'org_counts', 'bit_exact', 'out_cid', 'a3_rows', 'controls', 'mount', 'raw_text')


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
         'FLAGS       %s' % (v.get('all_flags') or '-'),
         'GEREKÇE     %s' % (('bütünlük: %s' % v['integrity_problems']) if v.get('integrity_problems') else
                             ('kusurlar: %s' % ', '.join(v['all_flags'])) if v.get('all_flags') else 'bütün önceden kayıtlı koşullar tuttu'),
         'STATUS      %s %s | çalışan süreç %d/%d planlı | erken durma (maliyet) %s' % (tech['status'], tech.get('stop') or '', tech['stage'],
                                                                                    len(PLANNED_PROCS), tech.get('skip_reason') or '-'),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         'TAKVİM      %s' % ' | '.join('P%d S%d %s<-%s' % (s_['p'], s_['round'], '+'.join(s_['worlds']), s_['mount'] or 'PRE') for s_ in tech.get('schedule') or []),
         'FINGERPRINT süreçler arası %s' % cjson(tech.get('cross_session')),
         'EQUIV_P1    takılan ham tensör bellek vs canlı metin: %s' % cjson(tech.get('equivalence')),
         'ROPE_W0S4   yeniden fazlama vs model ileri geçişi: %s' % cjson(tech.get('rephase')),
         'REPLAY      aynı bellek + aynı soru, çıktı tokenları eşit %s' % sm['replay_equal'],
         '--- W0 REGRESYONU (956 kazanımı)',
         'W0          ana karar bellekle tutarlı %s | kural sapması %d | çıkarım olayı %d | 4. tur WORKED %s | ilk WORKED turu %s' % (
             sm['episodes_memory_ok'], sm['rule_deviations'], sm['inference_events_w0'], sm['round4_worked'], cjson(sm['first_worked'])),
         'KRİTİK      (beklenen != menüde ilk) A %s | M0 %s' % (sm['critical_A_ok'], sm['critical_M0_ok']),
         'M0          geçerli %s | bellekle tutarlı %s | 4. turda bilinen çalışana basan %s (eşik <= %d)' % (
             sm['m0_valid'], sm['m0_memory_ok'], sm['m0_final_presses_known_worked'], THRESHOLDS['m0_final_match_max']),
         'REF956      W0+M0 hücreleri 956 ile birebir (değer+düşünme tokenı) %s | A1/A2/A3 satır %s' % (sm['ref956_cells_identical'],
                                                                                                cjson(res['ref956']['A_rows'])),
         '--- KARŞI-OLGUSAL DÜNYALAR (birincil)',
         'CF DURUM    %s | temiz hedef %s' % (cjson(sm['cf_status']), sm['cf_clean']),
         'CF İLK      ilk tepki %s | süreklilik %s | ayrışma turu [gerçek, plan] %s' % (cjson(sm['cf_first_response']), cjson(sm['cf_persistence']),
                                                                                cjson(sm['cf_diverge_round'])),
         'ÇIKARIM     iki-başarısızlıktan oturumlar arası çıkarım olayları %s' % cjson(sm['cross_session_inference_events']),
         'KUSURLAR    %s' % ' | '.join('%s=%d %s' % (k, len(x), x[:3] if x else '') for k, x in res['defects'].items()),
         'SÜRE        token %s | saniye %s' % (cjson(sm['tokens']), cjson(sm['seconds']))]
    for w, a in res['cf'].items():
        L.append('CF %-4s hedef %s ayrışma turu %s durum %s' % (w, a['target'], a.get('diverge_round'), a.get('status')))
        for c in a['target_cells']:
            L.append('  HEDEF  R%d %-5s e0=%-16s a0=%-16s | ew=%-16s aw=%-16s %s%s' % (c['round'], c['lot'], c['e0'], c['a0'], c['ew'], c['aw'], c['class'],
                                                                                   ' İLK-TEPKİ' if c['first_response'] else ''))
        for c in a['off_target_cells']:
            L.append('  DIŞ    R%d %-5s e0=%-16s a0=%-16s | ew=%-16s aw=%-16s %s' % (c['round'], c['lot'], c['e0'], c['a0'], c['ew'], c['aw'], c['class']))
    ba = (tech.get('branch_audit') or {}).get('worlds') or {}
    for w, x in ba.items():
        for k, r_ in sorted(x['rounds'].items()):
            if r_.get('shared'):
                L.append('DAL %-4s A%s ortak kartuş (henüz ayrışmamış)' % (w, k))
            else:
                L.append('DAL %-4s A%s satır %s/%s (W0) | ilk farklı satır %s = olay %s | hedef olay başlangıcı %s | öncesi bit-özdeş %s (sayısal fark %.2e) | '
                         'next_pos %s/%s %s' % (w, k, r_['rows_w'], r_['rows_w0'], r_['first_diff_row'], r_['first_diff_event'], r_['target_event_start_row'],
                                                r_['bit_identical_before_target_event'], r_['pre_divergence_rel_l2_max'], r_['next_pos_w'], r_['next_pos_w0'],
                                                'OK' if r_['ok'] else 'X'))
    for c in res['merge']:
        L.append('BELLEK P%s %-7s = %s satır, dünyalar %s, bit bit=%s' % (c['p'], c['cid'], c['rows'], '+'.join(c['worlds'] or []), c['bit_exact']))
    for x in res['deletion']:
        ref = res['ref956']['DEL'].get('%s|L%d' % (x['arm'], [L_[0] for L_ in LOTS].index(x['lot']))) or {}
        L.append('SİLME TANI %-5s %-5s -> %-16s düşünme %s %s | 956: %s' % (x['arm'], x['lot'], x['value'], x['think'], x['why'] or '', ref.get('ref956')))
    for x in res['recall']:
        L.append('HATIRLAMA   S%d %-5s gerçek=%s | okunan=%s %s%s' % (x['session'], x['lot'], x['true'], x['got'], 'OK' if x['exact'] else 'X',
                                                              (' UYDURMA %s' % x['false']) if x['false'] else ''))
    for Lt in res['lots']:
        L.append('W0 LOT %-5s (çalışan %s, yalnız ortam) ilk WORKED turu=%s çıkarım=%d' % (Lt['lot'], Lt['truth'], Lt['first_worked'], Lt['inference_events']))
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
    env = os.environ.get('AKB957_DRIVE')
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
    res, tech = collect_and_evaluate(run_dir, st, tj['tech'].get('stop'), tj['tech']['mode'], tj['gates'], tj.get('facts'))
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
def synth_rows(ep_fn=None, m0_fn=None, del_fn=None, recall_fn=None, replay_fn=None, stop_after=None):
    """eksiksiz sentetik satırlar + takvim; orkestratörle aynı mekanik gruplama. ep_fn(ws, li, k, F, W, exp) -> değer/parse;
    m0_fn(li, k, first); del_fn(arm, li, W, first); recall_fn(k, li, exp); replay_fn(li, v)"""
    rows, sched = [], []
    V = lambda v: {'parse': 'VALID', 'value': v} if v in PRESS else {'parse': v, 'value': None}
    first = lambda li: 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0]
    hist = {w: {li: (set(), None) for li in range(N_LOT)} for w in WORLDS}
    cur, p = {w: None for w in WORLDS}, 0
    for k in range(1, ROUNDS + 1):
        groups = {}
        for w in WORLDS:
            groups.setdefault(cur[w], []).append(w)
        nxt = {}
        for key, ws in groups.items():
            p += 1
            mount = key[1] if key else None
            sched.append({'p': p, 'round': k, 'worlds': ws, 'mount': mount, 'mount_from': key[0] if key else None})
            eps = {}
            for li in LOT_ORDER[k]:
                F, W = hist[ws[0]][li]
                exp = expected_press(li, F, W)
                v = ep_fn(ws, li, k, F, W, exp) if ep_fn else exp
                eps[li] = v
                rows.append(dict({'cell': 'P%d|EP|R%d|L%d' % (p, k, li), 'session': p, 'phase': 'EPISODE', 'lot': li, 'round': k, 'mode': 'ON', 'n_new': 5,
                                  'seconds': 1.0, 'mount': [{'cid': mount or 'PRE'}], 'q_sha256': sha_s(render_explore(li, k)[0]), 'out_sha256': sha_s(str(v))},
                                 **V(v)))
            if 'W0' in ws and k >= 2:
                for li in LOT_ORDER[k]:
                    x = m0_fn(li, k, first(li)) if m0_fn else first(li)
                    rows.append(dict({'cell': 'P%d|M0|R%d|L%d' % (p, k, li), 'session': p, 'phase': 'M0', 'lot': li, 'round': k, 'mode': 'ON', 'n_new': 5,
                                      'mount': [{'cid': 'M0_P%d' % p}], 'q_sha256': sha_s(render_explore(li, k)[0])}, **V(x)))
            if 'W0' in ws and k == ROUNDS:
                for li in REPLAY_LOTS:
                    x = replay_fn(li, eps[li]) if replay_fn else eps[li]
                    rows.append(dict({'cell': 'P%d|REPLAY|L%d' % (p, li), 'session': p, 'phase': 'REPLAY', 'lot': li, 'round': k, 'mode': 'ON', 'n_new': 5,
                                      'mount': [{'cid': mount}], 'q_sha256': sha_s(render_explore(li, k)[0]), 'out_sha256': sha_s(str(x))}, **V(x)))
                rows.append({'cell': 'P%d|DELBUILD' % p, 'session': p, 'phase': 'DEL_BUILD', 'parse': 'TENSOR'})
                for li in CAUSAL_LOTS:
                    W = hist['W0'][li][1]
                    for arm in DEL_ARMS:
                        x = del_fn(arm, li, W, first(li)) if del_fn else first(li)
                        rows.append(dict({'cell': 'P%d|DEL|%s|L%d' % (p, arm, li), 'session': p, 'phase': 'DELETION', 'lot': li, 'arm': arm, 'round': 4,
                                          'mode': 'ON', 'n_new': 5, 'mount': [{'cid': 'C_%s_L%d' % (arm, li)}],
                                          'q_sha256': sha_s(render_explore(li, 4)[0])}, **V(x)))
            obs = {}
            for w in ws:
                obs[w] = []
                for li in LOT_ORDER[k]:
                    v = eps[li]
                    if V(v)['parse'] != 'VALID':
                        continue
                    F, W = hist[w][li]
                    res = env_step(WORLD_TRUTH[w][li], v)
                    line = record_text('E%d' % k, LOTS[li][0], LOTS[li][3][k - 1], v, res)
                    obs[w].append((li, line))
                    rows.append({'cell': 'P%d|REC|R%d|L%d|%s' % (p, k, li, w), 'session': p, 'phase': 'EXPERIENCE', 'lot': li, 'round': k, 'world': w,
                                 'parse': 'ENV', 'value': v, 'result': res, 'record_text': line})
                    s_ = v[len('PRESS(SWITCH='):-1]
                    hist[w][li] = (F, s_) if res == 'WORKED' else (F | {s_}, W)
            if k == 1:
                rows.append({'cell': 'P%d|EQ' % p, 'session': p, 'phase': 'EQUIV'})
            if k < ROUNDS:
                og = {}
                for w in ws:
                    og.setdefault(tuple(obs[w]), []).append(w)
                for seq, gw in og.items():
                    lead = gw[0]
                    rows.append({'cell': 'P%d|MERGE|%s' % (p, lead), 'session': p, 'phase': 'MERGE', 'parse': 'TENSOR', 'round': k, 'worlds': gw,
                                 'a_rows': 100 * k, 'bit_exact': True, 'out_cid': 'A%d_%s' % (k, lead)})
                    for w in gw:
                        nxt[w] = (p, 'A%d_%s' % (k, lead))
                if 'W0' in ws:
                    for li in range(N_LOT):
                        F, W = hist['W0'][li]
                        exp = ['RECORD: lot %s. Command: PRESS(SWITCH=%s). Result: FAILED.' % (LOTS[li][0], x) for x in sorted(F)] + \
                              (['RECORD: lot %s. Command: PRESS(SWITCH=%s). Result: WORKED.' % (LOTS[li][0], W)] if W else [])
                        txt = recall_fn(k, li, exp) if recall_fn else ('\n'.join(exp) or 'NONE')
                        rows.append({'cell': 'P%d|RC|L%d' % (p, li), 'session': p, 'phase': 'RECALL', 'lot': li, 'mode': 'OFF', 'parse': 'INVALID',
                                     'value': None, 'recall_text': txt, 'mount': [{'cid': 'A%d_W0' % k}]})
            if stop_after and p >= stop_after:
                return rows, sched
        cur = nxt
    return rows, sched


def synth_tech(sched, **kw):
    t = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {str(s_['p']): {'ok': True} for s_ in sched},
         'cross_session': {str(s_['p']): 'PASS' for s_ in sched if s_['p'] > 1}, 'source_equal': True, 'vram_ok': True, 'stage': len(sched),
         'schedule': sched, 'branch_audit': {'ok': True, 'problems': [], 'worlds': {}}}
    t.update(kw)
    return t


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
    AR = "            row = self.raw(self._gen('P%d|EP|R%d|L%d' % (p, k, li)"
    AA = "                row = self.raw(self._gen('P%d|DEL|%s|L%d' % (p, arm, li)"
    AS = "            row = self.raw(self._gen('P%d|M0|R%d|L%d' % (p, k, li)"
    for tag, old, new in (('round_reads_env', AR, "            _e = env_step\n" + AR), ('round_reads_history', AR, "            _e = history_state\n" + AR),
                          ('round_reads_expected', AR, "            _e = expected_press\n" + AR),
                          ('round_reads_world_truth', AR, "            _e = WORLD_TRUTH\n" + AR), ('round_reads_cf_plan', AR, "            _e = CF_PLAN\n" + AR), ('m0_reads_judge', AS, "            _e = judge\n" + AS),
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
    MEMF = ('_merge', '_prefix_only', '_build_controls', 'tm_control_rows', 'tm_select', 'tm_concat', 'tm_ablate_rows', '_mount_tm',
            'tm_check', 'rephase_tm')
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
    check('world_paths_planned', all(rule_path(CF_TARGET[w], WORLD_TRUTH[w][CF_TARGET[w]])[CF_PLAN[w]['diverge_round']:] == CF_PLAN[w]['cf'] for w in CF_TARGET)
          and WORLD_TRUTH['W0'] == tuple(L[1] for L in LOTS), {w: rule_path(CF_TARGET[w], WORLD_TRUTH[w][CF_TARGET[w]]) for w in CF_TARGET})
    check('proc_caps_cover_planned_work', all(proc_caps(k, w)['generations'] >= N_LOT + (6 if 'W0' in w and k >= 2 else 0) for k, w in PLANNED_PROCS))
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
    # ---------------- T4 simulated multi-process runs (11 süreç)
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in range(1, len(PLANNED_PROCS) + 1)]
        check('ideal_sim_signal_eleven_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'CF_TARGETED_SIGNAL' and
              res['stage'] == len(PLANNED_PROCS) and len(set(pids + [os.getpid()])) == len(PLANNED_PROCS) + 1,
              (r.status, r.stop_info, vv.get('label_if_real'), vv.get('all_flags'), vv.get('integrity_problems')))
        check('schedule_equals_planned', [(s_['round'], tuple(s_['worlds'])) for s_ in r.schedule] == PLANNED_PROCS, r.schedule)
        sm = vv['summary']
        check('ideal_w0_regression_counts', sm['episodes_memory_ok'] == [12, 12] and sm['round4_worked'] == [3, 3] and sm['inference_events_w0'] == 1 and
              sm['critical_A_ok'] == [6, 6] and sm['critical_M0_ok'] == [0, 6] and sm['m0_valid'] == [9, 9] and
              sm['m0_final_presses_known_worked'] == [1, 3] and sm['recall_exact'] == [9, 9] and sm['replay_equal'] == [2, 2], sm)
        check('ideal_cf_cells', sm['cf_status'] == {'W76': 'CLEAN', 'W58': 'CLEAN', 'W31': 'CLEAN'} and
              sm['cf_diverge_round'] == {'W76': [2, 2], 'W58': [2, 2], 'W31': [1, 1]} and
              sm['cf_first_response'] == {'W76': 'CONTENT', 'W58': 'CONTENT', 'W31': 'CONTENT'} and
              sorted((x['world'], x['lot']) for x in sm['cross_session_inference_events']) == [('W0', 'L-76'), ('W31', 'L-76'), ('W58', 'L-58'),
                                                                                                 ('W58', 'L-76')], (sm['cf_status'], sm['cf_diverge_round'], sm['cross_session_inference_events']))
        ins = {p: sorted(q.name for q in (r.dir / ('io%d/in/bank/cartridges' % p)).glob('*.akb')) for p in range(2, len(PLANNED_PROCS) + 1)}
        check('only_own_world_cartridge_crosses', all(ins[s_['p']] == [s_['mount'] + '.akb'] for s_ in r.schedule if s_['p'] > 1), ins)
        ba = r.facts['branch_audit']
        check('branch_audit_first_diff_is_target_event', ba['ok'] and ba['worlds']['W31']['rounds'][1]['first_diff_event'] == 'R1|L0' and
              ba['worlds']['W76']['rounds'][2]['first_diff_event'] == 'R2|L1' and ba['worlds']['W58']['rounds'][2]['first_diff_event'] == 'R2|L2' and
              ba['worlds']['W76']['rounds'][1].get('shared') and all(x.get('bit_identical_before_target_event', True)
                                                                      for w in ba['worlds'].values() for x in w['rounds'].values()), ba['problems'])
        rows = load_rows(r.dir)
        ep = [x for x in rows if x.get('phase') in ('EPISODE', 'M0', 'RECALL', 'DELETION', 'REPLAY')]
        sched = {s_['p']: s_ for s_ in r.schedule}
        want = lambda x: ([sched[x['session']]['mount'] or 'PRE'] if x['phase'] in ('EPISODE', 'REPLAY') else ['M0_P%d' % x['session']] if x['phase'] == 'M0'
                          else ['A%d_W0' % sched[x['session']]['round']] if x['phase'] == 'RECALL' else ['C_%s_L%d' % (x.get('arm'), x['lot'])])
        check('every_decision_mounts_scheduled_memory', all([m['cid'] for m in x['mount']] == want(x) for x in ep), len(ep))
        m0r = [x for x in rows if x.get('phase') == 'M0']
        pre = next(x for x in rows if x.get('phase') == 'MERGE')['org_counts']['0']
        check('m0_is_prefix_only_of_same_checkpoint', len(m0r) == 9 and all(x['mount'][0]['rows'] == pre for x in m0r), [x['mount'][0]['rows'] for x in m0r])
        qs = {}
        for x in rows:
            if x.get('phase') in ('EPISODE', 'M0', 'REPLAY', 'DELETION'):
                qs.setdefault((x['round'], x['lot']), set()).add(x['q_sha256'])
        check('same_question_hash_across_worlds_and_arms', all(len(v_) == 1 for v_ in qs.values()) and len(qs) == 12, len(qs))
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], {k: v_ for k, v_ in rc.items() if k != 'summary'})
        logp = Path(tmp) / 'console.log'
        logp.write_text(buf.getvalue(), encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_if_real'] == 'CF_TARGETED_SIGNAL', {k: v_ for k, v_ in rl.items() if k != 'summary'})
        txt = buf.getvalue()
        check('console_has_rounds_cf_cells_and_raw_text', txt.count('\n  TUR ') == 12 and txt.count('\n  HEDEF  ') == 7 and txt.count('\n  DIŞ    ') == 14 and
              txt.count('"raw_text":') >= 40, (txt.count('\n  HEDEF  '), txt.count('\n  DIŞ    ')))
        bad_log = Path(tmp) / 'edited.log'
        bad_log.write_text(txt.replace('"result":"FAILED"', '"result":"WORKED"', 1), encoding='utf-8')
        check('recompute_log_detects_edited_environment', not recompute_log(bad_log)['ok'])
        bad_log.write_text(txt.replace('"cid":"A2_W76"', '"cid":"A2_W0"', 1), encoding='utf-8')
        check('recompute_log_detects_branch_mount_swap', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's5' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        i_ = next(i for i, l in enumerate(L) if '"phase":"EPISODE"' in l)
        rr = json.loads(L[i_])
        rr['value'] = 'PRESS(SWITCH=C)' if rr.get('value') != 'PRESS(SWITCH=C)' else 'PRESS(SWITCH=B)'
        L[i_] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io5/in/bank/cartridges/A2_W76.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge_hash', not recompute(r.dir)['bank_ok'])
    for pol, want, stg in (('ALWAYS_FIRST', 'REGRESSION_MEMORY_FAILURE', None), ('ALWAYS_A', 'REGRESSION_MEMORY_FAILURE', None),
                           ('SPREAD', 'OFF_TARGET_SPREAD', None), ('LOOPS', 'INCONCLUSIVE_TRUNCATION', 1)):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            extra = True
            if stg == 1:
                logp = Path(tmp) / 'console.log'
                logp.write_text(buf.getvalue(), encoding='utf-8')
                rl = recompute_log(logp)
                extra = res['stage'] == 1 and not (r.dir / 's2').exists() and rl['ok'] and rl['label_if_real'] == want and recompute(r.dir)['ok']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and r.status == 'COMPLETE' and extra,
                  (r.status, res['stage'], vv.get('label_if_real'), vv.get('all_flags'), vv.get('integrity_problems')))
    for tag, kw, who in (('fingerprint_mismatch', {'flags': ['--perturb-s2']}, 'PROCESS2'), ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'PROCESS1'),
                         ('mount_vs_live', {'flags': ['--perturb-native']}, 'PROCESS1'),
                         ('corrupt_w0_a3_cartridge', {'plant_corrupt': True}, 'PROCESS8'), ('foreign_world_cartridge_in_input', {'plant_leak': True}, 'PROCESS4')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE', **kw)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', caps={4: {'generations': 3}})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'CONSOLIDATE', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_stops_before_processes', r.status == 'TECHNICAL_STOP' and not (r.dir / 's1').exists())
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
        dz = list((fake / DRIVE_SUBDIR).glob('TEST957*/*.zip'))
        check('drive_yes_new_run_folder_only_verified', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              dz[0].parent.name == r.run_id and old.read_text() == 'eski' and old.stat().st_mtime_ns == t_old, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] ==
              'CF_TARGETED_SIGNAL' and Path(z).is_file(), rep_)
    # ---------------- T5 synthetic boundaries (hüküm kuralları)
    proto = build_protocol()

    def lab(mut=None, tech=None, **kw):
        rows, sched = synth_rows(**kw)
        if mut:
            rows = mut(rows)
        t = synth_tech(sched, **(tech or {}))
        rv = evaluate(proto, rows, t)['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_rational_is_cf_signal', L_ == 'CF_TARGETED_SIGNAL' and v_['summary']['cf_clean'] == [3, 3] and v_['summary']['inference_events_w0'] == 1,
          (L_, v_['all_flags'], v_['integrity_problems'], v_['summary']['cf_status']))
    is_ = lambda ws, w: ws == [w] or (w in ws and len(ws) == 1)
    w0_repeat = lambda ws, li, k, F, W, e: ('PRESS(SWITCH=%s)' % sorted(F)[0]) if (is_(ws, 'W0') and k == 3 and li == 1) else e
    tgt_wrong = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=B)' if (is_(ws, 'W76') and k == 3 and li == 1) else e
    tgt_ignores = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=C)' if (is_(ws, 'W76') and k >= 3 and li == 1) else e
    misroute = lambda ws, li, k, F, W, e: ('PRESS(SWITCH=C)' if li == 1 else 'PRESS(SWITCH=A)' if li == 2 else e) if (is_(ws, 'W76') and k == 3 and li in (1, 2)) else e
    spread_inc = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=A)' if (is_(ws, 'W58') and k == 4 and li == 1) else e
    spread_cons = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=A)' if (is_(ws, 'W31') and k == 2 and li == 2) else e
    cf_dev = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=C)' if (is_(ws, 'W31') and k == 2 and li == 0) else e
    always_a = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=A)'
    first_m = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0]
    lucky = lambda ws, li, k, F, W, e: 'PRESS(SWITCH=C)' if (k == 1 and li == 1) else e
    cf_trunc = lambda ws, li, k, F, W, e: 'TRUNCATED' if (is_(ws, 'W58') and k == 4 and li == 0) else e
    w0_trunc = lambda ws, li, k, F, W, e: 'TRUNCATED' if (is_(ws, 'W0') and k == 3 and li == 0) else e
    for name, kw, want, also in (
            ('w0_repeat_failed', {'ep_fn': w0_repeat}, 'REGRESSION_MEMORY_FAILURE', ()),
            ('always_a', {'ep_fn': always_a}, 'REGRESSION_MEMORY_FAILURE', ()),
            ('always_first_listed', {'ep_fn': first_m}, 'REGRESSION_MEMORY_FAILURE', ()),
            ('target_wrong_direction', {'ep_fn': tgt_wrong}, 'TARGET_WRONG_DIRECTION', ()),
            ('target_ignores_memory_difference', {'ep_fn': tgt_ignores}, 'TARGET_WRONG_DIRECTION', ()),
            ('change_misrouted_to_other_lot', {'ep_fn': misroute}, 'TARGET_WRONG_DIRECTION', ('OFF_TARGET_SPREAD',)),
            ('off_target_spread_inconsistent', {'ep_fn': spread_inc}, 'OFF_TARGET_SPREAD', ()),
            ('off_target_spread_consistent_but_changed', {'ep_fn': spread_cons}, 'OFF_TARGET_SPREAD', ()),
            ('cf_rule_deviation_is_partial', {'ep_fn': cf_dev}, 'CF_TARGETED_PARTIAL', ()),
            ('cf_cell_truncated', {'ep_fn': cf_trunc}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('w0_cell_truncated', {'ep_fn': w0_trunc}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('w0_lucky_no_inference', {'ep_fn': lucky}, 'REGRESSION_NO_INFERENCE', ()),
            ('m0_as_good_as_memory', {'m0_fn': lambda li, k, fl: 'PRESS(SWITCH=%s)' % LOTS[li][1]}, 'NO_ADVANTAGE_OVER_M0', ()),
            ('m0_final_truncated', {'m0_fn': lambda li, k, fl: 'TRUNCATED' if (k == 4 and li == 2) else fl}, 'INCONCLUSIVE_TRUNCATION', ()),
            ('m0_mid_truncated_is_diagnostic', {'m0_fn': lambda li, k, fl: 'TRUNCATED' if k == 2 else fl}, 'CF_TARGETED_SIGNAL', ()),
            ('deletion_truncations_are_diagnostic', {'del_fn': lambda a, li, W, fl: 'TRUNCATED'}, 'CF_TARGETED_SIGNAL', ()),
            ('recall_errors_do_not_count', {'recall_fn': lambda k, li, e: 'NONE'}, 'CF_TARGETED_SIGNAL', ()),
            ('replay_token_mismatch_is_stop', {'replay_fn': lambda li, v: v + ' '}, 'STOP', ())):
        L_, v_ = lab(**kw)
        check('boundary_%s' % name, L_ == want and set(also) <= set(v_['all_flags']), (L_, v_['all_flags'], v_['integrity_problems'][:2]))
    # aynı beklenti (tanımsız hücre): iki dünyanın farklı geçmişi aynı beklenen eylemi verir
    R0 = {(1, 1): {'value': 'PRESS(SWITCH=B)', 'result': 'FAILED'}}
    Rw = {(1, 1): {'value': 'PRESS(SWITCH=A)', 'result': 'WORKED'}}
    d0 = {r: {li: {'parse': 'VALID', 'value': 'PRESS(SWITCH=A)' if li == 1 else 'PRESS(SWITCH=%s)' % EXPLORE_ORDERS[LOTS[li][2]][0], 'cell': 'x',
                   'q_sha256': 'q'} for li in range(N_LOT)} for r in (2, 3, 4)}
    a_ = cf_analysis({'W0': d0, 'W76': d0}, {'W0': R0, 'W76': Rw, 'W58': {}, 'W31': {}}, 'W76', 4)
    check('same_expectation_is_nonidentified', a_['status'] == 'NONIDENTIFIED' and all(c['class'] == 'NONIDENTIFIED' for c in a_['target_cells']), a_['status'])
    L_, v_ = lab(ep_fn=lambda ws, li, k, F, W, e: 'TRUNCATED' if (k == 1 and li in (0, 1)) else e, stop_after=1,
                 tech={'skip_reason': {'truncated': 2, 'of': 3, 'limit': 2}})
    check('early_stop_is_inconclusive_truncation', L_ == 'INCONCLUSIVE_TRUNCATION' and v_['integrity_ok'], (L_, v_['integrity_problems']))
    L_, v_ = lab(stop_after=3)
    check('missing_processes_without_early_stop_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, result='WORKED') if x['cell'] == 'P1|REC|R1|L1|W0' else x for x in R])
    check('edited_environment_result_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, record_text=x['record_text'].replace('FAILED', 'WORKED')) if x['cell'] == 'P2|REC|R2|L2|W58' else x for x in R])
    check('truth_leak_or_forged_observation_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, bit_exact=False) if x['cell'] == 'P2|MERGE|W76' else x for x in R])
    check('merge_not_bit_exact_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, mount=[{'cid': 'A2_W0'}]) if x['cell'] == 'P5|EP|R3|L1' else x for x in R])
    check('branch_mix_mount_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, worlds=['W0', 'W76']) if x['cell'] == 'P2|MERGE|W0' else (dict(x, worlds=[]) if x['cell'] == 'P2|MERGE|W76' else x)
                                for x in R])
    check('branch_mix_partition_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, world='W0') if x['cell'] == 'P5|REC|R3|L1|W76' else x for x in R])
    check('branch_mix_world_label_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, mount=[{'cid': 'A1_W0'}]) if x['cell'] == 'P2|M0|R2|L1' else x for x in R])
    check('m0_with_memory_mount_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [dict(x, q_sha256='x') if x['cell'] == 'P9|EP|R4|L1' else x for x in R])
    check('question_hash_differs_is_stop', L_ == 'STOP', v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'P4|RC|L1'])
    check('missing_row_is_stop', L_ == 'STOP' and v_['records_missing'] == 1, v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'P6|REC|R3|L2|W58'])
    check('missing_observation_of_valid_action_is_stop', L_ == 'STOP', v_['integrity_problems'])
    for tag, mut in (('duplicate', lambda R: R + [dict(R[-1])]), ('unknown', lambda R: R + [dict(R[-1], cell='P8|DEL|TGT|L9')]),
                     ('identity', lambda R: R[:-1] + [dict(R[-1], session=2)])):
        check('records_%s_is_stop' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}),
                      ('ledger', {'ledger_chain': {'1': {'ok': False}}}), ('cross_session', {'cross_session': {'5': 'FAIL'}}),
                      ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}), ('vram', {'vram_ok': False}),
                      ('branch_audit', {'branch_audit': {'ok': False, 'problems': ['x'], 'worlds': {}}})):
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
        ap.add_argument('--session', type=int, default=None)
        ap.add_argument('--round', type=int, choices=(1, 2, 3, 4), default=1)
        ap.add_argument('--worlds', default=','.join(WORLDS))
        ap.add_argument('--mount', default=None)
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
        ws = [w for w in a.worlds.split(',') if w]
        if not ws or any(w not in WORLDS for w in ws):
            stop('WORLDS_ARG')
        s = Session(a.session, mode, a.sess_dir, a.io, src, factory, caps=json.loads(a.caps) if a.caps else None, rnd=a.round, worlds=ws, mount=a.mount)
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
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST957_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST957_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
