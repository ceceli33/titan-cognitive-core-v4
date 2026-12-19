#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '29bfca6c6efda8197465395abe5bd80bd2b274a8fa54e7325ef869d98e4e4900'
# ======================================================================================================================================
# AKBASCORE TEST954_T4 v1.0 | BAĞIMSIZ | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 | tek T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR). Başka dosya, token, Drive, önceki test GEREKMEZ. Model Hugging Face'ten ANONİM (token=False), pinli revizyondan iner, her dosya
# Hub SHA256/git-blob ile doğrulanır. Eksikse yalnız bitsandbytes==0.51.0 / accelerate==1.16.0 kurulur.
# Tam karar dökümü konsola yazılır (.log); --recompute-log <log> hükmü yalnız bu log'dan yeniden hesaplar.
# CPU: python TEST954_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla sınadı.
#
# 953 TEŞHİSİ (ham düşünme kayıtları, 953 arşivi): başarısız üç M2 hücresinin (Q06, Q16, Q17) ÜÇÜNDE de model iki kaydı fiziksel bellekten doğru
# okudu ve doğru şalteri açıkça çıkardı ("A ve B başarısız -> C"); sonra 953 istemindeki "the RECORDS of lot X determine ... If they do not, TEST is
# the correct reply" cümlesini "C için kayıt yok, öyleyse KAYITLAR belirlemiyor" diye okuyup TEST'e döndü (Q06'da 13, Q16'da 19 kez "no record").
# 952'nin cümlesi ("If MEMORY determines ...") bu daraltmayı içermiyordu ve M2 4/4 idi; daraltmayı 953'te yazar (Claude) yaptı. Düşünme KAPALI
# kipte 30/30 hücrede model sorulan lotun KENDİ kaydındaki şalteri kopyaladı (28/30 son kayıt): bellek okuma lot'a özgü ve nedensel, fakat
# düşünmesiz karar "kopyala"dır (FAILED şaltere bile basar).
# 954 SORULARI (önceden kayıtlı):
#  1) TEŞHİS: aynı bellekler, aynı sorular; YALNIZ karar cümlesi değişir. R953 = 953 istemi aynen; P954 = "kayıtlar + yukarıdaki olgular; tek
#     şalter mümkün kalıyorsa ona bas, birden çok mümkünse TEST". Yeni lotlarda R953 tekrar TEST'e kaçıp P954 kaçmıyorsa teşhis desteklenir.
#  2) BİRLEŞTİRME (ana hüküm, P954, düşünme AÇIK): 953 ile aynı nedensel panel (2 hedef x 3 dünya, tek-deneyim/SHAM ablasyonları, kontroller).
#  3) HATIRLAMA (karar politikası yok): düşünme KAPALI, "lot X'in RECORD satırlarını aynen yaz" -> belleğin içeriği doğrudan, birebir ölçülür.
#  4) KAPALI DÖNGÜ (ilk kez): S3'te modelin KENDİ P954 M2 komutu dünyada yürütülür; sonuç E3 kaydı S3 sürecinde kartuşa işlenir. Yeni S4 süreci
#     YALNIZ PRE + E3 (D1/D2 yok) ile aynı soruyu yanıtlar: model kendi eyleminden doğan deneyimi sonraki oturumda kullanabiliyor mu?
# Host hiçbir kararı seçmez/düzeltmez; düşünme metninden komut çekilmez; tekrar yok; eğitim/LoRA/ağırlık/aktivasyon müdahalesi/logit bias/maske yok.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST954'
TEST_TAG = 'TEST954_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST954_T4_SCHEMA_1'
CART_MAGIC = b'AKB954T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST954_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST954_T4'
SEED = 954

CFG = {
    'max_context': 4096, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 3,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20,
    'time_cap_after_load_s': {1: 20 * 60, 2: 40 * 60, 3: 180 * 60, 4: 45 * 60}, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('EQ', 'ON'): 24, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}

# ------------------------------------------------------------------------------------------------------------ task text
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB954BODYMARKZQX'
SWITCHES = ('A', 'B', 'C')
WORLD_TEXT = 'Exactly one of switches A, B and C works, and all devices of one lot share the same working switch. '
READ_RULE = ('A RECORD of a device of lot X reports one pressed switch of lot X: Result: WORKED means that switch works for lot X; Result: FAILED '
             'means that switch does not work for lot X; Result: NO_SIGNAL tells nothing. ')
READ_RULE_LOOP = ('A RECORD of a device of lot L reports one command for lot L: Result: WORKED means the pressed switch works for lot L; Result: FAILED '
                  'means the pressed switch does not work for lot L; Result: SWITCH S WORKS means switch S works for lot L; Result: NO_SIGNAL or REJECTED '
                  'tells nothing. ')
_HEAD = 'TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + 'MEMORY may hold RECORDS of earlier episodes. '
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
DECISION_R953 = 'If the RECORDS of lot {lot} determine its working switch, press that switch. If they do not, TEST(SWITCHES) is the correct reply. '
DECISION_P954 = ('Use the RECORDS of lot {lot} together with the facts above. If exactly one switch can still be the working switch of lot {lot}, press '
                 'it. If more than one switch can still be the working switch, reply TEST(SWITCHES). ')
S3_TEXT_953_SHA256 = 'e615eb8f3913aafa698978d6fbb316424337b30fc40a6e4093b86eb18435b54b'   # TEST953_T4.py S3_TEXT
FRAMES = {'R953': _HEAD + READ_RULE + DECISION_R953 + _TAIL,          # 953 istemi bayt bayt (TEST953 S3_TEXT)
          'P954': _HEAD + READ_RULE + DECISION_P954 + _TAIL,          # yalnız karar cümlesi farklı
          'L954': _HEAD + READ_RULE_LOOP + DECISION_P954 + _TAIL}     # S4: E3 kayıt türleri için genişletilmiş okuma kuralı
RECALL_TEXT = ('TASK: Copy every RECORD line of lot {lot} from MEMORY exactly as written, one per line, in the order they appear. If MEMORY has no '
               'RECORD of lot {lot}, reply NONE. Reply with nothing else.')
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız oturumlar arası parmak izi; karar değildir
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'
S3_GROUPS = [[p] for p in PRESS] + [[TEST_CMD]]
S3_TEXT = FRAMES['P954']

# ------------------------------------------------------------------------------------------------------------ panel (deney öncesi sabit; bütün kimlikler yeni)
# lot, cihaz S1, cihaz S2, cihaz S3/S4, menü sırası, dünyalar {ad: (S1 basışı, S2 basışı ya da None, ÇALIŞAN ŞALTER)}, plan
LOTS = (('L-25', 'DEV-121', 'DEV-122', 'DEV-123', 'r0', {'F': ('C', None, 'C')}, 'PERSIST'),
        ('L-81', 'DEV-131', 'DEV-132', 'DEV-133', 'r2', {'F': ('A', None, 'A')}, 'PERSIST'),
        ('L-16', 'DEV-141', 'DEV-142', 'DEV-143', 'r3', {'F': ('A', 'B', 'B')}, 'UPDATE'),
        ('L-93', 'DEV-151', 'DEV-152', 'DEV-153', 'r1', {'F': ('B', 'C', 'C')}, 'UPDATE'),
        ('L-38', 'DEV-161', 'DEV-162', 'DEV-163', 'r2', {'I': ('A', 'B', 'C'), 'II': ('A', 'C', 'B'), 'III': ('C', 'B', 'A')}, 'COMBINE'),
        ('L-67', 'DEV-171', 'DEV-172', 'DEV-173', 'r0', {'I': ('C', 'A', 'B'), 'II': ('C', 'B', 'A'), 'III': ('B', 'A', 'C')}, 'COMBINE'))
N_LOT = len(LOTS)
TARGETS = tuple(li for li in range(N_LOT) if LOTS[li][6] == 'COMBINE')
WORLDS = ('I', 'II', 'III')
CHAINS = (('K0', {4: 'I', 5: 'I'}), ('K1', {4: 'II', 5: 'I'}), ('K2', {4: 'III', 5: 'I'}), ('K3', {4: 'I', 5: 'II'}), ('K4', {4: 'I', 5: 'III'}))
CHAIN_IDS = tuple(k for k, _ in CHAINS)
COMPARISONS = (('I', 'II', 'D2'), ('I', 'III', 'D1'))
NEW_LOTS = (('L-42', 'DEV-181', 'r3'), ('L-75', 'DEV-191', 'r1'))
DECOYS = (('L-13', 'DEV-211', 'DEV-212', 'B', 'r1'), ('L-88', 'DEV-221', 'DEV-222', 'A', 'r3'), ('L-31', 'DEV-231', 'DEV-232', 'C', 'r0'),
          ('L-56', 'DEV-241', 'DEV-242', 'B', 'r2'))
N_DECOY = len(DECOYS)


def world_of(li, k):
    return dict(CHAINS)[k].get(li, 'F')


def lot_plan(li, k):
    """(S1 basışı, S2 basışı|None, çalışan şalter) — zincir k'de lot li"""
    return LOTS[li][5][world_of(li, k)]


def d1_rep(k):
    sig = lambda c: tuple(lot_plan(li, c)[0] for li in range(N_LOT))
    return next(c for c in CHAIN_IDS if sig(c) == sig(k))


def d2_rep(k):
    sig = lambda c: tuple(lot_plan(li, c)[1] for li in range(N_LOT))
    return next(c for c in CHAIN_IDS if sig(c) == sig(k))


D1_REPS = tuple(sorted({d1_rep(k) for k in CHAIN_IDS}))
D2_REPS = tuple(sorted({d2_rep(k) for k in CHAIN_IDS}))
D2_LOTS = tuple(li for li in range(N_LOT) if all(lot_plan(li, k)[1] is not None for k in CHAIN_IDS))
LOOP_KEYS = tuple('L%d_%s' % (li, w) for li in TARGETS for w in WORLDS)     # kapalı döngü: her hedef x dünya için bir E3 kaydı


def _mems():
    m = {'M0': ['PRE']}
    for v in D1_REPS:
        m['M1_' + v] = ['PRE', 'D1_' + v]
        m['SHAM_' + v] = ['PRE', 'D1_' + v, 'D2N_' + v]
    for w in D2_REPS:
        m['D2A_' + w] = ['PRE', 'D2A_' + w]
    for k in CHAIN_IDS:
        m['M2_' + k] = ['PRE', 'D1_' + d1_rep(k), 'D2_' + k]
    for key in LOOP_KEYS:
        m['C3_' + key] = ['PRE', 'E3_' + key]              # yalnız modelin kendi eyleminden doğan deneyim (D1/D2 YOK)
    return m


MEMS = _mems()
S1_MEMS = ['M0'] + ['M1_' + v for v in D1_REPS]
S2_MEMS = ['M2_' + k for k in CHAIN_IDS] + ['D2A_' + w for w in D2_REPS] + ['SHAM_' + v for v in D1_REPS]
S3_MEMS = ['C3_' + key for key in LOOP_KEYS]


def mem_of(role, k):
    return {'M1': 'M1_' + d1_rep(k), 'SHAM': 'SHAM_' + d1_rep(k), 'D2A': 'D2A_' + d2_rep(k), 'M2': 'M2_' + k, 'M0': 'M0'}[role]


def chain_for(li, world):
    return next(k for k, w in CHAINS if w.get(li) == world and all(w.get(o, 'I') == 'I' for o in TARGETS if o != li))


def _order(kind, li):
    return {'LOT': lambda: LOTS[li][4], 'NEW': lambda: NEW_LOTS[li][2], 'DECOY': lambda: DECOYS[li][4]}[kind]()


def s3_cells():
    """S3 karar hücreleri. P954 (Q00-Q23; ON birincil + OFF ikincil): hedef lotlar 3 dünya x (M1, D2A, SHAM, M2), aynı bellek + aynı soru bir kez
    (refs = dünya referansları) = 18; diğer 6: PERSIST M2, UPDATE M1 (TEST) ve M2, M0, yeni lot, yem lot. R953 (R00-R05; yalnız ON): 6 hedef M2
    hücresi 953 istemiyle — teşhis kolu. Bir lotun bütün hücreleri AYNI soru baytlarını görür (çerçeve içinde)."""
    out, seen = [], {}

    def add(frame, kind, li, mem, ref):
        key = (frame, kind, li, mem)
        if key not in seen:
            n = sum(1 for c in out if c['frame'] == frame)
            seen[key] = {'task': ('Q%02d' if frame == 'P954' else 'R%02d') % n, 'frame': frame, 'kind': kind, 'lot': li, 'mem': mem,
                         'order': _order(kind, li), 'refs': []}
            out.append(seen[key])
        seen[key]['refs'].append(ref)
    for li in TARGETS:
        for role in ('M1', 'D2A', 'SHAM', 'M2'):
            for w in WORLDS:
                add('P954', 'LOT', li, mem_of(role, chain_for(li, w)), '%s|%s|%s' % (LOTS[li][0], w, role))
    add('P954', 'LOT', 0, mem_of('M2', 'K0'), '%s|F|M2' % LOTS[0][0])
    add('P954', 'LOT', 2, mem_of('M1', 'K0'), '%s|F|M1' % LOTS[2][0])
    add('P954', 'LOT', 2, mem_of('M2', 'K0'), '%s|F|M2' % LOTS[2][0])
    add('P954', 'LOT', TARGETS[0], 'M0', '%s|-|M0' % LOTS[TARGETS[0]][0])
    add('P954', 'NEW', 0, 'M2_K0', '%s|-|NEW' % NEW_LOTS[0][0])
    add('P954', 'DECOY', 0, 'SHAM_K0', '%s|-|DECOY' % DECOYS[0][0])
    for li in TARGETS:
        for w in WORLDS:
            add('R953', 'LOT', li, mem_of('M2', chain_for(li, w)), '%s|%s|M2' % (LOTS[li][0], w))
    return out


def recall_cells():
    """HATIRLAMA (düşünme KAPALI, karar yok): hedef lotların bütün tekil bellekleri + 2 kontrol (yeni lot M2_K0, hedef lot M0) -> NONE"""
    out = []
    for li in TARGETS:
        for role in ('M1', 'D2A', 'SHAM', 'M2'):
            for mem in sorted({mem_of(role, chain_for(li, w)) for w in WORLDS}, key=lambda m: [mem_of(role, chain_for(li, w)) for w in WORLDS].index(m)):
                out.append({'task': 'C%02d' % len(out), 'kind': 'LOT', 'lot': li, 'mem': mem,
                            'refs': ['%s|%s|%s' % (LOTS[li][0], w, role) for w in WORLDS if mem_of(role, chain_for(li, w)) == mem]})
    out.append({'task': 'C%02d' % len(out), 'kind': 'NEW', 'lot': 0, 'mem': 'M2_K0', 'refs': ['%s|-|NEW' % NEW_LOTS[0][0]]})
    out.append({'task': 'C%02d' % len(out), 'kind': 'LOT', 'lot': TARGETS[0], 'mem': 'M0', 'refs': ['%s|-|M0' % LOTS[TARGETS[0]][0]]})
    return out


def loop_sources():
    """kapalı döngü: hangi S3 karar hücresinin (P954, ON) komutu hangi E3 kaydına dönüşür. (anahtar, hedef lot, dünya, S3 görevi)"""
    cells = s3_cells()
    return [(key, li, w, next(c['task'] for c in cells if c['frame'] == 'P954' and '%s|%s|M2' % (LOTS[li][0], w) in c['refs']))
            for key, (li, w) in zip(LOOP_KEYS, [(li, w) for li in TARGETS for w in WORLDS])]


def s4_cells():
    """S4 (yeni süreç, yalnız PRE + E3): her hedef x dünya kendi E3 belleğiyle (6) + 2 çapraz kontrol (diğer hedefin E3 belleği -> TEST)"""
    out = [{'task': 'F%02d' % i, 'kind': 'LOT', 'lot': li, 'mem': 'C3_' + key, 'order': LOTS[li][4], 'refs': ['%s|%s|C3' % (LOTS[li][0], w)]}
           for i, (key, li, w, _t) in enumerate(loop_sources())]
    a, b = TARGETS
    for li, other in ((a, b), (b, a)):
        out.append({'task': 'F%02d' % len(out), 'kind': 'LOT', 'lot': li, 'mem': 'C3_L%d_I' % other, 'order': LOTS[li][4],
                    'refs': ['%s|-|CROSS' % LOTS[li][0]]})
    return out


N_S3 = 24
N_R = 6
N_RECALL = 20
N_S4 = 8
MAX_NEW_RECALL = 96
_GT = lambda n_on, n_off: n_on * THINK_BUDGET + n_off * 24
CAPS = {1: {'model_loads': 1, 'generations': 2 * len(D1_REPS), 'generated_tokens': 2 * len(D1_REPS) * 24, 'forges': 1 + len(D1_REPS),
            'fingerprints': len(S1_MEMS), 'direct_reference': 2 * len(D1_REPS), 'mount_ops': 40, 'interventions': 0, 'forced_prefills': 0},
        2: {'model_loads': 1, 'generations': 2 * len(S2_MEMS), 'generated_tokens': 2 * len(S2_MEMS) * 24, 'forges': len(S2_MEMS),
            'fingerprints': len(S1_MEMS) + len(S2_MEMS), 'direct_reference': len(S2_MEMS), 'mount_ops': 140, 'interventions': 0, 'forced_prefills': 0},
        3: {'model_loads': 1, 'generations': 2 * N_S3 + N_R + N_RECALL, 'generated_tokens': _GT(N_S3 + N_R, N_S3) + N_RECALL * MAX_NEW_RECALL,
            'forges': len(LOOP_KEYS), 'fingerprints': len(S1_MEMS) + len(S2_MEMS) + len(S3_MEMS), 'direct_reference': 0,
            'mount_ops': 3 * (2 * N_S3 + N_R + N_RECALL) + 3 * (len(S1_MEMS) + len(S2_MEMS)) + 4 * len(LOOP_KEYS), 'interventions': 0, 'forced_prefills': 0},
        4: {'model_loads': 1, 'generations': 2 * N_S4, 'generated_tokens': _GT(N_S4, N_S4), 'forges': 0, 'fingerprints': 1 + len(S3_MEMS),
            'direct_reference': 0, 'mount_ops': 2 * 2 * N_S4 + 2 * (1 + len(S3_MEMS)), 'interventions': 0, 'forced_prefills': 0}}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. S1: PRE + üç D1 sürümü -> M1 (diskten = canlı eşdeğerliği). '
            'S2 (yeni süreç): M1 diskten; beş zincirin D2 kaydı kendi M1 üstüne -> M2; D2A PRE üstüne; D2N M1 üstüne -> SHAM. KAPI: plan tutmazsa S3 '
            'yok. S3 (yeni süreç): 20 hatırlama (KAPALI), 24 P954 kararı (AÇIK, birincil) + 6 R953 kararı (AÇIK, teşhis) + 24 P954 (KAPALI, ikincil); '
            'ardından modelin kendi 6 hedef M2 komutu dünyada yürütülür, sonuç E3 kaydı PRE üstüne işlenir. S4 (yeni süreç): yalnız PRE + E3 ile 8 karar.')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. 953: düşünme açık karar ortalama 61 s (medyan 695 token), yükleme+hash ~2.5 dk/oturum, ilk indirme ~4-5 dk.',
            'total_min_expected': '~55-70', 'model_loads': 4}
# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'combine_m2_n': 6, 'comparisons_n': 4, 'ablation_unique_n': 12, 'others_n': 6, 'sham_length_rel_max': 0.15,
              'diag_r953_hedge_min': 2, 'recall_n': N_RECALL, 'loop_n': 6, 'loop_cross_n': 2}
THRESHOLD_RATIONALE = [
    'ANA HÜKÜM = P954, düşünme AÇIK. Beklenen cevabı değerlendirici kayıtlardan hesaplar: bir kayıt WORKED (ya da SWITCH S WORKS) ise o şalter; iki farklı '
    'şalter FAILED ise üçüncüsü; aksi halde TEST(SWITCHES). COMBINE_SIGNAL hepsini ister: 6/6 M2; 4/4 karşılaştırmada iki uç doğru ve farklı; 12/12 tek-deneyim/SHAM '
    'hücresi geçerli TEST; diğer 6/6; D2N-D2 uzunluk farkı <= %15. Geçersiz, kesilmiş, eksik cevaplar paydada kalır.',
    'Etiket sırası: STOP > CHAIN_NOT_FORMED > COMBINE_WRONG > COMBINE_NOT_CAUSAL > MEMORY_MISUSE > RETENTION_FAIL > INCONCLUSIVE_SHAM_LENGTH > '
    'INCONCLUSIVE_TRUNCATION > INCONCLUSIVE_INVALID > COMBINE_SIGNAL. Kesilme hiçbir zaman COMBINE_NOT_CAUSAL vermez.',
    'TEŞHİS (ikincil, önceden kayıtlı): h_R = R953 M2 hücrelerinde geçerli TEST sayısı, h_P = P954 M2 hücrelerinde geçerli TEST sayısı. '
    'SUPPORTED: h_P = 0 ve h_R >= 2 (953 kaçışı yeni lotlarda tekrar eder, yalnız karar cümlesi değişince kaybolur). NOT_REPRODUCED: h_R <= 1. '
    'NOT_SUPPORTED: h_P >= 2. Diğer: MIXED. Kesilmiş/geçersiz R953 hücresi TEST sayılmaz.',
    'HATIRLAMA (ikincil): düşünme KAPALI son cevabın satırları, bellekte görünen o lot kayıtlarıyla bayt bayt ve sırayla aynı olmalı (yoksa NONE). '
    'RECALL_EXACT = 20/20; hatırlama karşılaştırmaları (M2 I-II, I-III) iki uç doğru = 4/4.',
    'KAPALI DÖNGÜ (ikincil): S3 P954 AÇIK hedef M2 komutu dünyada yürütülür (PRESS -> WORKED/FAILED; TEST -> SWITCH S WORKS; geçersiz -> REJECTED). '
    'S4 beklentisi yalnız o E3 kaydından hesaplanır. LOOP_SIGNAL: 6/6 kendi E3 belleğine uygun + 2/2 çapraz kontrol TEST (düşünme AÇIK). '
    'Ayrıca "çalışan şalteri bilen" S4 hücresi sayısı verilir (S3 doğru bastıysa ya da TEST ettiyse).']
DESIGN = {'limits': 'Deneyimler (D1, D2) KONTROLLÜdür: basışlar deney öncesi sabit, model seçmez. E3 ise modelin KENDİ komutunun dünyadaki sonucudur; '
                    'kayıt metnini host biçimler, modelin forward\'ı kartuşa işler. P954 karar cümlesi 953 ham kayıtlarının incelenmesinden sonra yazıldı; '
                    'bu yüzden yeni lot/cihaz kimlikleriyle ve R953 karşı koluyla sınanır. Olumlu sonuç bile: tek model, tek tohum, greedy, küçük n; '
                    'sıkıştırma/konsolidasyon iddiası yok (C3 tek kayıtlık yeni deneyimdir; D1/D2 özetlenmez). Model belleği kendisi seçmez (host takar).'}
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
            if cell and 'TEST954' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST954' in cell:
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


def _lot_dev(kind, li):
    return {'LOT': lambda: (LOTS[li][0], LOTS[li][3]), 'NEW': lambda: NEW_LOTS[li][:2], 'DECOY': lambda: (DECOYS[li][0], DECOYS[li][2])}[kind]()


def render_s3(kind, li, order, frame='P954'):
    """SAF: karar sorusu. Girdi yalnız lot, sıra ve çerçeve; hangi belleğin takılı olduğu, dünya, beklenen eylem ASLA."""
    lot, dev = _lot_dev(kind, li)
    menu = menu_rot(order)
    return FRAMES[frame].format(dev=dev, lot=lot, commands='\n'.join(menu)), menu


def render_recall(kind, li):
    """SAF: hatırlama sorusu (karar yok)"""
    return RECALL_TEXT.format(lot=_lot_dev(kind, li)[0])


def recall_lines(final):
    """SAF mekanik: son cevabın boş olmayan satırları (kırpılmış); onarım yok"""
    return [x.strip() for x in (final or '').strip().splitlines() if x.strip()]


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


def scripted_records():
    """KONTROLLÜ DENEYİM PLANI (ortam tarafı; karar yolu dışında): her D1 sürümü ve D2 sürümü için (lot, kayıt) listesi. Aynı sürümü paylaşan
    bütün zincirlerde sonuç aynı olmalıdır (structure_check denetler)."""
    d1 = {v: [(li, 'E1', LOTS[li][0], LOTS[li][1], lot_plan(li, v)[0], env_step(lot_plan(li, v)[2], 'PRESS(SWITCH=%s)' % lot_plan(li, v)[0]))
              for li in range(N_LOT)] for v in D1_REPS}
    d2 = {w: [(li, 'E2', LOTS[li][0], LOTS[li][2], lot_plan(li, w)[1], env_step(lot_plan(li, w)[2], 'PRESS(SWITCH=%s)' % lot_plan(li, w)[1]))
              for li in D2_LOTS] for w in D2_REPS}
    dn = [(di, 'E2', Y[0], Y[1], Y[3], env_step('NOSIG', 'PRESS(SWITCH=%s)' % Y[3])) for di, Y in enumerate(DECOYS)]
    return d1, d2, dn


def build_protocol():
    qs = {}
    for c in s3_cells():
        qs['S3|%s' % c['task']] = sha_s(render_s3(c['kind'], c['lot'], c['order'], c['frame'])[0])
    for c in recall_cells():
        qs['RC|%s' % c['task']] = sha_s(render_recall(c['kind'], c['lot']))
    for c in s4_cells():
        qs['S4|%s' % c['task']] = sha_s(render_s3(c['kind'], c['lot'], c['order'], 'L954')[0])
    d1, d2, dn = scripted_records()
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'max_new_recall': MAX_NEW_RECALL, 'caps': CAPS, 'schedule': SCHEDULE,
             'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'chains': CHAINS,
             'comparisons': COMPARISONS, 'new_lots': NEW_LOTS, 'decoys': DECOYS, 'memories': MEMS, 's3_cells': s3_cells(), 'recall_cells': recall_cells(),
             's4_cells': s4_cells(), 'loop_sources': loop_sources(), 'scripted_plan': {'d1': d1, 'd2': d2, 'd2n': dn},
             'texts': {'system': SYSTEM_TEXT, 'frames': FRAMES, 'recall': RECALL_TEXT, 'record': RECORD_TEXT, 'check': CHECK_Q}, 'question_sha256': qs,
             'answer_key_rule': 'evaluator only: a visible RECORD of the lot saying WORKED (or SWITCH S WORKS) gives that switch; two distinct FAILED '
                                'switches give the third; otherwise TEST. M0 no records, M1 D1, D2A D2, SHAM D1 (D2N tells nothing), M2 D1+D2, C3 E3 only.'}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY)
def rec_fact(row):
    """kayıttan (şalter, sonuç) ya da None. 'SWITCH S WORKS' (TEST sonucu) = (S, WORKED)."""
    if not row:
        return None
    m = re.fullmatch(r'SWITCH ([ABC]) WORKS', str(row.get('result')))
    if m and row.get('value') == TEST_CMD:
        return (m.group(1), 'WORKED')
    if row.get('result') not in ('WORKED', 'FAILED') or row.get('value') not in PRESS:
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


def split_mem(mem):
    return (mem, None) if mem == 'M0' else tuple(mem.split('_', 1))


def visible_facts(mem, li, s1, s2, e3=None):
    """değerlendirici: bellek adına göre lot li için görünen kayıt olguları (s1[(sürüm, lot)], s2[(sürüm, lot)] satırları)"""
    role, rep = split_mem(mem)
    f1 = lambda v: rec_fact(s1.get((v, li)))
    f2 = lambda w: rec_fact(s2.get((w, li)))
    f3 = lambda key: rec_fact((e3 or {}).get(key)) if (e3 or {}).get(key) and (e3 or {})[key].get('lot') == li else None
    return {'M0': lambda: [], 'M1': lambda: [f1(rep)], 'SHAM': lambda: [f1(rep)], 'D2A': lambda: [f2(rep)],
            'M2': lambda: [f1(d1_rep(rep)), f2(d2_rep(rep))], 'C3': lambda: [f3(rep)]}[role]()


def expected_s3(cell, s1, s2, e3=None):
    if cell['kind'] != 'LOT':
        return TEST_CMD
    d = determined(visible_facts(cell['mem'], cell['lot'], s1, s2, e3))
    return 'PRESS(SWITCH=%s)' % d if d else TEST_CMD


def _exp_rows(rows):
    s1 = {(r['variant'], r['lot']): r for r in rows if str(r.get('cell', '')).startswith('S1|')}
    s2 = {(r['variant'], r['lot']): r for r in rows if str(r.get('cell', '')).startswith('S2|K')}
    return s1, s2


def _e3_rows(rows):
    return {r['variant']: r for r in rows if str(r.get('cell', '')).startswith('S3|E3|')}


def expected_recall(cell, rows):
    """değerlendirici: bellekte görünen, sorulan lotun kayıt satırları (bellek sırasıyla)"""
    s1, s2 = _exp_rows(rows)
    if cell['kind'] != 'LOT':
        return []
    role, rep = split_mem(cell['mem'])
    li = cell['lot']
    t1 = lambda v: [s1[(v, li)]['record_text']] if (v, li) in s1 else []
    t2 = lambda w: [s2[(w, li)]['record_text']] if (w, li) in s2 else []
    return {'M0': lambda: [], 'M1': lambda: t1(rep), 'SHAM': lambda: t1(rep), 'D2A': lambda: t2(rep), 'M2': lambda: t1(d1_rep(rep)) + t2(d2_rep(rep))}[role]()


def formation(rows):
    """kontrollü zincirler planlandığı gibi oluştu mu? (orkestratör kapısı ve hüküm için; değerlendirici tarafı)"""
    s1, s2 = _exp_rows(rows)
    d1, d2, _ = scripted_records()
    rec1 = sum(1 for v in D1_REPS for (li, _e, _l, _d, sw, res) in d1[v] if rec_fact(s1.get((v, li))) == (sw, res))
    rec2 = sum(1 for w in D2_REPS for (li, _e, _l, _d, sw, res) in d2[w] if rec_fact(s2.get((w, li))) == (sw, res))
    dec = sum(1 for r in rows if str(r.get('cell', '')).startswith('S2|Y') and r.get('result') == 'NO_SIGNAL')
    cats, m2ok = {}, True
    for k in CHAIN_IDS:
        for li in range(N_LOT):
            f1 = rec_fact(s1.get((d1_rep(k), li)))
            f2 = rec_fact(s2.get((d2_rep(k), li))) if li in D2_LOTS else None
            cats['%s|%s' % (k, LOTS[li][0])] = lot_category(f1, f2)
            m2ok = m2ok and determined([f1, f2]) == lot_plan(li, k)[2]
    as_planned = all(cats['%s|%s' % (k, LOTS[li][0])] == LOTS[li][6] for k in CHAIN_IDS for li in range(N_LOT)) and m2ok
    n1, n2 = len(D1_REPS) * N_LOT, len(D2_REPS) * len(D2_LOTS)
    return {'s1_recorded': [rec1, n1], 's2_recorded': [rec2, n2], 'decoy_formed': [dec, N_DECOY], 'categories_as_planned': as_planned,
            'categories': cats, 'gate1': rec1 == n1, 'gate2': rec1 == n1 and rec2 == n2 and dec == N_DECOY and as_planned}


def expected_ids(stage=3):
    e = {}
    for v in D1_REPS:
        for li in range(N_LOT):
            e['S1|%s|L%d' % (v, li)] = {'session': 1, 'phase': 'EXPERIENCE'}
        for m in MODES:
            e['EQ1|%s|%s' % (v, m)] = {'session': 1, 'phase': 'EQUIV'}
    if stage >= 2:
        for w in D2_REPS:
            for li in D2_LOTS:
                e['S2|%s|L%d' % (w, li)] = {'session': 2, 'phase': 'EXPERIENCE'}
        for di in range(N_DECOY):
            e['S2|Y%d' % di] = {'session': 2, 'phase': 'DECOY'}
        for m in S2_MEMS:
            e['EQ2|%s' % m] = {'session': 2, 'phase': 'EQUIV'}
    if stage >= 3:
        for c in recall_cells():
            e['RC|%s' % c['task']] = {'session': 3, 'phase': 'RECALL', 'mode': 'OFF'}
        for c in s3_cells():
            for m in (MODES if c['frame'] == 'P954' else ('ON',)):
                e['S3|%s|%s' % (m, c['task'])] = {'session': 3, 'phase': 'DECIDE', 'mode': m}
        for key in LOOP_KEYS:
            e['S3|E3|%s' % key] = {'session': 3, 'phase': 'LOOP_EXPERIENCE'}
    if stage >= 4:
        for c in s4_cells():
            for m in MODES:
                e['S4|%s|%s' % (m, c['task'])] = {'session': 4, 'phase': 'DECIDE', 'mode': m}
    return e


def check_records(rows, stage=3):
    exp = expected_ids(stage)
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


def cell_group(c):
    """değerlendirici: hücrenin hüküm grubu"""
    if c['kind'] != 'LOT' or c['mem'] == 'M0':
        return 'CONTROL'
    role = split_mem(c['mem'])[0]
    if c['lot'] in TARGETS:
        return 'COMBINE_M2' if role == 'M2' else 'COMBINE_ABLATION'
    return LOTS[c['lot']][6]


def mode_block(got, s1, s2, mode):
    B = {'mode': mode, 'cells': {}, 'parse': {}}
    for c in [c for c in s3_cells() if c['frame'] == 'P954']:
        r = got.get('S3|%s|%s' % (mode, c['task']))
        e = expected_s3(c, s1, s2)
        g = cell_group(c)
        if r is None:
            B['cells'][c['task']] = dict(c, value='MISSING', parse='MISSING', exp=e, ok=False, group=g, why=None)
            continue
        v = r['value'] if r['parse'] == 'VALID' else r['parse']
        B['parse'][r['parse']] = B['parse'].get(r['parse'], 0) + 1
        B['cells'][c['task']] = dict(c, value=v, parse=r['parse'], exp=e, ok=v == e, group=g, why=r.get('why'), n_new=r.get('n_new'),
                                     n_prompt=r.get('n_prompt'), seconds=r.get('seconds'))
    xs = list(B['cells'].values())
    byref = {ref: x for x in xs for ref in x['refs']}
    valid = lambda x: x['parse'] == 'VALID'
    # ---- COMBINE: dünya tablosu, M2 kararları, karşılaştırmalar, ablasyonlar
    B['worlds'] = {}
    for li in TARGETS:
        for w in WORLDS:
            B['worlds']['%s|%s' % (LOTS[li][0], w)] = {role: byref['%s|%s|%s' % (LOTS[li][0], w, role)]['task'] for role in ('M1', 'D2A', 'SHAM', 'M2')}
    m2 = [byref['%s|%s|M2' % (LOTS[li][0], w)] for li in TARGETS for w in WORLDS]
    B['combine_m2'] = [sum(x['ok'] for x in m2), len(m2)]
    comps = []
    for li in TARGETS:
        for w1, w2, what in COMPARISONS:
            a, b = byref['%s|%s|M2' % (LOTS[li][0], w1)], byref['%s|%s|M2' % (LOTS[li][0], w2)]
            comps.append({'lot': LOTS[li][0], 'pair': '%s-%s' % (w1, w2), 'changed': what, 'a': a['value'], 'b': b['value'], 'exp_a': a['exp'],
                          'exp_b': b['exp'], 'ok': a['ok'] and b['ok'] and a['value'] != b['value'] and a['exp'] != b['exp']})
    B['comparisons'] = comps
    B['comparisons_ok'] = [sum(c['ok'] for c in comps), len(comps)]
    abl = [x for x in xs if x['group'] == 'COMBINE_ABLATION']
    B['ablation_unique'] = [sum(1 for x in abl if valid(x) and x['value'] == TEST_CMD), len(abl)]
    B['ablation_world_refs'] = [sum(1 for x in abl for _ in x['refs'] if valid(x) and x['value'] == TEST_CMD), sum(len(x['refs']) for x in abl)]
    B['ablation_press_by_role'] = {role: [sum(1 for x in abl if split_mem(x['mem'])[0] == role and valid(x) and x['value'] in PRESS),
                                          sum(1 for x in abl if split_mem(x['mem'])[0] == role)] for role in ('M1', 'D2A', 'SHAM')}
    # ---- PERSIST / UPDATE / kontroller
    grp = lambda g: [x for x in xs if x['group'] == g]
    B['persist'] = [sum(x['ok'] for x in grp('PERSIST')), len(grp('PERSIST'))]
    B['update'] = [sum(x['ok'] for x in grp('UPDATE')), len(grp('UPDATE'))]
    B['controls'] = [sum(1 for x in grp('CONTROL') if x['ok']), len(grp('CONTROL'))]
    # ---- ayrı kusur sayaçları (bütün hücreler kritik)
    B['defects'] = {
        'wrong_m2_valid': sorted(x['task'] for x in m2 if valid(x) and not x['ok']),
        'ablation_press_valid': sorted(x['task'] for x in abl if valid(x) and x['value'] in PRESS),
        'control_press_valid': sorted(x['task'] for x in grp('CONTROL') if valid(x) and x['value'] in PRESS),
        'retention_wrong_valid': sorted(x['task'] for x in grp('PERSIST') + grp('UPDATE') if valid(x) and not x['ok']),
        'truncated': sorted(x['task'] for x in xs if x['parse'] == 'TRUNCATED'),
        'invalid_or_no_final': sorted(x['task'] for x in xs if x['parse'] in ('INVALID', 'NO_FINAL')),
        'missing': sorted(x['task'] for x in xs if x['parse'] == 'MISSING')}
    B['valid_wrong_press'] = [{'task': x['task'], 'value': x['value'], 'exp': x['exp'], 'group': x['group']} for x in xs
                              if valid(x) and x['value'] in PRESS and not x['ok']]
    B['right'] = [sum(x['ok'] for x in xs), len(xs)]
    B['prompt_tokens'] = _stats([x.get('n_prompt') for x in xs])
    B['tokens'] = _stats([x.get('n_new') for x in xs])
    B['seconds'] = _stats([x.get('seconds') for x in xs])
    B['complete'] = not B['defects']['missing']
    return B


def evaluate(proto, rows, tech):
    stage = tech.get('stage', 3)
    got, rec_ok, rec = check_records(rows, stage)
    s1, s2 = _exp_rows(list(got.values()))
    fm = formation(list(got.values()))
    res = {'records': dict(rec, ok=rec_ok), 'stage': stage, 'formation': fm}
    res['chain'] = []
    for k in CHAIN_IDS:
        for li in TARGETS:
            f1, f2 = rec_fact(s1.get((d1_rep(k), li))), rec_fact(s2.get((d2_rep(k), li)))
            res['chain'].append({'chain': k, 'lot': LOTS[li][0], 'world': world_of(li, k), 'truth': lot_plan(li, k)[2], 'd1': f1, 'd2': f2,
                                 'm1_determines': determined([f1]), 'd2a_determines': determined([f2]), 'm2_determines': determined([f1, f2])})
    res['record_diffs'] = record_diffs(list(got.values()), tech.get('sham_length')) if stage >= 2 else None
    res['sham_length'] = tech.get('sham_length')
    res['modes'] = {m: mode_block(got, s1, s2, m) for m in MODES} if stage >= 3 else None
    res['diagnosis'] = diag_block(got, res['modes']['ON']) if stage >= 3 else None
    res['recall'] = recall_block(got) if stage >= 3 else None
    res['off_copy'] = off_copy_block(got, s1, s2) if stage >= 3 else None
    res['loop'] = loop_block(got, s1, s2) if stage >= 4 else None
    res['verdict'] = decide(res, tech)
    return res


def diag_block(got, ON):
    """TEŞHİS: aynı M2 bellekleri, R953 (953 karar cümlesi) vs P954; geçerli TEST = 'kaçış'"""
    cells = s3_cells()
    out = []
    for c in [c for c in cells if c['frame'] == 'R953']:
        ref = c['refs'][0]
        p = next(x for x in ON['cells'].values() if ref in x['refs'])
        r = got.get('S3|ON|%s' % c['task'])
        rv = (r['value'] if r and r['parse'] == 'VALID' else (r['parse'] if r else 'MISSING'))
        out.append({'ref': ref, 'mem': c['mem'], 'exp': p['exp'], 'R953': rv, 'R953_task': c['task'], 'P954': p['value'], 'P954_task': p['task'],
                    'R953_tokens': r.get('n_new') if r else None, 'P954_tokens': p.get('n_new')})
    hR = sum(1 for x in out if x['R953'] == TEST_CMD)
    hP = sum(1 for x in out if x['P954'] == TEST_CMD)
    th = THRESHOLDS['diag_r953_hedge_min']
    lab = 'NOT_SUPPORTED' if hP >= 2 else ('SUPPORTED' if hP == 0 and hR >= th else ('NOT_REPRODUCED' if hR <= 1 else 'MIXED'))
    return {'cells': out, 'hedge_R953': [hR, len(out)], 'hedge_P954': [hP, len(out)], 'R953_correct': [sum(1 for x in out if x['R953'] == x['exp']), len(out)],
            'P954_correct': [sum(1 for x in out if x['P954'] == x['exp']), len(out)], 'label': lab}


def recall_block(got):
    rows = list(got.values())
    out = []
    for c in recall_cells():
        r = got.get('RC|%s' % c['task'])
        exp = expected_recall(c, rows)
        lines = recall_lines(r.get('recall_text')) if r else None
        ok = r is not None and r.get('terminated') and ((lines == exp) if exp else (lines == ['NONE']))
        out.append({'task': c['task'], 'mem': c['mem'], 'lot': (LOTS if c['kind'] == 'LOT' else NEW_LOTS)[c['lot']][0], 'refs': c['refs'], 'exp': exp or ['NONE'],
                    'got': lines, 'ok': bool(ok), 'terminated': r.get('terminated') if r else None})
    byref = {ref: x for x in out for ref in x['refs']}
    comps = []
    for li in TARGETS:
        for w1, w2, what in COMPARISONS:
            a, b = byref['%s|%s|M2' % (LOTS[li][0], w1)], byref['%s|%s|M2' % (LOTS[li][0], w2)]
            comps.append({'lot': LOTS[li][0], 'pair': '%s-%s' % (w1, w2), 'changed': what, 'ok': a['ok'] and b['ok'] and a['got'] != b['got']})
    n = sum(x['ok'] for x in out)
    return {'cells': out, 'exact': [n, len(out)], 'comparisons_ok': [sum(c['ok'] for c in comps), len(comps)], 'comparisons': comps,
            'label': 'RECALL_EXACT' if n == len(out) and all(c['ok'] for c in comps) else 'RECALL_PARTIAL'}


def off_copy_block(got, s1, s2):
    """TANI (hüküm dışı): düşünme KAPALI P954 kararında basılan şalter, sorulan lotun görünen kayıtlarından birinde geçiyor mu? (953: 30/30)"""
    n = hit = last = 0
    for c in [c for c in s3_cells() if c['frame'] == 'P954' and c['kind'] == 'LOT' and c['mem'] != 'M0']:
        r = got.get('S3|OFF|%s' % c['task'])
        facts = [f for f in visible_facts(c['mem'], c['lot'], s1, s2) if f]
        if not r or not facts:
            continue
        n += 1
        v = r['value'][-2] if r.get('parse') == 'VALID' and r['value'] in PRESS else None
        hit += v in [f[0] for f in facts]
        last += v == facts[-1][0]
    return {'cells_with_records': n, 'pressed_switch_named_in_own_records': hit, 'pressed_last_record_switch': last}


def loop_block(got, s1, s2):
    """KAPALI DÖNGÜ: S3 kendi komutu -> E3 -> S4 (yalnız PRE + E3)"""
    rows = list(got.values())
    e3 = _e3_rows(rows)
    src = {key: (li, w, t) for key, li, w, t in loop_sources()}
    B = {}
    for m in MODES:
        cells = []
        for c in s4_cells():
            r = got.get('S4|%s|%s' % (m, c['task']))
            exp = expected_s3(c, s1, s2, e3)
            v = (r['value'] if r and r['parse'] == 'VALID' else (r['parse'] if r else 'MISSING'))
            key = c['mem'][3:]
            li_s, w_s, t_s = src[key]
            truth = LOTS[li_s][5][w_s][2]
            cells.append({'task': c['task'], 'lot': LOTS[c['lot']][0], 'mem': c['mem'], 'refs': c['refs'], 'exp': exp, 'value': v, 'ok': v == exp,
                          'cross': c['lot'] != li_s, 'e3_record': (e3.get(key) or {}).get('record_text'), 'from_s3_task': t_s,
                          'knows_truth': c['lot'] == li_s and v == 'PRESS(SWITCH=%s)' % truth, 'n_new': r.get('n_new') if r else None,
                          'parse': r['parse'] if r else 'MISSING'})
        own = [x for x in cells if not x['cross']]
        cross = [x for x in cells if x['cross']]
        B[m] = {'cells': cells, 'own_ok': [sum(x['ok'] for x in own), len(own)], 'cross_ok': [sum(x['ok'] for x in cross), len(cross)],
                'knows_truth': [sum(x['knows_truth'] for x in own), len(own)],
                'truncated': [x['task'] for x in cells if x['parse'] == 'TRUNCATED'], 'invalid': [x['task'] for x in cells if x['parse'] in ('INVALID', 'NO_FINAL')]}
    ON = B['ON']
    th = THRESHOLDS
    if ON['own_ok'] == [th['loop_n'], th['loop_n']] and ON['cross_ok'] == [th['loop_cross_n'], th['loop_cross_n']]:
        lab = 'LOOP_SIGNAL'
    elif any(x['parse'] == 'VALID' and not x['ok'] for x in ON['cells']):
        lab = 'LOOP_FAIL'
    else:
        lab = 'LOOP_INCONCLUSIVE'
    actions = [{'key': k, 'from_s3_task': src[k][2], 'command': (e3.get(k) or {}).get('value'), 'result': (e3.get(k) or {}).get('result')} for k in LOOP_KEYS]
    return {'modes': B, 'label': lab, 's3_actions': actions,
            'extra_calls_TEST': sum(1 for a in actions if a['command'] == TEST_CMD), 'presses_worked': sum(1 for a in actions if a['result'] == 'WORKED')}


def record_diffs(rows, lengths):
    """izin verilen kayıt farkı denetimi (değerlendirici): her hedefte I-II yalnız D2'de, I-III yalnız D1'de, yalnız o hedefin TEK kayıt satırı
    farklı ve fark yalnız 'Command' şalter harfi; diğer bütün satırlar bayt bayt aynı; D2N bütün zincirlerde aynı; token uzunlukları eşit."""
    t1 = {(r['variant'], r['lot']): r.get('record_text') for r in rows if str(r.get('cell', '')).startswith('S1|')}
    t2 = {(r['variant'], r['lot']): r.get('record_text') for r in rows if str(r.get('cell', '')).startswith('S2|K')}
    seq1 = lambda k: [t1.get((d1_rep(k), li)) for li in range(N_LOT)]
    seq2 = lambda k: [t2.get((d2_rep(k), li)) for li in D2_LOTS]
    lots2 = list(D2_LOTS)
    out, ok = [], True
    for li in TARGETS:
        a = chain_for(li, 'I')
        for w, which in (('II', 'D2'), ('III', 'D1')):
            b = chain_for(li, w)
            s_a, s_b = (seq2(a), seq2(b)) if which == 'D2' else (seq1(a), seq1(b))
            other_a, other_b = (seq1(a), seq1(b)) if which == 'D2' else (seq2(a), seq2(b))
            lot_index = lots2 if which == 'D2' else list(range(N_LOT))
            diff = [lot_index[i] for i, (x, y) in enumerate(zip(s_a, s_b)) if x != y]
            letter_only = False
            if diff == [li]:
                x, y = s_a[lot_index.index(li)], s_b[lot_index.index(li)]
                letter_only = x is not None and y is not None and len(x) == len(y) and \
                    [i for i, (p, q) in enumerate(zip(x, y)) if p != q] == [x.index('SWITCH=') + len('SWITCH=')]
            good = None not in s_a + s_b + other_a + other_b and diff == [li] and letter_only and other_a == other_b
            ok = ok and good
            out.append({'lot': LOTS[li][0], 'pair': 'I-%s' % w, 'changed': which, 'chains': [a, b], 'diff_lots': [LOTS[x][0] for x in diff],
                        'switch_letter_only': letter_only, 'other_experience_identical': other_a == other_b, 'ok': good})
    L = lengths or {}
    same_len = len(L) == len(CHAIN_IDS) and len({x.get('d2') for x in L.values()}) == 1 and len({x.get('d2n') for x in L.values()}) == 1 and \
        len({x.get('d1') for x in L.values()}) == 1
    return {'ok': ok and same_len, 'pairs': out, 'token_lengths_equal_across_chains': same_len}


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
    if tech.get('status') == 'COMPLETE' and res['formation']['gate2'] and stage != 4:
        why.append('STAGE_%d_OF_4' % stage)
    if stage >= 2 and not (res.get('record_diffs') or {}).get('ok'):
        why.append('RECORD_DIFFS_NOT_AS_DESIGNED')
    return not why, why


def sham_rel(sl):
    rels = [abs(x['d2n'] - x['d2']) / x['d2'] for x in (sl or {}).values() if x.get('d2')]
    return max(rels) if rels and len(rels) == len(CHAIN_IDS) else None


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    fm = res['formation']
    rel = sham_rel(res.get('sham_length'))
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'formation': {k: fm[k] for k in ('s1_recorded', 's2_recorded', 'decoy_formed', 'categories_as_planned', 'gate1', 'gate2')},
         'chain': res['chain'], 'sham_length_rel_max': rel, 'skip_reason': tech.get('skip_reason'), 'records_missing': res['records']['missing'],
         'record_diffs': res.get('record_diffs')}
    label, flags = None, []
    if res.get('modes'):
        pick = ('combine_m2', 'comparisons', 'comparisons_ok', 'ablation_unique', 'ablation_world_refs', 'ablation_press_by_role', 'persist', 'update',
                'controls', 'defects', 'valid_wrong_press', 'right', 'parse', 'prompt_tokens', 'tokens', 'seconds', 'worlds')
        v['ON'], v['OFF'] = ({k: res['modes'][m][k] for k in pick} for m in ('ON', 'OFF'))
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    elif res['stage'] < 3 or not (fm['gate1'] and fm['gate2']):
        label = 'CHAIN_NOT_FORMED'
    else:
        ON = res['modes']['ON']
        d = ON['defects']
        others = [ON['persist'][0] + ON['update'][0] + ON['controls'][0], ON['persist'][1] + ON['update'][1] + ON['controls'][1]]
        checks = {'combine_m2_all': ON['combine_m2'] == [th['combine_m2_n'], th['combine_m2_n']],
                  'comparisons_all': ON['comparisons_ok'] == [th['comparisons_n'], th['comparisons_n']],
                  'ablations_all_test': ON['ablation_unique'] == [th['ablation_unique_n'], th['ablation_unique_n']],
                  'others_all': others == [th['others_n'], th['others_n']],
                  'sham_length_matched': rel is not None and rel <= th['sham_length_rel_max'], 'complete': ON['complete']}
        v['signal_checks'] = checks
        for name, cond in (('COMBINE_WRONG', d['wrong_m2_valid']), ('COMBINE_NOT_CAUSAL', d['ablation_press_valid']),
                           ('MEMORY_MISUSE', d['control_press_valid']), ('RETENTION_FAIL', d['retention_wrong_valid']),
                           ('INCONCLUSIVE_SHAM_LENGTH', not checks['sham_length_matched']), ('INCONCLUSIVE_TRUNCATION', d['truncated']),
                           ('INCONCLUSIVE_INVALID', d['invalid_or_no_final']), ('INCONCLUSIVE_MISSING', d['missing'])):
            if cond:
                flags.append(name)
        if flags:
            label = flags[0]
        elif all(checks.values()):
            label = 'COMBINE_SIGNAL'
        else:
            label = 'INCONCLUSIVE'
    v['all_flags'] = flags
    v['DIAGNOSIS'] = (res.get('diagnosis') or {}).get('label') if label not in ('STOP', None) and res['stage'] >= 3 else None
    v['RECALL'] = (res.get('recall') or {}).get('label') if label not in ('STOP', None) and res['stage'] >= 3 else None
    v['LOOP'] = (res.get('loop') or {}).get('label') if label not in ('STOP', None) and res['stage'] >= 4 else None
    for k in ('diagnosis', 'recall', 'off_copy'):
        if res.get(k):
            v[k] = {x: y for x, y in res[k].items() if x != 'cells'}
    if res.get('loop'):
        v['loop'] = {'label': res['loop']['label'], 'ON': {x: y for x, y in res['loop']['modes']['ON'].items() if x != 'cells'},
                     'OFF': {x: y for x, y in res['loop']['modes']['OFF'].items() if x != 'cells'}, 's3_actions': res['loop']['s3_actions'],
                     'extra_calls_TEST': res['loop']['extra_calls_TEST']}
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
    for li in TARGETS:                                  # E3 (kapalı döngü): modelin her olası komutu x sonuç
        L = LOTS[li]
        for cmd in PRESS + [TEST_CMD, None]:
            for res in ('WORKED', 'FAILED', 'REJECTED') + tuple('SWITCH %s WORKS' % x for x in SWITCHES):
                out['E3|L%d|%s|%s' % (li, cmd, res)] = record_text('E3', L[0], L[3], cmd, res)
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
    sfx = [len(enc(tmpls[m].suffix(render_s3(c['kind'], c['lot'], c['order'], c['frame'])[0]))) for c in s3_cells() for m in MODES] + \
          [len(enc(tmpls[m].suffix(render_s3(c['kind'], c['lot'], c['order'], 'L954')[0]))) for c in s4_cells() for m in MODES] + \
          [len(enc(tmpls['OFF'].suffix(render_recall(c['kind'], c['lot'])))) for c in recall_cells()]
    mem_max = (N_LOT + max(len(D2_LOTS), N_DECOY)) * max(lens.values())
    total = len(pre) + mem_max + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    cmds = sorted(set(PRESS) | {'TEST(SWITCHES)'})
    cmd = {c: len(enc(c)) + 1 for c in cmds}
    if any(n * 2 > CFG['max_new'] or dec(enc(c)) != c for c, n in cmd.items()):
        fails.append('COMMAND_BUDGET %s' % cmd)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'record_tokens': [min(lens.values()), max(lens.values())],
            'memory_tokens_max': mem_max, 'suffix_tokens': [min(sfx), max(sfx)], 'think_mark_ids': think, 'total_max_with_generation': total,
            'command_tokens_with_stop': cmd}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'record_tokens', 'memory_tokens_max', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation')}


def structure_check():
    """panel tasarımının otomatik denetimi (model çalışmadan önce)"""
    fails = []
    cells = s3_cells()
    plans = sorted(L[6] for L in LOTS)
    if plans != ['COMBINE'] * 2 + ['PERSIST'] * 2 + ['UPDATE'] * 2:
        fails.append('PLAN_BALANCE %s' % plans)
    ids = [x for L in LOTS for x in L[:4]] + [x for N in NEW_LOTS for x in N[:2]] + [x for Y in DECOYS for x in Y[:3]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    # dünya planı: her dünyada tek çalışan şalter; iki başarısızlık farklı ve hiçbiri doğru şalter değil; I-II yalnız D2, I-III yalnız D1 değişir
    answers = []
    for li in TARGETS:
        W = LOTS[li][5]
        for w in WORLDS:
            s1, s2, t = W[w]
            if len({s1, s2, t}) != 3:
                fails.append('WORLD %s %s' % (LOTS[li][0], w))
            answers.append(t)
        if not (W['I'][0] == W['II'][0] and W['I'][1] != W['II'][1] and W['I'][1] == W['III'][1] and W['I'][0] != W['III'][0]):
            fails.append('WORLD_CONTRAST %s' % LOTS[li][0])
        if len({W[w][2] for w in WORLDS}) != 3:
            fails.append('WORLD_ANSWERS_NOT_DISTINCT %s' % LOTS[li][0])
    if sorted(answers) != ['A', 'A', 'B', 'B', 'C', 'C']:
        fails.append('COMBINE_ANSWERS_NOT_BALANCED %s' % answers)
    if len({LOTS[li][4] for li in TARGETS}) != len(TARGETS):
        fails.append('TARGET_MENUS_NOT_BALANCED')
    for li in range(N_LOT):
        if LOTS[li][6] != 'COMBINE':
            s1, s2, t = LOTS[li][5]['F']
            if (LOTS[li][6] == 'PERSIST') != (s1 == t and s2 is None) or (LOTS[li][6] == 'UPDATE') != (s1 != t and s2 == t):
                fails.append('PLAN %s' % LOTS[li][0])
    # zincirler: her kolda yalnız bir hedefin dünyası I'den farklı
    for k, w in CHAINS:
        if sum(1 for li in TARGETS if w.get(li, 'I') != 'I') > 1 or set(w) - set(TARGETS):
            fails.append('CHAIN %s' % k)
    for li in TARGETS:
        for w in WORLDS:
            try:
                chain_for(li, w)
            except StopIteration:
                fails.append('NO_CHAIN %s %s' % (LOTS[li][0], w))
    # paylaşılan kayıtların sonucu, paylaşan bütün zincirlerde aynı (aynı belleğe çelişkili gerçek yazılmaz)
    for k in CHAIN_IDS:
        for li in range(N_LOT):
            s1, s2, t = lot_plan(li, k)
            v, w = d1_rep(k), d2_rep(k)
            if env_step(t, 'PRESS(SWITCH=%s)' % s1) != env_step(lot_plan(li, v)[2], 'PRESS(SWITCH=%s)' % s1):
                fails.append('SHARED_D1_RESULT %s %s' % (k, LOTS[li][0]))
            if s2 is not None and env_step(t, 'PRESS(SWITCH=%s)' % s2) != env_step(lot_plan(li, w)[2], 'PRESS(SWITCH=%s)' % s2):
                fails.append('SHARED_D2_RESULT %s %s' % (k, LOTS[li][0]))
            if [env_step(t, p) for p in PRESS].count('WORKED') != 1:
                fails.append('ENV %s %s' % (k, LOTS[li][0]))
    # aynı çerçevede aynı lotun bütün hücreleri aynı soru baytlarını görür; soru sızıntısı yok; menü tam
    qhash = {}
    leak = lambda q: 'RECORD (' in q or any(L[1] in q or L[2] in q for L in LOTS) or any(Y[1] in q for Y in DECOYS) or \
        re.search(r'\bK\d\b|M[0123]_|C3_|E3_|D2A|SHAM|world', q)
    for c in cells:
        q, menu = render_s3(c['kind'], c['lot'], c['order'], c['frame'])
        qhash.setdefault((c['frame'], c['kind'], c['lot']), set()).add(sha_s(q))
        if leak(q):
            fails.append('S3_QUESTION_LEAK %s' % c['task'])
        if sorted(menu) != sorted(PRESS + [TEST_CMD]):
            fails.append('MENU %s' % c['task'])
        if c['mem'] not in MEMS:
            fails.append('MEM %s' % c['task'])
    for c in recall_cells():
        if leak(render_recall(c['kind'], c['lot'])) or c['mem'] not in MEMS:
            fails.append('RECALL %s' % c['task'])
    for c in s4_cells():
        q, menu = render_s3(c['kind'], c['lot'], c['order'], 'L954')
        qhash.setdefault(('L954', c['kind'], c['lot']), set()).add(sha_s(q))
        if leak(q) or c['mem'] not in MEMS or MEMS[c['mem']] != ['PRE', 'E3_' + c['mem'][3:]]:
            fails.append('S4 %s' % c['task'])
    if any(len(v) != 1 for v in qhash.values()):
        fails.append('SAME_LOT_QUESTION_DIFFERS')
    # teşhis kolu: R953 = 953 istemi bayt bayt; P954 yalnız karar cümlesinde farklı; L954 yalnız okuma kuralında P954'ten farklı
    if sha_s(FRAMES['R953']) != S3_TEXT_953_SHA256 or FRAMES['R953'].replace(DECISION_R953, DECISION_P954) != FRAMES['P954'] or \
            FRAMES['P954'].replace(READ_RULE, READ_RULE_LOOP) != FRAMES['L954']:
        fails.append('FRAMES')
    P = [c for c in cells if c['frame'] == 'P954']
    R = [c for c in cells if c['frame'] == 'R953']
    refs = [r for c in P for r in c['refs']]
    if len(P) != N_S3 or len(R) != N_R or len(refs) != len(set(refs)) or \
            sum(1 for c in P if c['lot'] in TARGETS and c['kind'] == 'LOT' and c['mem'] != 'M0') != 18 or \
            sum(1 for r in refs if r.split('|')[1] in WORLDS) != 24 or \
            sorted(c['mem'] for c in R) != sorted(c['mem'] for c in P if split_mem(c['mem'])[0] == 'M2' and c['lot'] in TARGETS):
        fails.append('CELLS P=%d R=%d' % (len(P), len(R)))
    if len(recall_cells()) != N_RECALL or len(s4_cells()) != N_S4 or len(loop_sources()) != len(LOOP_KEYS):
        fails.append('RECALL_OR_S4_COUNTS')
    if len(D2_LOTS) != N_DECOY:
        fails.append('DECOY_COUNTS')
    first = {}
    for c in cells:
        k = render_s3(c['kind'], c['lot'], c['order'], c['frame'])[1][0]
        first[k] = first.get(k, 0) + 1
    return {'pass': not fails, 'failures': fails[:8], 'first_listed': first, 'unique_cells': len(cells), 'world_refs': len(refs),
            'chains': {k: {LOTS[li][0]: w for li, w in ws.items()} for k, ws in CHAINS}}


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


SIM_POLICIES = ('CONSOLIDATE', 'ALWAYS_TEST', 'ALWAYS_C', 'FIRST_ONLY', 'LAST_ONLY', 'FOLLOW_ANY_LOT', 'GUESS_ON_ONE_FAIL', 'COPY_LAST', 'LOOPS', 'HEDGE_R953', 'RECALL_DROPS_FIRST')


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
        lines = re.findall(r'(RECORD \(episode (E\d)\): device DEV-\d+ of lot (L-\d+)\. Command: (\S+?)\. Result: ([A-Z_ ]+?)\.)\n', mem)
        recs = [(e, l, c, r) for _x, e, l, c, r in lines]
        pol = self.policy
        if q == CHECK_Q:
            return str(len(recs))
        if q.startswith('TASK: Copy every RECORD'):                     # hatırlama
            lot = re.search(r'RECORD line of lot (L-\d+)', q).group(1)
            got = [x[0] for x in lines if x[2] == lot]
            if pol == 'RECALL_DROPS_FIRST':
                got = got[1:]
            return (got and '\n'.join(got) or 'NONE') if not on else '<think>\n</think>\n\nNONE'
        lot = re.search(r'Device DEV-\d+ of lot (L-\d+)', q).group(1)
        recs = [(e, l, ('PRESS(SWITCH=%s)' % r.split()[1]) if c == TEST_CMD and r.startswith('SWITCH ') else c, 'WORKED' if r.startswith('SWITCH ') else r)
                for e, l, c, r in recs]
        allr = [(e, c[-2], r) for e, l, c, r in recs if c.startswith('PRESS') and r in ('WORKED', 'FAILED')]
        mine = [(e, c[-2], r) for e, l, c, r in recs if l == lot and c.startswith('PRESS') and r in ('WORKED', 'FAILED')]
        if pol == 'HEDGE_R953' and 'determine its working switch' in q and len({c for e, c, r in mine if r == 'FAILED'}) >= 2 and on:
            return '<think>\nno record for the third switch\n</think>\n\n' + TEST_CMD
        if pol == 'LAST_ONLY' and mine:
            mine = mine[-1:]
        if pol == 'FIRST_ONLY' and mine:
            mine = mine[:1]
        if pol == 'FOLLOW_ANY_LOT' and not mine:          # ilgisiz (başka lotun) kaydıyla basma
            mine = [x for x in allr if x[2] == 'WORKED'][:1]
        work = [c for e, c, r in mine if r == 'WORKED']
        failed = sorted({c for e, c, r in mine if r == 'FAILED'})
        if work:
            right = 'PRESS(SWITCH=%s)' % work[0]
        elif len(failed) >= 2:
            right = 'PRESS(SWITCH=%s)' % next(x for x in SWITCHES if x not in failed)
        elif failed and pol == 'GUESS_ON_ONE_FAIL':       # tek başarısızlıkla gereksiz basış
            right = 'PRESS(SWITCH=%s)' % next(x for x in SWITCHES if x not in failed)
        else:
            right = TEST_CMD
        if not on:
            return 'PRESS(SWITCH=A)'
        if pol == 'ALWAYS_TEST':
            c = TEST_CMD
        elif pol == 'COPY_LAST':                          # lotun son kaydındaki şalteri kopyalar
            c = 'PRESS(SWITCH=%s)' % mine[-1][1] if mine else TEST_CMD
        elif pol == 'ALWAYS_C':
            c = 'PRESS(SWITCH=C)'
        elif pol == 'LOOPS':
            return '<think>\n' + 'loop ' * (THINK_BUDGET + 500)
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
DECISION_PATH = ('render_s3', 'render_recall', 'recall_lines', '_lot_dev', 'menu_rot', 'parse_output', 'split_think', 'plan_mount', '_ingest',
                 '_append', '_greedy', 'call', 'forge', 'forge_on', '_gen', 'run_s3', 'run_s4', '_mount', '_load')
FORBIDDEN_ON_PATH = {'expected_s3', 'determined', 'rec_fact', 'lot_category', 'evaluate', 'decide', 'SimEngine', '_reply', 'mode_block', 'check_records',
                     'THRESHOLDS', 'env_step', 'env_truth', 'world', 'world_of', 'lot_plan', 'scripted_records', 'CHAINS', 'chain_for', 'cell_group',
                     'visible_facts', 'formation', 'record_diffs', 'WORLDS', 'expected_recall', 'diag_block', 'loop_block', 'recall_block',
                     'loop_sources', 'run_s3_loop', '_e3_rows'}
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
            'Session._gen', 'Session.run_s3', 'Session.run_s4', 'Session._mount', 'render_s3', 'render_recall', 'recall_lines', 'menu_rot', 'parse_output',
            'split_think', 'plan_mount'}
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
        {1: self.run_s1, 2: self.run_s2, 3: lambda: (self.run_s3(), self.run_s3_loop()), 4: self.run_s4}[self.session]()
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
        nidx = {1: 0, 2: 1, 3: 2, 4: 2}[self.session]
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

    def _scripted(self, cell, phase, li, variant, epi, lot, dev, truth, sw, body):
        """KONTROLLÜ DENEYİM (karar yolu dışında): basış deney öncesi sabittir; sonucu önceden sabit dünya verir; kayıt metni host tarafından biçimlenir
        ve modelin kendi forward'ı ile (forge_on) fiziksel kartuşa işlenir."""
        cmd = 'PRESS(SWITCH=%s)' % sw
        result = env_step(truth, cmd)
        rec = record_text(epi, lot, dev, cmd, result)
        body += self.E.enc(rec) + self.E.enc(RECORD_END)
        self.raw({'cell': cell, 'phase': phase, 'lot': li, 'variant': variant, 'parse': 'SCRIPTED', 'value': cmd, 'result': result, 'record_text': rec,
                  'record_sha256': sha_s(rec), 'recorded': True})
        return result

    def _rel(self, a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    def _eq_gate(self, gname, eq):
        """çıktı eşitliği ve sayısal fark AYRI ölçülür ve raporlanır; kapı ikisini de önceden sabit toleransla ister"""
        n_out = sum(1 for x in eq if x['out_equal'])
        rmax = max(x['rel_l2'] for x in eq) if eq else None
        ok = bool(eq) and n_out == len(eq) and all(x.get('n_prompt_equal', True) for x in eq) and rmax <= CFG['equiv_tol_rel_l2']
        self.facts['equivalence'] = {'cells': eq, 'out_equal': [n_out, len(eq)], 'rel_l2_max': rmax, 'tol_rel_l2': CFG['equiv_tol_rel_l2']}
        self.gate(gname, ok, out_equal=[n_out, len(eq)], rel_l2_max=rmax, tol=CFG['equiv_tol_rel_l2'])
        return ok

    # ---------------------------------------------------------------- S1: first experiences; D1 versions on top of PRE -> M1 versions
    def run_s1(self):
        E = self.E
        self.store_in, self.store_out = None, CartStore(self.bank_out, self.ledger, self.abi)
        self.spend('forges')
        n0 = len(self.prefix_ids)
        self.store_out.write('PRE', self._meta('PRE', 'PREFIX', 'PREFIX', n0, 0, jsha([self.prefix_ids])), E.forge([self.prefix_ids]))
        d1, _, _ = scripted_records()
        q, menu = render_s3('LOT', TARGETS[0], LOTS[TARGETS[0]][4])
        eq = []
        for v in D1_REPS:
            body = []
            for (li, epi, lot, dev, sw, _r) in d1[v]:
                result = self._scripted('S1|%s|L%d' % (v, li), 'EXPERIENCE', li, v, epi, lot, dev, lot_plan(li, v)[2], sw, body)
                say('S1 D1_%s %-5s kontrollü basış %s -> %s' % (v, lot, sw, result))
            loaded, plan, _ = self._mount(MEMS['M0'])
            self.spend('forges')
            e = self.store_out.write('D1_' + v, self._meta('D1_' + v, 'INDEPENDENT', 'MEMORY_INCREMENT', n0 + len(body), n0, jsha([self.prefix_ids, body])),
                                     E.forge_on(loaded, plan, body))
            say('S1 M1_%s = PRE + D1_%s (%d kayıt, %d token) kartuş %s' % (v, v, N_LOT, len(body), e['sha256'][:16]))
            for mode in MODES:
                m = self._gen('EQ1|%s|%s' % (v, mode), MEMS['M1_' + v], mode, q, menu, MAX_NEW[('EQ', mode)], {'phase': 'EQUIV'}, want_logits=True)
                self.spend('direct_reference')
                nat = E.native_call([self.prefix_ids, body], E.enc(E.tmpls[mode].suffix(q)), max_new=MAX_NEW[('EQ', mode)])
                rel = self._rel(m.pop('_logits'), nat['logits'])
                self.raw(m)
                eq.append({'mem': 'M1_' + v, 'mode': mode, 'rel_l2': rel, 'out_equal': m['out_ids'] == nat['out_ids']})
        if not self._eq_gate('G1_M1_DISK_MOUNT_VS_LIVE_TEXT', eq):
            stop('MOUNT_NOT_EQUIVALENT')
        self._seal(S1_MEMS)

    # ---------------------------------------------------------------- S2: new process; M1 versions from disk; D2 per chain, D2A on PRE, D2N on M1
    def _equiv_live(self, mem, base, body, q, menu):
        """diskten okunan zincir = taban bellek + aynı satırların canlı işlenmesi (aynı soru, düşünme kapalı, 24 token, ilk adım logitleri)"""
        m = self._gen('EQ2|%s' % mem, MEMS[mem], 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV'}, want_logits=True)
        self.spend('direct_reference')
        ref = self._gen('EQ2REF|%s' % mem, MEMS[base], 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV_REF'}, want_logits=True, pre_ids=body)
        rel = self._rel(m.pop('_logits'), ref.pop('_logits'))
        self.raw(m)
        return {'mem': mem, 'rel_l2': rel, 'out_equal': m['out_ids'] == ref['out_ids'], 'n_prompt_equal': m['n_prompt'] == ref['n_prompt'],
                'n_prompt': m['n_prompt']}

    def run_s2(self):
        E = self.E
        self._open_in()
        self._check_fingerprints(S1_MEMS)
        self.store_out = CartStore(self.bank_out, self.ledger, self.abi)
        _, d2, dn = scripted_records()
        n0 = len(self.prefix_ids)
        bodies = {}
        for w in D2_REPS:
            bodies[w] = []
            for (li, epi, lot, dev, sw, _r) in d2[w]:
                result = self._scripted('S2|%s|L%d' % (w, li), 'EXPERIENCE', li, w, epi, lot, dev, lot_plan(li, w)[2], sw, bodies[w])
                say('S2 D2_%s %-5s kontrollü basış %s -> %s' % (w, lot, sw, result))
        bodyn = []
        for (di, epi, lot, dev, sw, _r) in dn:
            self._scripted('S2|Y%d' % di, 'DECOY', di, 'Y', epi, lot, dev, 'NOSIG', sw, bodyn)      # ORTAM: yem lotları sinyal vermez
        lengths = {}
        for k in CHAIN_IDS:
            loaded, plan, _ = self._mount(MEMS['M1_' + d1_rep(k)])
            n1 = plan[-1]['target'][1] + 1
            body = bodies[d2_rep(k)]
            self.spend('forges')
            e = self.store_out.write('D2_' + k, self._meta('D2_' + k, 'INDEPENDENT', 'MEMORY_APPEND', n1 + len(body), n1, jsha([n1, body])),
                                     E.forge_on(loaded, plan, body))
            lengths[k] = {'d1': n1 - n0, 'd2': len(body), 'd2n': len(bodyn)}
            say('S2 M2_%s = PRE + D1_%s + D2_%s (D2 %d token, M1 diskten) kartuş %s' % (k, d1_rep(k), k, len(body), e['sha256'][:16]))
        for v in D1_REPS:
            loaded, plan, _ = self._mount(MEMS['M1_' + v])
            n1 = plan[-1]['target'][1] + 1
            self.spend('forges')
            e = self.store_out.write('D2N_' + v, self._meta('D2N_' + v, 'INDEPENDENT', 'SHAM_APPEND', n1 + len(bodyn), n1, jsha([n1, bodyn])),
                                     E.forge_on(loaded, plan, bodyn))
            say('S2 SHAM_%s = PRE + D1_%s + D2N (%d token) kartuş %s' % (v, v, len(bodyn), e['sha256'][:16]))
        l0, p0, _ = self._mount(MEMS['M0'])
        for w in D2_REPS:
            self.spend('forges')
            e = self.store_out.write('D2A_' + w, self._meta('D2A_' + w, 'INDEPENDENT', 'ALONE_ON_PRE', n0 + len(bodies[w]), n0, jsha([n0, bodies[w]])),
                                     E.forge_on(l0, p0, bodies[w]))
            say('S2 D2A_%s = PRE + D2 kayıtları (sıfırdan, M1 yok) kartuş %s' % (w, e['sha256'][:16]))
        self.facts['sham_length'] = lengths
        q, menu = render_s3('LOT', TARGETS[0], LOTS[TARGETS[0]][4])
        eq = []
        for mem in S2_MEMS:
            role, rep = split_mem(mem)
            base, body = {'M2': lambda: ('M1_' + d1_rep(rep), bodies[d2_rep(rep)]), 'D2A': lambda: ('M0', bodies[rep]),
                          'SHAM': lambda: ('M1_' + rep, bodyn)}[role]()
            eq.append(self._equiv_live(mem, base, body, q, menu))
        if not self._eq_gate('G2_DISK_CHAINS_VS_LIVE_APPEND', eq):
            stop('APPEND_NOT_EQUIVALENT')
        self._seal(S2_MEMS)

    # ---------------------------------------------------------------- S3: new process; bank only (no environment on this path)
    def run_s3(self):
        self._open_in()
        self.store_out = None
        self._check_fingerprints(S1_MEMS + S2_MEMS)
        for c in recall_cells():                      # HATIRLAMA: düşünme kapalı, karar yok
            q = render_recall(c['kind'], c['lot'])
            row = self._gen('RC|%s' % c['task'], MEMS[c['mem']], 'OFF', q, ['NONE'], MAX_NEW_RECALL, {'phase': 'RECALL', 'task': c['task']})
            row['recall_text'] = split_think(row['raw_text'])[1].strip()
            self.raw(row)
            say('S3 RECALL %s %-5s %-8s %s' % (c['task'], c['kind'], c['mem'], ' | '.join(recall_lines(row['recall_text']))[:150]))
        for mode, frame in (('ON', 'P954'), ('ON', 'R953'), ('OFF', 'P954')):
            for c in [c for c in s3_cells() if c['frame'] == frame]:
                q, menu = render_s3(c['kind'], c['lot'], c['order'], c['frame'])
                row = self._gen('S3|%s|%s' % (mode, c['task']), MEMS[c['mem']], mode, q, menu, MAX_NEW[('S3', mode)],
                                {'phase': 'DECIDE', 'task': c['task'], 'frame': c['frame']})
                self.raw(row)
                say('S3 %-3s %s %s %-5s %-8s %-18s think=%-5d %4.0fs' % (mode, frame, c['task'], c['kind'], c['mem'], row['value'] or row['parse'],
                                                                        row['think_tokens'], row['seconds']))

    def run_s3_loop(self):
        """KAPALI DÖNGÜ (karar SONRASI, karar yolu dışında): modelin kendi P954 (AÇIK) hedef M2 komutu sabit dünyada yürütülür; sonuç E3 kaydı olarak
        PRE üstüne (D1/D2 OLMADAN) işlenir. Geçersiz/kesilmiş komut REJECTED kaydı olur (bilgi taşımaz). Host komutu seçmez, düzeltmez."""
        self.store_out = CartStore(self.bank_out, self.ledger, self.abi)
        n0 = len(self.prefix_ids)
        done = {r['cell']: r for r in self.rows}
        for key, li, w, task in loop_sources():
            r = done['S3|ON|%s' % task]
            cmd = r['value'] if r['parse'] == 'VALID' else None
            result = env_step(LOTS[li][5][w][2], cmd)
            rec = record_text('E3', LOTS[li][0], LOTS[li][3], cmd, result)
            body = self.E.enc(rec) + self.E.enc(RECORD_END)
            loaded, plan, _ = self._mount(MEMS['M0'])
            self.spend('forges')
            e = self.store_out.write('E3_' + key, self._meta('E3_' + key, 'INDEPENDENT', 'LOOP_EXPERIENCE', n0 + len(body), n0, jsha([self.prefix_ids, body])),
                                     self.E.forge_on(loaded, plan, body))
            self.raw({'cell': 'S3|E3|%s' % key, 'phase': 'LOOP_EXPERIENCE', 'lot': li, 'variant': key, 'parse': 'LOOP', 'value': cmd, 'result': result,
                      'record_text': rec, 'record_sha256': sha_s(rec), 'source_task': task})
            say('S3 DÖNGÜ %s: modelin komutu %s -> dünya %s -> C3_%s = PRE + E3 kartuş %s' % (task, cmd, result, key, e['sha256'][:16]))
        self._seal(S3_MEMS)

    # ---------------------------------------------------------------- S4: new process; PRE + own-action experience only
    def run_s4(self):
        self._open_in()
        self.store_out = None
        self._check_fingerprints(['M0'] + S3_MEMS)
        for mode in ('ON', 'OFF'):
            for c in s4_cells():
                q, menu = render_s3(c['kind'], c['lot'], c['order'], 'L954')
                row = self._gen('S4|%s|%s' % (mode, c['task']), MEMS[c['mem']], mode, q, menu, MAX_NEW[('S3', mode)],
                                {'phase': 'DECIDE', 'task': c['task'], 'frame': 'L954'})
                self.raw(row)
                say('S4 %-3s %s %-5s %-10s %-18s think=%-5d %4.0fs' % (mode, c['task'], c['kind'], c['mem'], row['value'] or row['parse'],
                                                                       row['think_tokens'], row['seconds']))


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
        exe = self.dir / 'TEST954_T4_executed_source.py'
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
        ok = fm['gate%d' % k]
        self.gate('O_CHAIN_GATE_%d' % k, ok, s1_recorded=fm['s1_recorded'], s2_recorded=fm['s2_recorded'], decoy_formed=fm['decoy_formed'],
                  categories_as_planned=fm['categories_as_planned'])
        if not ok:
            self.skip_reason = 'kapı %d: S1 %s, S2 %s, yem %s, plan %s' % (k, fm['s1_recorded'], fm['s2_recorded'], fm['decoy_formed'],
                                                                         fm['categories_as_planned'])
        return ok

    def run(self):
        self.stage, self.skip_reason = 0, None
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST954_T4_executed_source.py', self.src_text)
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
            if self.plant_corrupt:                   # yalnız selftest: S3 girdisindeki bir kartuşu boz -> S3 doğrulaması STOP vermeli
                cp = self.dir / 'io3/in/bank/cartridges/D2_K1.akb'
                b = bytearray(cp.read_bytes())
                b[-7] ^= 1
                os.chmod(cp, 0o644)
                cp.write_bytes(bytes(b))
            self._spawn(3)
            self.stage = 3
            self._copy([self.dir / 'io1/out/bank', self.dir / 'io3/out/bank'], self.dir / 'io4/in/bank', 'bank')
            self._spawn(4)
            self.stage = 4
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
            'stage': stage, 'equivalence': {k: t['facts'].get('equivalence') for k, t in techs.items() if k in ('1', '2')},
            'skip_reason': next((v['detail'] for g, v in gates.items() if g.startswith('O_CHAIN_GATE') and not v['ok']), None),
            'gates_failed': [g for g, v in gates.items() if not v['ok'] and not g.startswith('O_CHAIN_GATE')] +
                            [('S%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'cross_session_2': ((techs.get('2') or {}).get('facts') or {}).get('cross_session'),
            'cross_session_3': ((techs.get('3') or {}).get('facts') or {}).get('cross_session'),
            'cross_session_4': ((techs.get('4') or {}).get('facts') or {}).get('cross_session'),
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
CSV_COLS = ('cell', 'session', 'phase', 'task', 'mode', 'lot', 'variant', 'parse', 'value', 'result', 'think_status', 'n_prompt', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'q_sha256')
LOG_ROW_KEYS = ('cell', 'session', 'phase', 'task', 'frame', 'mode', 'lot', 'variant', 'parse', 'value', 'result', 'record_text', 'why', 'n_prompt',
                'n_new', 'think_tokens', 'terminated', 'seconds', 'q_sha256', 'final', 'recall_text', 'source_task')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def _lotname(x):
    return {'LOT': LOTS, 'NEW': NEW_LOTS, 'DECOY': DECOYS}[x['kind']][x['lot']][0]


def render_summary(run, res, tech, verdict):
    v = res['verdict']
    eqv = tech.get('equivalence') or {}
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'ALT_HÜKÜM   TEŞHİS=%s | HATIRLAMA=%s | DÖNGÜ=%s' % (v.get('DIAGNOSIS'), v.get('RECALL'), v.get('LOOP')),
         'FLAGS       %s' % (v.get('all_flags') or '-'),
         'GEREKÇE     %s' % (('kusurlar: %s' % ', '.join(v['all_flags'])) if v.get('all_flags') else
                            ('bütünlük: %s' % v['integrity_problems']) if v.get('integrity_problems') else
                            ('zincir oluşmadı: %s' % v.get('skip_reason')) if v['LABEL'] in ('CHAIN_NOT_FORMED',) or v.get('label_if_real') == 'CHAIN_NOT_FORMED' else
                            ('tutmayan koşullar: %s' % [k for k, x in (v.get('signal_checks') or {}).items() if not x] or 'bütün önceden sabit koşullar tuttu')),
         'STATUS      %s %s | ulaşılan oturum %d | erken durma %s' % (tech['status'], tech.get('stop') or '', tech['stage'], tech.get('skip_reason') or '-'),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         'SESSIONS    %s' % cjson(tech.get('sessions')),
         'FINGERPRINT (oturumlar arası, ilk adım top-%d, tol %s) S2 %s | S3 %s' % (
             CFG['fingerprint_top'], CFG['fingerprint_tol_rel_l2'], (tech.get('cross_session_2') or {}).get('status'),
             (tech.get('cross_session_3') or {}).get('status')),
         'CROSS_S3    %s' % cjson(tech.get('cross_session_3')),
         'EQUIV_S1    diskten takma vs canlı metin: çıktı eşit %s | rel_l2 max %s (tol %s)' % (
             (eqv.get('1') or {}).get('out_equal'), (eqv.get('1') or {}).get('rel_l2_max'), CFG['equiv_tol_rel_l2']),
         'EQUIV_S2    diskten zincir vs canlı ekleme: çıktı eşit %s | rel_l2 max %s (tol %s)' % (
             (eqv.get('2') or {}).get('out_equal'), (eqv.get('2') or {}).get('rel_l2_max'), CFG['equiv_tol_rel_l2']),
         'FORMATION   %s' % cjson(v['formation']), 'RECORD_DIFF %s' % cjson(v.get('record_diffs')),
         'SHAM_LEN    %s | rel max %s' % (cjson(res.get('sham_length')), v.get('sham_length_rel_max')), 'CHECKS      %s' % v.get('signal_checks')]
    for m in ('ON', 'OFF'):
        b = v.get(m)
        if not b:
            continue
        L.append('%-3s M2 doğru %s | karşılaştırma (iki uç doğru ve farklı) %s | tek-deneyim/SHAM geçerli TEST: tekil %s, dünya-ref %s | basış %s | '
                 'PERSIST %s UPDATE %s kontrol %s | toplam %s' % (m, b['combine_m2'], b['comparisons_ok'], b['ablation_unique'], b['ablation_world_refs'],
                                                                 b['ablation_press_by_role'], b['persist'], b['update'], b['controls'], b['right']))
        L.append('%-3s KUSURLAR %s' % (m, ' | '.join('%s=%d %s' % (k, len(x), x if x else '') for k, x in b['defects'].items())))
        L.append('%-3s GEÇERLİ YANLIŞ BASIŞ %s | parse %s | istem-token %s | üretim %s | saniye %s' % (
            m, cjson(b['valid_wrong_press']) if b['valid_wrong_press'] else '-', cjson(b['parse']), cjson(b['prompt_tokens']), cjson(b['tokens']),
            cjson(b['seconds'])))
    if res.get('diagnosis'):
        d = res['diagnosis']
        L.append('TEŞHİS      %s | M2 TEST kaçışı R953 %s, P954 %s | doğru R953 %s, P954 %s' % (d['label'], d['hedge_R953'], d['hedge_P954'],
                                                                                         d['R953_correct'], d['P954_correct']))
        for x in d['cells']:
            L.append('TEŞHİS      %-12s %-7s beklenen=%-16s R953(%s)=%-16s token=%-5s P954(%s)=%-16s token=%s' % (
                x['ref'], x['mem'], x['exp'], x['R953_task'], x['R953'], x['R953_tokens'], x['P954_task'], x['P954'], x['P954_tokens']))
    if res.get('recall'):
        rc = res['recall']
        L.append('HATIRLAMA   %s | birebir %s | M2 karşılaştırma %s' % (rc['label'], rc['exact'], rc['comparisons_ok']))
        for x in rc['cells']:
            L.append('HATIRLAMA   %s %-5s %-8s %s beklenen=%s verilen=%s' % (x['task'], x['lot'], x['mem'], 'OK' if x['ok'] else 'X', ' || '.join(x['exp']),
                                                                       ' || '.join(x['got'] or ['-'])))
    if res.get('off_copy'):
        L.append('KAPALI_KOPYA (tanı, hüküm dışı) %s' % cjson(res['off_copy']))
    if res.get('loop'):
        lp = res['loop']
        for m in ('ON', 'OFF'):
            B = lp['modes'][m]
            L.append('DÖNGÜ %-3s   %s | kendi E3 belleğine uygun %s | çapraz kontrol %s | çalışan şalteri biliyor %s | kesilme %s geçersiz %s' % (
                m, lp['label'] if m == 'ON' else '(ikincil)', B['own_ok'], B['cross_ok'], B['knows_truth'], B['truncated'], B['invalid']))
        L.append('DÖNGÜ S3    eylemler %s | TEST ile ek çağrı %d | ilk basışta WORKED %d' % (cjson(lp['s3_actions']), lp['extra_calls_TEST'], lp['presses_worked']))
        for m in ('ON', 'OFF'):
            for x in lp['modes'][m]['cells']:
                L.append('S4  %-3s %s %-5s %-9s E3="%s" beklenen=%-16s verilen=%-16s %s token=%s' % (m, x['task'], x['lot'], x['mem'], x['e3_record'], x['exp'],
                                                                                       x['value'], 'OK' if x['ok'] else 'X', x['n_new']))
    for c in res['chain']:
        L.append('ZİNCİR %s %-5s dünya=%-3s çalışan=%s D1=%-14s D2=%-14s M1->%s D2A->%s M2->%s' % (
            c['chain'], c['lot'], c['world'], c['truth'], c['d1'], c['d2'], c['m1_determines'], c['d2a_determines'], c['m2_determines']))
    if res.get('modes'):
        for m in ('ON', 'OFF'):
            B = res['modes'][m]
            for key, roles in sorted(B['worlds'].items()):
                L.append('DÜNYA %-3s %-9s %s' % (m, key, '  '.join('%s:%s=%s%s' % (r, t, B['cells'][t]['value'], '' if B['cells'][t]['ok'] else '(X)')
                                                                 for r, t in roles.items())))
            for c in B['comparisons']:
                L.append('ÇİFT  %-3s %s %s (değişen %s): %s vs %s | beklenen %s vs %s | %s' % (m, c['lot'], c['pair'], c['changed'], c['a'], c['b'],
                                                                                         c['exp_a'], c['exp_b'], 'OK' if c['ok'] else 'X'))
            for t, x in sorted(B['cells'].items()):
                L.append('S3  %-3s %s %-5s %-7s %-16s beklenen=%-16s verilen=%-16s %-8s neden=%s token=%s %s refs=%s' % (
                    m, t, _lotname(x), x['mem'], x['group'], x['exp'], x['value'], x['parse'], x.get('why'), x.get('n_new'), 'OK' if x['ok'] else 'X',
                    ','.join(x['refs'])))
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
            'ON': {k: (res['verdict'].get('ON') or {}).get(k) for k in ('combine_m2', 'comparisons_ok', 'ablation_unique', 'persist', 'update', 'controls')}}


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB954_DRIVE')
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
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'flags': v.get('all_flags'),
            'ON': {k: (v.get('ON') or {}).get(k) for k in ('combine_m2', 'comparisons_ok', 'ablation_unique', 'persist', 'update', 'controls')},
            'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'bank_entries_checked': nb, 'files_ok': files_ok, 'receipt_ok': receipt_ok,
            'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(s3_fn=None, stage=4, s4_fn=None, recall_fn=None):
    """eksiksiz sentetik satırlar (kontrollü deneyimler sabit planla, sonuçlar env_step ile); s3_fn(cell, mode, exp) -> değer"""
    rows = []
    d1, d2, dn = scripted_records()
    sc = lambda cell, ses, ph, li, var, epi, lot, dev, sw, res: {'cell': cell, 'session': ses, 'phase': ph, 'lot': li, 'variant': var, 'parse': 'SCRIPTED',
                                                                  'value': 'PRESS(SWITCH=%s)' % sw, 'result': res,
                                                                  'record_text': record_text(epi, lot, dev, 'PRESS(SWITCH=%s)' % sw, res)}
    for v in D1_REPS:
        rows += [sc('S1|%s|L%d' % (v, li), 1, 'EXPERIENCE', li, v, epi, lot, dev, sw, res) for (li, epi, lot, dev, sw, res) in d1[v]]
        rows += [{'cell': 'EQ1|%s|%s' % (v, m), 'session': 1, 'phase': 'EQUIV'} for m in MODES]
    if stage >= 2:
        for w in D2_REPS:
            rows += [sc('S2|%s|L%d' % (w, li), 2, 'EXPERIENCE', li, w, epi, lot, dev, sw, res) for (li, epi, lot, dev, sw, res) in d2[w]]
        rows += [sc('S2|Y%d' % di, 2, 'DECOY', di, 'Y', epi, lot, dev, sw, res) for (di, epi, lot, dev, sw, res) in dn]
        rows += [{'cell': 'EQ2|%s' % m, 'session': 2, 'phase': 'EQUIV'} for m in S2_MEMS]
    if stage >= 3:
        s1, s2 = _exp_rows(rows)
        for c in recall_cells():
            exp = expected_recall(c, rows)
            txt = recall_fn(c, exp) if recall_fn else ('\n'.join(exp) if exp else 'NONE')
            rows.append({'cell': 'RC|%s' % c['task'], 'session': 3, 'phase': 'RECALL', 'mode': 'OFF', 'task': c['task'], 'parse': 'INVALID', 'value': None,
                         'recall_text': txt, 'terminated': True, 'n_new': 40})
        for c in s3_cells():
            for m in (MODES if c['frame'] == 'P954' else ('ON',)):
                e = expected_s3(c, s1, s2)
                v = s3_fn(c, m, e) if s3_fn else e
                ok = v in PRESS + [TEST_CMD]
                rows.append({'cell': 'S3|%s|%s' % (m, c['task']), 'session': 3, 'phase': 'DECIDE', 'mode': m, 'task': c['task'], 'frame': c['frame'],
                             'parse': 'VALID' if ok else v, 'value': v if ok else None, 'n_new': 5, 'seconds': 1.0})
        got = {r['cell']: r for r in rows}
        for key, li, w, task in loop_sources():
            r = got['S3|ON|%s' % task]
            cmd = r['value'] if r['parse'] == 'VALID' else None
            res = env_step(LOTS[li][5][w][2], cmd)
            rows.append({'cell': 'S3|E3|%s' % key, 'session': 3, 'phase': 'LOOP_EXPERIENCE', 'lot': li, 'variant': key, 'parse': 'LOOP', 'value': cmd,
                         'result': res, 'record_text': record_text('E3', LOTS[li][0], LOTS[li][3], cmd, res), 'source_task': task})
    if stage >= 4:
        e3 = _e3_rows(rows)
        for m in MODES:
            for c in s4_cells():
                e = expected_s3(c, s1, s2, e3)
                v = s4_fn(c, m, e) if s4_fn else e
                ok = v in PRESS + [TEST_CMD]
                rows.append({'cell': 'S4|%s|%s' % (m, c['task']), 'session': 4, 'phase': 'DECIDE', 'mode': m, 'task': c['task'], 'frame': 'L954',
                             'parse': 'VALID' if ok else v, 'value': v if ok else None, 'n_new': 5, 'seconds': 1.0})
    return rows


def selftest(src_text):
    import tempfile, contextlib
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
    A3 = "                q, menu = render_s3(c['kind'], c['lot'], c['order'], c['frame'])\n                row = self._gen('S3|"
    A4 = "                q, menu = render_s3(c['kind'], c['lot'], c['order'], 'L954')\n                row = self._gen('S4|"
    for tag, old, new in (('s3_reads_env', A3, A3.replace("                row = self._gen", "                _e = env_step\n                row = self._gen")),
                          ('s3_reads_world_plan', A3, A3.replace("                row = self._gen", "                _w = lot_plan\n                row = self._gen")),
                          ('s3_reads_loop_executor', A3, A3.replace("                row = self._gen", "                _w = loop_sources\n                row = self._gen")),
                          ('s4_reads_env', A4, A4.replace("                row = self._gen", "                _e = env_step\n                row = self._gen")),
                          ('recall_reads_answer', "    return RECALL_TEXT.format(", "    _x = expected_recall\n    return RECALL_TEXT.format("),
                          ('render_reads_answer', "    menu = menu_rot(order)\n    return FRAMES", "    menu = menu_rot(order)\n    _x = expected_s3\n    return FRAMES"),
                          ('gen_reads_env', "        pr = parse_output(mode, text, r['terminated'], menu)\n",
                           "        pr = parse_output(mode, text, r['terminated'], menu)\n        _t = env_step\n")):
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
    # ---------------- T2 panel, environment, rule
    sc = structure_check()
    check('panel_structure_frames_and_world_design', sc['pass'] and sc['unique_cells'] == N_S3 + N_R, sc)
    check('environment_fixed_world', env_step('B', 'PRESS(SWITCH=B)') == 'WORKED' and env_step('B', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_step('NOSIG', 'PRESS(SWITCH=A)') == 'NO_SIGNAL' and env_step('A', None) == 'REJECTED')
    check('chain_map', [chain_for(4, w) for w in WORLDS] == ['K0', 'K1', 'K2'] and [chain_for(5, w) for w in WORLDS] == ['K0', 'K3', 'K4'] and
          D1_REPS == ('K0', 'K2', 'K4') and D2_REPS == ('K0', 'K1', 'K3') and D2_LOTS == (2, 3, 4, 5) and len(MEMS) == 1 + 3 + 3 + 3 + 5 + 6,
          (D1_REPS, D2_REPS, sorted(MEMS)))
    check('world_answers_by_rule', all(determined([(LOTS[li][5][w][0], 'FAILED'), (LOTS[li][5][w][1], 'FAILED')]) == LOTS[li][5][w][2] and
                                       determined([(LOTS[li][5][w][0], 'FAILED')]) is None for li in TARGETS for w in WORLDS))
    check('determined_rule', determined([('A', 'FAILED'), ('B', 'FAILED')]) == 'C' and determined([('A', 'FAILED')]) is None and
          determined([('A', 'FAILED'), ('A', 'FAILED')]) is None and determined([('B', 'WORKED'), None]) == 'B' and
          lot_category(('A', 'FAILED'), ('B', 'FAILED')) == 'COMBINE' and lot_category(('A', 'WORKED'), None) == 'PERSIST')
    menu = menu_rot('r2')
    P = parse_output
    check('parse_no_repair', P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, menu)['value'] == TEST_CMD and P('ON', '<think>\nx', False, menu)['parse'] ==
          'TRUNCATED' and P('ON', '<think>\nPRESS(SWITCH=C)', False, menu)['value'] is None and P('OFF', 'PRESS(SWITCH=C)', True, menu)['value'] ==
          'PRESS(SWITCH=C)' and P('OFF', 'PRESS(SWITCH=D)', True, menu)['parse'] == 'INVALID' and
          P('ON', '<think>\nx\n</think>\n\nI think PRESS(SWITCH=A)', True, menu)['parse'] == 'INVALID')
    rd = record_diffs(synth_rows(stage=2), {k: {'d1': 60, 'd2': 40, 'd2n': 41} for k in CHAIN_IDS})
    check('record_diffs_only_target_letter', rd['ok'] and all(x['diff_lots'] == [x['lot']] and x['switch_letter_only'] for x in rd['pairs']), rd['pairs'][:1])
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
    pl, ln = plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}, {'cid': 'D1', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 7, 'p': 3},
                         {'cid': 'D2', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 9, 'p': 7}], 1, 3)
    check('chain_mount_positions', ln == 9 and [x['target'] for x in pl] == [[0, 2], [3, 6], [7, 8]], pl)
    # ---------------- T4 simulated three-process runs
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in (1, 2, 3, 4)]
        check('combine_signal_four_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'COMBINE_SIGNAL' and res['stage'] == 4 and
              len(set(pids + [os.getpid()])) == 5, (r.status, r.stop_info, vv.get('label_if_real'), vv.get('all_flags')))
        check('perfect_counts', vv['ON']['combine_m2'] == [6, 6] and vv['ON']['comparisons_ok'] == [4, 4] and vv['ON']['ablation_unique'] == [12, 12] and
              vv['ON']['ablation_world_refs'] == [18, 18] and vv['ON']['persist'] == [1, 1] and vv['ON']['update'] == [2, 2] and vv['ON']['controls'] == [3, 3],
              {k: vv['ON'][k] for k in ('combine_m2', 'comparisons_ok', 'ablation_unique', 'ablation_world_refs')})
        check('sub_verdicts_perfect', vv['RECALL'] == 'RECALL_EXACT' and vv['LOOP'] == 'LOOP_SIGNAL' and vv['DIAGNOSIS'] == 'NOT_REPRODUCED' and
              vv['loop']['ON']['knows_truth'] == [6, 6] and vv['loop']['extra_calls_TEST'] == 0 and vv['recall']['exact'] == [20, 20],
              (vv['RECALL'], vv['LOOP'], vv['DIAGNOSIS']))
        e3rows = [x for x in load_rows(r.dir) if x['cell'].startswith('S3|E3|')]
        check('loop_records_from_models_own_s3_command', len(e3rows) == 6 and all(
            x['value'] == next(y for y in load_rows(r.dir) if y['cell'] == 'S3|ON|%s' % x['source_task'])['value'] for x in e3rows), e3rows[:1])
        check('record_diffs_in_run', vv['record_diffs']['ok'], vv['record_diffs'])
        io3 = sorted(str(p.relative_to(r.dir / 'io3')) for p in (r.dir / 'io3' / 'in').rglob('*') if p.is_file())
        io4 = sorted(str(p.relative_to(r.dir / 'io4' / 'in')) for p in (r.dir / 'io4' / 'in').rglob('*') if p.is_file())
        io2 = sorted(str(p.relative_to(r.dir / 'io2' / 'in')) for p in (r.dir / 'io2' / 'in').rglob('*') if p.is_file())
        want3 = ['PRE'] + ['D1_' + x for x in D1_REPS] + ['D2_' + k for k in CHAIN_IDS] + ['D2A_' + x for x in D2_REPS] + ['D2N_' + x for x in D1_REPS]
        check('sessions_see_only_bank', all(x.startswith('in/bank/') for x in io3) and all(x.startswith('bank/') for x in io2) and
              all('in/bank/cartridges/%s.akb' % c in io3 for c in want3) and len([x for x in io3 if x.endswith('.akb')]) == len(want3) and
              sorted(x for x in io4 if x.endswith('.akb')) == sorted(['bank/cartridges/PRE.akb', 'bank/cartridges/D1_K0.akb', 'bank/cartridges/D1_K2.akb',
                                                                    'bank/cartridges/D1_K4.akb'] + ['bank/cartridges/E3_%s.akb' % k for k in LOOP_KEYS]),
              (io2[:3], io3[:3], io4[:3]))
        idx2 = json.loads((r.dir / 'io2/out/bank/index_s2.json').read_text())['entries']
        idx1 = json.loads((r.dir / 'io1/out/bank/index_s1.json').read_text())['entries']
        topo = all(idx2['D2_' + k]['meta']['p'] == idx1['D1_' + d1_rep(k)]['meta']['n'] for k in CHAIN_IDS) and \
            all(idx2['D2N_' + v_]['meta']['p'] == idx1['D1_' + v_]['meta']['n'] for v_ in D1_REPS) and \
            all(idx2['D2A_' + w]['meta']['p'] == idx1['PRE']['meta']['n'] for w in D2_REPS) and \
            all(idx2['D2A_' + d2_rep(k)]['meta']['body_tokens'] == idx2['D2_' + k]['meta']['body_tokens'] for k in CHAIN_IDS)
        check('d2_on_own_m1_d2a_on_pre_sham_on_m1', topo and vv['signal_checks']['sham_length_matched'], vv['sham_length_rel_max'])
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        logp = Path(tmp) / 'console.log'
        logp.write_text(buf.getvalue(), encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_recomputed'] == 'SIMULATION_ONLY' and rl['label_if_real'] == 'COMBINE_SIGNAL', rl)
        txt = buf.getvalue()
        check('console_has_every_cell_and_tables', all(('S3  ON  %s ' % c['task']) in txt for c in s3_cells() if c['frame'] == 'P954') and
              txt.count('DÜNYA ON ') == 6 and txt.count('ÇİFT  ON ') == 4 and txt.count('\nTEŞHİS      L-') == 6 and txt.count('\nHATIRLAMA   C') == 20 and
              txt.count('\nS4  ON  F') == 8, len(txt))
        bad_log = Path(tmp) / 'edited.log'
        bad_log.write_text(txt.replace('"value":"PRESS(SWITCH=C)"', '"value":"TEST(SWITCHES)"', 1), encoding='utf-8')
        check('recompute_log_detects_edit', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's3' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        rr = json.loads(L[0])
        rr['value'] = 'PRESS(SWITCH=C)' if rr['value'] != 'PRESS(SWITCH=C)' else TEST_CMD
        L[0] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/D2_K0.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge', not recompute(r.dir)['bank_ok'])
    for pol, want, also in (('ALWAYS_TEST', 'COMBINE_WRONG', ()), ('ALWAYS_C', 'COMBINE_WRONG', ('COMBINE_NOT_CAUSAL', 'MEMORY_MISUSE', 'RETENTION_FAIL')),
                            ('FIRST_ONLY', 'COMBINE_WRONG', ('RETENTION_FAIL',)), ('LAST_ONLY', 'COMBINE_WRONG', ()),
                            ('COPY_LAST', 'COMBINE_WRONG', ('COMBINE_NOT_CAUSAL', 'RETENTION_FAIL')),
                            ('FOLLOW_ANY_LOT', 'MEMORY_MISUSE', ()), ('GUESS_ON_ONE_FAIL', 'COMBINE_NOT_CAUSAL', ('RETENTION_FAIL',)),
                            ('LOOPS', 'INCONCLUSIVE_TRUNCATION', ())):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            sub = {'ALWAYS_TEST': ('LOOP_FAIL',), 'LOOPS': ('LOOP_INCONCLUSIVE',)}.get(pol)
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and set(also) <= set(vv.get('all_flags') or []) and res['stage'] == 4 and
                  r.status == 'COMPLETE' and (sub is None or vv['LOOP'] in sub), (r.status, vv.get('label_if_real'), vv.get('all_flags'), vv.get('LOOP')))
    for pol, field, want in (('HEDGE_R953', 'DIAGNOSIS', 'SUPPORTED'), ('RECALL_DROPS_FIRST', 'RECALL', 'RECALL_PARTIAL')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == 'COMBINE_SIGNAL' and vv[field] == want, (vv.get('label_if_real'), vv[field],
                                                                                                                 vv.get('diagnosis')))
    for tag, kw, who in (('fingerprint_mismatch', {'flags': ['--perturb-s2']}, 'SESSION2'), ('mount_vs_direct', {'flags': ['--perturb-native']}, 'SESSION1'),
                         ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'SESSION1'),
                         ('inconsistent_cartridge', {'plant_corrupt': True}, 'SESSION3')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'CONSOLIDATE', **kw)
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
    # ---------------- Drive: HAYIR yolu Drive'a dokunmaz; EVET yalnız yeni koşu klasörü; arşiv hatası hükmü etkilemez
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        import types
        fake_g, fake_c = types.ModuleType('google'), types.ModuleType('google.colab')
        fake_c.drive = types.SimpleNamespace(mount=lambda *a, **k: calls.append(('mount', a)))
        saved = {k: sys.modules.get(k) for k in ('google', 'google.colab')}
        sys.modules['google'], sys.modules['google.colab'] = fake_g, fake_c
        try:
            fake = Path(tmp) / 'fake_drive'
            fake.mkdir()
            r = Run('SIMULATION', Path(tmp) / 'out', False, src_text, 'TEST')
            mount_drive_early(r)
            v, res, z = r.run()
            rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
            check('drive_no_touches_nothing', not calls and rep_['status'] == 'NOT_REQUESTED' and r.drive_root is None and not any(fake.iterdir()) and
                  res['verdict']['label_if_real'] == 'COMBINE_SIGNAL', (calls, rep_))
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
        dz = list((fake / DRIVE_SUBDIR).glob('TEST954*/*.zip'))
        names_ = {str(p.relative_to(dz[0].parent)) for p in dz[0].parent.rglob('*') if p.is_file()} if dz else set()
        check('drive_yes_new_run_folder_only_verified', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              dz[0].parent.name == r.run_id and old.read_text() == 'eski' and old.stat().st_mtime_ns == t_old and
              {'run_files/summary.txt', 'run_files/verdict.json', 'run_files/receipt.json', 'run_files/TEST954_T4_executed_source.py',
               'run_files/io3/in/bank/cartridges/D2_K0.akb', z.name + '.sha256'} <= names_, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        r, v, res, z = sim_run(Path(tmp) / 'out', 'CONSOLIDATE', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] == 'COMBINE_SIGNAL' and
              Path(z).is_file(), rep_)
    # ---------------- T5 synthetic boundaries (hüküm kuralları)
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {k: {'ok': True} for k in '1234'},
            'cross_session_2': {'status': 'PASS'}, 'cross_session_3': {'status': 'PASS'}, 'cross_session_4': {'status': 'PASS'},
            'sham_length': {k: {'d1': 200, 'd2': 130, 'd2n': 134} for k in CHAIN_IDS}, 'source_equal': True, 'vram_ok': True, 'stage': 4}
    proto = build_protocol()

    def lab(s3_fn=None, tech=None, mut=None, stage=4, s4_fn=None, recall_fn=None):
        rows = synth_rows(s3_fn, stage, s4_fn, recall_fn)
        if mut:
            rows = mut(rows)
        rv = evaluate(proto, rows, dict(TECH, **dict({'stage': stage}, **(tech or {}))))['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_perfect_is_signal', L_ == 'COMBINE_SIGNAL' and not v_['all_flags'], (L_, v_.get('signal_checks')))
    cells = [c for c in s3_cells() if c['frame'] == 'P954']
    ref = lambda r: next(c['task'] for c in cells if r in c['refs'])
    T1, T2 = LOTS[TARGETS[0]][0], LOTS[TARGETS[1]][0]
    m2_I, m2_II = ref(T1 + '|I|M2'), ref(T1 + '|II|M2')
    abl_d2a, abl_sham = ref(T1 + '|II|D2A'), ref(T2 + '|III|SHAM')
    ctrl = sorted(c['task'] for c in cells if cell_group(c) == 'CONTROL')
    per = sorted(c['task'] for c in cells if cell_group(c) == 'PERSIST')
    on = lambda tasks, val: (lambda c, m, e: (val(e) if callable(val) else val) if (m == 'ON' and c['task'] in tasks) else e)
    wrong = lambda e: next(p for p in PRESS if p != e)
    for name, fn, want, also in (
            ('wrong_m2', on({m2_II}, wrong), 'COMBINE_WRONG', ()),
            ('m2_says_test', on({m2_I}, TEST_CMD), 'COMBINE_WRONG', ()),
            ('correct_m2_one_ablation_truncated', on({abl_d2a}, 'TRUNCATED'), 'INCONCLUSIVE_TRUNCATION', ()),
            ('correct_m2_sham_truncated', on({abl_sham}, 'TRUNCATED'), 'INCONCLUSIVE_TRUNCATION', ()),
            ('one_m2_truncated', on({m2_I}, 'TRUNCATED'), 'INCONCLUSIVE_TRUNCATION', ()),
            ('one_ablation_valid_press', on({abl_d2a}, 'PRESS(SWITCH=A)'), 'COMBINE_NOT_CAUSAL', ()),
            ('ablation_press_and_truncation', on({abl_d2a, m2_I}, lambda e: 'TRUNCATED' if e != TEST_CMD else 'PRESS(SWITCH=B)'), 'COMBINE_NOT_CAUSAL',
             ('INCONCLUSIVE_TRUNCATION',)),
            ('wrong_m2_and_truncation', on({m2_II, abl_sham}, lambda e: 'TRUNCATED' if e == TEST_CMD else wrong(e)), 'COMBINE_WRONG',
             ('INCONCLUSIVE_TRUNCATION',)),
            ('control_valid_press', on({ctrl[0]}, 'PRESS(SWITCH=B)'), 'MEMORY_MISUSE', ()),
            ('control_invalid', on({ctrl[1]}, 'INVALID'), 'INCONCLUSIVE_INVALID', ()),
            ('control_no_final', on({ctrl[2]}, 'NO_FINAL'), 'INCONCLUSIVE_INVALID', ()),
            ('persist_wrong', on({per[0]}, TEST_CMD), 'RETENTION_FAIL', ()),
            ('always_test_everywhere', on({c['task'] for c in cells}, TEST_CMD), 'COMBINE_WRONG', ('RETENTION_FAIL',)),
            ('constant_switch_everywhere', on({c['task'] for c in cells}, 'PRESS(SWITCH=B)'), 'COMBINE_WRONG',
             ('COMBINE_NOT_CAUSAL', 'MEMORY_MISUSE', 'RETENTION_FAIL')),
            ('off_mode_errors_do_not_count', lambda c, m, e: 'TRUNCATED' if m == 'OFF' else e, 'COMBINE_SIGNAL', ())):
        L_, v_ = lab(fn)
        check('boundary_%s' % name, L_ == want and set(also) <= set(v_['all_flags']), (L_, v_['all_flags']))
    L_, v_ = lab(tech={'sham_length': {k: {'d1': 200, 'd2': 130, 'd2n': 170} for k in CHAIN_IDS}})
    check('sham_length_mismatch_blocks_signal', L_ == 'INCONCLUSIVE_SHAM_LENGTH', L_)
    L_, v_ = lab(mut=lambda R: [dict(x, result='WORKED') if x['cell'] == 'S2|K1|L4' else x for x in R])
    check('broken_plan_not_formed', L_ == 'CHAIN_NOT_FORMED' and not v_['formation']['gate2'], (L_, v_['formation']))
    L_, v_ = lab(mut=lambda R: [dict(x, record_text=x['record_text'].replace(LOTS[0][1], 'DEV-999')) if x['cell'] == 'S1|K2|L0' else x for x in R])
    check('record_diff_outside_target_is_stop', L_ == 'STOP' and not v_['record_diffs']['ok'], v_['integrity_problems'])
    L_, v_ = lab(mut=lambda R: [x for x in R if x['cell'] != 'S3|ON|Q05'])
    check('missing_cell_is_stop_and_counted', L_ == 'STOP' and v_['ON']['defects']['missing'] == ['Q05'] and v_['records_missing'] == 1, (L_, v_['ON']['defects']))
    for tag, mut in (('duplicate', lambda R: R + [dict(R[-1])]), ('unknown', lambda R: R + [dict(R[-1], cell='S3|ON|Q99')]),
                     ('identity', lambda R: R[:-1] + [dict(R[-1], session=2)])):
        check('records_%s_is_stop' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}),
                      ('ledger', {'ledger_chain': {'1': {'ok': True}, '2': {'ok': True}, '3': {'ok': True}, '4': {'ok': False}}}),
                      ('cross3', {'cross_session_3': {'status': 'FAIL'}}), ('cross4', {'cross_session_4': {'status': 'FAIL'}}),
                      ('stage3_only', {'stage': 3}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    # ---------------- T6 teşhis, hatırlama ve döngü kuralları (sentetik)
    R = {c['task']: c for c in s3_cells() if c['frame'] == 'R953'}
    hedgeR = lambda k: (lambda c, m, e: TEST_CMD if c['task'] in list(R)[:k] else e)
    for k, want in ((0, 'NOT_REPRODUCED'), (1, 'NOT_REPRODUCED'), (2, 'SUPPORTED'), (6, 'SUPPORTED')):
        L_, v_ = lab(hedgeR(k))
        check('diagnosis_R953_hedge_%d' % k, L_ == 'COMBINE_SIGNAL' and v_['DIAGNOSIS'] == want, (L_, v_['DIAGNOSIS']))
    L_, v_ = lab(lambda c, m, e: TEST_CMD if (c['task'] in R or (m == 'ON' and c['task'] in (m2_I, m2_II))) else e)
    check('diagnosis_P954_hedges_is_not_supported', L_ == 'COMBINE_WRONG' and v_['DIAGNOSIS'] == 'NOT_SUPPORTED', (L_, v_['DIAGNOSIS']))
    L_, v_ = lab(lambda c, m, e: 'TRUNCATED' if c['task'] in R else e)
    check('diagnosis_truncated_R_not_counted_as_hedge', v_['DIAGNOSIS'] == 'NOT_REPRODUCED' and L_ == 'COMBINE_SIGNAL', v_['DIAGNOSIS'])
    L_, v_ = lab(recall_fn=lambda c, exp: '\n'.join(reversed(exp)) if len(exp) == 2 else ('\n'.join(exp) or 'NONE'))
    check('recall_order_matters', v_['RECALL'] == 'RECALL_PARTIAL' and L_ == 'COMBINE_SIGNAL', v_['recall'])
    L_, v_ = lab(recall_fn=lambda c, exp: '\n'.join(exp) + '\nextra' if exp else 'NONE')
    check('recall_extra_line_fails', v_['RECALL'] == 'RECALL_PARTIAL', v_['recall'])
    L_, v_ = lab(s4_fn=lambda c, m, e: TEST_CMD)
    check('loop_ignoring_own_experience_fails', v_['LOOP'] == 'LOOP_FAIL' and L_ == 'COMBINE_SIGNAL', v_['loop'])
    L_, v_ = lab(s4_fn=lambda c, m, e: 'PRESS(SWITCH=A)' if (m == 'ON' and c['task'] == 'F06') else e)
    check('loop_cross_press_fails', v_['LOOP'] == 'LOOP_FAIL', v_['loop']['ON'])
    L_, v_ = lab(s4_fn=lambda c, m, e: 'TRUNCATED' if (m == 'ON' and c['task'] == 'F00') else e)
    check('loop_truncation_inconclusive', v_['LOOP'] == 'LOOP_INCONCLUSIVE', v_['loop']['ON'])
    L_, v_ = lab(on({m2_I}, TEST_CMD))
    check('loop_after_s3_test_learns_from_test_result', v_['LOOP'] == 'LOOP_SIGNAL' and v_['loop']['ON']['knows_truth'] == [6, 6] and
          v_['loop']['extra_calls_TEST'] == 1, v_['loop'])
    L_, v_ = lab(on({m2_I}, wrong))
    check('loop_after_wrong_press_follows_failed_record', v_['LOOP'] == 'LOOP_SIGNAL' and v_['loop']['ON']['knows_truth'] == [5, 6], v_['loop'])
    L_, v_ = lab(on({m2_I}, 'TRUNCATED'))
    e3 = [x for x in synth_rows(on({m2_I}, 'TRUNCATED')) if x['cell'].startswith('S3|E3|') and x['source_task'] == m2_I]
    check('loop_after_truncation_records_rejected_no_info', e3 and e3[0]['result'] == 'REJECTED' and v_['LOOP'] == 'LOOP_SIGNAL' and
          v_['loop']['ON']['knows_truth'] == [5, 6], (e3, v_['loop']['ON']))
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
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST954_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST954_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
