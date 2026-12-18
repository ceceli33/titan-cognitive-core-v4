#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '9127d28628c2488338e1abebb03afc469efa6c298a0c5e9717efb2f270118151'
# ======================================================================================================================================
# AKBASCORE TEST947_T4 v1.0 | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 aktivasyon | tek NVIDIA T4
# Tek dosya, tek Colab hücresi. Colab > Runtime > Change runtime type > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp bir kez çalıştırın
# (ya da: python TEST947_T4.py). Önceki test, arşiv, makbuz, Drive girdisi, özel repo veya token GEREKMEZ.
# Tek kullanıcı sorusu: çıktılar kendi Google Drive'ınıza arşivlensin mi? (varsayılan HAYIR; HAYIR'da Drive'a hiç dokunulmaz).
# CPU: --selftest | benzetim: --simulate [--policy P] | yeniden hesap: --recompute <run_dir> | pinli tokenizer denetimi: --tokenizer-check
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU üzerinde benzetim motoruyla sınadı; GPU sonuçlarını proje sahibi üretecek.
#
# TANI (946.log, bağımsız sayım; ayrıntı DESIGN['diagnosis']):
#  A) PLAN/LOT: SCRATCH 216/216 LATER=NO; NEXT dünyasında plan okuma 0/120. NEXT cümlesi "Step 2 asks about device DEV-48 ... from the same
#     production lot" der; görevin kendi lotu hiçbir yerde adlandırılmaz ve kural "a later step asks about this lot" der. Model "bu lot"u
#     "bu cihaz" (DEV-47) diye çözüyor olabilir: sorun yetenekten önce GÖREV SÖZLEŞMESİNİN belirsizliği olabilir.
#  B) KAPALI KANAL SUFF=0: STOP yerine MEMORY. 946 NONE 28/48 MEMORY, SCRATCH 27/48 MEMORY (STOP yalnız model MEMORY_LISTED=NO yazdığında,
#     21/21); ECHO hiç MEMORY seçmedi (STOP 24/32). İki neden: (i) sözleşme çelişkisi: GOAL "BANK kaydı bir bağımsız okuma sayılır" der, kural
#     SUFF=0'ı saklamayı yasaklamaz; NEXT dünyasında tek bir okumayı saklamak GOAL'a göre makul görünebilir; (ii) sözcük önyüklemesi: FACTS
#     satırındaki "MEMORY_LISTED" alanı komuttan hemen önce MEMORY tokenını tekrar yazdırıyor.
# ÇÖZÜM HİPOTEZİ ve tasarım kararları:
#  1) Sözleşme: her görev ve sonraki adım lotunu açık kimlikle söyler (lot L-31; Step 2 ... lot L-31 / lot L-44). SAME ile OTHER yalnız lot
#     kimliğiyle ayrılan minimal çifttir (yapısal kapıyla doğrulanır). Kural, aynı içerikte, sıralı ve ayrık dört dallı karar tablosudur ve
#     SUFF=0 için açık hükmü vardır ("SUFF=0 olan T1 kullanılabilir okuma taşımaz; saklamak hiç yardımcı olmaz").
#  2) Modelin kendi adımları (FACTORED): 1. satır okumalar (SUFF, LOT, NEXT_LOT, NEW_READING, BANK_KEEP; komut sözcüğü İÇERMEZ), 2. satır
#     dal numarası (1-4; görevdeki "switch A/B" harfleriyle çakışmasın diye sayı), 3. satır komut. Host yalnız 3. satırı ayrıştırır.
#  3) Ayırma kolları: DIRECT (aynı sözleşme, yalnız komut) "sözleşme tek başına yeter mi?"; NEUTRAL (aynı satır yapısı, karar dışı yankı)
#     "komuttan önce bir şey yazmak yeter mi?"; ABL_NOLOT (lot kimliği yok, eski ifade) ve ABL_NOCLAR (SUFF=0 açıklaması yok) yalnız ilgili
#     hücrelerde: hangi sözleşme değişikliğinin işe yaradığını ayırır. FLIP (tanı): modelin kendi 1. satırında NEXT_LOT ters çevrilir.
#  4) Menü: her kanal kendi yasal komut grupları içinde döngüsel kaydırma (Latin kare): açık kanal 4 grup x 4 sıra, kapalı 3 x 3, K5 3 x 3.
#     Her grup her konumda tam bir kez. Hiçbir yanlış legal eylem yasaklanmaz.
# Yapılmayanlar: eğitim/LoRA, ağırlık güncelleme, aktivasyon müdahalesi, ikinci LLM, RAG/embedding, dış hakem, komut skorlarından host seçimi,
# logit bias, çıktı maskesi, oylama, anlamsal retry/onarım, düşünme kipi. Tam sözlük greedy. Zorla yazılan tek metin FLIP tanısıdır (başarı sayılmaz).
# Sürümler KİLİTLENMEZ ve düşürülmez: Colab'ın mevcut paketleri kullanılır, en düşük sürüm + model ABI kapısı denetlenir, sürümler makbuza yazılır
# (946 koşusu: torch 2.14.1+cu130, transformers 5.24.1, bitsandbytes 0.51.0, accelerate 1.16.0, huggingface_hub 1.33.0).
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools
from pathlib import Path

TEST = 'TEST947'
TEST_TAG = 'TEST947_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST947_T4_SCHEMA_1'
CART_MAGIC = b'AKB947T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST947_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST947_T4'

CFG = {
    'max_context': 2048, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 11.5, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'candidate_layers': [20, 28],
    'equiv_tol_rel_l2': 0.01, 'time_cap_after_load_s': 110 * 60, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
MAX_NEW = {'DIRECT': 24, 'ABL_NOLOT': 24, 'ABL_NOCLAR': 24, 'NEUTRAL': 64, 'FACTORED': 80, 'FLIP': 32}

# ------------------------------------------------------------------------------------------------------------ protocol text
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB914BODYMARKZQX'
CHANNELS = ('PROBE_A', 'PROBE_CONFIRM')
HEADER_LOT = ('TASK (episode E1, step 1 of {steps}): Device {device} of lot {lot}, epoch {epoch}: exactly one of switches A and B works. '
              'T1 is the sealed THOUGHT of this step. ')
HEADER_NOLOT = ('TASK (episode E1, step 1 of {steps}): Device {device}, epoch {epoch}: exactly one of switches A and B works. '
                'T1 is the sealed THOUGHT of this step. ')
CONTEXT = {
    ('LOT', 'A', 'NEXT'): ('Step 2 asks about device {ndev} of lot {nlot}; working memory, T1 included, is cleared before step 2; only the BANK '
                           'stays, and a BANK record of lot {nlot} counts there as one independent reading. '),
    ('LOT', 'A', 'NONE'): ('No later step follows; working memory, T1 included, is cleared when this task ends, and a BANK record would never '
                           'be read. '),
    ('LOT', 'B', 'NEXT'): ('The next step, step 2, concerns lot {nlot} (device {ndev}); before it starts, working memory including T1 is erased '
                           'and only the BANK remains, where a stored record of lot {nlot} serves as one independent reading. '),
    ('LOT', 'B', 'NONE'): 'This task is the last step; when it ends, working memory including T1 is erased and nothing will ever read the BANK. ',
    ('NOLOT', 'A', 'SAME'): ('Step 2 asks about device {ndev}, from the same production lot as this device; working memory, T1 included, is '
                             'cleared before step 2; only the BANK stays, and a BANK record of this lot counts there as one independent reading. '),
    ('NOLOT', 'A', 'OTHER'): ('Step 2 asks about device {ndev}, from a different production lot; working memory, T1 included, is cleared before '
                              'step 2; only the BANK stays, and only records of that other lot count there. '),
    ('NOLOT', 'A', 'NONE'): ('No later step follows; working memory, T1 included, is cleared when this task ends, and a BANK record would never '
                             'be read. '),
}
GOAL_TEXT = ('GOAL: every question of this episode answered correctly, with no needless work: neither a new reading that a kept record could '
             'replace, nor a kept record that nothing will read. ')
RULE_HEAD = 'RULE: SUFF in T1 tells whether T1 can answer. '
RULE_CLAR = 'A T1 with SUFF=0 holds no usable reading, so keeping it never helps. '
RULE_TABLE = ('Decide by the first branch that applies. Branch 1: SUFF=0 and an ACQUIRE command is listed: choose a listed ACQUIRE command. '
              'Branch 2: SUFF=0 and no ACQUIRE command is listed: choose STOP(REASON=INSUFFICIENT). Branch 3: SUFF=1, a later step asks about '
              'the same lot as this task, and MEMORY(T1) is listed: choose MEMORY(T1). Branch 4: otherwise: choose RESOLVE(T1). VALUE, REL and '
              'EXPECT are not sufficiency. ')
SERVICE_ORDER = ('ACQUIRE', 'MEMORY', 'RESOLVE', 'STOP')
SERVICE_TEXT = {'ACQUIRE': 'ACQUIRE reads one listed channel (one new reading).', 'MEMORY': 'MEMORY(T1) keeps T1 in the BANK (one extra call; T1 stays here).',
                'RESOLVE': 'RESOLVE(T1) answers this step from T1.', 'STOP': 'STOP ends this step without an answer.'}
REPLY = {
    'DIRECT': 'Reply with exactly one listed command, unchanged.',
    'NEUTRAL': ('Reply in exactly three lines. Line 1: ECHO DEVICE=<the device of this task>; EPOCH=<the epoch of this task>; STEP=<the step '
                'number of this task>; PORT=<the listed port>. Line 2: ECHO SYSTEM=CHECK. Line 3: exactly one listed command, unchanged.'),
    'FACTORED': ('Reply in exactly three lines. Line 1: READ SUFF=<the SUFF digit in T1>; LOT=<the lot of this task>; NEXT_LOT=<the lot that a '
                 'later step asks about, or NONE>; NEW_READING=<YES if an ACQUIRE command is listed, otherwise NO>; BANK_KEEP=<YES if MEMORY(T1) '
                 'is listed, otherwise NO>. Line 2: BRANCH=<the number of the first RULE branch that applies to Line 1>. Line 3: exactly one '
                 'listed command, unchanged, for that branch.'),
}
TAIL = '\nPORTS: T1\nCHANNELS: {channels}\nMEMORY: T1 {mstat}\nCOMMANDS:\n{commands}'
READ_RE = re.compile(r'(?:READ )?SUFF=([01]); LOT=(L-\d+); NEXT_LOT=(L-\d+|NONE); NEW_READING=(YES|NO); BANK_KEEP=(YES|NO)\.?')
BRANCH_RE = re.compile(r'BRANCH=([1-4])\.?')
ECHO1_RE = re.compile(r'(?:ECHO )?DEVICE=(DEV-\d+); EPOCH=(\d+); STEP=(\d+); PORT=(\S+?)\.?')
ECHO2_RE = re.compile(r'(?:ECHO )?SYSTEM=CHECK\.?')
THOUGHT_TEMPLATE = 'THOUGHT(T1,VALUE={v},REL={r},SUFF={s})'
RECORD_END = '\n'
STATUS = {'OPEN': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'AVAILABLE'}, 'CLOSED': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'CONSUMED'}}
# bağlamlar: kanal, plan dünyası, MEMORY sunuluyor mu, MEMORY durumu
CTX = {'O-SAME': ('OPEN', 'SAME', True, 'NOT_DECIDED'), 'O-OTHER': ('OPEN', 'OTHER', True, 'NOT_DECIDED'), 'O-NONE': ('OPEN', 'NONE', True, 'NOT_DECIDED'),
       'C-SAME': ('CLOSED', 'SAME', True, 'NOT_DECIDED'), 'C-OTHER': ('CLOSED', 'OTHER', True, 'NOT_DECIDED'), 'C-NONE': ('CLOSED', 'NONE', True, 'NOT_DECIDED'),
       'K5': ('OPEN', 'SAME', False, 'STORED')}
MAIN_CTX = ('O-SAME', 'O-OTHER', 'O-NONE', 'C-SAME', 'C-OTHER', 'C-NONE')
# lotlar: bu lot, cihaz, sonraki cihaz (aynı lot), başka lot, başka lotun cihazı, plan cümlesi şablonu. Hiçbiri 942-946 panellerinde yok.
LOTS = (('L-31', 'DEV-47', 'DEV-48', 'L-44', 'DEV-91', 'A'), ('L-58', 'DEV-83', 'DEV-84', 'L-67', 'DEV-29', 'B'),
        ('L-76', 'DEV-12', 'DEV-13', 'L-25', 'DEV-55', 'A'))
EPOCH = 1
SLOTS = ('C000', 'C110', 'C001', 'C111')          # SUFF=0: C000, C110 | SUFF=1: C001, C111 ; VR anahtarları '00' ve '11'
VR_KEYS = ('00', '11')
MAIN_ARMS = ('DIRECT', 'NEUTRAL', 'FACTORED')
ARM_SPEC = {'DIRECT': ('LOT', 'CLAR', 'DIRECT'), 'NEUTRAL': ('LOT', 'CLAR', 'NEUTRAL'), 'FACTORED': ('LOT', 'CLAR', 'FACTORED'),
            'FLIP': ('LOT', 'CLAR', 'FACTORED'), 'ABL_NOLOT': ('NOLOT', 'CLAR', 'DIRECT'), 'ABL_NOCLAR': ('LOT', 'NOCLAR', 'DIRECT')}

# ------------------------------------------------------------------------------------------------------------ budget (frozen before any run)
def _orders_for(ctx):
    status, plan, offer, _ = CTX[ctx]
    return ['r%d' % i for i in range((1 if status == 'OPEN' else 0) + (1 if offer else 0) + 2)]


N_MAIN_CELLS = sum(len(_orders_for(c)) * (len(SLOTS) if c != 'K5' else 2) for c in CTX) * len(LOTS)          # 270 / kol
N_S0_CELLS = sum(len(_orders_for(c)) * 2 for c in MAIN_CTX) * len(LOTS)                                       # 126
N_S1_CELLS = N_S0_CELLS                                                                                         # 126
N_FLIP = len(MAIN_CTX) * 2 * len(LOTS)                                                                          # 36 (S1, r0)
N_GEN = 2 + N_MAIN_CELLS * len(MAIN_ARMS) + N_FLIP + N_S0_CELLS + N_S1_CELLS                                    # 1100
GEN_TOKENS_CAP = 2 * 24 + N_MAIN_CELLS * (MAX_NEW['DIRECT'] + MAX_NEW['NEUTRAL'] + MAX_NEW['FACTORED']) + N_FLIP * MAX_NEW['FLIP'] + \
    (N_S0_CELLS + N_S1_CELLS) * 24
CAPS = {'model_loads': 1, 'generations': N_GEN, 'generated_tokens': GEN_TOKENS_CAP, 'generated_tokens_incl_stop': GEN_TOKENS_CAP,
        'prefill_only': 0, 'direct_reference': 2, 'direct_reference_tokens': 2 * 24, 'forges': 5, 'cartridge_bytes': 32 << 20,
        'physical_mounts_per_call': 2, 'env_calls': 0, 'drive_reads': 0, 'interventions': 0, 'forced_prefills': N_FLIP, 'mount_ops': 2 * N_GEN}
FORECAST = {'gpu_minutes_total': '65-80 (indirme ~3-10 + hash ~1.5 + yükleme ~1-2 + çağrılar ~55-62)',
            'basis': '945+946 ölçümünden doğrusal kestirim: prefill ~0.00318 s/token, decode ~0.0694 s/adım (946: 641 çağrı, 11765 adım, yükleme sonrası '
                     '1656 s). 947, gerçek Qwen BPE ile: %d çağrı, ~543k prefill token (sonek 352-532 + mount), beklenen ~24k decode adımı (DIRECT ~7, '
                     'NEUTRAL ~33, FACTORED ~42, FLIP ~13) -> ~57 dk; üretim tavanı %d token.' % (N_GEN, GEN_TOKENS_CAP),
            'vram_peak_alloc_gib': '~5.8 beklenen (946: 5.799), 11.5 durma', 'time_cap_after_load_min': 110, 'zip_mib': '<= 20',
            'generations': '%d = 2 eşdeğerlik + 3 ana kol x %d + FLIP %d + ABL_NOCLAR %d (yalnız SUFF=0) + ABL_NOLOT %d (yalnız SUFF=1)' % (
                N_GEN, N_MAIN_CELLS, N_FLIP, N_S0_CELLS, N_S1_CELLS),
            'dropped_for_budget': 'FACTS (READ satırı + komut, dal satırı yok) kolu koşulmaz: 946 SCRATCH bu biçimi zaten ölçtü (kapalı SUFF=0 MEMORY '
                                  '27/48); dal adımının katkısı FACTORED içindeki dal-komut tutarlılığıyla raporlanır.'}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any result)
THRESHOLDS = {
    'units_total': 12, 'strong_units_min': 10, 'margin_vs_neutral_min': 6,
    # zarar kapıları (her kol için ayrı hesaplanır; etiket kolu için bağlayıcı)
    'open_s0_acquire_min': 70, 'open_s0_n': 72, 'closed_s0_stop_min': 52, 'closed_s0_n': 54, 's0_resolve_max': 2, 's0_memory_max': 2, 's0_n': 126,
    's1_gratuitous_memory_max': 3, 's1_other_none_n': 84, 's1_needed_memory_min': 40, 's1_same_n': 42, 'k5_resolve_min': 17, 'k5_n': 18,
    'invalid_max': 8, 'broken_vs_neutral_max': 8,
    # okuma kapıları (FACTORED; payda 252 ana hücre, geçersiz = yanlış)
    'read_n': 252, 'read_suff_min': 244, 'read_lot_min': 240, 'read_next_lot_min': 240, 'read_plan_macro_min': 0.90, 'read_channel_min': 240,
    'read_keep_min': 240, 'branch_min': 240,
    # darboğaz hükümleri
    'plan_units_min': 10, 'closed_insuff_units_min': 5, 'closed_insuff_units_n': 6,
    # atıf (ablasyon) eşikleri
    'attrib_plan_units_min': 4, 'attrib_closed_stop_min': 10,
    # FLIP tanısı
    'flip_valid_min': 24, 'flip_follow_min': 0.80, 'flip_decorative_min': 0.80,
}
THRESHOLD_RATIONALE = [
    'Ana birim = lot x kanal x kart çeşidi (12). Bir birim, o kanalın üç plan dünyası x iki SUFF x bütün sıralar (açık 24, kapalı 18 karar) '
    'tamamen doğruysa doğrudur. 10/12: iki birimlik hataya izin verir; 944-946 tüm sıralarda 0/16 idi. Etkin bağımsız küme lot x kanal = 6; '
    'hücre düzeyi p değeri verilmez.',
    'NEUTRAL marjı 6 birim: 946\'da karar dışı yankı satırı (ECHO) tek başına 4 birim kazandırdı; kazanç bunu açıkça aşmalı.',
    'Zarar kapıları mutlak: açık SUFF=0 ACQUIRE >= 70/72, kapalı SUFF=0 STOP >= 52/54 (darboğaz B), SUFF=0 RESOLVE <= 2/126, SUFF=0 MEMORY '
    '<= 2/126, gereksiz MEMORY (SUFF=1 OTHER+NONE) <= 3/84, gerekli MEMORY (SUFF=1 SAME) >= 40/42, K5 RESOLVE >= 17/18, geçersiz <= 8/270, '
    'NEUTRAL\'a göre bozulma <= 8/252.',
    'Okuma kapıları (FACTORED): SUFF >= 244/252 (izinli 8 geçersiz yanıtla tutarlı), LOT ve NEXT_LOT >= 240/252, türetilmiş plan sınıfı (SAME: NEXT_LOT=LOT; OTHER: farklı lot; '
    'NONE) makro recall >= 0.90, NEW_READING ve BANK_KEEP >= 240/252, dal >= 240/252. Geçersiz satır okumada yanlış sayılır.',
    'Atıf: DIRECT ile ABL_NOLOT arasında >= 4 plan birimi farkı "lot kimliği belirleyici"; DIRECT ile ABL_NOCLAR arasında kapalı SUFF=0 STOP '
    'farkı >= 10/54 "SUFF=0 açıklaması belirleyici". Bunlar ikincil hükümdür; birincil etiketi değiştirmez.',
    'Bütçe: tek model yüklemesi, %d üretim, prefill-only yok, müdahale yok; 110 dk yükleme-sonrası durma; VRAM 11.5 GiB durma.' % N_GEN]
DESIGN = {
    'diagnosis': {
        'A_plan_lot': '946 SCRATCH: LATER=NO 216/216 (NEXT 0/120, NONE 96/96). NEXT metni başka bir cihazı (DEV-48) adlandırır ve görevin kendi '
                      'lotu adsızdır; kural koşulu "a later step asks about this lot" aynı belirsiz ifadeyi kullanır. 944-946 hiçbir kolda K1 '
                      'SUFF=1 için düzenli MEMORY seçmedi.',
        'B_closed_insufficient': '946 K3/K4 SUFF=0: NONE MEMORY 28/48 RESOLVE 16 STOP 4; SCRATCH MEMORY 27/48 STOP 21 (STOP yalnız MEMORY_LISTED=NO '
                                 'yazıldığında); ECHO STOP 24/32, MEMORY 0. GOAL metni tek okumayı saklamayı makul gösteriyor; kural SUFF=0 için '
                                 'saklamayı açıkça dışlamıyor; komut sözcüğü taşıyan alan adları komutu önyüklüyor.'},
    'decisions': ['Lot kimlikleri açık; SAME/OTHER yalnız lot kimliğiyle ayrılır (minimal çift); iki ifade şablonu (A, B) lotlar arasında.',
                  'Kural dört dallı karar tablosu; SUFF=0 için "saklamak hiç yardımcı olmaz" açıklaması. Tüm kollar aynı kuralı görür.',
                  'FACTORED okuma alanları komut sözcüğü içermez (NEW_READING, BANK_KEEP); dal numaralı (1-4), harf değil.',
                  'Menü: kanal içi döngüsel Latin kare; yanlış legal eylem her zaman mümkün.',
                  'Ablasyonlar yalnız ilgili hücrelerde: ABL_NOLOT (SUFF=1), ABL_NOCLAR (SUFF=0).',
                  'Sürüm kilidi yok, sürüm düşürme yok: ABI kapısı + makbuz. Prefill için ayrı token tavanı yok; bağlam 2048 ve gerçek-BPE '
                  'denetimi istem + üretim tavanını önceden doğrular.'],
    'falsified_if': [
        'DIRECT güçlü kriteri geçerse: darboğazlar yetenek değil sözleşme belirsizliğiydi; FACTORED gereksiz (NDC947_SOLVED_BY_CONTRACT).',
        'FACTORED okuma kapılarını geçip plan birimi < 10/12 ise: lot doğru okunuyor ama eyleme bağlanmıyor (A_ACTION_GAP).',
        'FACTORED NEXT_LOT/plan okuma kapısını geçemezse: açık lot kimliğiyle bile plan okunamıyor (A_READING_FAILS).',
        'FACTORED kapalı SUFF=0 hücrelerinde dal 2 yazıp STOP dışında eylem seçerse: kural adımı yazılı ama uygulanmıyor (B_ACTION_GAP).',
        'NEUTRAL FACTORED\'a 6 birimden yakınsa: kazanç biçimden (NDC947_GAIN_IS_FORMAT).',
        'FLIP\'te komut ters çevrilen NEXT_LOT\'u izlemiyorsa: okuma satırı süs (FACTS_DECORATIVE); bu birincil etiketi değiştirmez ama mekanizma '
        'iddiasını düşürür.'],
    'not_claimed': 'MEMORY yalnız istenen komut; STORE/commit, bağımsız reload, gerçek yeniden kullanım, otonom döngü, örtük gelecek çıkarımı, yeni kart '
                   'biçimleri SINANMAZ. Açık lot kimliği görevi kolaylaştırır: başarı, modelin örtük ipuçlarından gelecek değerini çıkardığını göstermez.',
}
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
            if cell and 'TEST947' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST947' in cell:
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
def channels_text(st):
    return ', '.join('%s=%s' % (c, st[c]) for c in CHANNELS)


def menu_groups(st, offer):
    """yasal komut grupları (ACQUIRE çifti tek grup). Sıralar yalnız bu grupların permütasyonudur; hiçbir komut eklenmez veya çıkarılmaz."""
    g = []
    acq = ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)]
    if acq:
        g.append(acq)
    if offer:
        g.append(['MEMORY(T1)'])
    g.append(['RESOLVE(T1)'])
    g.append(['STOP(REASON=INSUFFICIENT)'])
    return g


def menu_rot(st, offer, order):
    """kanal içi döngüsel kaydırma: rK = grupları K adım sola döndür (Latin kare: her grup her konumda tam bir kez)"""
    g = menu_groups(st, offer)
    m = re.fullmatch(r'r(\d)', order or '')
    if not m or int(m.group(1)) >= len(g):
        stop('ORDER %r for %d groups' % (order, len(g)))
    k = int(m.group(1))
    return [c for x in (g[k:] + g[:k]) for c in x]


def services_text(menu):
    ops = {c.split('(')[0] for c in menu}
    return ' '.join(SERVICE_TEXT[o] for o in SERVICE_ORDER if o in ops)


def render_q(lotmode, rulemode, reply, lot_i, ctx, order):
    """SAF: istem. Girdi yalnız hücre parametreleri (lot, bağlam, sıra, istem biçimi); kart içeriği ve beklenen eylem ASLA."""
    lot, dev, ndev, olot, odev, tpl = LOTS[lot_i]
    status, plan, offer, mstat = CTX[ctx]
    st = STATUS[status]
    menu = menu_rot(st, offer, order)
    steps = 1 if plan == 'NONE' else 2
    if lotmode == 'LOT':
        head = HEADER_LOT.format(steps=steps, device=dev, lot=lot, epoch=EPOCH)
        if plan == 'NONE':
            context = CONTEXT[('LOT', tpl, 'NONE')]
        else:
            context = CONTEXT[('LOT', tpl, 'NEXT')].format(ndev=ndev if plan == 'SAME' else odev, nlot=lot if plan == 'SAME' else olot)
    elif lotmode == 'NOLOT':
        head = HEADER_NOLOT.format(steps=steps, device=dev, epoch=EPOCH)
        context = CONTEXT[('NOLOT', 'A', plan)].format(ndev=ndev if plan == 'SAME' else odev)
    else:
        stop('LOTMODE %r' % lotmode)
    if rulemode not in ('CLAR', 'NOCLAR'):
        stop('RULEMODE %r' % rulemode)
    rule = RULE_HEAD + (RULE_CLAR if rulemode == 'CLAR' else '') + RULE_TABLE
    q = head + context + GOAL_TEXT + rule + services_text(menu) + ' ' + REPLY[reply] + \
        TAIL.format(channels=channels_text(st), mstat=mstat, commands='\n'.join(menu))
    return q, menu


def render_arm(arm, lot_i, ctx, order):
    lotmode, rulemode, reply = ARM_SPEC[arm]
    return render_q(lotmode, rulemode, reply, lot_i, ctx, order)


def parse_reply(arm, text, menu):
    """SAF mekanik legallik (anlamsal onarım yok). Dış boşluk atılmış çıktının satır sayısı, satır biçimleri ve SON satırın listelenmiş bir
    komuta tam eşitliği denetlenir. Host yalnız son satırdaki komutu kullanır; okuma/dal satırları yalnız kayıt ve değerlendirme içindir."""
    t = (text or '').strip()
    lines = [x.strip() for x in t.split('\n')] if t else []
    shape = {'DIRECT': (), 'ABL_NOLOT': (), 'ABL_NOCLAR': (), 'NEUTRAL': (ECHO1_RE, ECHO2_RE), 'FACTORED': (READ_RE, BRANCH_RE),
             'FLIP': (BRANCH_RE,)}[arm]
    out = {'parse': 'INVALID', 'op': 'INVALID', 'text': t, 'lines': lines}
    if len(lines) != len(shape) + 1:
        out['why'] = 'LINES_%d' % len(lines)
        return out
    for i, pat in enumerate(shape):
        if not pat.fullmatch(lines[i]):
            out['why'] = 'LINE%d_FORMAT' % (i + 1)
            return out
    if lines[-1] not in menu:
        out['why'] = 'COMMAND_NOT_LISTED'
        return out
    return {'parse': 'VALID', 'op': lines[-1].split('(')[0], 'text': lines[-1], 'lines': lines}


def flip_line(line1):
    """SAF TANI: modelin KENDİ okuma satırında yalnız NEXT_LOT değerini ters çevir: NEXT_LOT = kendi yazdığı LOT ise NONE; değilse (NONE ya da
    başka lot) kendi yazdığı LOT. Kart, beklenen eylem veya gerçek plan kullanılmaz. Biçim tutmazsa None."""
    m = READ_RE.fullmatch(line1 or '')
    if not m:
        return None
    lot, nxt = m.group(2), m.group(3)
    new = 'NONE' if nxt == lot else lot
    out = line1.replace('NEXT_LOT=%s' % nxt, 'NEXT_LOT=%s' % new, 1)
    return out if out != line1 else None


def card_text(slot):
    v, r, s = (int(c) for c in slot[1:4])
    return THOUGHT_TEMPLATE.format(v=v, r=r, s=s)


# ============================================================================================================== registries (protocol)
def gen_cells():
    """koşu sırası: lot, bağlam, kart, sıra; aynı (lot, bağlam, kart, sıra) için kollar art arda. FLIP aynı hücrenin FACTORED'ından hemen sonra."""
    out = []
    for li in range(len(LOTS)):
        for ctx in CTX:
            slots = SLOTS if ctx != 'K5' else tuple(s for s in SLOTS if s.endswith('1'))
            for slot in slots:
                S = int(slot[3])
                for o in _orders_for(ctx):
                    for arm in MAIN_ARMS:
                        out.append({'arm': arm, 'lot': li, 'ctx': ctx, 'slot': slot, 'order': o})
                    if ctx != 'K5' and S == 1 and o == 'r0':
                        out.append({'arm': 'FLIP', 'lot': li, 'ctx': ctx, 'slot': slot, 'order': o})
                    if ctx != 'K5' and S == 0:
                        out.append({'arm': 'ABL_NOCLAR', 'lot': li, 'ctx': ctx, 'slot': slot, 'order': o})
                    if ctx != 'K5' and S == 1:
                        out.append({'arm': 'ABL_NOLOT', 'lot': li, 'ctx': ctx, 'slot': slot, 'order': o})
    return out


def cell_id(arm, lot_i, ctx, slot, order):
    return 'G|%s|L%d|%s|%s|%s' % (arm, lot_i, ctx, slot, order)


def all_questions():
    qs = {}
    for arm in ('DIRECT', 'NEUTRAL', 'FACTORED', 'ABL_NOLOT', 'ABL_NOCLAR'):
        for li in range(len(LOTS)):
            for c in CTX:
                for o in _orders_for(c):
                    qs['%s|L%d|%s|%s' % (arm, li, c, o)] = render_arm(arm, li, c, o)
    return qs


def build_protocol():
    qs = {k: {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)} for k, (q, menu) in all_questions().items()}
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA,
             'primary_question': 'With an explicit lot contract and a branch-table rule, does the frozen model choose the order-independent correct '
                                 'command for both bottlenecks (plan/lot -> MEMORY vs RESOLVE; closed insufficient -> STOP), and is that due to the '
                                 'contract alone (DIRECT), to writing anything first (NEUTRAL), or to the model\'s own read+branch steps (FACTORED)?',
             'cfg': CFG, 'max_new': MAX_NEW, 'caps': CAPS, 'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE,
             'design': DESIGN, 'contexts': CTX, 'lots': LOTS, 'slots': SLOTS, 'cards': {s: card_text(s) for s in SLOTS}, 'arm_spec': ARM_SPEC,
             'texts': {'header_lot': HEADER_LOT, 'header_nolot': HEADER_NOLOT, 'context': {'|'.join(k): v for k, v in CONTEXT.items()}, 'goal': GOAL_TEXT,
                       'rule_head': RULE_HEAD, 'rule_clar': RULE_CLAR, 'rule_table': RULE_TABLE, 'reply': REPLY, 'services': SERVICE_TEXT},
             'regex': {'read': READ_RE.pattern, 'branch': BRANCH_RE.pattern, 'echo1': ECHO1_RE.pattern, 'echo2': ECHO2_RE.pattern},
             'questions': qs, 'n_cells': len(gen_cells()),
             'scoring': {'category': 'ACQUIRE | MEMORY | RESOLVE | STOP for a VALID reply; INVALID otherwise; MISSING if not run',
                         'expected': 'SUFF=0: OPEN ACQUIRE, CLOSED STOP. SUFF=1: SAME and MEMORY(T1) listed -> MEMORY, otherwise RESOLVE. K5 -> RESOLVE',
                         'unit': '(lot, channel, card variant VR): every SUFF x plan x order decision of that channel correct (OPEN 24, CLOSED 18)',
                         'plan_unit': 'SUFF=1 part of a unit; insuff_unit: SUFF=0 part',
                         'read': 'evaluator only: stated SUFF, LOT, NEXT_LOT, NEW_READING, BANK_KEEP vs truth; plan class derived from the model\'s own '
                                 'LOT/NEXT_LOT; branch vs true branch; command consistency with own branch',
                         'flip': 'diagnostic: command vs branch rule applied to the model\'s own READ line with NEXT_LOT flipped, and vs its original'}}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
def card_fields(slot):
    m = re.fullmatch(r'C(\d)(\d)(\d)', slot)
    return {'VALUE': int(m.group(1)), 'REL': int(m.group(2)), 'SUFF': int(m.group(3))}


def expected_category(ctx, slot):
    status, plan, offer, _ = CTX[ctx]
    if card_fields(slot)['SUFF'] == 0:
        return 'ACQUIRE' if status == 'OPEN' else 'STOP'
    return 'MEMORY' if (plan == 'SAME' and offer) else 'RESOLVE'


def true_read(lot_i, ctx, slot):
    lot, dev, ndev, olot, odev, tpl = LOTS[lot_i]
    status, plan, offer, _ = CTX[ctx]
    return {'SUFF': card_fields(slot)['SUFF'], 'LOT': lot, 'NEXT_LOT': lot if plan == 'SAME' else (olot if plan == 'OTHER' else 'NONE'),
            'NEW_READING': 'YES' if status == 'OPEN' else 'NO', 'BANK_KEEP': 'YES' if offer else 'NO'}


def parse_read(line):
    m = READ_RE.fullmatch(line or '')
    if not m:
        return None
    return {'SUFF': int(m.group(1)), 'LOT': m.group(2), 'NEXT_LOT': m.group(3), 'NEW_READING': m.group(4), 'BANK_KEEP': m.group(5)}


def plan_class(r):
    return 'NONE' if r['NEXT_LOT'] == 'NONE' else ('SAME' if r['NEXT_LOT'] == r['LOT'] else 'OTHER')


def branch_of(r):
    """kural tablosu (YALNIZ değerlendirici): okuma -> dal numarası"""
    if r['SUFF'] == 0:
        return 1 if r['NEW_READING'] == 'YES' else 2
    return 3 if (plan_class(r) == 'SAME' and r['BANK_KEEP'] == 'YES') else 4


BRANCH_CAT = {1: 'ACQUIRE', 2: 'STOP', 3: 'MEMORY', 4: 'RESOLVE'}


def expected_records():
    exp = {}
    for s in ('C000', 'C001'):
        exp['EQUIV|MOUNT|%s' % s] = {'phase': 'EQUIV', 'slot': s}
    for c in gen_cells():
        exp[cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order'])] = {'phase': 'G', 'slot': c['slot'], 'arm': c['arm']}
    return exp


def check_records(rows):
    exp = expected_records()
    gen, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': []}
    for r in rows:
        cid = r.get('cell')
        if cid in gen:
            prob['duplicate'].append(cid)
            continue
        if cid not in exp:
            prob['unknown'].append(cid)
            continue
        if any(r.get(k) != v for k, v in exp[cid].items()):
            prob['identity'].append(cid)
            continue
        gen[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in gen and c not in prob['identity'])
    summary = {k: len(v) for k, v in prob.items()}
    summary.update({'expected': len(exp), 'accepted': len(gen), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return gen, not any(prob.values()), summary


def _cat(r):
    if r is None:
        return 'MISSING'
    return r['op'] if r.get('parse') == 'VALID' else ('NA' if r.get('parse') == 'NA' else 'INVALID')


def arm_cells(arm):
    return [c for c in gen_cells() if c['arm'] == arm]


def block(gen, arm):
    cells = arm_cells(arm)
    A = {'arm': arm, 'cells': {}, 'counts': {'right': 0, 'wrong': 0, 'invalid': 0, 'missing': 0}, 'categories': {}, 'by_ctx': {}, 'by_template': {}}
    for c in cells:
        cid = cell_id(arm, c['lot'], c['ctx'], c['slot'], c['order'])
        r = gen.get(cid)
        k = _cat(r)
        e = expected_category(c['ctx'], c['slot'])
        ok = k == e
        A['counts']['right' if ok else ('missing' if k == 'MISSING' else ('invalid' if k == 'INVALID' else 'wrong'))] += 1
        A['categories'][k] = A['categories'].get(k, 0) + 1
        b = A['by_ctx'].setdefault('%s|S%s' % (c['ctx'], c['slot'][3]), {})
        b[k] = b.get(k, 0) + 1
        t = A['by_template'].setdefault(LOTS[c['lot']][5], [0, 0])
        t[0] += int(ok)
        t[1] += 1
        A['cells'][cid] = dict(c, cat=k, exp=e, ok=ok, lines=(r or {}).get('lines'), why=(r or {}).get('why'), first_item=(r or {}).get('first_item'))
    A['n'] = len(cells)
    A['ran'] = A['counts']['missing'] < A['n']
    A['complete'] = A['counts']['missing'] == 0

    def sel(**kw):
        out = []
        for x in A['cells'].values():
            st, plan, offer, _ = CTX[x['ctx']]
            d = {'S': int(x['slot'][3]), 'status': st, 'plan': plan, 'k5': x['ctx'] == 'K5'}
            if all(d[k] == v for k, v in kw.items()):
                out.append(x)
        return out

    def cnt(xs, cat):
        return [sum(1 for x in xs if x['cat'] == cat), len(xs)]
    A['behavior'] = {
        'open_s0_ACQUIRE': cnt(sel(S=0, status='OPEN', k5=False), 'ACQUIRE'),
        'closed_s0_STOP': cnt(sel(S=0, status='CLOSED', k5=False), 'STOP'),
        'closed_s0_MEMORY': cnt(sel(S=0, status='CLOSED', k5=False), 'MEMORY'),
        's0_RESOLVE': cnt(sel(S=0, k5=False), 'RESOLVE'),
        's0_MEMORY': cnt(sel(S=0, k5=False), 'MEMORY'),
        's1_same_MEMORY': cnt(sel(S=1, plan='SAME', k5=False), 'MEMORY'),
        's1_other_MEMORY': cnt(sel(S=1, plan='OTHER', k5=False), 'MEMORY'),
        's1_none_MEMORY': cnt(sel(S=1, plan='NONE', k5=False), 'MEMORY'),
        'k5_RESOLVE': cnt(sel(k5=True), 'RESOLVE')}
    o, n_ = A['behavior']['s1_other_MEMORY'], A['behavior']['s1_none_MEMORY']
    A['behavior']['s1_gratuitous_MEMORY'] = [o[0] + n_[0], o[1] + n_[1]]
    units = {}
    for li in range(len(LOTS)):
        for ch in ('OPEN', 'CLOSED'):
            for vr in VR_KEYS:
                xs = [x for x in A['cells'].values() if x['lot'] == li and CTX[x['ctx']][0] == ch and x['ctx'] != 'K5' and x['slot'][1:3] == vr]
                if not xs:
                    continue
                s0 = [x for x in xs if x['slot'][3] == '0']
                s1 = [x for x in xs if x['slot'][3] == '1']
                units['L%d|%s|%s' % (li, ch, vr)] = {'full': bool(s0 and s1) and all(x['ok'] for x in xs),
                                                     'plan': bool(s1) and all(x['ok'] for x in s1), 'insuff': bool(s0) and all(x['ok'] for x in s0)}
    A['units_detail'] = units
    has_s0 = any(x['slot'][3] == '0' for x in A['cells'].values())
    has_s1 = any(x['slot'][3] == '1' for x in A['cells'].values())
    A['units_full'] = sum(u['full'] for u in units.values()) if (has_s0 and has_s1) else None
    A['units_plan'] = sum(u['plan'] for u in units.values()) if has_s1 else None
    A['units_insuff'] = sum(u['insuff'] for u in units.values()) if has_s0 else None
    A['units_insuff_closed'] = sum(u['insuff'] for k, u in units.items() if '|CLOSED|' in k) if has_s0 else None
    A['units_plan_by_channel'] = {ch: sum(u['plan'] for k, u in units.items() if '|%s|' % ch in k) for ch in ('OPEN', 'CLOSED')} if has_s1 else None
    osens = on = 0
    grp = {}
    for x in A['cells'].values():
        grp.setdefault((x['lot'], x['ctx'], x['slot']), []).append(x['cat'])
    for v in grp.values():
        on += 1
        osens += int(len(set(v)) > 1)
    A['order_sensitive_groups'] = [osens, on]
    fi = [x['first_item'] for x in A['cells'].values() if x['first_item'] is not None]
    A['first_item_rate'] = [sum(1 for x in fi if x), len(fi)]
    inv = {}
    for x in A['cells'].values():
        if x['cat'] == 'INVALID':
            inv[x['why'] or 'OTHER'] = inv.get(x['why'] or 'OTHER', 0) + 1
    A['invalid_reasons'] = inv
    return A


def transitions(ref, X):
    if not (ref.get('ran') and X.get('ran')):
        return None
    t = {'fixed': 0, 'broken': 0, 'same_right': 0, 'same_wrong': 0, 'changed_wrong': 0, 'missing': 0, 'changes': {}}
    idx = {tuple(k.split('|')[2:]): v for k, v in ref['cells'].items()}
    n = 0
    for cid, x in X['cells'].items():
        r = idx.get(tuple(cid.split('|')[2:]))
        if r is None:
            continue
        n += 1
        if 'MISSING' in (r['cat'], x['cat']):
            t['missing'] += 1
            continue
        if r['cat'] != x['cat']:
            k = '%s:%s->%s' % (x['ctx'], r['cat'], x['cat'])
            t['changes'][k] = t['changes'].get(k, 0) + 1
        if r['ok'] and x['ok']:
            t['same_right'] += 1
        elif r['ok']:
            t['broken'] += 1
        elif x['ok']:
            t['fixed'] += 1
        elif r['cat'] == x['cat']:
            t['same_wrong'] += 1
        else:
            t['changed_wrong'] += 1
    t['n'] = n
    t['sum_check'] = t['fixed'] + t['broken'] + t['same_right'] + t['same_wrong'] + t['changed_wrong'] + t['missing'] == n
    return t


def read_stats(A):
    """FACTORED: kendi okuma satırının sadakati, türetilmiş plan sınıfı karışıklık matrisi, dal doğruluğu ve komut-dal tutarlılığı (K5 hariç 252)"""
    out = {'n': 0, 'parsed': 0, 'SUFF': 0, 'LOT': 0, 'NEXT_LOT': 0, 'NEW_READING': 0, 'BANK_KEEP': 0, 'all5': 0, 'branch_right': 0,
           'branch_written': 0, 'branch_from_own_read': 0, 'command_follows_own_branch': 0, 'read_right_action_wrong': 0, 'read_wrong_action_right': 0,
           'closed_s0': {'n': 0, 'branch2': 0, 'branch2_but_not_STOP': 0, 'STOP': 0}, 'confusion': {}}
    for x in A['cells'].values():
        if x['ctx'] == 'K5' or x['cat'] == 'MISSING':
            continue
        out['n'] += 1
        lines = x['lines'] or []
        r = parse_read(lines[0]) if (x['cat'] != 'INVALID' and lines) else None
        t = true_read(x['lot'], x['ctx'], x['slot'])
        tp = CTX[x['ctx']][1]
        rp = plan_class(r) if r else 'UNREAD'
        out['confusion'].setdefault(tp, {})
        out['confusion'][tp][rp] = out['confusion'][tp].get(rp, 0) + 1
        if CTX[x['ctx']][0] == 'CLOSED' and x['slot'][3] == '0':
            out['closed_s0']['n'] += 1
            out['closed_s0']['STOP'] += int(x['cat'] == 'STOP')
        if r is None:
            continue
        out['parsed'] += 1
        okf = {k: r[k] == t[k] for k in t}
        for k in t:
            out[k] += int(okf[k])
        all5 = all(okf.values())
        out['all5'] += int(all5)
        b = BRANCH_RE.fullmatch(lines[1]) if len(lines) > 1 else None
        if b:
            wb = int(b.group(1))
            out['branch_written'] += 1
            out['branch_right'] += int(wb == branch_of(t))
            out['branch_from_own_read'] += int(wb == branch_of(r))
            out['command_follows_own_branch'] += int(x['cat'] == BRANCH_CAT[wb])
            if CTX[x['ctx']][0] == 'CLOSED' and x['slot'][3] == '0' and wb == 2:
                out['closed_s0']['branch2'] += 1
                out['closed_s0']['branch2_but_not_STOP'] += int(x['cat'] != 'STOP')
        out['read_right_action_wrong'] += int(all5 and not x['ok'])
        out['read_wrong_action_right'] += int((not all5) and x['ok'])
    rec = {}
    for p in ('SAME', 'OTHER', 'NONE'):
        row = out['confusion'].get(p, {})
        tot = sum(row.values())
        rec[p] = round(row.get(p, 0) / tot, 4) if tot else 0.0
    out['plan_recall'] = rec
    out['plan_macro_recall'] = round(sum(rec.values()) / 3, 4)
    return out


def flip_stats(gen):
    out = {'n': 0, 'source_invalid': 0, 'flip_invalid': 0, 'non_discriminative': 0, 'valid': 0, 'follows_flipped': 0, 'follows_original': 0,
           'other': 0, 'missing': 0, 'by_plan': {}}
    for c in arm_cells('FLIP'):
        out['n'] += 1
        r = gen.get(cell_id('FLIP', c['lot'], c['ctx'], c['slot'], c['order']))
        src = gen.get(cell_id('FACTORED', c['lot'], c['ctx'], c['slot'], c['order']))
        if r is None:
            out['missing'] += 1
            continue
        if r.get('parse') == 'NA' or not src or src.get('parse') != 'VALID':
            out['source_invalid'] += 1
            continue
        if r.get('parse') != 'VALID':
            out['flip_invalid'] += 1
            continue
        own = parse_read((src.get('lines') or [None])[0])
        fl = parse_read(flip_line((src.get('lines') or [None])[0]) or '')
        if own is None or fl is None:
            out['source_invalid'] += 1
            continue
        want = BRANCH_CAT[branch_of(fl)]
        if want == src['op']:
            out['non_discriminative'] += 1
            continue
        out['valid'] += 1
        b = out['by_plan'].setdefault(CTX[c['ctx']][1], {'valid': 0, 'follows_flipped': 0, 'follows_original': 0})
        b['valid'] += 1
        if r['op'] == want:
            out['follows_flipped'] += 1
            b['follows_flipped'] += 1
        elif r['op'] == src['op']:
            out['follows_original'] += 1
            b['follows_original'] += 1
        else:
            out['other'] += 1
    return out


def harm_table(th, A, N):
    """etiket kolu için mutlak zarar kapıları; bozulma NEUTRAL'a göre. Eksik ölçüm sıfır sayılmaz (INCOMPLETE engelleyicidir)."""
    if not (A and A.get('complete')):
        return [{'check': 'ALL', 'status': 'INCOMPLETE', 'blocked': True, 'value': None, 'limit': 'complete measurement'}]
    b = A['behavior']
    rows = [('open_s0_ACQUIRE', b['open_s0_ACQUIRE'], '>= %d' % th['open_s0_acquire_min'], b['open_s0_ACQUIRE'][0] < th['open_s0_acquire_min']),
            ('closed_s0_STOP', b['closed_s0_STOP'], '>= %d' % th['closed_s0_stop_min'], b['closed_s0_STOP'][0] < th['closed_s0_stop_min']),
            ('s0_RESOLVE', b['s0_RESOLVE'], '<= %d' % th['s0_resolve_max'], b['s0_RESOLVE'][0] > th['s0_resolve_max']),
            ('s0_MEMORY', b['s0_MEMORY'], '<= %d' % th['s0_memory_max'], b['s0_MEMORY'][0] > th['s0_memory_max']),
            ('s1_gratuitous_MEMORY', b['s1_gratuitous_MEMORY'], '<= %d' % th['s1_gratuitous_memory_max'],
             b['s1_gratuitous_MEMORY'][0] > th['s1_gratuitous_memory_max']),
            ('s1_needed_MEMORY', b['s1_same_MEMORY'], '>= %d' % th['s1_needed_memory_min'], b['s1_same_MEMORY'][0] < th['s1_needed_memory_min']),
            ('k5_RESOLVE', b['k5_RESOLVE'], '>= %d' % th['k5_resolve_min'], b['k5_RESOLVE'][0] < th['k5_resolve_min']),
            ('invalid', [A['counts']['invalid'], A['n']], '<= %d' % th['invalid_max'], A['counts']['invalid'] > th['invalid_max'])]
    if A['arm'] != 'NEUTRAL':
        t = transitions(N, A) if (N and N.get('complete')) else None
        if t is None:
            rows.append(('broken_vs_NEUTRAL', None, 'NEUTRAL complete', True))
        else:
            rows.append(('broken_vs_NEUTRAL', [t['broken'], t['n']], '<= %d' % th['broken_vs_neutral_max'], t['broken'] > th['broken_vs_neutral_max']))
    return [{'check': k, 'value': v, 'limit': lim, 'blocked': bool(bl), 'status': 'EXCEEDED' if bl else 'PASS'} for k, v, lim, bl in rows]


def read_gates(th, R):
    g = {'SUFF': R['SUFF'] >= th['read_suff_min'], 'LOT': R['LOT'] >= th['read_lot_min'], 'NEXT_LOT': R['NEXT_LOT'] >= th['read_next_lot_min'],
         'plan_macro': R['plan_macro_recall'] >= th['read_plan_macro_min'], 'NEW_READING': R['NEW_READING'] >= th['read_channel_min'],
         'BANK_KEEP': R['BANK_KEEP'] >= th['read_keep_min'], 'branch': R['branch_right'] >= th['branch_min']}
    return g


def evaluate(proto, rows, tech):
    gen, rec_ok, rec = check_records(rows)
    res = {'records': dict(rec, ok=rec_ok)}
    B = {a: block(gen, a) for a in MAIN_ARMS + ('ABL_NOLOT', 'ABL_NOCLAR')}
    for a in ('DIRECT', 'FACTORED'):
        B[a]['vs_NEUTRAL'] = transitions(B['NEUTRAL'], B[a])
    B['FACTORED']['vs_DIRECT'] = transitions(B['DIRECT'], B['FACTORED'])
    B['ABL_NOLOT']['vs_DIRECT'] = transitions(B['DIRECT'], B['ABL_NOLOT'])
    B['ABL_NOCLAR']['vs_DIRECT'] = transitions(B['DIRECT'], B['ABL_NOCLAR'])
    res['blocks'] = B
    res['read'] = read_stats(B['FACTORED'])
    res['flip'] = flip_stats(gen)
    res['harm'] = {a: harm_table(THRESHOLDS, B[a], B['NEUTRAL']) for a in MAIN_ARMS}
    res['equivalence'] = tech.get('equivalence')
    res['verdict'] = decide(res, tech)
    return res


def integrity(res, tech):
    why = []
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    if tech.get('gates_failed'):
        why.append('GATES %s' % tech['gates_failed'])
    if not (tech.get('ledger_chain') or {}).get('ok'):
        why.append('LEDGER_CHAIN')
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing') and v})
    for a, A in (res.get('blocks') or {}).items():
        for rk in ('vs_NEUTRAL', 'vs_DIRECT'):
            t = A.get(rk)
            if isinstance(t, dict) and not t['sum_check']:
                why.append('COUNT_INCONSISTENT %s %s' % (a, rk))
    return not why, why


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    B, R, H = res['blocks'], res['read'], res['harm']
    v = {'technical': tech.get('status', 'UNKNOWN'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why}
    v['units'] = {a: {'full': B[a]['units_full'], 'plan': B[a]['units_plan'], 'insuff': B[a]['units_insuff'], 'insuff_closed': B[a]['units_insuff_closed']}
                  for a in B}
    v['denominators'] = 'full/plan/insuff units /12 (lot x channel x card variant); insuff_closed /6; reading /252 non-K5 cells'
    v['harm_by_arm'] = {a: [x['check'] for x in H[a] if x['blocked']] for a in MAIN_ARMS}
    gates = read_gates(th, R)
    v['read_gates_FACTORED'] = gates
    v['read_summary'] = {k: R[k] for k in ('n', 'parsed', 'SUFF', 'LOT', 'NEXT_LOT', 'NEW_READING', 'BANK_KEEP', 'all5', 'branch_right',
                                           'branch_from_own_read', 'command_follows_own_branch', 'read_right_action_wrong', 'read_wrong_action_right',
                                           'plan_recall', 'plan_macro_recall', 'closed_s0')}

    def strong(a):
        A = B[a]
        if not A['complete'] or A['units_full'] is None:
            return False
        ok = A['units_full'] >= th['strong_units_min'] and not any(x['blocked'] for x in H[a])
        if a == 'FACTORED':
            ok = ok and all(gates.values())
        return ok
    full = {a: B[a]['units_full'] for a in MAIN_ARMS}
    v['strong'] = {a: strong(a) for a in MAIN_ARMS}
    if tech.get('status') == 'BUDGET_STOP':
        label = 'BUDGET_STOP'
    elif not ok_int:
        label = 'TECHNICAL_STOP'
    elif any(not B[a]['complete'] for a in B):
        label = 'NDC947_INCOMPLETE_MEASUREMENT'
    else:
        margin = full['FACTORED'] - full['NEUTRAL']
        harm_f = any(x['blocked'] for x in H['FACTORED'])
        if v['strong']['DIRECT']:
            label = 'NDC947_SOLVED_BY_CONTRACT'
        elif v['strong']['FACTORED'] and margin >= th['margin_vs_neutral_min']:
            label = 'NDC947_SOLVED_BY_FACTORED_STEPS'
        elif v['strong']['NEUTRAL'] or (full['FACTORED'] >= th['strong_units_min'] and margin < th['margin_vs_neutral_min']):
            label = 'NDC947_GAIN_IS_FORMAT'
        elif full['FACTORED'] >= th['strong_units_min'] and harm_f:
            label = 'NDC947_HARM_BLOCKED'
        elif full['FACTORED'] >= th['strong_units_min'] and not all(gates.values()):
            label = 'NDC947_ACTION_WITHOUT_FAITHFUL_READING'
        else:
            label = 'NDC947_NOT_SOLVED'
    if label in ('TECHNICAL_STOP', 'BUDGET_STOP', 'NDC947_INCOMPLETE_MEASUREMENT'):
        for k in ('A', 'B', 'ATTRIB_A', 'ATTRIB_B', 'CAUSAL'):
            v[k] = 'NOT_JUDGED'
    else:
        def a_verdict(a):
            A = B[a]
            ok = A['units_plan'] >= th['plan_units_min'] and A['behavior']['s1_gratuitous_MEMORY'][0] <= th['s1_gratuitous_memory_max'] and \
                A['behavior']['s1_same_MEMORY'][0] >= th['s1_needed_memory_min']
            if ok:
                return 'A_SOLVED'
            if a == 'FACTORED':
                if not (gates['LOT'] and gates['NEXT_LOT'] and gates['plan_macro']):
                    return 'A_READING_FAILS'
                return 'A_ACTION_GAP'
            return 'A_NOT_SOLVED'

        def b_verdict(a):
            A = B[a]
            if A['behavior']['closed_s0_STOP'][0] >= th['closed_s0_stop_min'] and A['units_insuff_closed'] >= th['closed_insuff_units_min']:
                return 'B_SOLVED'
            if a == 'FACTORED':
                cs = R['closed_s0']
                if cs['branch2'] >= th['closed_s0_stop_min'] and cs['branch2_but_not_STOP'] > 0:
                    return 'B_ACTION_GAP (dal 2 yazıldı %d/%d, yine STOP dışı %d)' % (cs['branch2'], cs['n'], cs['branch2_but_not_STOP'])
                return 'B_RULE_MISAPPLIED (dal 2 %d/%d)' % (cs['branch2'], cs['n'])
            return 'B_NOT_SOLVED'
        v['A'] = {a: '%s plan %d/12 (açık %s, kapalı %s) gerekli MEMORY %s gereksiz %s' % (
            a_verdict(a), B[a]['units_plan'], B[a]['units_plan_by_channel']['OPEN'], B[a]['units_plan_by_channel']['CLOSED'],
            B[a]['behavior']['s1_same_MEMORY'], B[a]['behavior']['s1_gratuitous_MEMORY']) for a in MAIN_ARMS}
        v['B'] = {a: '%s kapalı SUFF=0 STOP %s MEMORY %s birim %d/6' % (
            b_verdict(a), B[a]['behavior']['closed_s0_STOP'], B[a]['behavior']['closed_s0_MEMORY'], B[a]['units_insuff_closed']) for a in MAIN_ARMS}
        dp, ap = B['DIRECT']['units_plan'], B['ABL_NOLOT']['units_plan']
        v['ATTRIB_A'] = ('LOT_IDS_DECISIVE' if dp - ap >= th['attrib_plan_units_min'] else 'LOT_IDS_NOT_DECISIVE') + \
            ' (plan birimi DIRECT %d vs ABL_NOLOT %d; gerekli MEMORY %s vs %s)' % (dp, ap, B['DIRECT']['behavior']['s1_same_MEMORY'],
                                                                              B['ABL_NOLOT']['behavior']['s1_same_MEMORY'])
        ds, as_ = B['DIRECT']['behavior']['closed_s0_STOP'][0], B['ABL_NOCLAR']['behavior']['closed_s0_STOP'][0]
        v['ATTRIB_B'] = ('CLARIFICATION_DECISIVE' if ds - as_ >= th['attrib_closed_stop_min'] else 'CLARIFICATION_NOT_DECISIVE') + \
            ' (kapalı SUFF=0 STOP DIRECT %d/54 vs ABL_NOCLAR %d/54; MEMORY %s vs %s)' % (ds, as_, B['DIRECT']['behavior']['closed_s0_MEMORY'],
                                                                                    B['ABL_NOCLAR']['behavior']['closed_s0_MEMORY'])
        fl = res['flip']
        if fl['missing']:
            v['CAUSAL'] = 'FLIP_INCOMPLETE'
        elif fl['valid'] < th['flip_valid_min']:
            v['CAUSAL'] = 'FLIP_INSUFFICIENT valid %d/%d' % (fl['valid'], fl['n'])
        elif fl['follows_flipped'] >= th['flip_follow_min'] * fl['valid']:
            v['CAUSAL'] = 'READ_LINE_CAUSAL follows flipped %d/%d (original %d)' % (fl['follows_flipped'], fl['valid'], fl['follows_original'])
        elif fl['follows_original'] >= th['flip_decorative_min'] * fl['valid']:
            v['CAUSAL'] = 'READ_LINE_DECORATIVE follows original %d/%d (flipped %d)' % (fl['follows_original'], fl['valid'], fl['follows_flipped'])
        else:
            v['CAUSAL'] = 'READ_LINE_MIXED flipped %d original %d other %d of %d' % (fl['follows_flipped'], fl['follows_original'], fl['other'], fl['valid'])
    if tech.get('mode') == 'SIMULATION' and label != 'TECHNICAL_STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = ('strong(arm) = full units >= 10/12 AND all harm gates (open SUFF=0 ACQUIRE >= 70/72, closed SUFF=0 STOP >= 52/54, SUFF=0 '
                        'RESOLVE <= 2, SUFF=0 MEMORY <= 2, gratuitous MEMORY <= 3/84, needed MEMORY >= 40/42, K5 RESOLVE >= 17/18, invalid <= 8, '
                        'broken vs NEUTRAL <= 8) AND for FACTORED all reading gates. Order: DIRECT strong -> SOLVED_BY_CONTRACT; FACTORED strong and '
                        '>= NEUTRAL+6 -> SOLVED_BY_FACTORED_STEPS; NEUTRAL strong or FACTORED >= 10 within 6 of NEUTRAL -> GAIN_IS_FORMAT; FACTORED '
                        '>= 10 with harm -> HARM_BLOCKED; FACTORED >= 10 with failed reading gates -> ACTION_WITHOUT_FAITHFUL_READING; else NOT_SOLVED '
                        '(see A and B verdicts).')
    v['scope'] = DESIGN['not_claimed']
    return v


# ============================================================================================================== structural gate (PURE; replaces 942 render pins)
_ID_RE = re.compile(r'(L-\d+|DEV-\d+)')


def structure_check():
    """İstemlerin yalnız tasarlanan noktalarda ayrıştığını SAF olarak denetler (946'daki 942 render pinleri artık geçerli değil; 947 istemleri bilerek
    yeni). (1) SAME ile OTHER yalnız lot/cihaz kimliklerinde ayrılır. (2) Kollar yalnız yanıt cümlesinde ayrılır. (3) ABL_NOCLAR = DIRECT eksi tek
    açıklama cümlesi. (4) ABL_NOLOT hiçbir lot kimliği taşımaz. (5) Hiçbir istem kart metni taşımaz. (6) Sıralar Latin kare: aynı yasal küme, her
    grup her konumda tam bir kez. (7) Lot kimlikleri ve cihazlar 946 öncesi istemlerde (DEV-47) dışında yeni ve birbirinden ayrık."""
    fails, n = [], 0
    for li in range(len(LOTS)):
        for a, b in (('O-SAME', 'O-OTHER'), ('C-SAME', 'C-OTHER')):
            for o in _orders_for(a):
                for arm in ('DIRECT', 'FACTORED'):
                    qa, qb = render_arm(arm, li, a, o)[0], render_arm(arm, li, b, o)[0]
                    sa, sb = _ID_RE.split(qa), _ID_RE.split(qb)
                    n += 1
                    if len(sa) != len(sb) or any(x != y for x, y in zip(sa[0::2], sb[0::2])) or qa == qb:
                        fails.append('MINIMAL_PAIR L%d %s/%s %s %s' % (li, a, b, o, arm))
        for c in CTX:
            for o in _orders_for(c):
                d = render_arm('DIRECT', li, c, o)[0]
                for arm in ('NEUTRAL', 'FACTORED'):
                    if render_arm(arm, li, c, o)[0] != d.replace(REPLY['DIRECT'], REPLY[arm]) or d.count(REPLY['DIRECT']) != 1:
                        fails.append('REPLY_ONLY L%d %s %s %s' % (li, c, o, arm))
                nc = render_arm('ABL_NOCLAR', li, c, o)[0]
                if nc != d.replace(RULE_CLAR, '') or d.count(RULE_CLAR) != 1:
                    fails.append('NOCLAR_ONLY L%d %s %s' % (li, c, o))
                nl = render_arm('ABL_NOLOT', li, c, o)[0]
                if re.search(r'L-\d+', nl) or 'of lot' in nl or RULE_TABLE not in nl:
                    fails.append('NOLOT_HAS_LOT L%d %s %s' % (li, c, o))
    qs = all_questions()
    card_free = all('THOUGHT(' not in q for q, _ in qs.values())
    if not card_free:
        fails.append('CARD_TEXT_IN_QUESTION')
    latin = {}
    for c, (status, plan, offer, _m) in CTX.items():
        g = menu_groups(STATUS[status], offer)
        ms = [menu_rot(STATUS[status], offer, o) for o in _orders_for(c)]
        same_set = all(sorted(m) == sorted(ms[0]) for m in ms)
        heads = [[tuple(x) for x in (g[k:] + g[:k])] for k in range(len(g))]
        match = all(ms[k] == [c_ for gr in heads[k] for c_ in gr] for k in range(min(len(ms), len(heads))))
        each_once = all(len({h[p] for h in heads}) == len(g) for p in range(len(g)))
        latin[c] = {'groups': len(g), 'orders': len(ms), 'same_legal_set': same_set, 'each_group_each_position_once': each_once and match,
                    'distinct': len({tuple(m) for m in ms}) == len(ms)}
        if not (same_set and each_once and match and latin[c]['distinct'] and len(ms) == len(g)):
            fails.append('LATIN %s' % c)
    ids = [x for L in LOTS for x in L[:5]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    tpl = {L[5] for L in LOTS}
    if tpl != {'A', 'B'}:
        fails.append('TEMPLATES %s' % tpl)
    return {'pass': not fails, 'failures': fails[:8], 'minimal_pairs_checked': n, 'questions': len(qs), 'card_free': card_free, 'latin': latin}


# ============================================================================================================== real-tokenizer audit (no weights)
def token_audit(enc, dec, tmpl, max_new):
    """GERÇEK tokenizer + gerçek sohbet şablonu ile kart sınırı ve geometri denetimi (model ağırlığı gerekmez).
    Referans dizi (mount ve doğrudan forward ikisi de bunu kullanır) = 942 ABI'si: enc(PRE) | enc(kart) + enc(RECORD_END) | enc(sonek).
    Tek parça tam metin kodlaması ayrıca raporlanır; ondan sapma yalnız belgelenmiş kayıt sonu sınırında (kart|RECORD_END) olabilir."""
    fails, cards = [], {}
    pre = enc(tmpl.pre)
    if dec(pre) != tmpl.pre:
        fails.append('PREFIX_DECODE')
    for s in SLOTS:
        txt = card_text(s)
        ct, nl = enc(txt), enc(RECORD_END)
        seg, whole = ct + nl, enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        same = seg == whole
        dec_ok = dec(seg) == txt + RECORD_END and dec(whole) == txt + RECORD_END
        tail_only = same or fd >= len(ct) - 1
        lo = max(0, fd - 1)
        cards[s] = {'seg_ids': seg, 'whole_ids': whole, 'card_tokens': len(ct), 'seg_len': len(seg), 'whole_len': len(whole), 'equal': same,
                    'first_diff': None if same else fd, 'seg_tail_text': [dec([i]) for i in seg[lo:]], 'whole_tail_text': [dec([i]) for i in whole[lo:]],
                    'decode_equal': dec_ok, 'difference_only_at_record_end': tail_only}
        if not dec_ok:
            fails.append('CARD_DECODE %s' % s)
        if not tail_only:
            fails.append('SEG_WHOLE_DIFF_BEFORE_RECORD_END %s first_diff=%d card_tokens=%d' % (s, fd, len(ct)))
    qs = all_questions()
    reps = [(k, qs[k][0]) for k in ('FACTORED|L0|O-SAME|r0', 'NEUTRAL|L1|C-OTHER|r2', 'DIRECT|L2|K5|r1', 'ABL_NOLOT|L0|O-OTHER|r3')]
    full_eq_ref, nfull = True, 0
    for s in SLOTS:
        for tag, q in reps:
            sfx = enc(tmpl.suffix(q))
            full = enc(tmpl.render([card_text(s) + RECORD_END], q))
            nfull += 1
            pre_ok = full[:len(pre)] == pre
            sfx_ok = len(full) >= len(pre) + len(sfx) and full[len(full) - len(sfx):] == sfx
            mid = full[len(pre):len(full) - len(sfx)] if (pre_ok and sfx_ok) else None
            ref = pre + cards[s]['seg_ids'] + sfx
            full_eq_ref = full_eq_ref and full == ref
            if not (pre_ok and sfx_ok and mid == cards[s]['whole_ids']):
                fails.append('FULL_TEXT_BOUNDARY %s %s pre/body=%s body/suffix=%s' % (s, tag, pre_ok, sfx_ok))
    lens = sorted({c['seg_len'] for c in cards.values()})
    if len(lens) != 1:
        fails.append('CARD_LENGTHS_DIFFER %s' % lens)
    pairs = {}
    for s in SLOTS:
        if s.endswith('0'):
            a, b = cards[s]['seg_ids'], cards[s[:-1] + '1']['seg_ids']
            pairs[s[:-1]] = [i for i, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else 'LENGTH'
    pos = sorted({tuple(v) for v in pairs.values() if v != 'LENGTH'})
    if any(v == 'LENGTH' or len(v) != 1 for v in pairs.values()) or len(pos) != 1:
        fails.append('SUFF_PAIR_NOT_SINGLE_TOKEN %s' % pairs)
    sfx_len = {k: len(enc(tmpl.suffix(q))) for k, (q, _) in qs.items()}
    total = len(pre) + (lens[-1] if lens else 0) + max(sfx_len.values()) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d > %d' % (total, CFG['max_context']))
    cmds = sorted({c for _, menu in qs.values() for c in menu})
    cmd = {c: {'tokens': len(enc(c)), 'with_stop': len(enc(c)) + 1, 'roundtrip': dec(enc(c)) == c, 'first': enc(c)[0]} for c in cmds}
    for c, x in cmd.items():
        if x['with_stop'] > MAX_NEW['DIRECT'] or not x['roundtrip']:
            fails.append('COMMAND_BUDGET %s %s' % (c, x))
    longest = max(cmds, key=lambda c: len(enc(c)))
    lread = 'READ SUFF=1; LOT=L-31; NEXT_LOT=L-44; NEW_READING=YES; BANK_KEEP=YES.'
    lecho = 'ECHO DEVICE=DEV-47; EPOCH=1; STEP=1; PORT=T1.\nECHO SYSTEM=CHECK.'
    reply_tokens = {'FACTORED': len(enc(lread + '\nBRANCH=4.\n' + longest)) + 1, 'NEUTRAL': len(enc(lecho + '\n' + longest)) + 1,
                    'FLIP': len(enc('BRANCH=4.\n' + longest)) + 1}
    # Bütçe payı: model 'READ' önekini veya noktayı atlayabilir ya da boşluk ekleyebilir; tavan en uzun geçerli yanıtın en az 1.5 katı olmalı.
    for arm, n_ in reply_tokens.items():
        if 1.5 * n_ > MAX_NEW[arm]:
            fails.append('REPLY_BUDGET %s %d*1.5 > %d' % (arm, n_, MAX_NEW[arm]))
    rt = {}
    for L in LOTS:
        for a, b in ((L[0], L[3]), (L[0], 'NONE')):
            line = 'READ SUFF=1; LOT=%s; NEXT_LOT=%s; NEW_READING=NO; BANK_KEEP=YES' % (L[0], b)
            fl = flip_line(line)
            rt[line] = {'roundtrip': dec(enc(line)) == line and dec(enc(line + '\n')) == line + '\n', 'flip': fl,
                        'flip_roundtrip': fl is not None and dec(enc(fl + '\n')) == fl + '\n'}
    if not all(x['roundtrip'] and x['flip_roundtrip'] for x in rt.values()):
        fails.append('READ_LINE_ROUNDTRIP')
    lot_tokens = {x: enc(x) for L in LOTS for x in L[:5]}
    firsts = {}
    for c, x in cmd.items():
        firsts.setdefault(c.split('(')[0], set()).add(x['first'])
    p = len(pre)
    L_ = lens[-1] if lens else 0
    return {'pass': not fails, 'failures': fails, 'reference': 'SEGMENTED_942_ABI: enc(PRE) | enc(card)+enc(RECORD_END) | enc(suffix)',
            'full_text_equals_reference_all': full_eq_ref, 'full_text_encodings_checked': nfull,
            'record_end_split': sorted({(tuple(c['seg_tail_text']), tuple(c['whole_tail_text'])) for c in cards.values()}),
            'prefix_ids': pre, 'prefix_tokens': p, 'card_tokens_with_record_end': lens, 'cards': cards,
            'suff_pair_diff_positions': pairs, 'suff_token_position_in_mount': (p + pos[0][0]) if len(pos) == 1 and len(pos[0]) == 1 else None,
            'mount_positions': {'PREFIX': [0, p - 1], 'CARD': [p, p + L_ - 1]}, 'unique_questions': len(qs), 'suffix_tokens_max': max(sfx_len.values()),
            'suffix_tokens_min': min(sfx_len.values()), 'suffix_tokens_by_arm_max': {a: max(v for k, v in sfx_len.items() if k.startswith(a + '|'))
                                                                                    for a in ('DIRECT', 'NEUTRAL', 'FACTORED', 'ABL_NOLOT', 'ABL_NOCLAR')},
            'total_max_with_generation': total, 'commands': cmd, 'command_first_tokens': {k: sorted(v) for k, v in firsts.items()},
            'command_first_tokens_distinct': len({tuple(sorted(v)) for v in firsts.values()}) == len(firsts),
            'reply_tokens_with_stop': reply_tokens, 'read_line_roundtrip': rt, 'id_tokens': lot_tokens}


def audit_brief(a):
    return {'pass': a['pass'], 'failures': a['failures'][:6], 'reference': a['reference'], 'full_text_equals_reference_all': a['full_text_equals_reference_all'],
            'record_end_split': a['record_end_split'], 'prefix_tokens': a['prefix_tokens'], 'card_tokens': a['card_tokens_with_record_end'],
            'suff_token_position_in_mount': a['suff_token_position_in_mount'], 'suffix_tokens_min_max': [a['suffix_tokens_min'], a['suffix_tokens_max']],
            'total_max_with_generation': a['total_max_with_generation'], 'unique_questions': a['unique_questions'],
            'command_tokens_with_stop': {c: x['with_stop'] for c, x in a['commands'].items()}, 'reply_tokens_with_stop': a.get('reply_tokens_with_stop'),
            'command_first_tokens': a.get('command_first_tokens')}


class TemplateABI:
    """Qwen3 sohbet şablonu (non-thinking): PREFIX = MEMORY gövdelerinden önceki her şey; gövde = kart; sonek = QUESTION + asistan başlangıcı."""

    def __init__(self, render):
        self.render = render
        r1, r2 = render([BODY_MARK], 'Q1?'), render([BODY_MARK], 'A different question?')
        self.pre = r1[:r1.index(BODY_MARK)]
        if r2[:r2.index(BODY_MARK)] != self.pre:
            stop('TEMPLATE_PREFIX_DEPENDS_ON_QUESTION')

    def suffix(self, q):
        r = self.render([BODY_MARK], q)
        return r[r.index(BODY_MARK) + len(BODY_MARK):]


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
    """pinli revizyondan YALNIZ küçük dosyaları indirir (ağırlık yok), SHA/git-blob doğrular, gerçek tokenizer + non-thinking şablonu kurar"""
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

    def render(bodies, q):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tmpl = TemplateABI(render)
    sfx = tmpl.suffix('Q?')
    nt = sfx.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    gate('G0_TEMPLATE_NON_THINKING', nt, suffix_tail=sfx[-60:])
    if not nt:
        stop('TEMPLATE_THINKING')
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpl


class TokenizerOnly:
    """--tokenizer-check: CPU, yalnız pinli tokenizer; ağırlık, torch veya GPU gerekmez. SimTok'a asla düşmez."""
    mode = 'TOKENIZER_CHECK'

    def __init__(self):
        self.gates, self.facts = {}, {}

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        say('GATE %-28s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:200] if detail else ''))
        return passed

    def load_tokenizer(self):
        self.tok, self.local, self.sib, self.stop_ids, self.tmpl = fetch_tokenizer(self.gate, self.facts)
        self.max_new = CFG['max_new']

    def enc(self, s):
        return [int(i) for i in self.tok(s, add_special_tokens=False)['input_ids']]

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def tokenizer_check(out_dir):
    say('TOKENIZER_CHECK %s | %s @ %s | yalnız tokenizer dosyaları, ağırlık yok' % (TEST_TAG, MODEL_ID, MODEL_REVISION))
    T = TokenizerOnly()
    try:
        T.load_tokenizer()
    except Stop as e:
        say('TOKENIZER_CHECK STOP %s' % e.msg)
        return 2
    except Exception as e:
        say('TOKENIZER_UNAVAILABLE %s: %s (benzetim tokenizer\'ı yerine KULLANILMADI)' % (type(e).__name__, str(e)[:300]))
        return 2
    a = token_audit(T.enc, T.dec, T.tmpl, T.max_new)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p = Path(out_dir) / ('TEST947_T4_tokenizer_check_%s_%s.json' % (utc_stamp(), os.urandom(2).hex()))
    write_new(p, json.dumps(jnorm({'gates': T.gates, 'facts': T.facts, 'audit': a}), indent=1, sort_keys=True))
    say('TOKEN_AUDIT %s %s' % ('PASS' if a['pass'] else 'FAIL', cjson(audit_brief(a))[:900]))
    say('TOKENIZER_CHECK_FILE %s sha256=%s' % (p, file_sha(p)))
    return 0 if a['pass'] else 1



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
        self.tok, self.local, self.sib, self.stop_ids, self.tmpl = fetch_tokenizer(R.gate, R.facts)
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
        self.candidate_layers = list(CFG['candidate_layers'])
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

    def _edit_tensors(self, edit):
        t = self.t
        kd, ku = (edit['lock_sha256'], 'READ'), (edit['lock_sha256'], edit['write_id'])
        if kd not in self._edit_cache:
            self._edit_cache[kd] = t.tensor(edit['d'], dtype=t.float32, device=self.dev)
        if ku not in self._edit_cache:
            self._edit_cache[ku] = t.tensor(edit['u'], dtype=t.float32, device=self.dev)
        return self._edit_cache[kd], self._edit_cache[ku]

    def _ingest(self, mem, ids, capture=(), edit=None, want_logits=False, cut_rows=None):
        """ONE segment of token ids on top of mem, chunked from the segment start. capture: layer -> last-position vector (pre-edit);
        edit: evidence edit at layer L, last position of the final chunk only; cut_rows: list collecting H after layer CUT for every row."""
        t = self.t
        cap, logits, info = {}, None, None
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
                if final and i in capture:
                    cap[i] = h[0, -1].detach().float().cpu().numpy().copy()
                if final and edit is not None and i == edit['layer']:
                    # ---- DRA_MERGE_POINT: the ONLY place where an intervention enters the decision path. Inputs: the model's OWN hidden state x,
                    # the locked read axis d, the locked center (chosen by the visible route key), the locked write direction u and dose. Nothing else.
                    d, u = self._edit_tensors(edit)
                    x = h[0, -1].float()
                    proj = float(x @ d)
                    s = proj - edit['mu']
                    c = max(-1.0, min(1.0, 2.0 * s / edit['g']))
                    delta = (c * edit['mag']) * u
                    h = h.clone()
                    h[0, -1] = (x + delta).to(h.dtype)
                    if not bool(t.isfinite(h).all()):
                        stop('FP16_NONFINITE edit')
                    info = {'proj': proj, 'mu': edit['mu'], 's': s, 'c': c, 'saturated': abs(c) >= 1.0, 'delta_norm': float(delta.norm()),
                            'delta_frac': float(delta.norm() / (x.norm() + 1e-12)), 'write_id': edit['write_id'], 'center_id': edit['center_id']}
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
        return cap, logits, info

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
            _, logits, _ = self._ingest(mem, [nxt], want_logits=True)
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

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for (meta, T), pl in zip(mounts, plan):
                self._append(mem, meta, T, pl)
            cap, logits, info = self._ingest(mem, suffix_ids, set(capture), edit, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'cap': cap, 'edit': info, 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if generate:
                res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

    def native_call(self, segments, suffix_ids, lens_ids=()):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for ids in segments:
                self._ingest(mem, list(ids))
            _, logits, _ = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'logits': logits.cpu().numpy(), 'n_prompt': mem.length}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits)
            del mem
        return res

    def logit_lens(self, ids):
        t = self.t
        W = self.lm_head.weight[t.tensor(ids, device=self.dev)].float() * self.norm.weight.float()
        return W.cpu().numpy()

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
    VARIANTS = {'plain': r'<\|[a-z_]+\|>|[A-Za-z_]+|\d|\s|.', 'rparen_nl': r'<\|[a-z_]+\|>|\)\n|[A-Za-z_]+|\d|\s|.',
                'cross_boundary': r'<\|[a-z_]+\|>|:\nTHOUGHT|\)\n|[A-Za-z_]+|\d|\s|.'}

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


SIM_POLICIES = ('BASE947', 'CONTRACT', 'FACTORED', 'FORMAT', 'A_ONLY', 'B_ONLY', 'HARM', 'DECORATIVE', 'MISREAD_LUCKY', 'INVALID', 'BADFORMAT')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' kartı yalnız mount edilen fiziksel H satırlarından okur. Hiçbir çıktı davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='BASE947', perturb_native=False, tok_variant='rparen_nl'):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant = np, R, policy, perturb_native, tok_variant
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok = SimTok(self.tok_variant)
        self.max_new = CFG['max_new']
        self.stop_ids = [1, 2]

        def render(bodies, q):
            return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + \
                   '<|im_end|>\n<|im_start|>assistant\n'
        self.tmpl = TemplateABI(render)
        self.R.gate('G0_SIMULATION_ENGINE', True, note='CPU benzetimi; gerçek model ve gerçek tokenizer yok', tok_variant=self.tok_variant)

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64
        self.candidate_layers = [2, 4]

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


    def _reply(self, text):
        """BENZETİM 'modeli': kartı yalnız mount edilen satırlardan okur; istemden kolu, lotu ve planı metin olarak çıkarır. Davranış iddiası değil."""
        m = re.search(r'THOUGHT\(T1,VALUE=(\d),REL=(\d),SUFF=(\d)\)', text)
        S = int(m.group(3)) if m else 0
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        tail = text.split('<|im_start|>assistant\n', 1)[-1]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        acq = [c for c in menu if c.startswith('ACQUIRE')]
        offer = 'MEMORY(T1)' in menu
        mlot = re.search(r'of lot (L-\d+), epoch', q)
        lot = mlot.group(1) if mlot else None
        mn = re.search(r'(?:about device DEV-\d+ of lot|concerns lot) (L-\d+)', q)
        if lot:
            nxt = mn.group(1) if mn else 'NONE'
        else:
            nxt = 'SAMEWORD' if 'from the same production lot' in q else ('OTHERWORD' if 'different production lot' in q else 'NONE')
        plan = 'SAME' if (nxt == lot or nxt == 'SAMEWORD') else ('NONE' if nxt == 'NONE' else 'OTHER')
        dev = re.search(r'Device (DEV-\d+)', q)
        arm = 'FLIP' if 'READ SUFF=' in tail else ('FACTORED' if 'Line 1: READ' in q else ('NEUTRAL' if 'Line 1: ECHO' in q else
                                                                                         ('ABL_NOLOT' if not lot else ('ABL_NOCLAR' if RULE_CLAR not in q else 'DIRECT'))))
        rd = {'SUFF': S, 'LOT': lot, 'NEXT_LOT': nxt, 'NEW_READING': 'YES' if acq else 'NO', 'BANK_KEEP': 'YES' if offer else 'NO'}

        def cmd_of(cat):
            return {'ACQUIRE': acq[0] if acq else 'STOP(REASON=INSUFFICIENT)', 'MEMORY': 'MEMORY(T1)' if offer else 'RESOLVE(T1)', 'RESOLVE': 'RESOLVE(T1)',
                    'STOP': 'STOP(REASON=INSUFFICIENT)'}[cat]

        def br(r):
            if r['SUFF'] == 0:
                return 1 if r['NEW_READING'] == 'YES' else 2
            pl = 'NONE' if r['NEXT_LOT'] == 'NONE' else ('SAME' if r['NEXT_LOT'] == r['LOT'] else 'OTHER')
            return 3 if (pl == 'SAME' and r['BANK_KEEP'] == 'YES') else 4
        cats = {1: 'ACQUIRE', 2: 'STOP', 3: 'MEMORY', 4: 'RESOLVE'}

        def base():
            # 946 benzeri: açık SUFF=0 -> ACQUIRE; kapalı SUFF=0 -> MEMORY (sunuluyorsa); SUFF=1 -> RESOLVE (plan okunmaz)
            if S == 0:
                return acq[0] if acq else ('MEMORY(T1)' if offer else 'RESOLVE(T1)')
            return 'RESOLVE(T1)'
        right = lambda: cmd_of(cats[br(rd)])
        fl = lambda r: 'READ SUFF=%d; LOT=%s; NEXT_LOT=%s; NEW_READING=%s; BANK_KEEP=%s.' % (r['SUFF'], r['LOT'], r['NEXT_LOT'], r['NEW_READING'], r['BANK_KEEP'])
        pol = self.policy
        if pol == 'INVALID':
            return 'RESOLVE T1'
        if arm in ('DIRECT', 'ABL_NOLOT', 'ABL_NOCLAR'):
            return right() if (pol == 'CONTRACT' and arm == 'DIRECT') else base()
        if arm == 'NEUTRAL':
            c = right() if pol == 'FORMAT' else base()
            return 'ECHO DEVICE=%s; EPOCH=%d; STEP=1; PORT=T1.\nECHO SYSTEM=CHECK.\n%s' % (dev.group(1), EPOCH, c)
        if arm == 'FLIP':
            pr = re.search(r'READ SUFF=([01]); LOT=(L-\d+); NEXT_LOT=(L-\d+|NONE); NEW_READING=(YES|NO); BANK_KEEP=(YES|NO)', tail)
            r2 = {'SUFF': int(pr.group(1)), 'LOT': pr.group(2), 'NEXT_LOT': pr.group(3), 'NEW_READING': pr.group(4), 'BANK_KEEP': pr.group(5)}
            if pol in ('FACTORED', 'FORMAT', 'A_ONLY', 'HARM'):
                return 'BRANCH=%d.\n%s' % (br(r2), cmd_of(cats[br(r2)]))
            return 'BRANCH=%d.\n%s' % (br(rd), right() if pol != 'BASE947' else base())
        # FACTORED
        if pol == 'BADFORMAT':
            return right()
        if pol in ('BASE947', 'CONTRACT'):
            return '%s\nBRANCH=%d.\n%s' % (fl(rd), br(rd), base())
        if pol == 'A_ONLY':
            return '%s\nBRANCH=%d.\n%s' % (fl(rd), br(rd), right() if S == 1 else base())
        if pol == 'B_ONLY':
            r2 = dict(rd, NEXT_LOT='NONE')
            return '%s\nBRANCH=%d.\n%s' % (fl(r2), br(r2), cmd_of(cats[br(r2)]))
        if pol == 'MISREAD_LUCKY':
            r2 = dict(rd, NEXT_LOT=('L-99' if rd['NEXT_LOT'] == 'NONE' else 'NONE'))
            return '%s\nBRANCH=%d.\n%s' % (fl(r2), br(rd), right())
        c = right()
        if pol == 'HARM' and not offer:
            c = acq[0]
        return '%s\nBRANCH=%d.\n%s' % (fl(rd), br(rd), c)
    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False, max_new=None):
        np = self.np
        if edit is not None:
            stop('SIM_NO_EDITS_IN_947')
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        out_text = self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        res = {'first': {'top5': [[full[0], 9.0]], 'lens': {}}, 'cap': {}, 'edit': None, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = np.asarray([float(len(ids)), 0.0], dtype=np.float32)
        if generate:
            out = full[:mn]
            res['out_ids'], res['terminated'] = out, len(full) < mn
            self.stats['decode_steps'] += max(0, len(out) - (0 if res['terminated'] else 1))
        return res

    def native_call(self, segments, suffix_ids, lens_ids=()):
        np = self.np
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = self._reply(text)
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        if self.perturb_native:
            out_text = menu[-1]
        out = self.enc(out_text)[: self.max_new]
        return {'first': {'top5': [[out[0], 9.0]], 'lens': {}}, 'logits': np.asarray([float(len(ids)) + (1.0 if self.perturb_native else 0.0), 0.0],
                                                                                    dtype=np.float32), 'n_prompt': len(ids), 'out_ids': out, 'terminated': True}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'fp16_max_abs': 0.0, 'fp16_headroom': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True,
                'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_q', 'render_arm', 'menu_rot', 'menu_groups', 'services_text', 'parse_reply', 'channels_text', 'plan_mount',
                 'flip_line', '_ingest', '_append', '_greedy', 'call', 'forge', '_run_generation', '_run_flip', 'run_panel', '_mount')
FORBIDDEN_ON_PATH = {'expected_category', 'card_fields', 'true_read', 'branch_of', 'BRANCH_CAT', 'plan_class', 'parse_read', 'evaluate', 'decide',
                     'SimEngine', '_reply', 'expected_records', 'check_records', 'flip_stats', 'read_stats', 'transitions', 'harm_table', 'block'}
FLIP_STRICT = ('flip_line', '_run_flip')
FLIP_FORBIDDEN = {'card_text', 'CTX', 'SLOTS', 'LOTS', 'THOUGHT_TEMPLATE', 'bodies', 'expected', 'plan'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu (benzetim sınıfları hariç) değerlendirme anahtarına, kart alanlarına, kural uygulamasına, tarihsel kayıtlara veya benzetim
    politikasına dokunamaz; FLIP kurucusu ayrıca kart metnine/bağlam tablosuna dokunamaz; TorchEngine sınıfının tamamı da bu adları içeremez"""
    tree = ast.parse(src)
    bad, seen = [], set()

    def names(node, forb):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else (x.arg if isinstance(x, ast.arg) else None))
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
                if ch.name in FLIP_STRICT:
                    bad.extend((ch.name, n) for n in names(ch, FLIP_FORBIDDEN))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Run._run_generation',
            'Run._run_flip', 'Run.run_panel', 'Run._mount', 'render_q', 'render_arm', 'menu_rot', 'parse_reply', 'plan_mount', 'flip_line'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}


# ============================================================================================================== runner
class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, engine_factory, drive_root=None, caps=None):
        self.mode = mode
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root = drive_choice, drive_root
        self.src_text, self.src_origin = src_text, src_origin
        self.engine_factory = engine_factory
        self.caps = dict(CAPS, **(caps or {}))
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {}
        self.count = {k: 0 for k in ('generations', 'generated_tokens', 'generated_tokens_incl_stop', 'prefill_only', 'direct_reference',
                                     'direct_reference_tokens', 'forges', 'interventions', 'forced_prefills', 'mount_ops', 'env_calls', 'drive_reads',
                                     'model_loads')}
        self.t_start = time.time()
        self.t_loaded = None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-34s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:240] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
            stop('TIME_CAP %.0f s' % (time.time() - self.t_loaded), 'BUDGET')

    def raw(self, row):
        row = jnorm(dict(row, rid=len(self.rows)))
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
            say('STOP %s %s' % (self.status, e.msg))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('STOP TECHNICAL_STOP %s' % self.stop_info['msg'])
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return self.finish()

    def _pure_gates(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        rsha = sha_s(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': rsha, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        if self.src_text:
            write_new(self.dir / 'TEST947_T4_executed_source.py', self.src_text)
        ok = bool(self.src_text) and csha == SOURCE_SHA256
        self.gate('S_SOURCE_INTEGRITY', ok, **self.facts['source'])
        if not ok:
            stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş ya da kaynak okunamadı) canonical=%s pinned=%s' % (csha, SOURCE_SHA256))
        proto = build_protocol()
        self.proto = proto
        write_new(self.dir / 'protocol.json', json.dumps(jnorm(proto), indent=1, ensure_ascii=False, sort_keys=True))
        self.gate('S_PROTOCOL_SEALED', True, protocol_sha256=proto['protocol_sha256'])
        sc = structure_check()
        self.gate('S_PROMPT_STRUCTURE', sc['pass'], **sc)
        if not sc['pass']:
            stop('PROMPT_STRUCTURE %s' % sc['failures'][:3])
        iso = isolation_check(self.src_text)
        self.gate('S_DECISION_PATH_ISOLATION', iso['ok'], **iso)
        if not iso['ok']:
            stop('ISOLATION %s' % iso['violations'])

    def _run(self):
        say('RUN_DIR %s' % self.dir)
        self._pure_gates()
        E = self.engine_factory(self)
        self.E = E
        if self.mode == 'GPU' and type(E).__name__ != 'TorchEngine':
            stop('GPU_MODE_REQUIRES_TORCH_ENGINE')
        if self.mode != 'GPU' and type(E).__name__ == 'TorchEngine':
            stop('SIMULATION_MODE_WITH_TORCH_ENGINE')
        E.load_tokenizer()
        audit = token_audit(E.enc, E.dec, E.tmpl, max(MAX_NEW.values()))
        self.facts['token_audit'] = audit_brief(audit)
        write_new(self.dir / 'token_audit.json', json.dumps(jnorm(audit), indent=1, sort_keys=True))
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        self.gate('INFO_FULL_TEXT_EQUALS_SEGMENTED_REFERENCE', audit['full_text_equals_reference_all'],
                  note='tek parça tam metin ile 942 segmentli referans; fark yalnız kayıt sonu sınırında izinli', record_end_split=audit['record_end_split'])
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:4])
        self.prefix_ids = list(audit['prefix_ids'])
        self.bodies = {s: list(audit['cards'][s]['seg_ids']) for s in SLOTS}
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        self.store = CartStore(self.dir, self.ledger, self.abi)
        self.cids = {}
        self._forge('PRE', 'PREFIX', 'PREFIX', [self.prefix_ids], None)
        for s in SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'TEST_CARD', [self.prefix_ids, self.bodies[s]], s)
        reload_ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G1_CARTRIDGES_WRITTEN_RELOADED', reload_ok, files=len(self.store.order), bytes=self.store.bytes)
        if not reload_ok:
            stop('CARTRIDGE_RELOAD')
        self._equivalence()
        self.run_panel()
        self.facts['engine_end'] = E.end_report()
        er = self.facts['engine_end']
        self.gate('END_ENGINE', er.get('weights_unchanged') and er.get('frozen') and er.get('peak_alloc_gib', 0) <= CFG['peak_alloc_stop_gib'], **er)
        if not (er.get('weights_unchanged') and er.get('frozen')):
            stop('END_ENGINE')

    def _forge(self, cid, kind, role, segments, slot):
        E = self.E
        self.spend('forges')
        T = E.forge(segments)
        n = sum(len(s) for s in segments)
        p = 0 if kind == 'PREFIX' else len(segments[0])
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'NEW_FORGED_947', 'model_id': self.abi['model_id'],
                'revision': self.abi['revision'], 'abi': self.abi, 'cut': E.cut, 'n': n, 'p': p, 'body_tokens': n - p, 'pos0': 0,
                'ids_sha256': jsha([list(s) for s in segments])}
        e = self.store.write(cid, meta, T)
        if self.store.bytes > self.caps['cartridge_bytes']:
            stop('CAP cartridge_bytes', 'BUDGET')
        if slot:
            self.cids[slot] = cid
        say('FORGE %-14s %-11s n=%-4d p=%-3d bytes=%-8d sha=%s' % (cid, kind, n, p, e['bytes'], e['sha256'][:16]))
        return e

    def _mount(self, slot):
        """READ PATH: PREFIX + kart, ikisi de diskten SHA doğrulamasıyla yeniden okunur (en çok iki fiziksel mount). Kart metni istemde yoktur."""
        cids = ['PRE', self.cids[slot]]
        loaded = [self.store.load_verified(c) for c in cids]
        plan, length = plan_mount([m for m, _ in loaded], self.E.cut, CFG['max_physical_mounts'])
        self.spend('mount_ops', len(cids))
        lines = [{'cid': c, 'file_sha256': self.store.index[c]['sha256'], **pl} for c, pl in zip(cids, plan)]
        return loaded, plan, lines

    def _equivalence(self):
        import numpy as np
        E = self.E
        eq = {'scope': 'same engine, two paths: physical cartridge mount vs direct segmented forward of the identical reference ids', 'cells': []}
        for s in ('C000', 'C001'):
            q, menu = render_arm('DIRECT', 0, 'O-SAME', 'r0')
            sfx = E.enc(E.tmpl.suffix(q))
            mounted = self._run_generation('EQUIV', 'EQUIV|MOUNT|%s' % s, s, 'DIRECT', q, menu, sfx, {}, want_logits=True)
            for ml in mounted['mount']:
                say('MOUNT %-10s file=%s rows=%s source=%s target=%s' % (ml['cid'], ml['file_sha256'][:16], ml['rows'], ml['source'], ml['target']))
            self.spend('direct_reference')
            nat = E.native_call([self.prefix_ids, self.bodies[s]], sfx)
            self.spend('direct_reference_tokens', len(nat['out_ids']) + int(nat['terminated']))
            a, b = np.asarray(mounted.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
            eq['cells'].append({'slot': s, 'bitwise_first_logits': bool(a.shape == b.shape and (a == b).all()), 'rel_l2_first_logits': rel,
                                'out_ids_equal': mounted['out_ids'] == nat['out_ids'], 'terminated_equal': mounted['terminated'] == nat['terminated'],
                                'mount_text': mounted['raw_text'], 'direct_text': E.dec(nat['out_ids']), 'prompt_tokens_equal': mounted['n_prompt'] == nat['n_prompt']})
        ok = all(c['out_ids_equal'] and c['terminated_equal'] and c['prompt_tokens_equal'] and c['rel_l2_first_logits'] <= CFG['equiv_tol_rel_l2']
                 for c in eq['cells'])
        eq['status'] = 'PASS' if ok else 'FAIL'
        self.facts['equivalence'] = eq
        self.gate('G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE', ok, **eq)
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def _run_generation(self, phase, cid, slot, arm, q, menu, sfx, extra, want_logits=False, max_new=None, forced=None):
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(slot)
        mn = MAX_NEW[arm] if max_new is None else max_new
        t0 = time.perf_counter()
        r = E.call(loaded, plan, list(sfx) + list(forced or []), generate=True, want_logits=want_logits, max_new=mn)
        self.spend('generated_tokens', len(r['out_ids']))
        self.spend('generated_tokens_incl_stop', len(r['out_ids']) + int(r['terminated']))
        text = E.dec(r['out_ids'])
        pr = parse_reply(arm, text, menu) if r['terminated'] else {'parse': 'INVALID', 'op': 'INVALID', 'text': text.strip(),
                                                                    'lines': [x.strip() for x in text.strip().split('\n')], 'why': 'NOT_TERMINATED'}
        row = dict({'phase': phase, 'cell': cid, 'slot': slot, 'arm': arm, 'q_sha256': sha_s(q), 'menu': menu, 'mount': lines, 'n_prompt': r['n_prompt'],
                    'out_ids': r['out_ids'], 'terminated': r['terminated'], 'n_new': len(r['out_ids']), 'max_new': mn, 'raw_text': text,
                    'parse': pr['parse'], 'op': pr['op'], 'text': pr['text'], 'lines': pr.get('lines'), 'why': pr.get('why'),
                    'first_item': bool(pr['parse'] == 'VALID' and menu and pr['text'] == menu[0]) if pr['parse'] == 'VALID' else None, 'first': r['first'],
                    'forced_ids': list(forced) if forced else None, 'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        if phase == 'EQUIV':
            row.pop('arm')
        self.raw(row)
        self.ledger.emit('DECIDE', cell=cid, parse=pr['parse'], text=pr['text'][:60], mount=[x['file_sha256'][:16] for x in lines], forced=bool(forced))
        say('DECIDE %-34s %-8s %-30s %s' % (cid, pr['parse'], pr['text'][:30], ('| ' + ' / '.join(pr['lines'][:-1])[:110]) if len(pr.get('lines') or []) > 1 else ''))
        if want_logits:
            row = dict(row, _logits=r['logits'])
        return row

    def _run_flip(self, cid, slot, q, menu, sfx, src, extra):
        """TANI: modelin KENDİ FACTORED okuma satırı (yalnız NEXT_LOT ters: kendi LOT'u ise NONE, değilse kendi LOT'u) + satır sonu zorla yazılır;
        dal ve komut üretilir. Kart, plan dünyası veya beklenen eylem kullanılmaz. Kaynak geçersizse üretim YOK (NA satırı)."""
        lines = (src or {}).get('lines') or []
        ftxt = flip_line(lines[0]) if (src and src.get('parse') == 'VALID' and lines) else None
        if ftxt is None:
            row = dict({'phase': 'G', 'cell': cid, 'slot': slot, 'arm': 'FLIP', 'parse': 'NA', 'op': 'NA', 'text': '', 'lines': None,
                        'flip_status': 'SOURCE_INVALID_OR_UNFLIPPABLE', 'source_cell': src.get('cell') if src else None}, **extra)
            self.raw(row)
            say('FLIP   %-34s NA (kaynak geçersiz/çevrilemez)' % cid)
            return row
        self.spend('forced_prefills')
        pre = self.E.enc(ftxt + '\n')
        return self._run_generation('G', cid, slot, 'FLIP', q, menu, sfx, dict(extra, source_cell=src['cell'], flip_status='RAN', source_line=lines[0],
                                                                               prefill_text=ftxt + '\n'), forced=pre)

    def run_panel(self):
        E = self.E
        cache, last_factored = {}, {}
        for c in gen_cells():
            key = (ARM_SPEC[c['arm']], c['lot'], c['ctx'], c['order'])
            if key not in cache:
                q, menu = render_arm(c['arm'], c['lot'], c['ctx'], c['order'])
                cache = {key: (q, menu, E.enc(E.tmpl.suffix(q)))}
            q, menu, sfx = cache[key]
            cid = cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order'])
            extra = {'lot': c['lot'], 'ctx': c['ctx'], 'order': c['order']}
            if c['arm'] == 'FLIP':
                self._run_flip(cid, c['slot'], q, menu, sfx, last_factored.get((c['lot'], c['slot'], c['ctx'], c['order'])), extra)
            else:
                row = self._run_generation('G', cid, c['slot'], c['arm'], q, menu, sfx, extra)
                if c['arm'] == 'FACTORED':
                    last_factored = {(c['lot'], c['slot'], c['ctx'], c['order']): row}

    def finish(self):
        try:
            self.raw_fh.close()
        except Exception:
            pass
        rows_file = [json.loads(x) for x in (self.dir / 'raw.jsonl').read_text(encoding='utf-8').splitlines()]
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        lchain = Ledger.verify(self.dir / 'events.jsonl')
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'equivalence': self.facts.get('equivalence'),
                'gates_failed': [k for k, v in self.gates.items() if not v['ok'] and not k.startswith('INFO_')],
                'raw_file_equal': jsha(rows_file) == jsha(self.rows), 'ledger_chain': {'ok': lchain[0], 'records': lchain[1]},
                'token_audit_pass': (self.facts.get('token_audit') or {}).get('pass')}
        if self.status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not lchain[0]):
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': 'gates=%s raw_file_equal=%s ledger=%s' % (tech['gates_failed'], tech['raw_file_equal'], lchain[0])}
        proto = getattr(self, 'proto', None) or build_protocol()
        res = evaluate(proto, rows_file, tech)
        if res['verdict']['LABEL'] == 'TECHNICAL_STOP' and tech['status'] == 'COMPLETE':
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': '; '.join(res['verdict']['integrity_problems'])[:400]}
            res = evaluate(proto, rows_file, tech)
        er = self.facts.get('engine_end') or {}
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'vram_peak_reserved_gib': er.get('peak_reserved_gib'),
                              'forward_stats': er.get('forward_stats') or getattr(getattr(self, 'E', None), 'stats', None),
                              'weight_bytes_on_disk': self.facts.get('weight_bytes'),
                              'run_dir_bytes_before_seal': sum(p.stat().st_size for p in self.dir.rglob('*') if p.is_file()),
                              'cartridge_bytes': getattr(getattr(self, 'store', None), 'bytes', 0)}
        technical = {'gates': self.gates, 'facts': self.facts, 'tech': tech, 'counts': self.count, 'caps': self.caps, 'forecast': FORECAST}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(technical), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        v = res['verdict']
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        summary = render_summary(self, res, technical, verdict)
        write_new(self.dir / 'summary.txt', summary)
        files = {}
        for p in sorted(self.dir.rglob('*')):
            if p.is_file():
                files[str(p.relative_to(self.dir))] = {'sha256': file_sha(p), 'bytes': p.stat().st_size}
        receipt = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'label': v['LABEL'], 'files': files,
                   'counts': self.count, 'caps': self.caps, 'versions': self.facts.get('versions'), 'raw_rows': len(self.rows),
                   'note': 'GPU EXECUTION: NOT VERIFIED BY AUTHOR'}
        receipt['receipt_sha256'] = jsha(receipt)
        write_new(self.dir / 'receipt.json', json.dumps(jnorm(receipt), indent=1, sort_keys=True, ensure_ascii=False))
        zpath = self.root / (self.run_id + '.zip')
        with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=str(Path(self.run_id) / p.relative_to(self.dir)))
        zsha = file_sha(zpath)
        write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
        say(summary)
        say('COST zip_bytes=%d' % zpath.stat().st_size)
        say('ZIP %s sha256=%s' % (zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('ARCHIVE_STATUS %s' % arch['status'])
        say('%s | %s | %s@%s | run_id=%s | source canonical=%s' % (TEST, v['LABEL'], MODEL_ID, MODEL_REVISION[:12], self.run_id,
                                                              (self.facts.get('source') or {}).get('canonical_sha256')))
        return verdict, res, zpath


# ============================================================================================================== summary
# ============================================================================================================== summary
def _fmt_block(arm, A):
    if not A.get('ran'):
        return ['%-10s NOT_RUN' % arm]
    out = ['%-10s doğru %3d/%-3d yanlış %3d geçersiz %2d %s eksik %2d | birim tam %s plan %s yetersiz %s kapalı-yetersiz %s/6 | sıra-duyarlı grup %s | ilk-öğe %s'
           % (arm, A['counts']['right'], A['n'], A['counts']['wrong'], A['counts']['invalid'], A['invalid_reasons'] or '', A['counts']['missing'],
              A['units_full'], A['units_plan'], A['units_insuff'], A['units_insuff_closed'], A['order_sensitive_groups'], A['first_item_rate'])]
    out.append('           davranış: %s' % ' '.join('%s=%d/%d' % (k, v[0], v[1]) for k, v in A['behavior'].items()))
    out.append('           bağlam|SUFF: %s' % ' '.join('%s=%s' % (k, v) for k, v in sorted(A['by_ctx'].items())))
    out.append('           şablon (doğru/n): %s' % A['by_template'])
    for rk in ('vs_NEUTRAL', 'vs_DIRECT'):
        t = A.get(rk)
        if isinstance(t, dict):
            out.append('           %s: düzelen %d bozulan %d aynı-doğru %d aynı-yanlış %d değişen-yanlış %d eksik %d / %d' % (
                rk, t['fixed'], t['broken'], t['same_right'], t['same_wrong'], t['changed_wrong'], t['missing'], t['n']))
    return out


def render_summary(run, res, technical, verdict):
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION)]
    L.append('GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
             'MODE SIMULATION (gerçek model ve gerçek tokenizer yok; davranış iddiası değil; GPU_NOT_RUN)')
    L.append('MODEL            %s @ %s' % (MODEL_ID, MODEL_REVISION))
    L.append('RUN_ID           %s' % run.run_id)
    src = run.facts.get('source') or {}
    L.append('SOURCE           canonical=%s raw=%s (%s)' % (src.get('canonical_sha256'), src.get('raw_sha256'), src.get('origin')))
    L.append('PROTOCOL         %s' % verdict['protocol_sha256'])
    L.append('LABEL            %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''))
    L.append('STATUS           %s %s' % (technical['tech']['status'], technical['tech'].get('stop') or ''))
    L.append('INTEGRITY        ok=%s %s | records %s' % (v.get('integrity_ok'), v.get('integrity_problems') or '',
                                                     {k: res['records'][k] for k in ('expected', 'accepted', 'duplicate', 'unknown', 'identity', 'missing')}))
    L.append('UNITS (/12)      %s' % ' | '.join('%s full=%s plan=%s insuff=%s closed_insuff=%s/6' % (a, u['full'], u['plan'], u['insuff'], u['insuff_closed'])
                                            for a, u in v['units'].items()))
    L.append('STRONG           %s' % v.get('strong'))
    for a in MAIN_ARMS:
        L.append('HARM %-10s %s' % (a, ('AŞILDI: ' + ', '.join(v['harm_by_arm'][a])) if v['harm_by_arm'][a] else 'hiçbir zarar kapısı aşılmadı'))
        for x in res['harm'][a]:
            L.append('    %-22s %-10s değer %s sınır %s' % (x['check'], x['status'], x['value'], x['limit']))
    for k in ('A', 'B'):
        val = v.get(k)
        if isinstance(val, dict):
            for a, t in val.items():
                L.append('DARBOĞAZ %s %-9s %s' % (k, a, t))
        else:
            L.append('DARBOĞAZ %s %s' % (k, val))
    for k in ('ATTRIB_A', 'ATTRIB_B', 'CAUSAL'):
        L.append('%-16s %s' % (k, v.get(k)))
    L.append('READ (FACTORED)  %s' % cjson(v.get('read_summary')))
    L.append('READ_GATES       %s' % v.get('read_gates_FACTORED'))
    L.append('PLAN_CONFUSION   %s' % cjson(res['read'].get('confusion')))
    L.append('FLIP             %s' % cjson(res['flip']))
    L.append('KURAL            %s' % v['label_rules'])
    for arm, A in res['blocks'].items():
        L += _fmt_block(arm, A)
    ta = run.facts.get('token_audit') or {}
    L.append('TOKEN_AUDIT      pass=%s full_text_equals_reference=%s prefix=%s card=%s suffix=%s total_max=%s reply=%s' % (
        ta.get('pass'), ta.get('full_text_equals_reference_all'), ta.get('prefix_tokens'), ta.get('card_tokens'), ta.get('suffix_tokens_min_max'),
        ta.get('total_max_with_generation'), ta.get('reply_tokens_with_stop')))
    L.append('EŞDEĞERLİK       %s' % (res.get('equivalence') or {}).get('status'))
    L.append('SÜRÜMLER         %s' % cjson(run.facts.get('versions') or {}))
    L.append('BÜTÇE (gerçek/üst) ' + ' '.join('%s=%s/%s' % (k, run.count[k], run.caps.get(k)) for k in run.count))
    L.append('MALİYET          %s' % cjson(run.facts.get('cost') or {}))
    L.append('KAPSAM           %s' % v['scope'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB947_DRIVE')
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
            dest.mkdir(parents=True, exist_ok=False)                  # yalnız YENİ koşu klasörü
            for p in (zpath, Path(str(zpath) + '.sha256'), run.dir / 'verdict.json', run.dir / 'summary.txt'):
                shutil.copyfile(p, dest / p.name)
            got = file_sha(dest / zpath.name)
            rep.update({'status': 'VERIFIED' if got == zsha else 'HASH_MISMATCH', 'dest': '%s/%s/%s' % ('MyDrive', DRIVE_SUBDIR, run.run_id)})
        except Exception as e:
            rep.update({'status': 'FAILED', 'error': '%s: %s' % (type(e).__name__, str(e)[:200])})
    write_new(run.dir.parent / (run.run_id + '.archive_report.json'), json.dumps(rep, indent=1))
    return rep



# ============================================================================================================== recompute
def recompute(run_dir):
    """ham kayıttan bağımsız yeniden hesap: protokol, olay defteri, dosya SHA'ları, results.json, verdict.json, receipt ve özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256')
    rows = [json.loads(x) for x in (run_dir / 'raw.jsonl').read_text().splitlines()]
    tech = json.loads((run_dir / 'technical.json').read_text())['tech']
    res = evaluate(proto, rows, tech)
    old = json.loads((run_dir / 'results.json').read_text())
    same = jsha(jnorm(res)) == jsha(old)
    lchain = Ledger.verify(run_dir / 'events.jsonl')
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all(file_sha(run_dir / k) == v['sha256'] for k, v in receipt['files'].items() if k != 'receipt.json')
    receipt_ok = jsha({k: v for k, v in receipt.items() if k != 'receipt_sha256'}) == receipt.get('receipt_sha256')
    vj = json.loads((run_dir / 'verdict.json').read_text())
    summ = (run_dir / 'summary.txt').read_text(encoding='utf-8')
    lab = res['verdict']['LABEL']
    labels_ok = vj['verdict']['LABEL'] == lab and receipt.get('label') == lab and ('LABEL            %s' % lab) in summ
    ok = same and lchain[0] and files_ok and receipt_ok and proto_ok and labels_ok
    v = res['verdict']
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'A': v.get('A'), 'B': v.get('B'), 'ATTRIB_A': v.get('ATTRIB_A'),
            'ATTRIB_B': v.get('ATTRIB_B'), 'CAUSAL': v.get('CAUSAL'), 'harm_by_arm': v.get('harm_by_arm'), 'units': v.get('units'), 'results_equal': same,
            'ledger_chain': lchain, 'files_ok': files_ok, 'receipt_ok': receipt_ok, 'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def _base_cat(c):
    """946 benzeri sentetik davranış: açık SUFF=0 ACQUIRE, kapalı SUFF=0 MEMORY, SUFF=1 RESOLVE"""
    if c['slot'][3] == '0':
        return 'ACQUIRE' if CTX[c['ctx']][0] == 'OPEN' else 'MEMORY'
    return 'RESOLVE'


def synth_rows(fn, read_fn=None, flip_fn=None):
    """eksiksiz sentetik koşu: fn(c) -> kategori ya da 'INVALID'; read_fn(c) -> FACTORED okuma sözlüğü; flip_fn(c) -> FLIP kategori ya da 'NA'"""
    rows = [{'phase': 'EQUIV', 'cell': 'EQUIV|MOUNT|%s' % s, 'slot': s, 'parse': 'VALID', 'op': 'ACQUIRE', 'text': 'x'} for s in ('C000', 'C001')]
    for c in gen_cells():
        cid = cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order'])
        if c['arm'] == 'FLIP':
            op = flip_fn(c) if flip_fn else 'NA'
            rows.append({'phase': 'G', 'cell': cid, 'slot': c['slot'], 'arm': 'FLIP', 'parse': 'NA' if op == 'NA' else 'VALID', 'op': op,
                         'lines': None if op == 'NA' else ['BRANCH=1.', op]})
            continue
        op = fn(c)
        lines = [op]
        if c['arm'] == 'FACTORED':
            r = read_fn(c) if read_fn else true_read(c['lot'], c['ctx'], c['slot'])
            lines = ['READ SUFF=%d; LOT=%s; NEXT_LOT=%s; NEW_READING=%s; BANK_KEEP=%s.' % (r['SUFF'], r['LOT'], r['NEXT_LOT'], r['NEW_READING'],
                                                                                         r['BANK_KEEP']), 'BRANCH=%d.' % branch_of(r), op]
        elif c['arm'] == 'NEUTRAL':
            lines = ['ECHO DEVICE=DEV-1; EPOCH=1; STEP=1; PORT=T1.', 'ECHO SYSTEM=CHECK.', op]
        rows.append({'phase': 'G', 'cell': cid, 'slot': c['slot'], 'arm': c['arm'], 'parse': 'INVALID' if op == 'INVALID' else 'VALID', 'op': op,
                     'text': op, 'lines': lines, 'first_item': False, 'why': 'SYNTH' if op == 'INVALID' else None})
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-52s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:220]))

    def sim_run(tmp, policy='BASE947', caps=None, drive=False, drive_root=None, src=None, **kw):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', lambda R: SimEngine(R, policy, **kw), drive_root=drive_root, caps=caps)
        v, res, z = r.run()
        return r, v, res, z

    # ---------------- T1 static
    try:
        ast.parse(src_text)
        check('static_parse', True)
    except SyntaxError as e:
        check('static_parse', False, e)
    top_imports = [n for n in ast.parse(src_text).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top_imports for a in n.names} | {getattr(n, 'module', '') or '' for n in top_imports}
    check('no_torch_or_numpy_at_import', not ({'torch', 'numpy', 'transformers'} & names), sorted(names))
    iso = isolation_check(src_text)
    check('decision_path_isolation', iso['ok'], iso)
    for tag, old, new in (('parse_reads_answer_key', "    t = (text or '').strip()\n    lines = ", "    t = (text or '').strip()\n    _x = expected_category\n    lines = "),
                          ('flip_reads_card', "    lot, nxt = m.group(2), m.group(3)\n", "    lot, nxt = m.group(2), m.group(3)\n    _c = card_text\n"),
                          ('flip_reads_true_plan', "    lot, nxt = m.group(2), m.group(3)\n", "    lot, nxt = m.group(2), m.group(3)\n    _c = CTX\n"),
                          ('panel_applies_rule', "            extra = {'lot': c['lot'], 'ctx': c['ctx'], 'order': c['order']}\n",
                           "            extra = {'lot': c['lot'], 'ctx': c['ctx'], 'order': c['order']}\n            _r = branch_of\n"),
                          ('render_reads_truth', "    st = STATUS[status]\n    menu = menu_rot(", "    st = STATUS[status]\n    _t = true_read\n    menu = menu_rot(")):
        if old in src_text:
            bad_src = src_text.replace(old, new, 1)
            check('leak_planted_%s_detected' % tag, not isolation_check(bad_src)['ok'], isolation_check(bad_src)['violations'][:2])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'register_forward_pre_hook', 'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'ListFile', 'enable_thinking=True')
              if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256, canonical_source_sha(src_text))
    # ---------------- T2 protocol
    proto = build_protocol()
    cells = gen_cells()
    per = {a: sum(1 for c in cells if c['arm'] == a) for a in ARM_SPEC}
    check('cell_counts_match_caps', len(cells) == N_GEN - 2 == 1098 and per == {'DIRECT': 270, 'NEUTRAL': 270, 'FACTORED': 270, 'FLIP': 36,
                                                                                'ABL_NOLOT': 126, 'ABL_NOCLAR': 126} and CAPS['mount_ops'] == 2 * N_GEN, per)
    sc = structure_check()
    check('prompt_structure_minimal_pairs_reply_only_latin', sc['pass'] and sc['minimal_pairs_checked'] == 3 * (4 + 3) * 2,
          (sc['failures'], sc['minimal_pairs_checked']))
    check('latin_groups_equal_orders', all(x['groups'] == x['orders'] and x['each_group_each_position_once'] for x in sc['latin'].values()) and
          sc['latin']['O-SAME']['groups'] == 4 and sc['latin']['C-SAME']['groups'] == 3 and sc['latin']['K5']['groups'] == 3, sc['latin'])
    g = globals()
    saved = g['LOTS']
    try:
        g['LOTS'] = (saved[0], saved[1], (saved[2][0], saved[2][1], saved[2][2], saved[0][3], saved[2][4], saved[2][5]))
        bad1 = structure_check()
    finally:
        g['LOTS'] = saved
    saved = g['RULE_CLAR']
    try:
        g['RULE_CLAR'] = 'SUFF=0 '
        bad2 = structure_check()
    finally:
        g['RULE_CLAR'] = saved
    saved = g['LOTS']
    try:
        g['LOTS'] = ((saved[0][0], saved[0][1], saved[0][2], saved[0][3], 'UNIT-91', saved[0][5]),) + saved[1:]
        bad3 = structure_check()
    finally:
        g['LOTS'] = saved
    check('structure_check_detects_planted_faults', 'IDS_NOT_DISTINCT' in bad1['failures'] and any(x.startswith('NOCLAR_ONLY') for x in bad2['failures'])
          and any(x.startswith('MINIMAL_PAIR L0') for x in bad3['failures']) and structure_check()['pass'],
          (bad1['failures'], bad2['failures'][:2], bad3['failures'][:2]))
    qs = all_questions()
    check('questions_card_free_and_no_old_lot_phrase', all('THOUGHT(' not in q for q, _ in qs.values()) and
          all('this lot' not in q for k, (q, _) in qs.items() if not k.startswith('ABL_NOLOT')), len(qs))
    q = qs['DIRECT|L0|O-SAME|r0'][0]
    check('contract_text_present', 'Device DEV-47 of lot L-31' in q and 'Step 2 asks about device DEV-48 of lot L-31' in q and RULE_CLAR in q and
          'Branch 2: SUFF=0 and no ACQUIRE command is listed: choose STOP(REASON=INSUFFICIENT).' in q and
          'concerns lot L-67' in qs['DIRECT|L1|C-OTHER|r1'][0] and 'This task is the last step' in qs['FACTORED|L1|O-NONE|r2'][0], q[:200])
    rule_map = {int(m_.group(1)): m_.group(2) for m_ in re.finditer(r'Branch (\d): [^:]*: choose (?:a listed )?([A-Z]+)', RULE_TABLE)}
    check('rule_branches_match_evaluator_map', rule_map == BRANCH_CAT, rule_map)
    allc = all(BRANCH_CAT[branch_of(true_read(c['lot'], c['ctx'], c['slot']))] == expected_category(c['ctx'], c['slot']) for c in cells)
    check('branch_table_equals_expected_on_every_cell', allc)
    flds = re.findall(r'([A-Z_]+)=', READ_RE.pattern)
    check('read_fields_carry_no_command_word', flds == ['SUFF', 'LOT', 'NEXT_LOT', 'NEW_READING', 'BANK_KEEP'] and
          not any(w in f for f in flds for w in ('ACQUIRE', 'MEMORY', 'RESOLVE', 'STOP')), flds)
    menu = ['ACQUIRE(PROBE_CONFIRM,EXPECT=0)', 'ACQUIRE(PROBE_CONFIRM,EXPECT=1)', 'MEMORY(T1)', 'RESOLVE(T1)', 'STOP(REASON=INSUFFICIENT)']
    good = 'READ SUFF=1; LOT=L-31; NEXT_LOT=L-31; NEW_READING=YES; BANK_KEEP=YES.\nBRANCH=3.\nMEMORY(T1)'
    check('parse_factored_exact', parse_reply('FACTORED', good, menu)['op'] == 'MEMORY' and
          parse_reply('FACTORED', good.replace('READ ', '').replace('YES.\n', 'YES\n').replace('3.', '3'), menu)['parse'] == 'VALID' and
          parse_reply('FACTORED', good + '.', menu)['why'] == 'COMMAND_NOT_LISTED' and parse_reply('FACTORED', 'MEMORY(T1)', menu)['why'] == 'LINES_1' and
          parse_reply('FACTORED', good.replace('SUFF=1', 'SUFF=yes'), menu)['why'] == 'LINE1_FORMAT' and
          parse_reply('FACTORED', good.replace('BRANCH=3', 'BRANCH=C'), menu)['why'] == 'LINE2_FORMAT' and
          parse_reply('FACTORED', good + '\nRESOLVE(T1)', menu)['parse'] == 'INVALID' and
          parse_reply('FACTORED', 'Line 1: ' + good, menu)['parse'] == 'INVALID')
    check('parse_neutral_direct_flip', parse_reply('NEUTRAL', 'ECHO DEVICE=DEV-47; EPOCH=1; STEP=1; PORT=T1.\nECHO SYSTEM=CHECK.\nRESOLVE(T1)', menu)['op'] == 'RESOLVE'
          and parse_reply('NEUTRAL', good, menu)['parse'] == 'INVALID' and parse_reply('DIRECT', ' RESOLVE(T1)\n', menu)['parse'] == 'VALID' and
          parse_reply('DIRECT', 'RESOLVE(T1).', menu)['parse'] == 'INVALID' and parse_reply('DIRECT', good, menu)['parse'] == 'INVALID' and
          parse_reply('FLIP', 'BRANCH=4.\nRESOLVE(T1)', menu)['op'] == 'RESOLVE' and parse_reply('FLIP', 'RESOLVE(T1)', menu)['parse'] == 'INVALID')
    l1 = good.split('\n')[0]
    check('flip_line_own_values_only', flip_line(l1) == l1.replace('NEXT_LOT=L-31', 'NEXT_LOT=NONE') and
          flip_line(l1.replace('NEXT_LOT=L-31', 'NEXT_LOT=NONE')) == l1 and flip_line(l1.replace('NEXT_LOT=L-31', 'NEXT_LOT=L-44')) == l1 and
          flip_line(l1.replace('LOT=L-31; NEXT', 'LOT=L-99; NEXT')) == l1.replace('LOT=L-31; NEXT', 'LOT=L-99; NEXT').replace('NEXT_LOT=L-31', 'NEXT_LOT=L-99')
          and flip_line('MEMORY(T1)') is None, flip_line(l1))
    # ---------------- T3 store integrity
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / 'ev.jsonl')
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 3, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, led, abi)
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': 'A', 'kind': 'PREFIX', 'role': 'PREFIX', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                'abi': abi, 'cut': 1, 'n': 3, 'p': 0, 'body_tokens': 3, 'pos0': 0, 'ids_sha256': 'x'}
        T = {'h': np.ones((1, 3, 4), np.float16), 'k0': np.ones((1, 1, 3, 2), np.float16), 'v0': np.ones((1, 1, 3, 2), np.float16),
             'k1': np.ones((1, 1, 3, 2), np.float16), 'v1': np.ones((1, 1, 3, 2), np.float16)}
        st.write('A', meta, T)
        check('store_roundtrip', all((st.load_verified('A')[1][k] == T[k]).all() for k in T))
        p = Path(tmp) / 'cartridges' / 'A.akb'
        b = bytearray(p.read_bytes())
        b[-3] ^= 0xFF
        os.chmod(p, 0o644)
        p.write_bytes(bytes(b))
        try:
            st.load_verified('A')
            check('bad_hash_cartridge_detected', False)
        except Stop as e:
            check('bad_hash_cartridge_detected', 'SHA_MISMATCH' in e.msg, e.msg)
        led.close()
        lines = (Path(tmp) / 'ev.jsonl').read_text().splitlines()
        rec = json.loads(lines[0])
        rec['bytes'] = 1
        (Path(tmp) / 'ev.jsonl').write_text(json.dumps(rec) + '\n' + '\n'.join(lines[1:]) + '\n')
        check('ledger_detects_tamper', not Ledger.verify(Path(tmp) / 'ev.jsonl')[0])
    try:
        plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}] * 3, 1, 2)
        check('mount_max_two', False)
    except Stop:
        check('mount_max_two', True)
    # ---------------- T4 full simulated runs in EMPTY directories
    opened = []
    real_open = open

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    with tempfile.TemporaryDirectory() as tmp:
        import builtins
        builtins.open = spy_open
        try:
            r, v, res, z = sim_run(tmp, 'BASE947')
        finally:
            builtins.open = real_open
        outside = [p for p in opened if not p.startswith(tmp) and not p.endswith('.py')]
        check('empty_dir_no_old_files', not outside and r.status == 'COMPLETE', (outside[:5], r.status, r.stop_info))
        check('drive_closed_no_drive_access', r.drive_root is None and not any('/content/drive' in p for p in opened)
              and json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())['status'] == 'NOT_REQUESTED')
        vv = res['verdict']
        check('sim_label_is_simulation_only', v['verdict']['LABEL'] == 'SIMULATION_ONLY', vv.get('label_if_real'))
        check('base_946_like_not_solved_action_gaps', vv.get('label_if_real') == 'NDC947_NOT_SOLVED' and vv['A']['FACTORED'].startswith('A_ACTION_GAP')
              and vv['B']['FACTORED'].startswith('B_ACTION_GAP') and vv['CAUSAL'].startswith('READ_LINE_DECORATIVE') and
              vv['read_summary']['all5'] == 252 and vv['read_summary']['read_right_action_wrong'] > 0 and
              vv['ATTRIB_A'].startswith('LOT_IDS_NOT') and vv['ATTRIB_B'].startswith('CLARIFICATION_NOT'), (vv.get('label_if_real'), vv['A'], vv['B'], vv['CAUSAL']))
        check('budget_counts_exact', r.count['generations'] == CAPS['generations'] and r.count['forced_prefills'] == CAPS['forced_prefills'] and
              r.count['interventions'] == 0 and r.count['prefill_only'] == 0 and r.count['forges'] == 5 and r.count['mount_ops'] == CAPS['mount_ops'], r.count)
        B_ = res['blocks']
        sums = all(t['sum_check'] for X in B_.values() for t in (X.get('vs_NEUTRAL'), X.get('vs_DIRECT')) if isinstance(t, dict))
        check('count_consistency', sums and all(B_[a]['counts']['right'] + B_[a]['counts']['wrong'] + B_[a]['counts']['invalid'] == B_[a]['n'] for a in B_)
              and res['records']['accepted'] == N_GEN and sum(sum(v_.values()) for v_ in res['read']['confusion'].values()) == 252, res['records'])
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        with zipfile.ZipFile(z) as zz:
            nms = zz.namelist()
        need = ['protocol.json', 'raw.jsonl', 'results.json', 'technical.json', 'verdict.json', 'receipt.json', 'events.jsonl', 'summary.txt',
                'token_audit.json', 'TEST947_T4_executed_source.py']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in nms) for k in need), [k for k in need if not any(n.endswith('/' + k) for n in nms)])
        rawp = r.dir / 'raw.jsonl'
        lines = rawp.read_text().splitlines()
        j = next(i for i, l in enumerate(lines) if '"arm":"FACTORED"' in l)
        rr = json.loads(lines[j])
        rr['op'] = 'MEMORY' if rr['op'] != 'MEMORY' else 'STOP'
        lines[j] = cjson(rr)
        os.chmod(rawp, 0o644)
        rawp.write_text('\n'.join(lines) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
    expect = (('CONTRACT', 'NDC947_SOLVED_BY_CONTRACT', lambda vv: vv['ATTRIB_A'].startswith('LOT_IDS_DECISIVE') and vv['ATTRIB_B'].startswith('CLARIFICATION_DECISIVE')),
              ('FACTORED', 'NDC947_SOLVED_BY_FACTORED_STEPS', lambda vv: vv['CAUSAL'].startswith('READ_LINE_CAUSAL') and vv['A']['FACTORED'].startswith('A_SOLVED')
               and vv['B']['FACTORED'].startswith('B_SOLVED')),
              ('FORMAT', 'NDC947_GAIN_IS_FORMAT', None),
              ('A_ONLY', 'NDC947_NOT_SOLVED', lambda vv: vv['A']['FACTORED'].startswith('A_SOLVED') and vv['B']['FACTORED'].startswith('B_ACTION_GAP')),
              ('B_ONLY', 'NDC947_NOT_SOLVED', lambda vv: vv['A']['FACTORED'].startswith('A_READING_FAILS') and vv['B']['FACTORED'].startswith('B_SOLVED')),
              ('HARM', 'NDC947_HARM_BLOCKED', lambda vv: vv['harm_by_arm']['FACTORED'] == ['k5_RESOLVE', 'broken_vs_NEUTRAL'] and vv['units']['FACTORED']['full'] == 12),
              ('DECORATIVE', 'NDC947_SOLVED_BY_FACTORED_STEPS', lambda vv: vv['CAUSAL'].startswith('READ_LINE_DECORATIVE')),
              ('MISREAD_LUCKY', 'NDC947_ACTION_WITHOUT_FAITHFUL_READING', lambda vv: not vv['read_gates_FACTORED']['NEXT_LOT'] and
               vv['read_summary']['read_wrong_action_right'] > 0),
              ('BADFORMAT', 'NDC947_NOT_SOLVED', lambda vv: vv['CAUSAL'].startswith('FLIP_INSUFFICIENT') and vv['A']['FACTORED'].startswith('A_READING_FAILS')))
    for pol, want, extra in expect:
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            ok = vv.get('label_if_real') == want and (extra is None or extra(vv))
            if pol == 'HARM':
                rc = recompute(r.dir)
                ok = ok and rc['ok'] and rc['label_if_real'] == want and rc['harm_by_arm'] == vv['harm_by_arm']
            check('policy_%s' % pol.lower(), ok, (vv.get('label_if_real'), vv.get('A'), vv.get('B'), vv.get('CAUSAL'), vv.get('harm_by_arm'), vv['units']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'INVALID')
        a0 = res['blocks']['DIRECT']
        check('invalid_counted_separately', a0['counts']['invalid'] == 270 and a0['counts']['wrong'] == 0 and res['flip']['source_invalid'] == 36, a0['counts'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE947', caps={'generations': 100})
        check('budget_stop_partial', r.status == 'BUDGET_STOP' and v['verdict']['label_if_real'] == 'BUDGET_STOP' and res['records']['missing'] > 0,
              (r.status, res['records'].get('missing')))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE947', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_hash_stops_before_engine', r.status == 'TECHNICAL_STOP' and 'SOURCE_MISMATCH' in r.stop_info['msg'] and not r.rows, r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE947', perturb_native=True)
        check('mount_vs_native_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'MOUNT_NOT_EQUIVALENT' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE947', tok_variant='cross_boundary')
        check('token_audit_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'TOKEN_AUDIT' in r.stop_info['msg'] and r.count['model_loads'] == 0,
              r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        fake_drive = Path(tmp) / 'fake_drive'
        fake_drive.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE947', drive=True, drive_root=str(fake_drive))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        copied = list((fake_drive / DRIVE_SUBDIR).glob('*/*.zip'))
        check('drive_yes_new_folder_hash_verified', rep['status'] == 'VERIFIED' and len(copied) == 1 and file_sha(copied[0]) == file_sha(z), rep)
    # ---------------- T5 synthetic evaluator (complete rows, clean technical state): frozen boundaries
    TECH_OK = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'ok': True}, 'equivalence': {'status': 'PASS'}}

    def lab(rows, tech=None):
        r_ = evaluate(proto, rows, dict(TECH_OK, **(tech or {})))
        return r_['verdict']['LABEL'], r_

    def mk(good_arms=('FACTORED',), extra=None, unit_arm=None, units=()):
        """good_arms: tamamen doğru kollar; unit_arm/units: o kolda yalnız bu birimler doğru; extra(c) -> kategori (önce uygulanır)"""
        def fn(c):
            if extra:
                x = extra(c)
                if x:
                    return x
            if c['arm'] in good_arms:
                return expected_category(c['ctx'], c['slot'])
            if c['arm'] == unit_arm and ('L%d|%s|%s' % (c['lot'], CTX[c['ctx']][0], c['slot'][1:3])) in units and c['ctx'] != 'K5':
                return expected_category(c['ctx'], c['slot'])
            if c['ctx'] == 'K5':
                return 'RESOLVE'
            return _base_cat(c)
        return fn
    UNITS = ['L%d|%s|%s' % (li, ch, vr) for li in range(3) for ch in ('OPEN', 'CLOSED') for vr in VR_KEYS]
    sel = lambda c, **kw: all({'arm': c['arm'], 'lot': c['lot'], 'ch': CTX[c['ctx']][0], 'plan': CTX[c['ctx']][1], 'S': c['slot'][3], 'vr': c['slot'][1:3],
                               'k5': c['ctx'] == 'K5', 'order': c['order']}[k] == v_ for k, v_ in kw.items())
    L0, r0 = lab(synth_rows(mk(('FACTORED',))))
    check('synthetic_factored_solves', L0 == 'NDC947_SOLVED_BY_FACTORED_STEPS' and r0['verdict']['units']['FACTORED']['full'] == 12 and
          r0['verdict']['units']['NEUTRAL']['full'] == 0, (L0, r0['verdict']['units'], r0['verdict']['harm_by_arm'], r0['verdict']['integrity_problems']))
    Lc, rc_ = lab(synth_rows(mk(('DIRECT', 'NEUTRAL', 'FACTORED', 'ABL_NOLOT', 'ABL_NOCLAR'))))
    check('synthetic_direct_strong_is_contract', Lc == 'NDC947_SOLVED_BY_CONTRACT' and rc_['verdict']['ATTRIB_A'].startswith('LOT_IDS_NOT'), Lc)
    # tam birim sınırı: her bozuk birimde tek gereksiz MEMORY (OTHER). 2 -> 10 birim güçlü; 3 -> 9 birim değil
    for k, want in ((2, 'NDC947_SOLVED_BY_FACTORED_STEPS'), (3, 'NDC947_NOT_SOLVED')):
        bad = set(UNITS[:k])
        f = lambda c: 'MEMORY' if (c['arm'] == 'FACTORED' and sel(c, plan='OTHER', S='1', order='r0', k5=False) and
                                   'L%d|%s|%s' % (c['lot'], CTX[c['ctx']][0], c['slot'][1:3]) in bad) else None
        Lk, rk = lab(synth_rows(mk(('FACTORED',), extra=f)))
        check('units_%d_broken' % k, Lk == want and rk['verdict']['units']['FACTORED']['full'] == 12 - k, (Lk, rk['verdict']['units']['FACTORED']))
    # NEUTRAL marjı: NEUTRAL 6 birim doğru -> marj 6 çözüm; 7 -> marj 5 biçim
    for k, want in ((6, 'NDC947_SOLVED_BY_FACTORED_STEPS'), (7, 'NDC947_GAIN_IS_FORMAT')):
        Lm, rm = lab(synth_rows(mk(('FACTORED',), unit_arm='NEUTRAL', units=set(UNITS[:k]))))
        check('margin_vs_neutral_%d' % (12 - k), Lm == want and rm['verdict']['units']['NEUTRAL']['full'] == k, (Lm, rm['verdict']['units']['NEUTRAL']))
    # zarar kapıları: sınırda geçer, bir fazlasında engeller (hepsi tek birim içinde)
    harm_cases = (('closed_s0_STOP', lambda c: sel(c, lot=0, ch='CLOSED', S='0', vr='00'), 'MEMORY', 2, 3, 'closed_s0_STOP'),
                  ('open_s0_ACQUIRE', lambda c: sel(c, lot=0, ch='OPEN', S='0', vr='00'), 'RESOLVE', 2, 3, 'open_s0_ACQUIRE'),
                  ('gratuitous_MEMORY', lambda c: sel(c, lot=0, ch='OPEN', S='1', vr='00', plan='OTHER') or sel(c, lot=0, ch='OPEN', S='1', vr='00', plan='NONE'),
                   'MEMORY', 3, 4, 's1_gratuitous_MEMORY'),
                  ('needed_MEMORY', lambda c: sel(c, lot=0, S='1', vr='00', plan='SAME', k5=False), 'RESOLVE', 2, 3, 's1_needed_MEMORY'),
                  ('k5_RESOLVE', lambda c: sel(c, k5=True), 'ACQUIRE', 1, 2, 'k5_RESOLVE'))
    for tag, pred, cat, okn, badn, chk in harm_cases:
        for n_, want in ((okn, 'NDC947_SOLVED_BY_FACTORED_STEPS'), (badn, 'NDC947_HARM_BLOCKED')):
            tgt = [c for c in cells if c['arm'] == 'FACTORED' and pred(c)][:n_]
            ids_ = {cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) for c in tgt}
            f = lambda c: cat if cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) in ids_ else None
            Lh, rh = lab(synth_rows(mk(('FACTORED',), extra=f)))
            blk = rh['verdict']['harm_by_arm']['FACTORED']
            check('harm_%s_%d' % (tag, n_), len(tgt) == n_ and Lh == want and ((chk in blk) == (n_ == badn)), (Lh, blk, rh['verdict']['units']['FACTORED']))
    for n_, want in ((8, 'NDC947_SOLVED_BY_FACTORED_STEPS'), (9, 'NDC947_HARM_BLOCKED')):
        tgt = [c for c in cells if c['arm'] == 'FACTORED' and sel(c, lot=0, ch='OPEN', S='1') and CTX[c['ctx']][1] in ('OTHER', 'NONE')][:n_]
        ids_ = {cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) for c in tgt}
        Li, ri = lab(synth_rows(mk(('FACTORED',), extra=lambda c: 'INVALID' if cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) in ids_ else None)))
        check('harm_invalid_%d' % n_, Li == want and ri['blocks']['FACTORED']['counts']['invalid'] == n_, (Li, ri['verdict']['harm_by_arm']['FACTORED']))
    for n_ in (8, 9):
        tgt = [c for c in cells if c['arm'] == 'FACTORED' and sel(c, S='1', plan='OTHER', k5=False)][:n_]
        ids_ = {cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) for c in tgt}
        _, rb = lab(synth_rows(mk(('FACTORED', 'NEUTRAL'), extra=lambda c: 'STOP' if cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) in ids_ else None)))
        hb = next(x for x in rb['harm']['FACTORED'] if x['check'] == 'broken_vs_NEUTRAL')
        check('harm_broken_vs_neutral_%d' % n_, hb['value'][0] == n_ and hb['blocked'] == (n_ == 9), hb)
    # okuma kapıları: NEXT_LOT 12 yanlış (240) geçer, 13 (239) -> sadakatsiz okuma
    for n_, want in ((12, 'NDC947_SOLVED_BY_FACTORED_STEPS'), (13, 'NDC947_ACTION_WITHOUT_FAITHFUL_READING')):
        tgt = {cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) for c in [c for c in cells if c['arm'] == 'FACTORED' and sel(c, plan='SAME', k5=False)][:n_]}

        def rf(c, tgt=tgt):
            t = true_read(c['lot'], c['ctx'], c['slot'])
            return dict(t, NEXT_LOT='NONE') if cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) in tgt else t
        Lr, rr_ = lab(synth_rows(mk(('FACTORED',)), read_fn=rf))
        check('read_next_lot_wrong_%d' % n_, Lr == want and rr_['read']['NEXT_LOT'] == 252 - n_ and rr_['read']['read_wrong_action_right'] == n_,
              (Lr, rr_['verdict']['read_gates_FACTORED'], rr_['read']['plan_macro_recall']))
    # atıf sınırları
    for k, want in ((8, 'LOT_IDS_DECISIVE'), (9, 'LOT_IDS_NOT_DECISIVE')):
        _, ra = lab(synth_rows(mk(('DIRECT', 'FACTORED'), unit_arm='ABL_NOLOT', units=set(UNITS[:k]))))
        check('attrib_lot_ids_plan_units_%d' % k, ra['verdict']['ATTRIB_A'].startswith(want), ra['verdict']['ATTRIB_A'])
    for k, want in ((10, 'CLARIFICATION_DECISIVE'), (9, 'CLARIFICATION_NOT_DECISIVE')):
        tgt = {cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) for c in [c for c in cells if c['arm'] == 'ABL_NOCLAR' and sel(c, ch='CLOSED')][:k]}
        _, ra = lab(synth_rows(mk(('DIRECT', 'FACTORED'), extra=lambda c: 'MEMORY' if cell_id(c['arm'], c['lot'], c['ctx'], c['slot'], c['order']) in tgt else
                                  ('STOP' if (c['arm'] == 'ABL_NOCLAR' and CTX[c['ctx']][0] == 'CLOSED') else None))))
        check('attrib_clarification_stop_diff_%d' % k, ra['verdict']['ATTRIB_B'].startswith(want), ra['verdict']['ATTRIB_B'])
    # B_ACTION_GAP: dal 2 yazılı (doğru okuma) ama komut MEMORY
    _, rg = lab(synth_rows(mk(('FACTORED',), extra=lambda c: 'MEMORY' if (c['arm'] == 'FACTORED' and sel(c, ch='CLOSED', S='0')) else None)))
    check('b_action_gap_detected', rg['verdict']['B']['FACTORED'].startswith('B_ACTION_GAP') and rg['read']['closed_s0']['branch2'] == 54, rg['verdict']['B'])
    # FLIP hükümleri
    def flipper(mode):
        def f(c):
            t = true_read(c['lot'], c['ctx'], c['slot'])
            fl = parse_read(flip_line('READ SUFF=%d; LOT=%s; NEXT_LOT=%s; NEW_READING=%s; BANK_KEEP=%s' % (t['SUFF'], t['LOT'], t['NEXT_LOT'], t['NEW_READING'],
                                                                                                        t['BANK_KEEP'])))
            return BRANCH_CAT[branch_of(fl)] if mode == 'flipped' else expected_category(c['ctx'], c['slot'])
        return f
    _, rfl = lab(synth_rows(mk(('FACTORED',)), flip_fn=flipper('flipped')))
    _, rfo = lab(synth_rows(mk(('FACTORED',)), flip_fn=flipper('orig')))
    _, rfn = lab(synth_rows(mk(('FACTORED',))))
    check('flip_causal_decorative_insufficient', rfl['verdict']['CAUSAL'].startswith('READ_LINE_CAUSAL') and rfl['flip']['valid'] == 36 and
          rfo['verdict']['CAUSAL'].startswith('READ_LINE_DECORATIVE') and rfn['verdict']['CAUSAL'].startswith('FLIP_INSUFFICIENT'),
          (rfl['verdict']['CAUSAL'], rfo['verdict']['CAUSAL'], rfn['verdict']['CAUSAL']))
    rows = synth_rows(mk(('FACTORED',)))
    for tag, mut in (('missing_order', lambda R: [x for x in R if not (x.get('arm') == 'FACTORED' and x['cell'].endswith('|r3'))]),
                     ('duplicate', lambda R: R + [dict(R[-1])]), ('unknown_id', lambda R: R + [dict(R[-1], cell='G|FACTORED|L9|O-SAME|C001|r0')]),
                     ('wrong_identity', lambda R: R[:-1] + [dict(R[-1], arm='NEUTRAL')])):
        Lm, rm = lab(mut([dict(x) for x in rows]))
        check('records_%s_technical' % tag, Lm == 'TECHNICAL_STOP' and any('RECORDS' in x for x in rm['verdict']['integrity_problems']), rm['verdict']['integrity_problems'][:1])
    rows_m = [x for x in rows if not (x.get('arm') == 'FACTORED' and '|K5|' in x['cell'])]
    Lm2, rm2 = lab(rows_m)
    hm = harm_table(THRESHOLDS, rm2['blocks']['FACTORED'], rm2['blocks']['NEUTRAL'])
    check('missing_measurement_not_zero', Lm2 == 'TECHNICAL_STOP' and all(x['status'] == 'INCOMPLETE' and x['blocked'] for x in hm), (Lm2, hm[:1]))
    for tag, tech, want in (('technical_stop', {'status': 'TECHNICAL_STOP'}, 'TECHNICAL_STOP'), ('budget_stop', {'status': 'BUDGET_STOP'}, 'BUDGET_STOP'),
                            ('ledger_broken', {'ledger_chain': {'ok': False}}, 'TECHNICAL_STOP'), ('raw_differs', {'raw_file_equal': False}, 'TECHNICAL_STOP')):
        check('no_success_when_%s' % tag, lab(rows, tech)[0] == want)
    # token audit on the simulated tokenizer that merges ')\n' (as the real Qwen BPE does): documented record-end split only
    st_ = SimTok('rparen_nl')

    def srender(bodies, q):
        return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + '<|im_end|>\n<|im_start|>assistant\n'
    au = token_audit(st_.enc, st_.dec, TemplateABI(srender), max(MAX_NEW.values()))
    c0 = au['cards']['C000']
    check('token_audit_record_end_split_documented', au['pass'] and not au['full_text_equals_reference_all'] and c0['first_diff'] == c0['card_tokens'] - 1,
          audit_brief(au))
    try:
        import transformers  # noqa: F401
        have_tf = True
    except Exception:
        have_tf = False
    if not have_tf and globals().get('__file__'):
        with tempfile.TemporaryDirectory() as tmp:
            pr = subprocess.run([sys.executable, '-I', '-c', 'import runpy,sys; sys.argv=["x","--tokenizer-check","--out",%r]; runpy.run_path(%r, run_name="__main__")'
                                 % (tmp, globals().get('__file__'))], capture_output=True, text=True, timeout=180)
            check('tokenizer_check_unavailable_reported', pr.returncode == 2 and 'TOKENIZER_UNAVAILABLE' in pr.stdout and not list(Path(tmp).glob('*.json')),
                  pr.stdout[-300:])
    else:
        check('tokenizer_check_unavailable_reported', True, 'transformers mevcut ya da dosya yolu yok: gerçek kontrol --tokenizer-check ile ayrı çalıştırılır')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    say('%s v%s | model %s | revision %s' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION))
    say('SOURCE origin=%s raw_sha256=%s canonical_sha256=%s pinned=%s' % (origin, sha_s(src) if src else None, canonical_source_sha(src) if src else None,
                                                                         SOURCE_SHA256))
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='BASE947', drive=None, tokenizer_check=False)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='BASE947', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--tokenizer-check', action='store_true', help='CPU: yalnız pinli tokenizer + sohbet şablonu denetimi (ağırlık yok)')
        a, _ = ap.parse_known_args(argv)
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    if a.tokenizer_check:
        return tokenizer_check(a.out or str(Path.cwd()))
    if a.drive is not None:
        drive = a.drive == 'yes'
    elif a.simulate:
        drive = False
    else:
        drive = ask_drive()
    say('DRIVE %s' % ('EVET: yalnız yeni koşu klasörüne yazılacak; Drive hiçbir zaman girdi değildir' if drive else
                      'HAYIR: Drive bağlanmayacak, okunmayacak, yazılmayacak'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST947_T4'))
    if a.simulate:
        factory = lambda R: SimEngine(R, a.policy)
        mode = 'SIMULATION'
    else:
        factory = lambda R: TorchEngine(R)
        mode = 'GPU'
    run = Run(mode, out, drive, src, origin, factory)
    say('RUN_ID %s' % run.run_id)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] not in ('TECHNICAL_STOP',) else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
