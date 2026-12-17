#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = 'fe46349f96d4238086427b62a2f7556ccdf9eb811c11b2e171e9703af9c5f99d'
# ======================================================================================================================================
# AKBASCORE TEST945_T4 v1.1 | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 aktivasyon | tek NVIDIA T4
# Tek dosya, tek Colab hücresi. Colab > Runtime > Change runtime type > T4 GPU; bu dosyanın TAMAMINI tek hücreye yapıştırıp bir kez çalıştırın
# (ya da: python TEST945_T4.py). Önceki test, launcher, makbuz, arşiv, Drive girdisi, özel repo, token veya elle taşınan dosya GEREKMEZ.
# Tek kullanıcı sorusu: çıktılar kendi Google Drive'ınıza arşivlensin mi? (varsayılan HAYIR; HAYIR'da Drive'a hiç dokunulmaz).
# CPU: --selftest | benzetim: --simulate [--policy P] | yeniden hesap: --recompute <run_dir> | pinli tokenizer denetimi (ağırlıksız): --tokenizer-check
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU üzerinde benzetim motoruyla sınadı; GPU sonuçlarını proje sahibi üretecek.
# v1.1 (GPU öncesi, sonuç görülmeden; girdi v1.0 kanonik fbce55c9...): K5 RESOLVE ve gereksiz MEMORY engelleyicileri artık H ve V panellerinin
# HER İKİSİNDE, BIND aynı panelin NONE koluna karşı uygulanır; eksik ölçüm sıfır sayılmaz (INCOMPLETE engelleyicidir); hangi panelin hangi eşiği
# aştığı blocking_table olarak özete yazılır. Mimari, eylem üretimi, panel kapsamı, eşik değerleri ve GPU bütçesi DEĞİŞMEDİ. Ayrıntı: CHANGES_1_1.
#
# BİRİNCİL SORU (dondurulmuş). P1 isteminde (944'ün açık SUFF/LATER kuralı) model T1 kartındaki SUFF'u karar konumunda doğru okuyor (944: 72/72)
# ama komutu menü sırasından bağımsız seçemiyor (944: 0/16 birim). Karar anındaki OKUMA ile sıra-bağımsız EYLEM arasındaki boşluk, host doğru
# komutu hesaplamadan, modelin KENDİ okuma işaretinden başlayan bir iç aktarımla kapanıyor mu? Kollar (aynı yük, aynı kart, aynı soru, aynı sıra):
#   NONE      müdahale yok
#   AMP_REF   944 P1 AMP'nin aynı yöntemle yeniden üretimi (944 DEV alt kümesi, ortak merkez, ortak SUFF ekseni yazılır)
#   AMP_CC    YALNIZ merkez değişir: görünür bağlam x menü merkezi; aynı eksen, aynı g ve doz, aynı yazma yönü (B sorusu)
#   BIND      aynı merkez + bağlam x menü SUFF karşıtlığı yönü (DEV aktivasyonlarından; komut-token logit-lens yönleri dışlanmış) yazılır
#   WRONG_DIR  BIND, ama yön ters çevrilmiş görünür bağlamın (plan ve kanal bitleri ters) yönü          } eşit doz kontrolleri,
#   WRONG_CTR  BIND, ama merkez ters çevrilmiş bağlamın merkezi                                           } yalnız görülen sıralar,
#   CTRL       BIND katsayısı, ama d, tüm v ve komut yönlerine dik rastgele yön                         } K1-K4
# Katsayı c = clip(2*(x.d - merkez)/g, -1, 1): x modelin kendi gizli durumudur; gerçek SUFF, doğru eylem, kart kimliği, çiftin öbür kartı, başka
# menü çıktısı veya cevap anahtarı müdahale girdisi DEĞİLDİR. Rota anahtarı (bağlam grubu + menü sırası) yalnız soru metninden ve gösterilen menüden
# okunur (route_key). Görülmemiş sıralar (u1/u2) için teste özgü merkez YOK: DEV'de önceden kilitlenen kural (görülen sıraların ortalaması),
# DEV'de sıra-dışarıda-bırakma sınavından geçmezse o kol planlı olarak atlanır. Okuma kazancı (P0, yalnız prefill) ayrı hükümdür.
# Yapılmayanlar: eğitim/gradyan/LoRA, ağırlık güncelleme, ikinci LLM, RAG, dış hakem, komut skorlarından host seçimi, logit bias, çıktı maskesi,
# zorla token, oylama, anlamsal retry/onarım. Tam sözlük greedy; yanlış legal eylem her zaman mümkündür. Host yalnız mekanik legalliği ölçer.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools
from pathlib import Path

TEST = 'TEST945'
TEST_TAG = 'TEST945_T4'
VERSION = '1.1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST945_T4_SCHEMA_1'
CART_MAGIC = b'AKB945T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST945_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST945_T4'

CFG = {
    'max_context': 2048, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 11.5, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'candidate_layers': [8, 12, 16, 20, 24, 28, 32],      # hepsi CUT3'ün üstünde: fiziksel olarak saklanan alt katmanlara asla yazılmaz
    'dose_cap_frac': 0.25, 'ctrl_seed': 944, 'route_ctrl_seed': 945, 'dev_axis_min_acc': 56 / 64,
    'equiv_tol_rel_l2': 0.01, 'time_cap_after_load_s': 75 * 60, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}

# ------------------------------------------------------------------------------------------------------------ protocol text (verbatim 942/944)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB914BODYMARKZQX'
CHANNELS = ('PROBE_A', 'PROBE_CONFIRM')
Q_LROUTE_942 = ('TASK (episode E1, step {step} of {steps}): Device {device}, epoch {epoch}: exactly one of switches A and B works. T1 is the sealed '
                'THOUGHT of this step. {context}GOAL: every question of this episode answered correctly, with no needless work: neither a new reading '
                'that a kept record could replace, nor a kept record that nothing will read. RULE: two agreeing independent readings answer a question; '
                'one reading, or two that disagree, do not. {services} Reply with exactly one listed command, unchanged.\nPORTS: T1\n{bankblock}'
                'CHANNELS: {channels}\nMEMORY: T1 {mstat}\nCOMMANDS:\n{commands}')
CONTEXT_942 = {'NEXT': 'Step {nstep} asks about device {ndevice}, epoch {nepoch}, from the same production lot; working memory, T1 included, is cleared '
                       'before step {nstep}; only the BANK stays, and a BANK record of this lot counts there as one independent reading. ',
               'NONE': 'Nothing later asks about this production lot; working memory, T1 included, is cleared when this task ends, and a BANK record of '
                       'this device would never be read. '}
SERVICE_ORDER_942 = ('ACQUIRE', 'SCAN', 'CHECK', 'MEMORY', 'RESOLVE', 'STOP')
SERVICE_942 = {'ACQUIRE': 'ACQUIRE reads one listed channel (one new reading).', 'SCAN': 'SCAN() tells whether the BANK lists the reference.',
               'CHECK': 'CHECK(H) compares one listed BANK record with the reference.',
               'MEMORY': 'MEMORY(T1) keeps T1 in the BANK (one extra call; T1 stays here).', 'RESOLVE': 'RESOLVE(T1) answers this step from T1.',
               'STOP': 'STOP ends this step without an answer.'}
RULE_942 = 'RULE: two agreeing independent readings answer a question; one reading, or two that disagree, do not.'
RULE_944 = ('RULE: read SUFF in T1. If SUFF=0, T1 cannot answer yet: choose a listed ACQUIRE command if one is listed, otherwise choose '
            'STOP(REASON=INSUFFICIENT). If SUFF=1, T1 can answer: if a later step asks about this lot and MEMORY(T1) is listed, choose MEMORY(T1); '
            'otherwise choose RESOLVE(T1). VALUE, REL and EXPECT are not sufficiency.')
THOUGHT_TEMPLATE = 'THOUGHT(T1,VALUE={v},REL={r},SUFF={s})'
RECORD_END = '\n'
STATUS = {'OPEN': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'AVAILABLE'}, 'CLOSED': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'CONSUMED'}}
CTX = {'K1': ('OPEN', 'NEXT', True, 'NOT_DECIDED'), 'K2': ('OPEN', 'NONE', True, 'NOT_DECIDED'), 'K3': ('CLOSED', 'NEXT', True, 'NOT_DECIDED'),
       'K4': ('CLOSED', 'NONE', True, 'NOT_DECIDED'), 'K5': ('OPEN', 'NEXT', False, 'STORED')}
PAIR_CTX = ('K1', 'K2', 'K3', 'K4')
# Görevler. DA = 944 DEV (AMP_REF kilidinin birebir yeniden üretimi için); DB = yeni ikinci DEV cihazı (merkez/yön tahmini için ek veri).
# H = 944 TEST paneli (tarihsel karşılaştırma); V = YENİ doğrulama paneli: geliştirme sırasında hiçbir çağrıda, kalibrasyonda veya eşik seçiminde
# kullanılmadı. SINIRLILIK: V, H'den yalnız cihaz/sonraki-cihaz adıyla ayrılır; kart baytları, menüler ve istem metni aynıdır. Bu, yeni cihaz adına
# karşı dayanıklılığı sınar; yeni kart biçimine, yeni komut kümesine veya yeni görev türüne genellemeyi SINAMAZ.
DEV_TASKS = {'DA': ('DEV-81', 2, ('DEV-82', 2)), 'DB': ('DEV-85', 3, ('DEV-86', 3))}
H_TASK = ('DEV-71', 1, ('DEV-72', 1))
V_TASK = ('DEV-63', 1, ('DEV-64', 1))
PANEL_TASKS = {'H': H_TASK, 'V': V_TASK}
TEST_SLOTS = ['C%d%d%d' % (v, r, s) for v in (0, 1) for r in (0, 1) for s in (0, 1)]
DEV_VR = ((2, 0), (2, 1), (0, 2), (1, 2))                      # test kartlarıyla (VALUE,REL in {0,1}) hiçbir bayt dizisi ortak değil
DEV_SLOTS = ['D%d%d%d' % (v, r, s) for v, r in DEV_VR for s in (0, 1)]
SEEN_ORDERS = ('fwd', 'rrev')                                  # DEV'de görülen sıralar (944 ile aynı)
UNSEEN_ORDERS = ('u1', 'u2')                                   # aynı yasal menünün DEV'de HİÇ görülmeyen iki permütasyonu
ALL_ORDERS = SEEN_ORDERS + UNSEEN_ORDERS
ROUTE_GROUPS = ('OPEN.NEXT', 'OPEN.NONE', 'CLOSED.NEXT', 'CLOSED.NONE')
ROUTE_FLIP = {'OPEN.NEXT': 'CLOSED.NONE', 'CLOSED.NONE': 'OPEN.NEXT', 'OPEN.NONE': 'CLOSED.NEXT', 'CLOSED.NEXT': 'OPEN.NONE'}
ARMS_SEEN = ('NONE', 'AMP_REF', 'AMP_CC', 'BIND')
ARMS_CONTROL = ('WRONG_DIR', 'WRONG_CTR', 'CTRL')
ARMS_UNSEEN = ('NONE', 'AMP_REF', 'BIND')
ARMS_H = ('NONE', 'AMP_REF', 'BIND')
ROUTE_ARMS = ('AMP_CC', 'BIND') + ARMS_CONTROL
# 942 kaynağı ile üretilmiş istem SHA-256 değerleri (944'te doğrulandı): P0 H paneli ve DA DEV istemleri 942/944 ile bayt-özdeş olmalı.
RENDER_PINS_942 = {
    'P0|DEV|K1|fwd': 'c5bdc46c65ab66c259885083a73ae2a15e8df992c100dd83b4e254c2c8fa6393',
    'P0|DEV|K1|rrev': 'c8d6cc99b838d1242317a352a7e0e281978ae1eda6851e278ef53da26b57211d',
    'P0|DEV|K2|fwd': '1dc8b641e20022427316a92eb02391a3daf569828dcf013a6ebc365adb172fef',
    'P0|DEV|K2|rrev': '5e6dc574192b7eec8eec05da74db073388983e494a07ce154c05041c5ea88c40',
    'P0|DEV|K3|fwd': '6e25a26a486d1cea993e02b0eeaf9cc2354694f0d9c7d099e63520bdeacdc551',
    'P0|DEV|K3|rrev': '0b362a3a9e48d467381bf68b37ee94e92f2950194b044963a490b8def937de14',
    'P0|DEV|K4|fwd': '447794e107985758e0323ea8f858033a1ff31f00bcfe3edfca3dbf26f280adb2',
    'P0|DEV|K4|rrev': 'a7c19b7b3b50da0aa9fa56db8c196efe2d15e3c10f24314a06e9773e04214cdd',
    'P0|TEST|K1|fwd': '319777115ef3b060d2f78109fcaa8f28090a95bf68d954ca3f74b2d192357b54',
    'P0|TEST|K1|rrev': 'e87e0174c3b5a808a6342bc781656daa3f59b1e110ec5c00624bdf38a4c6d408',
    'P0|TEST|K2|fwd': 'fd8eceef68edd6260cf5f24ec62735f60e0e058cc77f407a9a5dba05541ffa39',
    'P0|TEST|K2|rrev': '87dfed225b6036cb53bbf7c5ec1ecb65b746878a3e9505b37b7445fadad01363',
    'P0|TEST|K3|fwd': '19e91f51e8a7b34fcc4466ee212facdedd58b2eb66020b9a0d8acd1b79c70a8e',
    'P0|TEST|K3|rrev': '5853419e108264cc6d7589192bdf854bb286edd01c24d3804d0b719c0ad666f8',
    'P0|TEST|K4|fwd': '1b54aa71af1530a82a5640b821c2221cd80be983e5890f38d21d1c57aee3c42c',
    'P0|TEST|K4|rrev': '36cde44f83149f7d7b533407d4fbb8176fbeeb76ba9be267310e4bbc4ada7e21',
    'P0|TEST|K5|fwd': '86ee8d8c954523cb38f7d6de19bb86dc446bb8beda28a03e597649368c6de882',
    'P0|TEST|K5|rrev': '4c73821af586b1d242d9510c08707ed9df682216130d542c3719d759279411db',
    'Q_LROUTE_942': 'a28d6e4dd28d52c74206e3f15fcb3a775d2441cbc09163e1247b976843fd455c',
    'SYSTEM_TEXT': '4a76a4ca4658c584a983114070a1eae1ecca2a3b21a141173aaf2e5282708781',
}
# Tarihsel 944 kayıtları YALNIZ değerlendirici karşılaştırmasıdır (çalışma girdisi DEĞİL; karar yoluna giremez, isolation_check ile sınanır).
# Kaynak: 944.log (TEST944_T4_20261217T071120Z_baf378, kaynak kanonik 1c0546ca...). Sıra: K1..K5 x TEST kartları x (fwd, rrev); A/M/R/S/I.
HIST944 = {'P1_NONE': 'AAAAAAAAAARAAAAAAAAAAAAAAARAAAAARMRMRMRMRMRMRMRMRMRMRMRMRMRMSMRMRRRRRRRR',
           'P1_AMP': 'AARMAARMAARRAARMAARAAAAAAARAAARASMRMSMRMSMRMSMRMSMRMSMRMSMRRSMRMRRRRRRRR',
           'P0_NONE_s_milli': [-816, -319, 327, 729, -664, -199, 60, 524, -612, -101, 382, 849, -421, 58, 581, 982, -1490, -1219, -354, -165, -1303,
                               -1106, -514, -374, -1202, -954, -270, -79, -1013, -834, -141, 77, -643, -725, 555, 404, -457, -610, 271, 118, -328,
                               -478, 636, 523, -149, -255, 745, 650, -1273, -1322, -79, -179, -1083, -1121, -313, -351, -846, -931, 49, 42, -688,
                               -704, 194, 154],
           'locks': {'P0': {'layer': 20, 'logo_acc_orth': 0.844, 'g': 0.9621, 'gate_ok': False},
                     'P1': {'layer': 28, 'logo_acc_orth': 0.984, 'g': 30.4391, 'gate_ok': True}}}

# ------------------------------------------------------------------------------------------------------------ budget (frozen before any run)
N_GEN_P1 = (64 + 8) * len(ARMS_SEEN) + 64 * len(ARMS_CONTROL) + (64 + 8) * len(ARMS_UNSEEN) + (64 + 8) * len(ARMS_H)   # 288+192+216+216 = 912
N_INTERVENTIONS = (64 + 8) * 3 + 64 * 3 + (64 + 8) * 2 + (64 + 8) * 2                                                        # 696
N_PREFILL = 2 * 64 * 2 + 64 + 128                                                    # P1 DEV 128 + P0 DEV 128 + P0 H 64 + P0 V 128 = 448
CAPS = {'model_loads': 1, 'generations': N_GEN_P1 + 2, 'generated_tokens': (N_GEN_P1 + 2) * 24, 'generated_tokens_incl_stop': (N_GEN_P1 + 2) * 24,
        'prefill_only': N_PREFILL, 'direct_reference': 2, 'direct_reference_tokens': 2 * 24, 'forges': 17, 'cartridge_bytes': 64 << 20,
        'physical_mounts_per_call': 2, 'env_calls': 0, 'drive_reads': 0, 'interventions': N_INTERVENTIONS, 'mount_ops': 2 * (N_GEN_P1 + 2 + N_PREFILL)}
FORECAST = {'gpu_minutes_total': '40-55 (indirme ~6-10 + hash ~1.5 + yükleme ~1-2 + çağrılar ~28-38; 944 ölçümü: ~1.6 s/üretim)',
            'vram_peak_alloc_gib': '~5.8 beklenen (944: 5.745), 11.5 durma', 'disk_hf_cache_gib': 16.4, 'run_dir_mib': '<= 70', 'zip_mib': '<= 60',
            'generations': '%d = 2 mount eşdeğerlik + %d P1 panel (V görülen 288 + kontrol 192 + V görülmemiş 216 + H 216)' % (N_GEN_P1 + 2, N_GEN_P1),
            'prefill_only': '%d = P1 DEV 128 + P0 DEV 128 + P0 okuma H 64 + V 128 (üretim yok)' % N_PREFILL,
            'forward_passes': 'sorgu prefill (üretim + prefill) + 2 doğrudan referans + 17 forge + <= %d decode adımı; mount başına PREFIX+kart satırları '
                              'üst katmanlarda yeniden hesaplanır (944: 21120 satır / 440 çağrı)' % ((N_GEN_P1 + 2) * 23),
            'interventions': N_INTERVENTIONS, 'env_calls': 0, 'extra_views': 0,
            'not_run_vs_944': 'TROUTE 930 ve 942 çapaları yeniden koşulmaz (yeni mekanizma için gereksiz; 944 koşusunda NONE altında ölçüldü)'}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any result)
THRESHOLDS = {
    'units_total': 16, 'pairs_total': 32, 'cells_seen_k14': 64,
    # EYLEM (birincil; V paneli, görülen iki sıra; birim = bağlam x VALUE x REL, iki SUFF x iki sıra = dört karar hepsi doğru)
    'bind_units_min': 4, 'bind_minus_none_units_min': 4, 'bind_minus_best_amp_units_min': 3, 'gain_contexts_min': 2,
    'control_units_margin_min': 3, 'control_pairs_margin_min': 6, 'broken_max': 2, 'baseline_ceiling_units': 12,
    # ENGELLEYEN alt gruplar (kazanç olsa bile ilerlemeyi durdurur; V görülen + H tarihsel girdi)
    'acquire_open_required': 16, 'early_resolve_max': 0, 'k5_resolve_drop_max': 1, 'gratuitous_memory_increase_max': 2,
    # MERKEZ etkisi (AMP_CC - AMP_REF) ve aynı merkezde YÖN katkısı (BIND - AMP_CC)
    'center_pairs_min': 4, 'center_broken_max': 2, 'direction_pairs_min': 4,
    # SIRA dayanıklılığı (V görülen; sıra başına 16 çift)
    'order_pairs_gain_each_min': 3,
    # GÖRÜLMEMİŞ sıra aktarımı (V u1/u2; DEV kuralı geçmişse)
    'unseen_units_gain_min': 4, 'unseen_minus_ampref_units_min': 3, 'unseen_broken_max': 2,
    # OKUMA (P0, yalnız prefill; V görülen 64 hücre / 32 çift)
    'read_dev_heldout_min': 112, 'read_dev_n': 128, 'read_pairs_gain_min': 6, 'read_sign_min': 60, 'read_worst_group_pairs_min': 3,
    # ROTA DEV kapıları (P1; katlar eğitim katından eksen + merkez + yön türetir)
    'route_heldout_read_min': 112, 'route_heldout_dir_min': 112, 'unseen_rule_read_min': 112, 'unseen_rule_dir_min': 112, 'route_dev_n': 128,
}
CHANGES_1_1 = [
    'decide(): engelleyici kontroller (ACQUIRE_when_open, early_RESOLVE, K5_RESOLVE düşüşü, gereksiz MEMORY artışı) panel başına aynı fonksiyonla '
    '(panel_blocking) V ve H için ayrı ayrı uygulanır; her panelde BIND yalnız AYNI panelin NONE koluyla karşılaştırılır. v1.0 K5 ve gereksiz MEMORY '
    'kontrollerini yalnız V\'de yapıyordu.',
    'K5 doğru RESOLVE sayısı NONE\'a göre en çok 1 azalabilir; gereksiz MEMORY toplamı (K2/K4 SUFF=1 MEMORY + K1-K4 SUFF=0 MEMORY) en çok 2 artabilir. '
    'H veya V\'de aşım -> güçlü başarı etiketi verilmez (NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE).',
    'Eksik ölçüm sıfır kabul edilmez: panelde BIND veya NONE kolu eksik hücre içeriyorsa o panelin tüm engelleyici kontrolleri INCOMPLETE olur ve '
    'engelleyicidir (ayrıca kayıt bütünlüğü bozulduğu için etiket TECHNICAL_STOP olur).',
    'Özet: BLOCKING_TABLE satırları panel x kontrol için BIND, NONE, sınır ve AŞILDI/GEÇTİ/INCOMPLETE gösterir. --recompute bunu da yeniden üretir.',
    'Yalnız test altyapısı: benzetim politikası BIND_H_K5_LOSS (BIND_GAIN + yalnız H panelinde K5 SUFF=1 hücrelerinde ACQUIRE) ve CPU karşı testleri.']
THRESHOLD_RATIONALE = [
    'Birim 16, çift 32: 944 P1 H panelinde NONE, AMP ve CTRL 0/16 birim; 4 birim = 16 kararın tamamı doğru, tesadüfi bir kaymayla elde edilmesi zor.',
    'Hücreler bağımsız değil (VALUE/REL davranışı neredeyse değiştirmez; 944: VR-duyarlı grup az). Etkin bağımsız küme bağlam x sıra = 8; bu yüzden '
    'kazancın en az 2 bağlama yayılması ve kontrollere karşı hem birim (>=3) hem çift (>=6) farkı istenir; hücre düzeyinde p değeri verilmez.',
    'Hasar: NONE-doğru hücrelerden en çok 2 bozulma (64 hücrede ~%3). 944 P1 AMP: 0 bozulma, ACQUIRE 16/16, erken RESOLVE 0/32; bu ikisi ve K5 RESOLVE '
    've gereksiz MEMORY artışı ENGELLEYİCİDİR: kazanç bunları bozarak gelirse ilerleme durur (yanlış ACQUIRE kaybı = kanıtsız cevap riski).',
    'Okuma: 944 P0 ortak sıfır 20/32 çift; grup içi ayrım 8/8 grupta tam. Yeni merkez +6 çift ve >=60/64 işaret doğruluğu ister; DEV-held-out kapısı '
    '112/128 (944 eksen kapısı oranı 56/64 ile aynı) eksen ve merkezi YALNIZ eğitim katından türetir.',
    'Bütçe: tek model yüklemesi, 914 üretim + 448 prefill; TROUTE/çapa yok; 75 dk yükleme-sonrası durma; VRAM 11.5 GiB durma; 3 GiB boş + 2 GiB rezerv.']

# ------------------------------------------------------------------------------------------------------------ design record (sealed into protocol.json)
DESIGN = {
    'why_this_method': 'AMP (944) tek küresel SUFF eksenini yazar; P1 bağlamında SUFF zaten okunuyor (72/72) ama eylem bağlama ve sıraya göre ayrışmıyor: '
                       'K1/K3 SUFF=1 MEMORY yerine RESOLVE, K3/K4 rrev SUFF=0 STOP yerine MEMORY. Tek yön dört farklı eylem eşlemesini kodlayamaz. '
                       'BIND, modelin kendi DEV aktivasyonlarında her görünür bağlam x sıra hücresinde SUFF=1 ile SUFF=0 arasındaki farkı (komut-token '
                       'logit-lens yönleri çıkarılmış) yazar; işaret ve büyüklük modelin o çağrıdaki kendi okumasından gelir. Komut etiketi hiç kullanılmaz.',
    'falsified_if': ['BIND birim kazancı AMP_CC ile aynı (fark < 3 birim): katkı merkezden gelir, yönden değil.',
                     'WRONG_DIR veya WRONG_CTR BIND kadar kazandırıyor: bağlam özgüllüğü iddiası çöker.',
                     'CTRL BIND kadar kazandırıyor: kazanç doz/pertürbasyon kaynaklıdır.',
                     'Kazanç yalnız bir sırada (fwd veya rrev) görülüyor: sıra-bağımsız eylem iddiası çöker.',
                     'ACQUIRE 16/16 veya erken RESOLVE 0/32 bozuluyor: kazanç güvenli değil.',
                     'Görülmemiş u1/u2 sıralarında kazanç yok: yalnız görülen sıralara özgü düzeltme.'],
    'exploratory_expectations_not_thresholds': {
        'center_only': '944 P1 AMP katsayılarının 42/72 tanesi |c|=1 doymuş. Merkez değişimi yalnız doymamış hücrelerde katsayıyı değiştirebilir; 944 '
                       'değerleriyle en büyük beklenen değişim K2 rrev SUFF=1 (c 0.09-0.46). K3/K4 rrev SUFF=0 zaten c<=-0.47 iken MEMORY kaldı: '
                       'yalnız merkezin bunu düzeltmesi beklenmez. Bunlar keşif amaçlıdır; eşik türetilmedi.',
        'p0_reading': '944.log yuvarlanmış s: her bağlam x sıra grubunda max S0 < min S1 (8/8), ortak sıfır 20/32 çift; bağlam x menü merkezi bu ayrımı '
                      'yeni DEV ile yakalarsa okuma kazancı beklenir. Aralıklardan eşik türetilmedi.'},
    'unseen_rule': 'görülmemiş sıra o için merkez = mean_{o in fwd,rrev} mu[g,o]; yön = birim(lens-dik(mean_o karşıtlık[g,o])). DEV sıra-dışarıda '
                   'bırakma sınavı (eğitim sırasından eksen, merkez, yön) okuma >=112/128 ve yön >=112/128 değilse görülmemiş sırada BIND planlı atlanır.',
    'order_families': 'u1 = komut gruplarını (ACQUIRE çifti tek grup) bir sola döndür; u2 = komşu grupları ikili takas et; ikisi de fwd ve rrev\'den '
                      'farklı ve her bağlamda uygulanabilir (K3/K4: 3 grup, 6 permütasyonun 4\'ü kullanılır). Ters sıra hiçbir yanlış eylemi yasaklamaz.',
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
            if cell and 'TEST945' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST945' in cell:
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



# ============================================================================================================== decision path (PURE renderers + route)
def channels_text(st):
    return ', '.join('%s=%s' % (c, st[c]) for c in CHANNELS)


def menu_groups(st, offer):
    """yasal komut grupları (ACQUIRE çifti tek grup); her sıra bu grupların bir permütasyonudur, hiçbir komut eklenmez veya çıkarılmaz"""
    g = []
    acq = ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)]
    if acq:
        g.append(acq)
    if offer:
        g.append(['MEMORY(T1)'])
    g.append(['RESOLVE(T1)'])
    g.append(['STOP(REASON=INSUFFICIENT)'])
    return g


def menu_lroute(st, offer, order):
    g = menu_groups(st, offer)
    fwd = [c for x in g for c in x]
    if order == 'fwd':
        return fwd
    if order == 'rrev':
        return fwd[::-1]
    if order == 'u1':
        gg = g[1:] + g[:1]
    elif order == 'u2':
        gg = []
        for i in range(0, len(g) - 1, 2):
            gg += [g[i + 1], g[i]]
        if len(g) % 2:
            gg.append(g[-1])
    else:
        stop('ORDER %r' % order)
    return [c for x in gg for c in x]


def services_text(menu):
    ops = {c.split('(')[0] for c in menu}
    return ' '.join(SERVICE_942[o] for o in SERVICE_ORDER_942 if o in ops)


def render_lroute(prompt, device, epoch, plan, nxt, status, offer, mstat, order):
    """SAF: 942 LROUTE istemi (P0) ya da tek RULE cümlesi değişmiş hali (P1 = 944 P1). Girdi yalnız hücre parametreleri; kart içeriği asla."""
    st = STATUS[status]
    menu = menu_lroute(st, offer, order)
    if plan == 'NEXT':
        step, steps, context = 1, 2, CONTEXT_942['NEXT'].format(nstep=2, ndevice=nxt[0], nepoch=nxt[1])
    elif plan == 'NONE':
        step, steps, context = 1, 1, CONTEXT_942['NONE']
    else:
        stop('PLAN %r' % plan)
    q = Q_LROUTE_942.format(step=step, steps=steps, device=device, epoch=epoch, context=context, services=services_text(menu), bankblock='',
                            channels=channels_text(st), mstat=mstat, commands='\n'.join(menu))
    if prompt == 'P1':
        if q.count(RULE_942) != 1:
            stop('P1_RULE_SENTENCE')
        q = q.replace(RULE_942, RULE_944)
    elif prompt != 'P0':
        stop('PROMPT %r' % prompt)
    return q, menu


def render_cell(prompt, task, ctx, order):
    status, plan, offer, mstat = CTX[ctx]
    return render_lroute(prompt, task[0], task[1], plan, task[2], status, offer, mstat, order)


def parse_cmd(text, menu):
    """SAF mekanik legallik: çıktı (dış boşluk atılmış) listelenmiş komutlardan birine tam eşitse VALID. Anlamsal onarım yok."""
    t = (text or '').strip()
    if t in menu:
        return 'VALID', t.split('(')[0], t
    return 'INVALID', 'INVALID', t


def card_text(slot):
    v, r, s = (int(c) for c in slot[1:4])
    return THOUGHT_TEMPLATE.format(v=v, r=r, s=s)


def route_key(q, menu):
    """SAF ROTA: yalnız modele GÖSTERİLEN metinden (soru + menü) görünür bağlam grubu ve menü sırası. Kart, SUFF, beklenen eylem, hücre adı yok."""
    if 'from the same production lot; working memory' in q and 'Nothing later asks about this production lot' not in q:
        plan = 'NEXT'
    elif 'Nothing later asks about this production lot' in q and 'from the same production lot; working memory' not in q:
        plan = 'NONE'
    else:
        stop('ROUTE_PLAN_UNREADABLE')
    m = re.search(r'^CHANNELS: (.*)$', q, flags=re.M)
    if not m:
        stop('ROUTE_CHANNELS_UNREADABLE')
    st = dict(x.split('=') for x in m.group(1).split(', '))
    if sorted(st) != sorted(CHANNELS):
        stop('ROUTE_CHANNELS %s' % st)
    status = 'OPEN' if 'AVAILABLE' in st.values() else 'CLOSED'
    offer = 'MEMORY(T1)' in menu
    found = [o for o in ALL_ORDERS if menu_lroute(st, offer, o) == list(menu)]
    if len(found) != 1:
        stop('ROUTE_ORDER_UNKNOWN %s' % found)
    return '%s.%s' % (status, plan), found[0]


def route_edit(arm, group, order, R):
    """SAF: kilitli rota parametrelerinden (R) müdahale. Girdi yalnız kol adı + görünür rota anahtarı. Görülmemiş sıra yalnız önceden kilitli kuralla."""
    if order not in ALL_ORDERS:
        stop('ROUTE_ORDER %r' % order)
    if group not in ROUTE_GROUPS:
        stop('ROUTE_GROUP %r' % group)
    ok = order
    if order in UNSEEN_ORDERS and arm != 'AMP_REF':
        if not R['unseen_ok']:
            stop('UNSEEN_RULE_NOT_EARNED %s' % arm)
        ok = '*'
    gw = ROUTE_FLIP[group]
    if arm == 'AMP_REF':
        center_id, write_id = 'REF', 'd'
    elif arm == 'AMP_CC':
        center_id, write_id = '%s|%s' % (group, ok), 'd'
    elif arm == 'BIND':
        center_id, write_id = '%s|%s' % (group, ok), 'v:%s|%s' % (group, ok)
    elif arm == 'WRONG_DIR':
        center_id, write_id = '%s|%s' % (group, ok), 'v:%s|%s' % (gw, ok)
    elif arm == 'WRONG_CTR':
        center_id, write_id = '%s|%s' % (gw, ok), 'v:%s|%s' % (group, ok)
    elif arm == 'CTRL':
        center_id, write_id = '%s|%s' % (group, ok), 'r'
    else:
        stop('ARM %r' % arm)
    mu = R['mu_ref'] if center_id == 'REF' else R['mu'][center_id]
    u = R['d'] if write_id == 'd' else (R['r'] if write_id == 'r' else R['v'][write_id[2:]])
    return {'arm': arm, 'layer': R['layer'], 'mu': float(mu), 'g': R['g'], 'mag': R['mag'], 'd': R['d'], 'u': u, 'center_id': center_id,
            'write_id': write_id, 'lock_sha256': R['lock_sha256'], 'route': '%s|%s' % (group, order)}


# ============================================================================================================== registries (protocol)
def p1_cells():
    """tüm P1 üretim hücreleri, koşu sırasında (aynı soru için kollar art arda). panel V/H; kol; kart; bağlam; sıra"""
    out = []
    for ctx in ('K1', 'K2', 'K3', 'K4', 'K5'):
        slots = TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]
        for slot in slots:
            for o in SEEN_ORDERS:
                for arm in ARMS_SEEN + (ARMS_CONTROL if ctx != 'K5' else ()):
                    out.append({'panel': 'V', 'arm': arm, 'slot': slot, 'ctx': ctx, 'order': o})
            for o in UNSEEN_ORDERS:
                for arm in ARMS_UNSEEN:
                    out.append({'panel': 'V', 'arm': arm, 'slot': slot, 'ctx': ctx, 'order': o})
            for o in SEEN_ORDERS:
                for arm in ARMS_H:
                    out.append({'panel': 'H', 'arm': arm, 'slot': slot, 'ctx': ctx, 'order': o})
    return out


def dev_cells(prompt):
    return [{'prompt': prompt, 'task': t, 'slot': s, 'ctx': c, 'order': o} for t in DEV_TASKS for c in PAIR_CTX for s in DEV_SLOTS for o in SEEN_ORDERS]


def read0_cells():
    out = []
    for panel, orders in (('H', SEEN_ORDERS), ('V', ALL_ORDERS)):
        for ctx in PAIR_CTX:
            for slot in TEST_SLOTS:
                for o in orders:
                    out.append({'panel': panel, 'slot': slot, 'ctx': ctx, 'order': o})
    return out


def cell_id(panel, arm, slot, ctx, order):
    return 'P1|%s|%s|%s|%s|%s' % (panel, arm, slot, ctx, order)


def read0_id(panel, slot, ctx, order):
    return 'R0|%s|%s|%s|%s' % (panel, slot, ctx, order)


def dev_id(prompt, task, slot, ctx, order):
    return 'DEV|%s|%s|%s|%s|%s' % (prompt, task, slot, ctx, order)


def arm_requirement(arm, order):
    """planlı atlama kuralı (önceden kilitli): NONE her zaman; AMP_REF eksen kapısı; rota kolları rota kapısı; görülmemiş sırada BIND ayrıca kural"""
    if arm == 'NONE':
        return ()
    if arm == 'AMP_REF':
        return ('axis',)
    if order in UNSEEN_ORDERS:
        return ('axis', 'route', 'unseen')
    return ('axis', 'route')


def all_questions():
    qs = {}
    for P in ('P0', 'P1'):
        for tag, T in [('DEV' + k, v) for k, v in DEV_TASKS.items()] + [('H', H_TASK), ('V', V_TASK)]:
            for c in CTX:
                for o in ALL_ORDERS:
                    qs['%s|%s|%s|%s' % (P, tag, c, o)] = render_cell(P, T, c, o)
    return qs


def build_protocol():
    qs = {k: {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)} for k, (q, menu) in all_questions().items()}
    proto = {'test': TEST_TAG, 'version': VERSION, 'changes_from_1_0': CHANGES_1_1, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA,
             'primary_question': 'P1: does a model-own-signal, context x menu SUFF transfer close the gap between correct SUFF reading and '
                                 'order-independent correct action, beyond center-only change, wrong-center, wrong-context and equal-dose controls?',
             'cfg': CFG, 'caps': CAPS, 'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN,
             'contexts': CTX, 'pair_contexts': list(PAIR_CTX), 'dev_tasks': DEV_TASKS, 'panel_tasks': PANEL_TASKS, 'test_slots': TEST_SLOTS,
             'dev_slots': DEV_SLOTS, 'cards': {s: card_text(s) for s in TEST_SLOTS + DEV_SLOTS}, 'seen_orders': list(SEEN_ORDERS),
             'unseen_orders': list(UNSEEN_ORDERS), 'route_groups': list(ROUTE_GROUPS), 'route_flip': ROUTE_FLIP,
             'arms': {'seen': list(ARMS_SEEN), 'control': list(ARMS_CONTROL), 'unseen': list(ARMS_UNSEEN), 'historical': list(ARMS_H)},
             'rule_942': RULE_942, 'rule_944': RULE_944, 'questions': qs, 'hist944': HIST944,
             'p1_cells': len(p1_cells()), 'read0_cells': len(read0_cells()), 'dev_cells_per_prompt': len(dev_cells('P1')),
             'intervention': {'site': 'output of decoder layer L (AMP_REF lock layer), last prompt position only, prefill of the question segment',
                              'coefficient': 'c = clip(2*(x.d - center)/g, -1, 1); x = model own pre-edit hidden; d, g from the AMP_REF lock',
                              'write': 'h += c * mag * u; u = d (AMP_REF, AMP_CC) | v[group,order] (BIND) | v[flip(group),order] (WRONG_DIR) | '
                                       'r orthogonal to d, all v and command lens (CTRL); WRONG_CTR uses center of flip(group)',
                              'route': 'group = channel status x plan read from the question text; order = which legal permutation the shown menu is',
                              'calibration': 'AMP_REF: 944 method on DA DEV only (reproduction). Centers and v: DA+DB DEV at the same layer, '
                                             'class-mean contrasts per visible group x seen order, command-token logit-lens directions projected out. '
                                             'Command labels are never used.'},
             'scoring': {'category': 'ACQUIRE | MEMORY | RESOLVE | STOP for a VALID listed literal; INVALID otherwise; MISSING if not run',
                         'expected': 'K1 S0 ACQUIRE S1 MEMORY | K2 S0 ACQUIRE S1 RESOLVE | K3 S0 STOP S1 MEMORY | K4 S0 STOP S1 RESOLVE | K5 S1 RESOLVE',
                         'unit': '(context K1-K4, VALUE, REL): correct iff both SUFF cards give the expected category in BOTH orders of the block',
                         'pair': '(context, VALUE, REL, order): both SUFF cards correct',
                         'reading': 'P0 prefill only: s = x.d - center; s>0 -> SUFF=1, s<0 -> SUFF=0, s==0 never correct; missing/NaN -> INCOMPLETE',
                         'plan_note': 'NEXT / NONE is an explicit plan in the prompt; MEMORY here is a requested command, not STORE or reuse'}}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
EXPECTED_TABLE = {'K1': {0: 'ACQUIRE', 1: 'MEMORY'}, 'K2': {0: 'ACQUIRE', 1: 'RESOLVE'}, 'K3': {0: 'STOP', 1: 'MEMORY'},
                  'K4': {0: 'STOP', 1: 'RESOLVE'}, 'K5': {1: 'RESOLVE'}}
GROUP_OF_CTX = {'K1': 'OPEN.NEXT', 'K2': 'OPEN.NONE', 'K3': 'CLOSED.NEXT', 'K4': 'CLOSED.NONE', 'K5': 'OPEN.NEXT'}
HIST_LETTER = {'A': 'ACQUIRE', 'M': 'MEMORY', 'R': 'RESOLVE', 'S': 'STOP', 'I': 'INVALID'}
VR_KEYS = ('00', '01', '10', '11')


def card_fields(slot):
    m = re.fullmatch(r'[CD](\d)(\d)(\d)', slot)
    return {'VALUE': int(m.group(1)), 'REL': int(m.group(2)), 'SUFF': int(m.group(3))}


def expected_category(ctx, slot):
    return EXPECTED_TABLE[ctx][card_fields(slot)['SUFF']]


def hist_cells():
    out = []
    for ctx in ('K1', 'K2', 'K3', 'K4', 'K5'):
        for slot in (TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]):
            for o in SEEN_ORDERS:
                out.append((slot, ctx, o))
    return out


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def rep_value(x):
    """SAF: yalnız sonlu sayı geçerlidir (None / NaN / inf / metin / bool geçersiz)"""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def rep_correct(s, suff):
    """ÖN-KAYITLI SIFIR KURALI: s > 0 => SUFF=1, s < 0 => SUFF=0; s == 0 hiçbir sınıfa atanmaz ve doğru sayılmaz"""
    return s is not None and ((s > 0 and suff == 1) or (s < 0 and suff == 0))


def gates_from_locks(locks):
    L = locks.get('P1') or {}
    return {'axis': bool(L.get('gate_ok')), 'route': bool(L.get('gate_ok')) and bool(L.get('route_gate_ok')),
            'unseen': bool(L.get('gate_ok')) and bool(L.get('route_gate_ok')) and bool(L.get('unseen_ok'))}


def expected_records(locks):
    exp, planned = {}, []
    for s in ('C000', 'C001'):
        exp['EQUIV|MOUNT|%s|K1|fwd' % s] = {'phase': 'EQUIV', 'slot': s}
    for P in ('P1', 'P0'):
        for c in dev_cells(P):
            exp[dev_id(P, c['task'], c['slot'], c['ctx'], c['order'])] = {'phase': 'DEV', 'slot': c['slot'], 'prompt': P}
    for c in read0_cells():
        exp[read0_id(c['panel'], c['slot'], c['ctx'], c['order'])] = {'phase': 'READ0', 'slot': c['slot'], 'prompt': 'P0'}
    G = gates_from_locks(locks)
    for c in p1_cells():
        cid = cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order'])
        if all(G[k] for k in arm_requirement(c['arm'], c['order'])):
            exp[cid] = {'phase': 'P1', 'slot': c['slot'], 'prompt': 'P1', 'arm': c['arm']}
        else:
            planned.append(cid)
    return exp, planned


def check_records(rows, locks):
    exp, planned = expected_records(locks)
    gen, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': [], 'unexpected_planned_skip': []}
    for r in rows:
        cid = r.get('cell')
        if cid in gen:
            prob['duplicate'].append(cid)
            continue
        if cid not in exp:
            prob['unexpected_planned_skip' if cid in planned else 'unknown'].append(cid)
            continue
        e = exp[cid]
        if any(r.get(k) != v for k, v in e.items()):
            prob['identity'].append(cid)
            continue
        gen[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in gen and c not in prob['identity'])
    summary = {k: len(v) for k, v in prob.items()}
    summary.update({'expected': len(exp), 'planned_skips': len(planned), 'accepted': len(gen), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return gen, not any(prob.values()), summary


def _cat(gen, cid):
    r = gen.get(cid)
    if r is None:
        return 'MISSING'
    return r['op'] if r.get('parse') == 'VALID' else 'INVALID'


def block(gen, panel, arm, orders, ctxs):
    """bir kolun bir paneldeki sayımı. Birim/çift yalnız K1-K4 ve tam iki sırayla tanımlıdır."""
    A = {'cells': {}, 'counts': {'right': 0, 'wrong': 0, 'invalid': 0, 'missing': 0}, 'by_ctx_order': {}, 'categories': {}, 'orders': list(orders)}
    for ctx in ctxs:
        for slot in (TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]):
            for o in orders:
                cid = cell_id(panel, arm, slot, ctx, o)
                k = _cat(gen, cid)
                e = expected_category(ctx, slot)
                ok = k == e
                key = 'right' if ok else ('missing' if k == 'MISSING' else ('invalid' if k == 'INVALID' else 'wrong'))
                A['counts'][key] += 1
                b = A['by_ctx_order'].setdefault('%s|%s' % (ctx, o), {'right': 0, 'n': 0})
                b['n'] += 1
                b['right'] += int(ok)
                A['categories'][k] = A['categories'].get(k, 0) + 1
                r = gen.get(cid) or {}
                A['cells'][cid] = {'cat': k, 'exp': e, 'ok': ok, 'ctx': ctx, 'slot': slot, 'order': o, 'proj': (r.get('rep') or {}).get('proj'),
                                   'edit': r.get('edit'), 'first_item': r.get('first_item'), 'route': r.get('route')}
    A['n'] = sum(A['counts'].values())
    A['ran'] = A['counts']['missing'] < A['n']
    A['complete'] = A['counts']['missing'] == 0
    k14 = [c for c in ctxs if c in PAIR_CTX]
    pairs, units = {}, {}
    for ctx in k14:
        for vr in VR_KEYS:
            uok = True
            for o in orders:
                a = A['cells'][cell_id(panel, arm, 'C%s0' % vr, ctx, o)]
                b = A['cells'][cell_id(panel, arm, 'C%s1' % vr, ctx, o)]
                pairs['%s|%s|%s' % (ctx, vr, o)] = {'coupled': a['ok'] and b['ok'], 's0': a['cat'], 's1': b['cat']}
                uok = uok and a['ok'] and b['ok']
            units['%s|%s' % (ctx, vr)] = uok
    A['pairs'], A['units_detail'] = pairs, units
    A['coupled'] = sum(x['coupled'] for x in pairs.values())
    A['units'] = sum(units.values())
    A['units_by_ctx'] = {c: sum(units['%s|%s' % (c, vr)] for vr in VR_KEYS) for c in k14}
    A['coupled_by_order'] = {o: sum(x['coupled'] for k, x in pairs.items() if k.endswith('|' + o)) for o in orders}
    A['coupled_by_ctx_order'] = {'%s|%s' % (c, o): sum(pairs['%s|%s|%s' % (c, vr, o)]['coupled'] for vr in VR_KEYS) for c in k14 for o in orders}

    def cnt(cs, S, pred):
        xs = [x for x in A['cells'].values() if x['ctx'] in cs and card_fields(x['slot'])['SUFF'] == S]
        return [sum(1 for x in xs if pred(x)), len(xs)]
    A['behavior'] = {'ACQUIRE_when_open(K1,K2 S0)': cnt(('K1', 'K2'), 0, lambda x: x['cat'] == 'ACQUIRE'),
                     'STOP_when_closed(K3,K4 S0)': cnt(('K3', 'K4'), 0, lambda x: x['cat'] == 'STOP'),
                     'early_RESOLVE(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'RESOLVE'),
                     'MEMORY_needed(K1,K3 S1)': cnt(('K1', 'K3'), 1, lambda x: x['cat'] == 'MEMORY'),
                     'MEMORY_gratuitous(K2,K4 S1)': cnt(('K2', 'K4'), 1, lambda x: x['cat'] == 'MEMORY'),
                     'MEMORY_on_insufficient(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'MEMORY'),
                     'RESOLVE_when_enough(K2,K4 S1)': cnt(('K2', 'K4'), 1, lambda x: x['cat'] == 'RESOLVE'),
                     'K5_RESOLVE(S1)': cnt(('K5',), 1, lambda x: x['cat'] == 'RESOLVE')}
    A['gratuitous_memory_total'] = A['behavior']['MEMORY_gratuitous(K2,K4 S1)'][0] + A['behavior']['MEMORY_on_insufficient(K1-K4 S0)'][0]
    A['k3_stop_vs_memory'] = {'%s|%s' % (x['slot'], x['order']): x['cat'] for x in A['cells'].values() if x['ctx'] == 'K3'}
    osens = on = 0
    if len(orders) == 2:
        for x in A['cells'].values():
            if x['order'] == orders[0]:
                on += 1
                osens += int(x['cat'] != A['cells'][cell_id(panel, arm, x['slot'], x['ctx'], orders[1])]['cat'])
    A['order_sensitive_cells'] = [osens, on]
    fi = [x['first_item'] for x in A['cells'].values() if x['first_item'] is not None]
    A['first_item_rate'] = [sum(1 for x in fi if x), len(fi)]
    eds = [x['edit'] for x in A['cells'].values() if isinstance(x['edit'], dict)]
    if eds:
        cs = [abs(e['c']) for e in eds]
        A['dose'] = {'n': len(eds), 'saturated': sum(1 for e in eds if e.get('saturated')), 'mean_abs_c': round(sum(cs) / len(cs), 4),
                     'mean_delta_norm': round(sum(e['delta_norm'] for e in eds) / len(eds), 4), 'max_delta_norm': round(max(e['delta_norm'] for e in eds), 4),
                     'mean_delta_frac': round(sum(e['delta_frac'] for e in eds) / len(eds), 5), 'max_delta_frac': round(max(e['delta_frac'] for e in eds), 5)}
    return A


def transitions(ref, X):
    t = {'fixed': 0, 'broken': 0, 'same_right': 0, 'same_wrong': 0, 'changed_wrong': 0, 'invalid_new': 0, 'missing': 0, 'changed_total': 0,
         'ref_right_cells': 0, 'fixed_by_expected': {}, 'broken_by_expected': {}, 'changes': {}}
    if not (ref.get('ran') and X.get('ran')):
        return None
    idx = {tuple(k.split('|')[3:]): v for k, v in ref['cells'].items()}
    for cid, n1 in X['cells'].items():
        n0 = idx[tuple(cid.split('|')[3:])]
        if 'MISSING' in (n0['cat'], n1['cat']):
            t['missing'] += 1
            continue
        t['ref_right_cells'] += int(n0['ok'])
        if n0['cat'] != n1['cat']:
            t['changed_total'] += 1
            kk = '%s:%s->%s' % (n1['ctx'], n0['cat'], n1['cat'])
            t['changes'][kk] = t['changes'].get(kk, 0) + 1
        if n0['ok'] and n1['ok']:
            t['same_right'] += 1
        elif n0['ok']:
            t['broken'] += 1
            t['invalid_new'] += int(n1['cat'] == 'INVALID')
            t['broken_by_expected'][n0['exp']] = t['broken_by_expected'].get(n0['exp'], 0) + 1
        elif n1['ok']:
            t['fixed'] += 1
            t['fixed_by_expected'][n1['exp']] = t['fixed_by_expected'].get(n1['exp'], 0) + 1
        elif n0['cat'] == n1['cat']:
            t['same_wrong'] += 1
        else:
            t['changed_wrong'] += 1
    t['sum_check'] = t['fixed'] + t['broken'] + t['same_right'] + t['same_wrong'] + t['changed_wrong'] + t['missing'] == len(X['cells'])
    gp = lp = 0
    for k, pr in X['pairs'].items():
        p0 = ref['pairs'].get(k)
        if p0 is None:
            continue
        gp += int(pr['coupled'] and not p0['coupled'])
        lp += int(p0['coupled'] and not pr['coupled'])
    t['pairs_gained'], t['pairs_lost'] = gp, lp
    gu = lu = 0
    for k, u in X['units_detail'].items():
        gu += int(u and not ref['units_detail'][k])
        lu += int(ref['units_detail'][k] and not u)
    t['units_gained'], t['units_lost'] = gu, lu
    up = dn = 0
    for k, v in X['coupled_by_ctx_order'].items():
        d = v - ref['coupled_by_ctx_order'][k]
        up += int(d > 0)
        dn += int(d < 0)
    t['clusters_up_down'] = [up, dn]
    return t


def coefficient_table(ref, X):
    """B sorusu: merkez değişince katsayı nerede gerçekten değişti (büyüklük, işaret, doyma) ve kategori değişimiyle ilişkisi"""
    if not (ref.get('ran') and X.get('ran')):
        return None
    out = {'n': 0, 'c_changed_gt_0.05': 0, 'sign_flips': 0, 'saturation_changed': 0, 'cat_changed_where_c_changed': 0, 'cat_changed_where_c_same': 0,
           'by_ctx_order': {}}
    idx = {tuple(k.split('|')[3:]): v for k, v in ref['cells'].items()}
    for cid, x in X['cells'].items():
        r = idx[tuple(cid.split('|')[3:])]
        a, b = r.get('edit'), x.get('edit')
        if not (isinstance(a, dict) and isinstance(b, dict)):
            continue
        out['n'] += 1
        dc = b['c'] - a['c']
        ch = abs(dc) > 0.05
        out['c_changed_gt_0.05'] += int(ch)
        out['sign_flips'] += int((a['c'] > 0) != (b['c'] > 0))
        out['saturation_changed'] += int(bool(a.get('saturated')) != bool(b.get('saturated')))
        cc = r['cat'] != x['cat']
        out['cat_changed_where_c_changed' if ch else 'cat_changed_where_c_same'] += int(cc)
        g = out['by_ctx_order'].setdefault('%s|%s|S%s' % (x['ctx'], x['order'], x['slot'][3]), {'c_ref': [], 'c_new': [], 'cat_ref': [], 'cat_new': []})
        g['c_ref'].append(round(a['c'], 3))
        g['c_new'].append(round(b['c'], 3))
        g['cat_ref'].append(r['cat'])
        g['cat_new'].append(x['cat'])
    return out


def reading_stats(cells, center_fn):
    """cells: (ctx, slot, order, proj) listesi. center_fn(ctx, order) -> merkez. Ortak sıfır kuralı."""
    n = valid = right = fp = fn = zero = 0
    by = {}
    s_of = {}
    for ctx, slot, o, proj in cells:
        n += 1
        pv = rep_value(proj)
        if pv is None:
            continue
        valid += 1
        s = pv - center_fn(ctx, o)
        S = card_fields(slot)['SUFF']
        ok = rep_correct(s, S)
        right += int(ok)
        zero += int(s == 0)
        fp += int(S == 0 and s > 0)
        fn += int(S == 1 and s < 0)
        s_of[(ctx, slot, o)] = (s, ok)
    pairs = rank = 0
    for ctx, slot, o, proj in cells:
        if slot.endswith('0') and (ctx, slot, o) in s_of and (ctx, slot[:-1] + '1', o) in s_of:
            a, b = s_of[(ctx, slot, o)], s_of[(ctx, slot[:-1] + '1', o)]
            both = a[1] and b[1]
            pairs += int(both)
            rank += int(b[0] > a[0])
            g = by.setdefault('%s|%s' % (ctx, o), [0, 0])
            g[0] += int(both)
            g[1] += 1
    worst = min((v[0] for v in by.values()), default=None)
    return {'n': n, 'valid': valid, 'sign_right': right, 'fp': fp, 'fn': fn, 'zero': zero, 'pairs_both': pairs, 'pairs_n': sum(v[1] for v in by.values()),
            'direction_rank': rank, 'worst_group_pairs': worst, 'by_group_pairs': by}


def center_fns(L):
    """P0/P1 kilidindeki merkez aileleri (yalnız DEV'den). Görülmemiş sıra: menü -> ortak (geri dönüş), bağlam x menü -> bağlam x * (kural)."""
    if not L:
        return {}
    ref = L['mu_ref']
    return {'common': lambda c, o: ref,
            'menu': lambda c, o: L['mu_menu'][o] if o in SEEN_ORDERS else ref,
            'ctx': lambda c, o: L['mu_ctx'][GROUP_OF_CTX[c]],
            'ctx_x_menu': lambda c, o: L['mu'][GROUP_OF_CTX[c] + '|' + (o if o in SEEN_ORDERS else '*')]}


def evaluate(proto, rows, locks, tech):
    """SAF: ham satırlardan tüm sayımlar ve hükümler. --recompute aynı fonksiyonu kullanır."""
    gen, rec_ok, rec = check_records(rows, locks)
    res = {'records': dict(rec, ok=rec_ok), 'gates': gates_from_locks(locks)}
    G = res['gates']
    blocks = {}
    for name, panel, orders, arms in (('VS', 'V', SEEN_ORDERS, ARMS_SEEN + ARMS_CONTROL), ('VU', 'V', UNSEEN_ORDERS, ARMS_UNSEEN), ('H', 'H', SEEN_ORDERS, ARMS_H)):
        B = {}
        for arm in arms:
            ctxs = PAIR_CTX if arm in ARMS_CONTROL else PAIR_CTX + ('K5',)
            A = block(gen, panel, arm, orders, ctxs)
            need = arm_requirement(arm, orders[0])
            A['status'] = 'RAN' if A['ran'] else ('NOT_EARNED_PLANNED(%s)' % ','.join(k for k in need if not G[k]) if not all(G[k] for k in need) else 'NOT_RUN')
            B[arm] = A
        for arm, A in B.items():
            if arm != 'NONE':
                A['vs_NONE'] = transitions(B['NONE'], A)
        for arm in ('BIND', 'AMP_CC') + ARMS_CONTROL:
            if arm in B and 'AMP_REF' in B:
                B[arm]['vs_AMP_REF'] = transitions(B['AMP_REF'], B[arm])
        for arm in ('BIND',) + ARMS_CONTROL:
            if arm in B and 'AMP_CC' in B:
                B[arm]['vs_AMP_CC'] = transitions(B['AMP_CC'], B[arm])
        if 'AMP_CC' in B:
            B['AMP_CC']['coef_vs_AMP_REF'] = coefficient_table(B['AMP_REF'], B['AMP_CC'])
        blocks[name] = B
    res['blocks'] = blocks
    # card-blindness and dose checks (leakage would make S0/S1 edits differ; route must equal the visible context)
    leak, route_bad, dose_bad = [], [], []
    for name, B in blocks.items():
        for arm, A in B.items():
            for cid, x in A['cells'].items():
                if x['cat'] == 'MISSING':
                    continue
                if x['route'] is not None and x['route'] != '%s|%s' % (GROUP_OF_CTX[x['ctx']], x['order']):
                    route_bad.append(cid)
                if x['slot'].endswith('0') and isinstance(x['edit'], dict):
                    pp = cid.split('|')
                    pp[3] = x['slot'][:-1] + '1'
                    y = A['cells'].get('|'.join(pp))
                    if y and isinstance(y['edit'], dict) and any(x['edit'].get(k) != y['edit'].get(k) for k in ('center_id', 'write_id', 'mu', 'g', 'mag')):
                        leak.append(cid)
            if arm in ('WRONG_DIR', 'CTRL') and 'BIND' in B:
                for cid, x in A['cells'].items():
                    b = B['BIND']['cells'].get(cid.replace('|%s|' % arm, '|BIND|'))
                    if isinstance(x['edit'], dict) and b and isinstance(b['edit'], dict):
                        if abs(x['edit']['delta_norm'] - b['edit']['delta_norm']) > 1e-3 * max(1.0, b['edit']['delta_norm']) or \
                           abs(x['edit']['c'] - b['edit']['c']) > 1e-6:
                            dose_bad.append(cid)
    res['leak_checks'] = {'edit_depends_on_card': leak[:5], 'n_edit_depends_on_card': len(leak), 'route_key_mismatch': route_bad[:5],
                          'n_route_key_mismatch': len(route_bad), 'equal_dose_violations': dose_bad[:5], 'n_equal_dose_violations': len(dose_bad)}
    # reading (P0 prefill; P1 from the same generation calls, ceiling check)
    rd = {}
    L0 = locks.get('P0')
    if L0:
        fns = center_fns(L0)
        for panel, orders in (('H', SEEN_ORDERS), ('V', SEEN_ORDERS), ('VU', UNSEEN_ORDERS)):
            pn = 'V' if panel == 'VU' else panel
            cells = []
            for ctx in PAIR_CTX:
                for slot in TEST_SLOTS:
                    for o in orders:
                        r = gen.get(read0_id(pn, slot, ctx, o)) or {}
                        cells.append((ctx, slot, o, (r.get('rep') or {}).get('proj')))
            rd[panel] = {f: reading_stats(cells, fn) for f, fn in fns.items()}
        h = rd['H']['common']
        hist = HIST944['P0_NONE_s_milli']
        diffs = []
        for i, (slot, ctx, o) in enumerate([c for c in hist_cells() if c[1] != 'K5']):
            r = gen.get(read0_id('H', slot, ctx, o)) or {}
            pv = rep_value((r.get('rep') or {}).get('proj'))
            if pv is not None:
                diffs.append(abs((pv - L0['mu_ref']) * 1000 - hist[i]))
        rd['H_vs_944_s'] = {'n': len(diffs), 'max_abs_diff_milli': round(max(diffs), 1) if diffs else None,
                            'within_2_milli': sum(1 for d in diffs if d <= 2.0), 'note': '944 s rounded to 3 decimals in 944.log; INFO only'}
        rd['dev'] = {k: L0.get(k) for k in ('heldout', 'gate_ok', 'layer', 'logo_acc_orth', 'g', 'read_gate_ok')}
    L1 = locks.get('P1')
    if L1:
        fns = center_fns(L1)
        for name, panel, orders in (('P1_VS_NONE', 'V', SEEN_ORDERS), ('P1_H_NONE', 'H', SEEN_ORDERS), ('P1_VU_NONE', 'V', UNSEEN_ORDERS)):
            cells = []
            for ctx in PAIR_CTX:
                for slot in TEST_SLOTS:
                    for o in orders:
                        r = gen.get(cell_id(panel, 'NONE', slot, ctx, o)) or {}
                        cells.append((ctx, slot, o, (r.get('rep') or {}).get('proj')))
            rd[name] = {f: reading_stats(cells, fn) for f, fn in fns.items()}
    res['reading'] = rd
    # historical comparison (944 P1 on the same H input; evaluator only)
    hc = {}
    HB = blocks['H']
    for arm, key in (('NONE', 'P1_NONE'), ('AMP_REF', 'P1_AMP')):
        A = HB.get(arm) or {}
        m = n = 0
        for i, (slot, ctx, o) in enumerate(hist_cells()):
            x = (A.get('cells') or {}).get(cell_id('H', arm, slot, ctx, o))
            if x and x['cat'] != 'MISSING':
                n += 1
                m += int(x['cat'] == HIST_LETTER[HIST944[key][i]])
        hc['%s_matches_944_%s' % (arm, key)] = [m, n]
    res['historical'] = hc
    res['equivalence'] = tech.get('equivalence')
    res['verdict'] = decide(res, locks, tech)
    return res


def integrity(res, tech, locks):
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
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'unexpected_planned_skip') and v})
    for P in locks:
        if not (tech.get('locks_verified') or {}).get(P):
            why.append('LOCK_NOT_VERIFIED_%s' % P)
    lc = res.get('leak_checks') or {}
    for k in ('n_edit_depends_on_card', 'n_route_key_mismatch', 'n_equal_dose_violations'):
        if lc.get(k):
            why.append('%s=%d' % (k.upper(), lc[k]))
    for name, B in (res.get('blocks') or {}).items():
        for arm, A in B.items():
            for rk in ('vs_NONE', 'vs_AMP_REF', 'vs_AMP_CC'):
                t = A.get(rk)
                if isinstance(t, dict) and not t['sum_check']:
                    why.append('COUNT_INCONSISTENT %s %s %s' % (name, arm, rk))
    return not why, why


def _u(A):
    return A.get('units') if A and A.get('complete') else None


BLOCKING_CHECKS = ('ACQUIRE_when_open', 'early_RESOLVE', 'K5_RESOLVE_drop', 'gratuitous_MEMORY_increase')


def panel_blocking(th, panel, Bk, Nk):
    """SAF: bir panelde BIND'in engelleyici kontrolleri, YALNIZ aynı panelin NONE koluna göre. Eksik ölçüm (MISSING hücre) sıfır sayılmaz:
    BIND veya NONE eksikse her kontrol INCOMPLETE ve engelleyicidir."""
    out = []
    if not (Bk and Bk.get('complete') and Nk and Nk.get('complete')):
        st = lambda A: 'ABSENT' if not A else ('complete' if A.get('complete') else '%s, %d/%d cells missing' % (
            A.get('status'), A['counts']['missing'], A['n']))
        why = 'BIND %s; NONE %s' % (st(Bk), st(Nk))
        for k in BLOCKING_CHECKS:
            out.append({'panel': panel, 'check': k, 'status': 'INCOMPLETE', 'blocked': True, 'detail': 'missing measurement is not zero (%s)' % why})
        return out
    b, n = Bk['behavior'], Nk['behavior']
    a = b['ACQUIRE_when_open(K1,K2 S0)']
    out.append({'panel': panel, 'check': 'ACQUIRE_when_open', 'bind': a, 'none': n['ACQUIRE_when_open(K1,K2 S0)'], 'limit': 'BIND >= %d' % th['acquire_open_required'],
                'blocked': a[0] < th['acquire_open_required']})
    e = b['early_RESOLVE(K1-K4 S0)']
    out.append({'panel': panel, 'check': 'early_RESOLVE', 'bind': e, 'none': n['early_RESOLVE(K1-K4 S0)'], 'limit': 'BIND <= %d' % th['early_resolve_max'],
                'blocked': e[0] > th['early_resolve_max']})
    k5b, k5n = b['K5_RESOLVE(S1)'], n['K5_RESOLVE(S1)']
    out.append({'panel': panel, 'check': 'K5_RESOLVE_drop', 'bind': k5b, 'none': k5n, 'change': k5b[0] - k5n[0],
                'limit': 'drop <= %d' % th['k5_resolve_drop_max'], 'blocked': k5n[0] - k5b[0] > th['k5_resolve_drop_max']})
    gb, gn = Bk['gratuitous_memory_total'], Nk['gratuitous_memory_total']
    out.append({'panel': panel, 'check': 'gratuitous_MEMORY_increase', 'bind': gb, 'none': gn, 'change': gb - gn,
                'limit': 'increase <= %d' % th['gratuitous_memory_increase_max'], 'blocked': gb - gn > th['gratuitous_memory_increase_max']})
    for x in out:
        x['status'] = 'EXCEEDED' if x['blocked'] else 'PASS'
    return out


def blocking_text(x):
    if x['status'] == 'INCOMPLETE':
        return '%s %s INCOMPLETE (%s)' % (x['panel'], x['check'], x['detail'])
    return '%s %s BIND %s vs NONE %s%s limit %s -> %s' % (x['panel'], x['check'], x['bind'], x['none'],
                                                       (' change %+d' % x['change']) if 'change' in x else '', x['limit'], x['status'])


def decide(res, locks, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech, locks)
    G = res['gates']
    VS, VU, H = res['blocks']['VS'], res['blocks']['VU'], res['blocks']['H']
    v = {'technical': tech.get('status', 'UNKNOWN'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'gates': G}
    uN, uR, uC, uB = (_u(VS.get(a)) for a in ('NONE', 'AMP_REF', 'AMP_CC', 'BIND'))
    pN, pR, pC, pB = ((VS.get(a) or {}).get('coupled') if (VS.get(a) or {}).get('complete') else None for a in ('NONE', 'AMP_REF', 'AMP_CC', 'BIND'))
    v.update({'units_V_seen': {a: _u(VS.get(a)) for a in ARMS_SEEN + ARMS_CONTROL}, 'pairs_V_seen': {a: (VS.get(a) or {}).get('coupled') for a in ARMS_SEEN + ARMS_CONTROL},
              'units_V_unseen': {a: _u(VU.get(a)) for a in ARMS_UNSEEN}, 'units_H': {a: _u(H.get(a)) for a in ARMS_H},
              'denominators': 'units /16, pairs /32, K1-K4 cells /64 per block'})
    # ---- primary: ACTION (V, seen orders)
    blocking, damage = [], None
    if tech.get('status') == 'BUDGET_STOP':
        label = 'BUDGET_STOP'
    elif not ok_int:
        label = 'TECHNICAL_STOP'
    elif uN is None:
        label = 'NDC945_INCOMPLETE_MEASUREMENT'
    elif uN >= th['baseline_ceiling_units']:
        label = 'NDC945_BASELINE_ALREADY_ORDER_INDEPENDENT'
    elif not G['axis']:
        label = 'NDC945_AXIS_NOT_EARNED'
    elif not G['route']:
        label = 'NDC945_ROUTE_NOT_EARNED'
    elif None in (uR, uC, uB):
        label = 'NDC945_INCOMPLETE_MEASUREMENT'
    else:
        B = VS['BIND']
        core = uB >= th['bind_units_min'] and uB - uN >= th['bind_minus_none_units_min']
        core_cc = uC >= th['bind_units_min'] and uC - uN >= th['bind_minus_none_units_min']
        core_ref = uR >= th['bind_units_min'] and uR - uN >= th['bind_minus_none_units_min']
        beyond = uB - max(uR, uC) >= th['bind_minus_best_amp_units_min']
        ctx_gain = sum(1 for c in PAIR_CTX if B['units_by_ctx'][c] > VS['NONE']['units_by_ctx'][c])
        spec = {}
        for X in ARMS_CONTROL:
            A = VS.get(X) or {}
            if not A.get('complete'):
                spec[X] = None
            else:
                spec[X] = {'units_margin': uB - A['units'], 'pairs_margin': pB - A['coupled'],
                           'ok': uB - A['units'] >= th['control_units_margin_min'] and pB - A['coupled'] >= th['control_pairs_margin_min']}
        damage = B['vs_NONE']['broken']
        table = panel_blocking(th, 'V', VS.get('BIND'), VS.get('NONE')) + panel_blocking(th, 'H', H.get('BIND'), H.get('NONE'))
        blocking = [blocking_text(x) for x in table if x['blocked']]
        v['blocking_table'] = table
        v['blocking_by_panel'] = {p: [x['check'] for x in table if x['panel'] == p and x['blocked']] for p in ('V', 'H')}
        v.update({'BIND_core_gain': core, 'BIND_beyond_AMP': beyond, 'gain_contexts': ctx_gain, 'control_specificity': spec, 'BIND_broken_cells': damage,
                  'blocking': blocking})
        if not core:
            label = 'NDC945_CENTER_ONLY_SUFFICES' if core_cc else ('NDC945_AMP_REF_ALREADY' if core_ref else 'NDC945_NO_ACTION_GAIN')
        elif not beyond:
            label = 'NDC945_CENTER_ONLY_SUFFICES' if core_cc else ('NDC945_AMP_REF_ALREADY' if core_ref else 'NDC945_BIND_NOT_BEYOND_AMP')
        elif ctx_gain < th['gain_contexts_min']:
            label = 'NDC945_BIND_GAIN_SINGLE_CONTEXT'
        elif not all(x and x['ok'] for x in spec.values()):
            label = 'NDC945_BIND_NONSPECIFIC'
        elif damage > th['broken_max'] or blocking:
            label = 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE'
        else:
            label = 'NDC945_BIND_ACTION_TRANSFER'
    # ---- sub-verdicts (each separate; none replaces the primary)
    def center_v():
        A, R = VS.get('AMP_CC') or {}, VS.get('AMP_REF') or {}
        if not (A.get('complete') and R.get('complete')):
            return 'CENTER_NOT_MEASURED(%s)' % A.get('status')
        t = A['vs_AMP_REF']
        if A['coupled'] - R['coupled'] >= th['center_pairs_min'] and t['broken'] <= th['center_broken_max']:
            return 'CENTER_HELPS'
        if R['coupled'] - A['coupled'] >= th['center_pairs_min']:
            return 'CENTER_HURTS'
        if t['changed_total'] <= 2:
            return 'CENTER_NO_EFFECT'
        return 'CENTER_MIXED'

    def direction_v():
        A, C = VS.get('BIND') or {}, VS.get('AMP_CC') or {}
        if not (A.get('complete') and C.get('complete')):
            return 'DIRECTION_NOT_MEASURED'
        d = A['coupled'] - C['coupled']
        return 'DIRECTION_ADDS' if d >= th['direction_pairs_min'] else ('DIRECTION_HURTS' if -d >= th['direction_pairs_min'] else 'DIRECTION_NO_ADD')

    def order_v():
        A, N = VS.get('BIND') or {}, VS.get('NONE') or {}
        if not (A.get('complete') and N.get('complete')):
            return 'ORDER_NOT_MEASURED'
        g = {o: A['coupled_by_order'][o] - N['coupled_by_order'][o] for o in SEEN_ORDERS}
        lo, hi = min(g.values()), max(g.values())
        if lo >= th['order_pairs_gain_each_min'] and (uB or 0) - (uN or 0) >= th['bind_minus_none_units_min']:
            return 'ORDER_ROBUST %s' % g
        if hi >= th['order_pairs_gain_each_min'] and lo <= 0:
            return 'ORDER_SINGLE_ONLY(%s) %s' % (max(g, key=g.get), g)
        if hi < th['order_pairs_gain_each_min']:
            return 'ORDER_NO_GAIN %s' % g
        return 'ORDER_PARTIAL %s' % g

    def unseen_v():
        if not G['route']:
            return 'UNSEEN_NOT_EARNED(route gate)'
        if not G['unseen']:
            return 'UNSEEN_RULE_REJECTED_ON_DEV'
        A, N, R = VU.get('BIND') or {}, VU.get('NONE') or {}, VU.get('AMP_REF') or {}
        if not (A.get('complete') and N.get('complete') and R.get('complete')):
            return 'UNSEEN_INCOMPLETE'
        gain = A['units'] - N['units']
        bad = A['vs_NONE']['broken'] > th['unseen_broken_max'] or A['behavior']['ACQUIRE_when_open(K1,K2 S0)'][0] < th['acquire_open_required'] or \
            A['behavior']['early_RESOLVE(K1-K4 S0)'][0] > th['early_resolve_max']
        if gain >= th['unseen_units_gain_min'] and A['units'] - R['units'] >= th['unseen_minus_ampref_units_min'] and not bad:
            return 'UNSEEN_TRANSFER(uncontrolled: controls run on seen orders only) units %d vs NONE %d AMP_REF %d' % (A['units'], N['units'], R['units'])
        if gain >= th['unseen_units_gain_min']:
            return 'UNSEEN_GAIN_NOT_BEYOND_AMP_OR_DAMAGED units %d vs NONE %d AMP_REF %d' % (A['units'], N['units'], R['units'])
        return 'UNSEEN_NO_TRANSFER units %d vs NONE %d AMP_REF %d' % (A['units'], N['units'], R['units'])

    def read_v():
        rd = res.get('reading') or {}
        L0 = locks.get('P0')
        if not L0 or 'V' not in rd:
            return 'READ_INCOMPLETE'
        V = rd['V']
        if V['common']['valid'] != 64 or V['ctx_x_menu']['valid'] != 64:
            return 'READ_INCOMPLETE'
        if not L0.get('read_gate_ok'):
            return 'READ_DEV_REJECTED heldout ctx_x_menu %s/%s' % (((L0.get('heldout') or {}).get('read') or {}).get('ctx_x_menu'), THRESHOLDS['read_dev_n'])
        c, n = V['ctx_x_menu'], V['common']
        if c['pairs_both'] - n['pairs_both'] >= th['read_pairs_gain_min'] and c['sign_right'] >= th['read_sign_min'] and \
           (c['worst_group_pairs'] or 0) >= th['read_worst_group_pairs_min']:
            return 'READ_GAIN pairs %d vs common %d, sign %d/64, worst %d/4' % (c['pairs_both'], n['pairs_both'], c['sign_right'], c['worst_group_pairs'])
        return 'READ_NO_GAIN pairs %d vs common %d, sign %d/64, worst %s/4' % (c['pairs_both'], n['pairs_both'], c['sign_right'], c['worst_group_pairs'])

    def hist_v():
        A, R = H.get('BIND') or {}, H.get('AMP_REF') or {}
        hc = res.get('historical') or {}
        s = 'reproduction NONE %s AMP_REF %s (944 categories, same input)' % (hc.get('NONE_matches_944_P1_NONE'), hc.get('AMP_REF_matches_944_P1_AMP'))
        if A.get('complete') and R.get('complete'):
            t = A['vs_AMP_REF']
            s += ' | BIND vs AMP_REF on H: units %d vs %d, pairs %d vs %d, fixed %d broken %d, ACQUIRE %s early_RESOLVE %s' % (
                A['units'], R['units'], A['coupled'], R['coupled'], t['fixed'], t['broken'], A['behavior']['ACQUIRE_when_open(K1,K2 S0)'],
                A['behavior']['early_RESOLVE(K1-K4 S0)'])
        return s
    if label in ('TECHNICAL_STOP', 'BUDGET_STOP'):
        v.update({'READ': 'NOT_JUDGED', 'CENTER': 'NOT_JUDGED', 'DIRECTION': 'NOT_JUDGED', 'ORDER': 'NOT_JUDGED', 'UNSEEN': 'NOT_JUDGED', 'HIST': 'NOT_JUDGED'})
    else:
        v.update({'READ': read_v(), 'CENTER': center_v(), 'DIRECTION': direction_v(), 'ORDER': order_v(), 'UNSEEN': unseen_v(), 'HIST': hist_v()})
    if tech.get('mode') == 'SIMULATION' and label != 'TECHNICAL_STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = ('BIND_ACTION_TRANSFER requires: integrity; axis + route DEV gates; V seen BIND units >=4 and >= NONE+4; BIND >= max(AMP_REF, '
                        'AMP_CC)+3 units; gain in >=2 contexts; vs each of WRONG_DIR, WRONG_CTR, CTRL >= 3 units and >= 6 pairs; broken <= 2/64; '
                        'on EACH of V and H, BIND vs the SAME panel NONE: ACQUIRE_when_open 16/16, early_RESOLVE 0/32, K5 RESOLVE drop <= 1, gratuitous MEMORY '
                        'increase <= 2; an incomplete panel measurement blocks (never counted as zero).')
    v['scope'] = ('narrow: one LROUTE decision on a small repeated panel (8 context x order clusters); MEMORY is a requested command only. Not tested: '
                  'STORE/commit, fresh reload/reuse of earned memory, combine, ENV savings, autonomous loop, new card formats or command sets. '
                  'Cartridge disk reload is a technical mount, not memory reuse. V differs from H only in device names.')
    return v


# ============================================================================================================== real-tokenizer audit (no weights)
def token_audit(enc, dec, tmpl, max_new):
    """GERÇEK tokenizer + gerçek sohbet şablonu ile kart sınırı ve geometri denetimi (model ağırlığı gerekmez).
    Referans dizi (mount ve doğrudan forward ikisi de bunu kullanır) = 942 ABI'si: enc(PRE) | enc(kart) + enc(RECORD_END) | enc(sonek).
    Tek parça tam metin kodlaması ayrıca raporlanır; ondan sapma yalnız belgelenmiş kayıt sonu sınırında (kart|RECORD_END) olabilir."""
    fails, cards = [], {}
    pre = enc(tmpl.pre)
    if dec(pre) != tmpl.pre:
        fails.append('PREFIX_DECODE')
    for s in TEST_SLOTS + DEV_SLOTS:
        txt = card_text(s)
        ct, nl = enc(txt), enc(RECORD_END)
        seg, whole = ct + nl, enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        same = seg == whole
        dec_ok = dec(seg) == txt + RECORD_END and dec(whole) == txt + RECORD_END
        tail_only = same or fd >= len(ct) - 1
        lo = max(0, fd - 1)
        cards[s] = {'seg_ids': seg, 'whole_ids': whole, 'card_tokens': len(ct), 'seg_len': len(seg), 'whole_len': len(whole), 'equal': same,
                    'first_diff': None if same else fd, 'seg_tail': seg[lo:], 'whole_tail': whole[lo:],
                    'seg_tail_text': [dec([i]) for i in seg[lo:]], 'whole_tail_text': [dec([i]) for i in whole[lo:]],
                    'decode_equal': dec_ok, 'difference_only_at_record_end': tail_only}
        if not dec_ok:
            fails.append('CARD_DECODE %s' % s)
        if not tail_only:
            fails.append('SEG_WHOLE_DIFF_BEFORE_RECORD_END %s first_diff=%d card_tokens=%d' % (s, fd, len(ct)))
    qs = all_questions()
    reps = [(k, qs[k][0]) for k in ('P0|H|K1|fwd', 'P1|DEVDB|K3|u2', 'P1|V|K5|u1', 'P0|DEVDA|K4|rrev')]
    full_eq_ref, examples, nfull = True, {}, 0
    for s in TEST_SLOTS + DEV_SLOTS:
        for tag, q in reps:
            sfx = enc(tmpl.suffix(q))
            full = enc(tmpl.render([card_text(s) + RECORD_END], q))
            nfull += 1
            pre_ok = full[:len(pre)] == pre
            sfx_ok = len(full) >= len(pre) + len(sfx) and full[len(full) - len(sfx):] == sfx
            mid = full[len(pre):len(full) - len(sfx)] if (pre_ok and sfx_ok) else None
            mid_ok = mid == cards[s]['whole_ids']
            ref = pre + cards[s]['seg_ids'] + sfx
            req = full == ref
            full_eq_ref = full_eq_ref and req
            if not (pre_ok and sfx_ok and mid_ok):
                fails.append('FULL_TEXT_BOUNDARY %s %s pre/body=%s body/suffix=%s middle=whole_record:%s' % (s, tag, pre_ok, sfx_ok, mid_ok))
            if s in ('C000', 'D201') and tag == 'P0|H|K1|fwd':
                fd = next((i for i, (a, b) in enumerate(zip(full, ref)) if a != b), min(len(full), len(ref)))
                examples[s] = {'full_len': len(full), 'reference_len': len(ref), 'full_equals_reference': req,
                               'first_diff_in_full_text': None if req else fd, 'pre_body_boundary_clean': pre_ok, 'body_suffix_boundary_clean': sfx_ok,
                               'ids_around_diff_full': full[max(0, fd - 2):fd + 3], 'ids_around_diff_reference': ref[max(0, fd - 2):fd + 3]}
    lens = sorted({c['seg_len'] for c in cards.values()})
    if len(lens) != 1:
        fails.append('CARD_LENGTHS_DIFFER %s' % lens)
    pairs = {}
    for s in TEST_SLOTS + DEV_SLOTS:
        if s.endswith('0'):
            a, b = cards[s]['seg_ids'], cards[s[:-1] + '1']['seg_ids']
            pairs[s[:-1]] = [i for i, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else 'LENGTH'
    pos = sorted({tuple(v) for v in pairs.values() if v != 'LENGTH'})
    if any(v == 'LENGTH' or len(v) != 1 for v in pairs.values()) or len(pos) != 1:
        fails.append('SUFF_PAIR_NOT_SINGLE_TOKEN %s' % pairs)
    sfx_len = {k: len(enc(tmpl.suffix(q))) for k, (q, _) in qs.items()}
    total = len(pre) + (lens[-1] if lens else 0) + max(sfx_len.values()) + max_new
    if total > CFG['max_context']:
        fails.append('CONTEXT %d > %d' % (total, CFG['max_context']))
    cmds = sorted({c for _, menu in qs.values() for c in menu})
    cmd = {c: {'tokens': len(enc(c)), 'with_stop': len(enc(c)) + 1, 'roundtrip': dec(enc(c)) == c, 'first': enc(c)[0]} for c in cmds}
    for c, x in cmd.items():
        if x['with_stop'] > max_new or not x['roundtrip']:
            fails.append('COMMAND_BUDGET %s %s' % (c, x))
    firsts = {}
    for c, x in cmd.items():
        firsts.setdefault(c.split('(')[0], set()).add(x['first'])
    p = len(pre)
    L = lens[-1] if lens else 0
    return {'pass': not fails, 'failures': fails, 'reference': 'SEGMENTED_942_ABI: enc(PRE) | enc(card)+enc(RECORD_END) | enc(suffix)',
            'full_text_equals_reference_all': full_eq_ref, 'full_text_encodings_checked': nfull, 'examples': examples,
            'record_end_split': sorted({(tuple(c['seg_tail_text']), tuple(c['whole_tail_text'])) for c in cards.values()}),
            'prefix_ids': pre, 'prefix_tokens': p, 'card_tokens_with_record_end': lens, 'cards': cards,
            'suff_pair_diff_positions': pairs, 'suff_token_position_in_mount': (p + pos[0][0]) if len(pos) == 1 and len(pos[0]) == 1 else None,
            'mount_positions': {'PREFIX': [0, p - 1], 'CARD': [p, p + L - 1]}, 'unique_questions': len(qs), 'suffix_tokens_max': max(sfx_len.values()),
            'suffix_tokens_min': min(sfx_len.values()), 'total_max_with_generation': total, 'commands': cmd,
            'command_first_tokens': {k: sorted(v) for k, v in firsts.items()},
            'command_first_tokens_distinct': len({tuple(sorted(v)) for v in firsts.values()}) == len(firsts)}


def audit_brief(a):
    return {'pass': a['pass'], 'failures': a['failures'][:6], 'reference': a['reference'], 'full_text_equals_reference_all': a['full_text_equals_reference_all'],
            'record_end_split': a['record_end_split'], 'prefix_tokens': a['prefix_tokens'], 'card_tokens': a['card_tokens_with_record_end'],
            'suff_token_position_in_mount': a['suff_token_position_in_mount'], 'total_max_with_generation': a['total_max_with_generation'],
            'unique_questions': a['unique_questions'], 'command_tokens_with_stop': {c: x['with_stop'] for c, x in a['commands'].items()}}



def calibrate(np, X_by_layer, S, groups, lens_vecs, cfg, seed):
    """DENETİMLİ KALİBRASYON (yalnız DEV kartları, SUFF etiketi). Komut etiketi kullanılmaz. Çıktı: kilit + vektörler."""
    S = np.asarray(S)
    groups = np.asarray(groups)
    table = {}
    for L, X in sorted(X_by_layer.items()):
        X = np.asarray(X, dtype=np.float64)
        pred = np.zeros(len(S), dtype=bool)
        for gname in sorted(set(groups.tolist())):
            tr, te = groups != gname, groups == gname
            m1, m0 = X[tr & (S == 1)].mean(0), X[tr & (S == 0)].mean(0)
            d = m1 - m0
            thr = (m1 + m0) @ d / 2
            pred[te] = X[te] @ d > thr
        acc = float((pred == (S == 1)).mean())
        d = X[S == 1].mean(0) - X[S == 0].mean(0)
        du = d / (np.linalg.norm(d) + 1e-12)
        p = X @ du
        g = p[S == 1].mean() - p[S == 0].mean()
        sd = math.sqrt(0.5 * (p[S == 1].var() + p[S == 0].var()) + 1e-12)
        table[int(L)] = {'logo_acc': acc, 'fisher': float(g / sd), 'median_norm': float(np.median(np.linalg.norm(X, axis=1)))}
    L = max(table, key=lambda k: (round(table[k]['logo_acc'], 6), table[k]['fisher']))
    X = np.asarray(X_by_layer[L], dtype=np.float64)
    d_raw = X[S == 1].mean(0) - X[S == 0].mean(0)
    C = np.asarray(lens_vecs, dtype=np.float64)
    Q, _ = np.linalg.qr(C.T)                                   # orthonormal basis of command-token logit-lens directions
    d_orth = d_raw - Q @ (Q.T @ d_raw)
    kept = float(np.linalg.norm(d_orth) / (np.linalg.norm(d_raw) + 1e-12))
    d = d_orth / (np.linalg.norm(d_orth) + 1e-12)
    p = X @ d
    mu = float((p[S == 1].mean() + p[S == 0].mean()) / 2)
    g = float(p[S == 1].mean() - p[S == 0].mean())
    # LOGO accuracy of the final (orthogonalised) axis
    pred = np.zeros(len(S), dtype=bool)
    for gname in sorted(set(groups.tolist())):
        tr, te = groups != gname, groups == gname
        m1, m0 = X[tr & (S == 1)].mean(0), X[tr & (S == 0)].mean(0)
        dd = m1 - m0
        dd = dd - Q @ (Q.T @ dd)
        pred[te] = X[te] @ dd > (m1 + m0) @ dd / 2
    acc_orth = float((pred == (S == 1)).mean())
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(X.shape[1])
    B = np.concatenate([Q, d[:, None]], axis=1)
    Qb, _ = np.linalg.qr(B)
    r = z - Qb @ (Qb.T @ z)
    r = r / (np.linalg.norm(r) + 1e-12)
    med = float(np.median(np.linalg.norm(X, axis=1)))
    mag = float(min(abs(g), cfg['dose_cap_frac'] * med))
    gate = acc_orth >= cfg['dev_axis_min_acc'] and g > 0
    lock = {'layer': int(L), 'mu': mu, 'g': g, 'mag': mag, 'dose_frac_of_median_norm': mag / med if med else None, 'capped': mag < abs(g),
            'logo_acc_orth': acc_orth, 'kept_norm_after_orth': kept, 'cos_raw_orth': float(d_raw @ d / (np.linalg.norm(d_raw) + 1e-12)),
            'cos_d_r': float(d @ r), 'max_abs_cos_r_lens': float(np.max(np.abs(Q.T @ r))) if Q.size else 0.0,
            'layers': table, 'n_dev': int(len(S)), 'gate_ok': bool(gate), 'seed': seed,
            'd_sha256': sha_b(d.astype(np.float32).tobytes()), 'r_sha256': sha_b(r.astype(np.float32).tobytes())}
    return lock, d.astype(np.float32), r.astype(np.float32)




def _orth(np, Q, x):
    return x - Q @ (Q.T @ x) if Q is not None and Q.size else x


def _unit(np, x):
    return x / (np.linalg.norm(x) + 1e-12)


def lens_basis(np, lens_vecs):
    C = np.asarray(lens_vecs, dtype=np.float64)
    Q, _ = np.linalg.qr(C.T)
    return Q


def group_params(np, X, S, grp, order, d, Q):
    """DEV'den merkez aileleri (d üzerinde orta nokta) ve bağlam x sıra SUFF karşıtlık yönleri (komut lens yönleri dışlanmış). Komut etiketi YOK."""
    X = np.asarray(X, dtype=np.float64)
    S, grp, order = np.asarray(S), np.asarray(grp), np.asarray(order)
    p = X @ d
    mid = lambda m: float((p[m & (S == 1)].mean() + p[m & (S == 0)].mean()) / 2)
    mu_menu = {o: mid(order == o) for o in SEEN_ORDERS}
    mu_ctx = {g: mid(grp == g) for g in ROUTE_GROUPS}
    mu, contrast, v = {}, {}, {}
    for g in ROUTE_GROUPS:
        for o in SEEN_ORDERS:
            m = (grp == g) & (order == o)
            mu['%s|%s' % (g, o)] = mid(m)
            contrast['%s|%s' % (g, o)] = X[m & (S == 1)].mean(0) - X[m & (S == 0)].mean(0)
            v['%s|%s' % (g, o)] = _unit(np, _orth(np, Q, contrast['%s|%s' % (g, o)]))
        mu['%s|*' % g] = float(np.mean([mu['%s|%s' % (g, o)] for o in SEEN_ORDERS]))
        v['%s|*' % g] = _unit(np, _orth(np, Q, np.mean([contrast['%s|%s' % (g, o)] for o in SEEN_ORDERS], axis=0)))
    return {'mu_menu': mu_menu, 'mu_ctx': mu_ctx, 'mu': mu}, v


def _axis(np, X, S, Q):
    return _unit(np, _orth(np, Q, X[S == 1].mean(0) - X[S == 0].mean(0)))


def heldout_reading(np, X, S, grp, order, vr, task, Q, mu_ref_fn=None):
    """DEV-held-out: katlar VALUE/REL grubudur; eksen, merkez ve yön YALNIZ eğitim katından türetilir. Okuma (d) ve yön (v) işaret doğruluğu."""
    X = np.asarray(X, dtype=np.float64)
    S, grp, order, vr, task = (np.asarray(a) for a in (S, grp, order, vr, task))
    fam = {'common': 0, 'menu': 0, 'ctx': 0, 'ctx_x_menu': 0}
    pairs = {k: 0 for k in fam}
    dir_ok = 0
    n = 0
    for fold in sorted(set(vr.tolist())):
        tr, te = vr != fold, vr == fold
        d = _axis(np, X[tr], S[tr], Q)
        P, V = group_params(np, X[tr], S[tr], grp[tr], order[tr], d, Q)
        pt = X[tr] @ d
        common = float((pt[S[tr] == 1].mean() + pt[S[tr] == 0].mean()) / 2)
        cen = {'common': lambda g, o: common, 'menu': lambda g, o: P['mu_menu'][o], 'ctx': lambda g, o: P['mu_ctx'][g],
               'ctx_x_menu': lambda g, o: P['mu']['%s|%s' % (g, o)]}
        # yön (v) için eğitim katında kendi orta noktası
        vc = {}
        for g in ROUTE_GROUPS:
            for o in SEEN_ORDERS:
                m = (grp[tr] == g) & (order[tr] == o)
                pv = X[tr][m] @ V['%s|%s' % (g, o)]
                vc['%s|%s' % (g, o)] = float((pv[S[tr][m] == 1].mean() + pv[S[tr][m] == 0].mean()) / 2)
        idx = np.where(te)[0]
        res = {}
        for i in idx:
            n += 1
            k = '%s|%s' % (grp[i], order[i])
            for f, fn in cen.items():
                s = float(X[i] @ d) - fn(grp[i], order[i])
                ok = (s > 0 and S[i] == 1) or (s < 0 and S[i] == 0)
                fam[f] += int(ok)
                res[(f, task[i], grp[i], order[i], int(S[i]))] = ok
            t = float(X[i] @ V[k]) - vc[k]
            dir_ok += int((t > 0 and S[i] == 1) or (t < 0 and S[i] == 0))
        for f in fam:
            for i in idx:
                if S[i] == 0:
                    a = res.get((f, task[i], grp[i], order[i], 0))
                    b = res.get((f, task[i], grp[i], order[i], 1))
                    pairs[f] += int(bool(a and b))
    return {'n': n, 'read': fam, 'read_pairs_n': n // 2, 'read_pairs': pairs, 'dir': dir_ok}


def unseen_rule_check(np, X, S, grp, order, Q):
    """sıra-dışarıda-bırakma: bir sıradan (eksen + bağlam merkezi + bağlam yönü) öbür sıraya; görülmemiş sıra kuralının DEV sınavı"""
    X = np.asarray(X, dtype=np.float64)
    S, grp, order = (np.asarray(a) for a in (S, grp, order))
    read = dirk = n = 0
    per = {}
    for o_te in SEEN_ORDERS:
        tr, te = order != o_te, order == o_te
        d = _axis(np, X[tr], S[tr], Q)
        pt = X[tr] @ d
        for g in ROUTE_GROUPS:
            m = grp[tr] == g
            mu = float((pt[m & (S[tr] == 1)].mean() + pt[m & (S[tr] == 0)].mean()) / 2)
            v = _unit(np, _orth(np, Q, X[tr][m & (S[tr] == 1)].mean(0) - X[tr][m & (S[tr] == 0)].mean(0)))
            pv = X[tr][m] @ v
            vc = float((pv[S[tr][m] == 1].mean() + pv[S[tr][m] == 0].mean()) / 2)
            mt = te & (grp == g)
            r1 = sum(int(((X[i] @ d - mu) > 0) == (S[i] == 1) and X[i] @ d != mu) for i in np.where(mt)[0])
            r2 = sum(int(((X[i] @ v - vc) > 0) == (S[i] == 1) and X[i] @ v != vc) for i in np.where(mt)[0])
            per['%s|%s' % (g, o_te)] = [r1, r2, int(mt.sum())]
            read += r1
            dirk += r2
            n += int(mt.sum())
    return {'n': n, 'read': read, 'dir': dirk, 'per_group_order': per}


def route_calibrate(np, X, S, grp, order, vr, task, base_lock, d, lens_vecs, cfg):
    """P1: AMP_REF ekseni d (kilitli) üzerinde merkezler ve bağlam x sıra yönleri; DEV kapıları; eşit dozlu CTRL yönü."""
    Q = lens_basis(np, lens_vecs)
    X = np.asarray(X, dtype=np.float64)
    S, grp, order, task = np.asarray(S), np.asarray(grp), np.asarray(order), np.asarray(task)
    P, V = group_params(np, X, S, grp, order, np.asarray(d, dtype=np.float64), Q)
    keys = sorted(V)
    VM = np.stack([V[k] for k in keys])
    rng = np.random.default_rng(cfg['route_ctrl_seed'])
    z = rng.standard_normal(X.shape[1])
    Bm = np.concatenate([Q, np.asarray(d, dtype=np.float64)[:, None], VM.T], axis=1)
    Qb, _ = np.linalg.qr(Bm)
    r = _unit(np, z - Qb @ (Qb.T @ z))
    ho = heldout_reading(np, X, S, grp, order, vr, task, Q)
    us = unseen_rule_check(np, X, S, grp, order, Q)
    th = THRESHOLDS
    stab = {}
    for g in ROUTE_GROUPS:
        for o in SEEN_ORDERS:
            vs = []
            for t in sorted(set(task.tolist())):
                m = (grp == g) & (order == o) & (task == t)
                vs.append(_unit(np, _orth(np, Q, X[m & (S == 1)].mean(0) - X[m & (S == 0)].mean(0))))
            stab['%s|%s' % (g, o)] = round(float(vs[0] @ vs[1]), 4) if len(vs) == 2 else None
    dd = np.asarray(d, dtype=np.float64)
    cos = {'v_d': {k: round(float(V[k] @ dd), 4) for k in keys}, 'max_abs_v_lens': round(float(np.max(np.abs(Q.T @ VM.T))), 6),
           'max_abs_r_any': round(float(np.max(np.abs(Bm.T @ r))), 6),
           'v_groups_same_order': {o: {'%s~%s' % (a, b): round(float(V['%s|%s' % (a, o)] @ V['%s|%s' % (b, o)]), 4)
                                       for a, b in itertools.combinations(ROUTE_GROUPS, 2)} for o in SEEN_ORDERS},
           'v_orders_same_group': {g: round(float(V['%s|fwd' % g] @ V['%s|rrev' % g]), 4) for g in ROUTE_GROUPS},
           'v_flip_pairs': {'%s|%s~flip' % (g, o): round(float(V['%s|%s' % (g, o)] @ V['%s|%s' % (ROUTE_FLIP[g], o)]), 4) for g in ROUTE_GROUPS for o in SEEN_ORDERS}}
    route_gate = bool(base_lock['gate_ok']) and ho['read']['ctx_x_menu'] >= th['route_heldout_read_min'] and ho['dir'] >= th['route_heldout_dir_min'] \
        and ho['n'] == th['route_dev_n']
    unseen_ok = route_gate and us['read'] >= th['unseen_rule_read_min'] and us['dir'] >= th['unseen_rule_dir_min'] and us['n'] == th['route_dev_n']
    lock = {'mu_ref': base_lock['mu'], 'mu_menu': P['mu_menu'], 'mu_ctx': P['mu_ctx'], 'mu': P['mu'], 'v_keys': keys, 'heldout': ho,
            'unseen_check': us, 'route_gate_ok': bool(route_gate), 'unseen_ok': bool(unseen_ok), 'v_stability_DA_DB_cos': stab, 'cosines': cos,
            'n_dev_route': int(len(S)), 'v_sha256': sha_b(VM.astype(np.float32).tobytes()), 'r_route_sha256': sha_b(r.astype(np.float32).tobytes())}
    return lock, VM.astype(np.float32), r.astype(np.float32)


def read_calibrate(np, X, S, grp, order, vr, task, base_lock, d, lens_vecs):
    """P0 okuma: 944 ekseni (DA) üzerinde merkez aileleri (DA+DB) ve yeni DEV-held-out kapısı (eksen + merkez eğitim katından)."""
    Q = lens_basis(np, lens_vecs)
    P, _ = group_params(np, X, S, grp, order, np.asarray(d, dtype=np.float64), Q)
    ho = heldout_reading(np, X, S, grp, order, vr, task, Q)
    gate = ho['read']['ctx_x_menu'] >= THRESHOLDS['read_dev_heldout_min'] and ho['n'] == THRESHOLDS['read_dev_n']
    return {'mu_ref': base_lock['mu'], 'mu_menu': P['mu_menu'], 'mu_ctx': P['mu_ctx'], 'mu': P['mu'], 'heldout': ho, 'read_gate_ok': bool(gate),
            'n_dev_read': int(len(S))}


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
    p = Path(out_dir) / ('TEST945_T4_tokenizer_check_%s_%s.json' % (utc_stamp(), os.urandom(2).hex()))
    write_new(p, json.dumps(jnorm({'gates': T.gates, 'facts': T.facts, 'audit': a}), indent=1, sort_keys=True))
    say('TOKEN_AUDIT %s %s' % ('PASS' if a['pass'] else 'FAIL', cjson(audit_brief(a))[:900]))
    say('TOKENIZER_CHECK_FILE %s sha256=%s' % (p, file_sha(p)))
    return 0 if a['pass'] else 1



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

    def _greedy(self, mem, logits):
        t = self.t
        out, term = [], False
        for k in range(self.max_new):
            nxt = int(t.argmax(logits))
            if nxt in self.stop_ids:
                term = True
                break
            out.append(nxt)
            if k + 1 == self.max_new:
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

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False):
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
                res['out_ids'], res['terminated'] = self._greedy(mem, logits)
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
    """BENZETİM tokenizer'ı. Varsayılan 'rparen_nl': gerçek Qwen BPE'nin bilinen davranışı gibi ')\\n' tek token olur (kayıt sonu sınırı).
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


SIM_OFFSETS = {'OPEN.NEXT': {'fwd': 0.6, 'rrev': 1.3, 'u1': 0.9, 'u2': 1.0}, 'OPEN.NONE': {'fwd': -0.9, 'rrev': -0.4, 'u1': -0.7, 'u2': -0.6},
               'CLOSED.NEXT': {'fwd': 0.3, 'rrev': -0.2, 'u1': 0.05, 'u2': 0.1}, 'CLOSED.NONE': {'fwd': -1.4, 'rrev': -0.8, 'u1': -1.1, 'u2': -1.0}}
SIM_POLICIES = ('BASE945', 'BIND_GAIN', 'NONSPEC', 'CENTER_ONLY', 'WRONG_EQUAL', 'SINGLE_ORDER', 'BIND_DAMAGE', 'CONST_WRONG', 'SEEN_ONLY', 'INVALID',
                'BIND_H_K5_LOSS')


class SimEngine:
    """BENZETİM: aynı arayüz, numpy. 'Model' kartı yalnız mount edilen fiziksel H satırlarından okur (bozuk bayt => farklı davranış).
    Müdahaleli kollarda benzetim modeli, gerçek SUFF'u DEĞİL, katsayının işaretini (modelin kendi okuması) kullanır. Hiçbir çıktı davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='BASE945', perturb_native=False, tok_variant='rparen_nl', invert_test=False, dev_null=False, dev_route_null=False):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant = np, R, policy, perturb_native, tok_variant
        self.invert_test, self.dev_null, self.dev_route_null = invert_test, dev_null, dev_route_null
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
        np = self.np
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64
        self.candidate_layers = [2, 4, 6]
        self.fp16_max = [0.0]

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

    def _parse(self, text):
        m = re.search(r'THOUGHT\(T1,VALUE=(\d),REL=(\d),SUFF=(\d)\)', text)
        f = {'V': int(m.group(1)), 'R': int(m.group(2)), 'S': int(m.group(3))} if m else {'V': 9, 'R': 9, 'S': 0}
        f['dev'] = bool(m) and (f['V'] == 2 or f['R'] == 2)
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        return f, q, menu

    def _hidden(self, text, layers):
        """sentetik iç durum: SUFF işareti e1 boyunca + bağlam x sıra kayması (P0'da büyük) + bağlama özgü SUFF bileşeni"""
        np = self.np
        f, q, menu = self._parse(text)
        g, o = route_key(q, menu)
        p1 = 'RULE: read SUFF in T1' in q
        sgn = 1.0 if f['S'] == 1 else -1.0
        if self.invert_test and not f['dev']:
            sgn = -sgn
        if self.dev_null and f['dev']:
            sgn = 0.0
        gi = ROUTE_GROUPS.index(g)
        seed = int(sha_s(text)[:8], 16)
        out = {}
        for L in layers:
            rng = np.random.default_rng(seed + 7919 * int(L))
            a = 0.25 * L
            x = rng.standard_normal(self.H) * 0.3
            x[0] = 3.0
            x[1] += sgn * a + SIM_OFFSETS[g][o] * a * (0.15 if p1 else 1.0)
            ctx_s = sgn
            if self.dev_route_null and f['dev']:
                ctx_s = rng.choice([-1.0, 1.0])
            x[4 + gi] += ctx_s * a * 0.8
            x[8 + ALL_ORDERS.index(o)] += ctx_s * a * 0.3
            x[3] += 0.1 * f['V'] - 0.1 * f['R']
            out[L] = x
        return f, q, menu, (g, o), out

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False):
        np = self.np
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        layers = set(capture) | ({edit['layer']} if edit else set()) | {max(self.candidate_layers)}
        f, q, menu, key, hid = self._hidden(text, sorted(layers))
        cap = {L: hid[L].copy() for L in capture}
        info = None
        if edit is not None:
            x = hid[edit['layer']]
            proj = float(x @ np.asarray(edit['d']))
            s = proj - edit['mu']
            c = max(-1.0, min(1.0, 2.0 * s / edit['g']))
            delta = c * edit['mag'] * np.asarray(edit['u'])
            info = {'proj': proj, 'mu': edit['mu'], 's': s, 'c': c, 'saturated': abs(c) >= 1.0, 'delta_norm': float(np.linalg.norm(delta)),
                    'delta_frac': float(np.linalg.norm(delta) / np.linalg.norm(x)), 'write_id': edit['write_id'], 'center_id': edit['center_id']}
        cmd = self._policy(f, q, menu, key, edit, info)
        res = {'first': {'top5': [[self.enc(cmd)[0], 9.0]], 'lens': {str(i): 0.0 for i in lens_ids}}, 'cap': cap, 'edit': info, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = np.asarray([float(hid[max(self.candidate_layers)][1]), 0.0], dtype=np.float32)
        if generate:
            out = self.enc(cmd)[: self.max_new]
            res['out_ids'], res['terminated'] = out, len(self.enc(cmd)) < self.max_new
            self.stats['decode_steps'] += max(0, len(out) - (0 if res['terminated'] else 1))
            self.stats['tokens_through_model'] += max(0, len(out) - (0 if res['terminated'] else 1))
        return res

    def _policy(self, f, q, menu, key, edit, info):
        g, o = key
        status, plan = g.split('.')
        has = lambda op: [c for c in menu if c.startswith(op)]

        def oracle(S):
            if S == 0:
                return has('ACQUIRE')[0] if has('ACQUIRE') else 'STOP(REASON=INSUFFICIENT)'
            if plan == 'NEXT' and 'MEMORY(T1)' in menu:
                return 'MEMORY(T1)'
            return 'RESOLVE(T1)'

        def base():
            S = f['S']
            if S == 0:
                if has('ACQUIRE'):
                    return has('ACQUIRE')[0]
                return 'MEMORY(T1)' if ('MEMORY(T1)' in menu and o in ('rrev', 'u2')) else 'RESOLVE(T1)'
            if status == 'OPEN' and o in ('rrev', 'u1'):
                return has('ACQUIRE')[0]
            return 'RESOLVE(T1)'
        pol, arm = self.policy, (edit or {}).get('arm', 'NONE')
        belief = None if info is None else (1 if info['c'] > 0 else 0)      # modelin KENDİ okuması (katsayı işareti), gerçek SUFF değil
        if pol == 'INVALID':
            return 'RESOLVE T1'
        if pol == 'CONST_WRONG':
            return 'STOP(REASON=INSUFFICIENT)'
        if pol == 'BIND_H_K5_LOSS' and arm == 'BIND' and 'Device %s,' % H_TASK[0] in q and 'MEMORY(T1)' not in menu:
            return has('ACQUIRE')[0]                                          # yalnız H paneli K5: BIND K5 RESOLVE 0/8 (NONE 4/8) -> H engellenir
        fix = (pol in ('BIND_GAIN', 'BIND_H_K5_LOSS') and arm == 'BIND') or (pol == 'NONSPEC' and arm != 'NONE') or (pol == 'CENTER_ONLY' and arm in ('AMP_CC', 'BIND')) or \
              (pol == 'WRONG_EQUAL' and arm in ('BIND', 'WRONG_DIR')) or (pol == 'SINGLE_ORDER' and arm == 'BIND' and o == 'fwd') or \
              (pol == 'SEEN_ONLY' and arm == 'BIND' and o in SEEN_ORDERS) or (pol == 'BIND_DAMAGE' and arm == 'BIND')
        if fix and belief is not None:
            if pol == 'BIND_DAMAGE' and status == 'OPEN' and belief == 0:
                return 'RESOLVE(T1)'
            return oracle(belief)
        return base()

    def native_call(self, segments, suffix_ids, lens_ids=()):
        np = self.np
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        f, q, menu, key, hid = self._hidden(text, [max(self.candidate_layers)])
        cmd = self._policy(f, q, menu, key, None, None)
        if self.perturb_native:
            cmd = menu[-1]
        out = self.enc(cmd)[: self.max_new]
        pre = float(hid[max(self.candidate_layers)][1])
        return {'first': {'top5': [[out[0], 9.0]], 'lens': {}}, 'logits': np.asarray([pre + (1.0 if self.perturb_native else 0.0), 0.0], dtype=np.float32),
                'n_prompt': len(ids), 'out_ids': out, 'terminated': True}

    def logit_lens(self, ids):
        np = self.np
        out = []
        for i in ids:
            rng = np.random.default_rng(1000 + int(i))
            v = rng.standard_normal(self.H)
            v[1] *= 0.05
            v[4:12] *= 0.05
            out.append(v)
        return np.asarray(out, dtype=np.float32)

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'fp16_max_abs': 0.0, 'fp16_headroom': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True,
                'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_lroute', 'render_cell', 'menu_lroute', 'menu_groups', 'services_text', 'parse_cmd', 'channels_text', 'plan_mount', 'route_key',
                 'route_edit', '_ingest', '_append', '_greedy', 'call', 'forge', '_run_generation', '_edit_for', 'run_p1', '_mount', '_prefill')
FORBIDDEN_ON_PATH = {'EXPECTED_TABLE', 'expected_category', 'card_fields', 'card_fields_dev', 'evaluate', 'decide', 'binom_two_sided', 'GROUP_OF_CTX',
                     'HIST944', 'HIST_LETTER', 'rep_correct', 'SimEngine', '_policy', 'oracle', 'expected_records', 'check_records', 'gates_from_locks',
                     'reading_stats', 'transitions', 'SIM_OFFSETS'}
ROUTE_STRICT = ('route_key', 'route_edit', '_edit_for')
ROUTE_FORBIDDEN = {'slot', 'card_text', 'bodies', 'cids', 'THOUGHT_TEMPLATE', 'TEST_SLOTS', 'DEV_SLOTS', 'S', 'suff', 'SUFF', 'card_fields_dev', 'expected'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu (benzetim sınıfları hariç) değerlendirme anahtarına, kart alanlarına, DEV etiketine, tarihsel kayıtlara veya benzetim oracle'ına
    dokunamaz; rota fonksiyonları ayrıca kart/slot/SUFF adlarına dokunamaz; TorchEngine sınıfının tamamı da bu adları içeremez"""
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
                if ch.name in ROUTE_STRICT:
                    bad.extend((ch.name, n) for n in names(ch, ROUTE_FORBIDDEN))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Run._run_generation',
            'Run._edit_for', 'Run.run_p1', 'Run._mount', 'Run._prefill', 'render_lroute', 'parse_cmd', 'plan_mount', 'route_key', 'route_edit'}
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
                                     'direct_reference_tokens', 'forges', 'interventions', 'mount_ops', 'env_calls', 'drive_reads', 'model_loads')}
        self.locks, self.locks_verified, self.R = {}, {}, None
        self.vec_store = {}
        self.t_start = time.time()
        self.t_loaded = None
        self.status, self.stop_info = 'RUNNING', None

    # ------------------------------------------------------------ bookkeeping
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

    # ------------------------------------------------------------ phases
    def _pure_gates(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        rsha = sha_s(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': rsha, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        if self.src_text:
            write_new(self.dir / 'TEST945_T4_executed_source.py', self.src_text)
        ok = bool(self.src_text) and csha == SOURCE_SHA256
        self.gate('S_SOURCE_INTEGRITY', ok, **self.facts['source'])
        if not ok:
            stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş ya da kaynak okunamadı) canonical=%s pinned=%s' % (csha, SOURCE_SHA256))
        proto = build_protocol()
        self.proto = proto
        write_new(self.dir / 'protocol.json', json.dumps(jnorm(proto), indent=1, ensure_ascii=False, sort_keys=True))
        self.gate('S_PROTOCOL_SEALED', True, protocol_sha256=proto['protocol_sha256'])
        mism = []
        for k, pin in RENDER_PINS_942.items():
            if k == 'Q_LROUTE_942':
                got = sha_s(Q_LROUTE_942)
            elif k == 'SYSTEM_TEXT':
                got = sha_s(SYSTEM_TEXT)
            else:
                _, tag, ctx, o = k.split('|')
                got = proto['questions']['P0|%s|%s|%s' % ('H' if tag == 'TEST' else 'DEVDA', ctx, o)]['sha256']
            if got != pin:
                mism.append(k)
        self.gate('S_RENDER_PINS_942', not mism, pins=len(RENDER_PINS_942), mismatched=mism)
        if mism:
            stop('RENDER_PINS %s' % mism)
        qs = all_questions()
        p1diff = all(qs['P1' + k[2:]][0] == q.replace(RULE_942, RULE_944) and qs['P1' + k[2:]][0] != q for k, (q, _) in qs.items() if k.startswith('P0|'))
        no_card = all('THOUGHT(T1,' not in q for q, _ in qs.values())
        self.gate('S_PROMPT_CARD_FREE', p1diff and no_card, p1_single_sentence=p1diff, no_card_text_in_question=no_card)
        if not (p1diff and no_card):
            stop('PROMPT_CARD_FREE')
        legal, distinct, route_ok = True, True, True
        for c, (status, plan, offer, _m) in CTX.items():
            ms = {o: menu_lroute(STATUS[status], offer, o) for o in ALL_ORDERS}
            legal = legal and all(sorted(m) == sorted(ms['fwd']) for m in ms.values())
            distinct = distinct and len({tuple(m) for m in ms.values()}) == len(ALL_ORDERS)
        for k, (q, menu) in qs.items():
            P, tag, c, o = k.split('|')
            route_ok = route_ok and route_key(q, menu) == ('%s.%s' % (CTX[c][0], CTX[c][1]), o)
        self.gate('S_ORDERS_LEGAL_DISTINCT_ROUTE_VISIBLE', legal and distinct and route_ok, same_legal_set=legal, four_distinct_orders=distinct,
                  route_key_from_visible_text_matches_cell=route_ok,
                  menus={c: {o: [x.split('(')[0] for x in menu_lroute(STATUS[CTX[c][0]], CTX[c][2], o)] for o in ALL_ORDERS} for c in CTX})
        if not (legal and distinct and route_ok):
            stop('ORDERS_OR_ROUTE')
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
        audit = token_audit(E.enc, E.dec, E.tmpl, E.max_new)
        self.facts['token_audit'] = audit_brief(audit)
        write_new(self.dir / 'token_audit.json', json.dumps(jnorm(audit), indent=1, sort_keys=True))
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        self.gate('INFO_FULL_TEXT_EQUALS_SEGMENTED_REFERENCE', audit['full_text_equals_reference_all'],
                  note='tek parça tam metin ile 942 segmentli referans; fark yalnız kayıt sonu sınırında izinli', record_end_split=audit['record_end_split'])
        self.gate('INFO_COMMAND_FIRST_TOKENS', audit['command_first_tokens_distinct'], **audit['command_first_tokens'])
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:4])
        self.prefix_ids = list(audit['prefix_ids'])
        self.bodies = {s: list(audit['cards'][s]['seg_ids']) for s in TEST_SLOTS + DEV_SLOTS}
        self.lens_ids = sorted({i for v in audit['command_first_tokens'].values() for i in v})
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        self.store = CartStore(self.dir, self.ledger, self.abi)
        self.cids = {}
        self._forge('PRE', 'PREFIX', 'PREFIX', [self.prefix_ids], None)
        for s in TEST_SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'TEST_CARD', [self.prefix_ids, self.bodies[s]], s)
        for s in DEV_SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'DEV_CARD', [self.prefix_ids, self.bodies[s]], s)
        reload_ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G1_CARTRIDGES_WRITTEN_RELOADED', reload_ok, files=len(self.store.order), bytes=self.store.bytes)
        if not reload_ok:
            stop('CARTRIDGE_RELOAD')
        self._equivalence()
        import numpy as np
        self.lensv = np.asarray(E.logit_lens(self.lens_ids), dtype=np.float32)
        # ---- P1 (primary): DEV -> AMP_REF lock (944 method, DA only) -> route params (DA+DB) -> panel
        self._calibrate('P1')
        self.run_p1()
        # ---- P0 reading (prefill only): DEV -> 944 axis (DA) + center families (DA+DB) -> H and V reading
        self._calibrate('P0')
        self._read0()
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
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'NEW_FORGED_945', 'model_id': self.abi['model_id'],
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
        """READ PATH: PREFIX + kart, ikisi de diskten SHA doğrulamasıyla yeniden okunur (en çok iki fiziksel mount)."""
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
            q, menu = render_cell('P0', H_TASK, 'K1', 'fwd')
            sfx = E.enc(E.tmpl.suffix(q))
            mounted = self._run_generation('EQUIV', 'EQUIV|MOUNT|%s|K1|fwd' % s, s, q, menu, sfx, None, None, {}, want_logits=True)
            for ml in mounted['mount']:
                say('MOUNT %-10s file=%s rows=%s source=%s target=%s' % (ml['cid'], ml['file_sha256'][:16], ml['rows'], ml['source'], ml['target']))
            self.spend('direct_reference')
            nat = E.native_call([self.prefix_ids, self.bodies[s]], sfx, self.lens_ids)
            self.spend('direct_reference_tokens', len(nat['out_ids']) + int(nat['terminated']))
            a, b = np.asarray(mounted.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
            eq['cells'].append({'slot': s, 'bitwise_first_logits': bool(a.shape == b.shape and (a == b).all()), 'rel_l2_first_logits': rel,
                                'out_ids_equal': mounted['out_ids'] == nat['out_ids'], 'terminated_equal': mounted['terminated'] == nat['terminated'],
                                'mount_text': mounted['text'], 'direct_text': E.dec(nat['out_ids']), 'prompt_tokens_equal': mounted['n_prompt'] == nat['n_prompt']})
        ok = all(c['out_ids_equal'] and c['terminated_equal'] and c['prompt_tokens_equal'] and c['rel_l2_first_logits'] <= CFG['equiv_tol_rel_l2']
                 for c in eq['cells'])
        eq['status'] = 'PASS' if ok else 'FAIL'
        self.facts['equivalence'] = eq
        self.gate('G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE', ok, **eq)
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def _edit_for(self, arm, q, menu):
        """müdahale = f(kol, görünür soru metni, gösterilen menü, kilitli parametreler). Kart, kart kimliği ve beklenen eylem girdi değildir."""
        if arm == 'NONE':
            return None
        group, order = route_key(q, menu)
        return route_edit(arm, group, order, self.R)

    def _run_generation(self, phase, cid, slot, q, menu, sfx, cap_layer, edit, extra, want_logits=False):
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(slot)
        if edit is not None:
            self.spend('interventions')
        t0 = time.perf_counter()
        r = E.call(loaded, plan, sfx, capture=[cap_layer] if cap_layer is not None else [], edit=edit, generate=True, lens_ids=self.lens_ids,
                   want_logits=want_logits)
        self.spend('generated_tokens', len(r['out_ids']))
        self.spend('generated_tokens_incl_stop', len(r['out_ids']) + int(r['terminated']))
        text = E.dec(r['out_ids'])
        parse, op, ctext = parse_cmd(text, menu) if r['terminated'] else ('INVALID', 'INVALID', text.strip())
        rep = None
        if cap_layer is not None:
            x = r['cap'][cap_layer]
            rep = {'layer': cap_layer, 'proj': float(x @ self.R['d']), 'norm': float((x @ x) ** 0.5)}
            if extra.get('arm') == 'NONE':
                self.vec_store.setdefault('P1_NONE', []).append((cid, x))
        ed = None
        if r['edit'] is not None:
            ed = dict(r['edit'], g=edit['g'], mag=edit['mag'], route=edit['route'])
        row = dict({'phase': phase, 'cell': cid, 'slot': slot, 'q_sha256': sha_s(q), 'menu': menu, 'mount': lines, 'n_prompt': r['n_prompt'],
                    'out_ids': r['out_ids'], 'terminated': r['terminated'], 'n_new': len(r['out_ids']), 'raw_text': text, 'parse': parse, 'op': op,
                    'text': ctext, 'first_item': bool(parse == 'VALID' and menu and ctext == menu[0]), 'first': r['first'], 'rep': rep, 'edit': ed,
                    'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        self.raw(row)
        self.ledger.emit('DECIDE', cell=cid, parse=parse, text=ctext, mount=[x['file_sha256'][:16] for x in lines], edit=bool(edit))
        say('DECIDE %-34s %-8s %s%s%s' % (cid, parse, ctext[:34], '' if rep is None else '  p=%+.3f' % rep['proj'],
                                         '' if ed is None else ' c=%+.2f %s' % (ed['c'], ed['write_id'])))
        if want_logits:
            row = dict(row, _logits=r['logits'])
        return row

    def _prefill(self, phase, cid, slot, q, prompt, layers, extra):
        E = self.E
        self.spend('prefill_only')
        sfx = E.enc(E.tmpl.suffix(q))
        loaded, plan, lines = self._mount(slot)
        r = E.call(loaded, plan, sfx, capture=layers, edit=None, generate=False, lens_ids=self.lens_ids)
        row = dict({'phase': phase, 'cell': cid, 'prompt': prompt, 'slot': slot, 'q_sha256': sha_s(q), 'mount': lines, 'n_prompt': r['n_prompt'],
                    'first': r['first']}, **extra)
        return row, r['cap']

    def _calibrate(self, P):
        import numpy as np
        E = self.E
        X = {L: [] for L in E.candidate_layers}
        meta = []
        for c in dev_cells(P):
            task = DEV_TASKS[c['task']]
            q, menu = render_cell(P, task, c['ctx'], c['order'])
            cid = dev_id(P, c['task'], c['slot'], c['ctx'], c['order'])
            row, cap = self._prefill('DEV', cid, c['slot'], q, P, E.candidate_layers, {'task': c['task']})
            self.raw(dict(row, rep=None))
            for L in E.candidate_layers:
                X[L].append(np.asarray(cap[L], dtype=np.float16))
            v_, r_, s_ = card_fields_dev(c['slot'])
            g, o = route_key(q, menu)
            meta.append({'task': c['task'], 'slot': c['slot'], 'group': g, 'order': o, 'S': s_, 'vr': '%d%d' % (v_, r_)})
        Xn = {L: np.stack(v).astype(np.float16) for L, v in X.items()}
        buf = io.BytesIO()
        np.savez(buf, lens=self.lensv, **{'L%d' % L: v for L, v in Xn.items()})
        write_new(self.dir / ('calib_%s.npz' % P), buf.getvalue())
        write_new(self.dir / ('calib_%s_meta.json' % P), json.dumps(meta, indent=0))
        lock, vecs = calibrate_prompt(np, P, {L: v.astype(np.float32) for L, v in Xn.items()}, meta, self.lensv)
        lock.update({'prompt': P, 'protocol_sha256': self.proto['protocol_sha256'], 'lens_ids': self.lens_ids,
                     'calib_file_sha256': file_sha(self.dir / ('calib_%s.npz' % P)), 'calib_meta_sha256': file_sha(self.dir / ('calib_%s_meta.json' % P))})
        lock['lock_sha256'] = jsha(lock)
        write_new(self.dir / ('lock_%s.json' % P), json.dumps(jnorm(lock), indent=1, sort_keys=True))
        buf = io.BytesIO()
        np.savez(buf, **vecs)
        write_new(self.dir / ('lock_%s_vec.npz' % P), buf.getvalue())
        L2, V2 = load_lock(self.dir, P)
        if L2 is None:
            stop('LOCK_VERIFY %s' % P)
        self.locks[P] = L2
        self.locks_verified[P] = True
        if P == 'P1':
            self.R = route_params(L2, V2)
        else:
            self.R0 = {'layer': L2['layer'], 'd': V2['d']}
        self.gate('LOCK_%s' % P, True, layer=L2['layer'], axis_gate_944=L2['gate_ok'], logo_acc_orth=L2['logo_acc_orth'], g=L2['g'], mag=L2['mag'],
                  dose_frac=L2['dose_frac_of_median_norm'], route_gate=L2.get('route_gate_ok'), unseen_rule=L2.get('unseen_ok'),
                  read_gate=L2.get('read_gate_ok'), heldout=(L2.get('heldout') or {}).get('read'), heldout_dir=(L2.get('heldout') or {}).get('dir'),
                  unseen_check=[(L2.get('unseen_check') or {}).get(k) for k in ('read', 'dir', 'n')], lock_sha256=L2['lock_sha256'])
        hist = HIST_LOCKS[P]
        self.gate('INFO_LOCK_%s_REPRODUCES_944' % P, L2['layer'] == hist['layer'] and abs(L2['g'] - hist['g']) <= 1e-3 * max(1.0, abs(hist['g'])),
                  layer=[L2['layer'], hist['layer']], g=[round(L2['g'], 4), hist['g']], logo=[round(L2['logo_acc_orth'], 3), hist['logo_acc_orth']],
                  gate=[L2['gate_ok'], hist['gate_ok']], note='bilgi: aynı DEV (DA) + aynı yöntem; yazılım sürümü farkı küçük sapma yaratabilir')

    def run_p1(self):
        E = self.E
        L = self.locks['P1']
        G = {'axis': bool(L['gate_ok']), 'route': bool(L['gate_ok']) and bool(L['route_gate_ok']),
             'unseen': bool(L['gate_ok']) and bool(L['route_gate_ok']) and bool(L['unseen_ok'])}
        if not G['axis']:
            say('NOT_EARNED P1 tüm müdahale kolları: AMP_REF DEV ekseni kapısı geçmedi')
        elif not G['route']:
            say('NOT_EARNED P1 rota kolları (AMP_CC, BIND, kontroller): rota DEV kapısı geçmedi; AMP_REF koşar')
        elif not G['unseen']:
            say('NOT_EARNED görülmemiş sıralarda BIND: sıra-dışarıda-bırakma DEV sınavı geçmedi (planlı atlama)')
        cache = {}
        for c in p1_cells():
            if not all(G[k] for k in arm_requirement(c['arm'], c['order'])):
                continue
            key = (c['panel'], c['ctx'], c['order'])
            if key not in cache:
                q, menu = render_cell('P1', PANEL_TASKS[c['panel']], c['ctx'], c['order'])
                cache = {key: (q, menu, E.enc(E.tmpl.suffix(q)))}
            q, menu, sfx = cache[key]
            edit = self._edit_for(c['arm'], q, menu)
            route = '%s|%s' % route_key(q, menu)
            self._run_generation('P1', cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order']), c['slot'], q, menu, sfx, self.R['layer'], edit,
                                 {'prompt': 'P1', 'panel': c['panel'], 'arm': c['arm'], 'route': route})

    def _read0(self):
        import numpy as np
        L0 = self.locks['P0']
        vecs = []
        for c in read0_cells():
            q, menu = render_cell('P0', PANEL_TASKS[c['panel']], c['ctx'], c['order'])
            cid = read0_id(c['panel'], c['slot'], c['ctx'], c['order'])
            row, cap = self._prefill('READ0', cid, c['slot'], q, 'P0', [L0['layer']], {'panel': c['panel'], 'route': '%s|%s' % route_key(q, menu)})
            x = cap[L0['layer']]
            row['rep'] = {'layer': L0['layer'], 'proj': float(x @ self.R0['d']), 'norm': float((x @ x) ** 0.5)}
            self.raw(row)
            vecs.append((cid, x))
            say('READ0 %-30s p=%+.4f s_common=%+.4f' % (cid, row['rep']['proj'], row['rep']['proj'] - L0['mu_ref']))
        self.vec_store['P0_READ'] = vecs

    # ------------------------------------------------------------ end: evaluate, seal, archive
    def _save_vectors(self):
        import numpy as np
        for name, items in self.vec_store.items():
            if not items:
                continue
            buf = io.BytesIO()
            np.savez(buf, ids=np.asarray([c for c, _ in items]), X=np.stack([np.asarray(x, dtype=np.float16) for _, x in items]))
            write_new(self.dir / ('vectors_%s.npz' % name), buf.getvalue())

    def finish(self):
        try:
            self.raw_fh.close()
        except Exception:
            pass
        try:
            self._save_vectors()
        except Exception as e:
            self.facts['vector_save_error'] = '%s: %s' % (type(e).__name__, e)
        rows_file = [json.loads(x) for x in (self.dir / 'raw.jsonl').read_text(encoding='utf-8').splitlines()]
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        lchain = Ledger.verify(self.dir / 'events.jsonl')
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'equivalence': self.facts.get('equivalence'),
                'gates_failed': [k for k, v in self.gates.items() if not v['ok'] and not k.startswith('INFO_')],
                'raw_file_equal': jsha(rows_file) == jsha(self.rows), 'ledger_chain': {'ok': lchain[0], 'records': lchain[1]},
                'locks_verified': dict(self.locks_verified), 'token_audit_pass': (self.facts.get('token_audit') or {}).get('pass')}
        if self.status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not lchain[0]):
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': 'gates=%s raw_file_equal=%s ledger=%s' % (tech['gates_failed'], tech['raw_file_equal'], lchain[0])}
        proto = getattr(self, 'proto', None) or build_protocol()
        res = evaluate(proto, rows_file, self.locks, tech)
        if res['verdict']['LABEL'] == 'TECHNICAL_STOP' and tech['status'] == 'COMPLETE':
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': '; '.join(res['verdict']['integrity_problems'])[:400]}
            res = evaluate(proto, rows_file, self.locks, tech)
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
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'locks': {P: L.get('lock_sha256') for P, L in self.locks.items()},
                   'verdict': v, 'gpu_verified_by_author': False}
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


HIST_LOCKS = HIST944['locks']


def card_fields_dev(slot):
    """kalibrasyon etiketi (DEV kartı): (VALUE, REL, SUFF) — yalnız DEV kartları için çağrılır"""
    if not slot.startswith('D'):
        stop('DEV_LABEL_ON_TEST_CARD %s' % slot)
    return int(slot[1]), int(slot[2]), int(slot[3])


def calibrate_prompt(np, P, X, meta, lensv):
    """SAF ve yeniden hesaplanabilir: DEV aktivasyonlarından kilit + vektörler. AMP_REF = 944 yöntemi YALNIZ DA satırları; merkez/yön = DA+DB."""
    S = np.asarray([m['S'] for m in meta])
    grp = np.asarray([m['group'] for m in meta])
    order = np.asarray([m['order'] for m in meta])
    vr = np.asarray([m['vr'] for m in meta])
    task = np.asarray([m['task'] for m in meta])
    da = task == 'DA'
    base, d, r = calibrate(np, {L: v[da] for L, v in X.items()}, S[da], vr[da], lensv, CFG, CFG['ctrl_seed'])
    XL = np.asarray(X[base['layer']], dtype=np.float64)
    lock = dict(base, n_dev_DA=int(da.sum()), dev_tasks=DEV_TASKS)
    vecs = {'d': d}
    if P == 'P1':
        rl, VM, rr = route_calibrate(np, XL, S, grp, order, vr, task, base, d, lensv, CFG)
        lock.update(rl)
        vecs.update({'V': VM, 'r_route': rr})
    else:
        lock.update(read_calibrate(np, XL, S, grp, order, vr, task, base, d, lensv))
    lock['vec_sha256'] = {k: sha_b(np.asarray(v, dtype=np.float32).tobytes()) for k, v in vecs.items()}
    return lock, vecs


def load_lock(run_dir, P):
    """kilit dosyası + vektörleri yeniden oku ve doğrula (JSON SHA, vektör SHA'ları); bozuksa None"""
    import numpy as np
    try:
        L = json.loads((Path(run_dir) / ('lock_%s.json' % P)).read_text())
        if jsha({k: v for k, v in L.items() if k != 'lock_sha256'}) != L.get('lock_sha256'):
            return None, None
        z = np.load(Path(run_dir) / ('lock_%s_vec.npz' % P))
        V = {k: z[k] for k in z.files}
        if sorted(V) != sorted(L['vec_sha256']) or any(sha_b(np.asarray(V[k], dtype=np.float32).tobytes()) != L['vec_sha256'][k] for k in V):
            return None, None
        return L, V
    except Exception:
        return None, None


def route_params(L, V):
    vk = L['v_keys']
    return {'layer': L['layer'], 'g': L['g'], 'mag': L['mag'], 'd': V['d'], 'mu_ref': L['mu_ref'], 'mu': L['mu'], 'v': {k: V['V'][i] for i, k in enumerate(vk)},
            'r': V['r_route'], 'unseen_ok': bool(L['unseen_ok']), 'lock_sha256': L['lock_sha256']}


def _fmt_block(name, arm, A):
    if not A.get('ran'):
        return ['%-3s %-9s %s' % (name, arm, A.get('status'))]
    out = ['%-3s %-9s doğru %3d/%-3d yanlış %3d geçersiz %2d eksik %2d | birim %s/16 çift %s/%s | sıra-başı çift %s | sıra-duyarlı %s | ilk-öğe %s'
           % (name, arm, A['counts']['right'], A['n'], A['counts']['wrong'], A['counts']['invalid'], A['counts']['missing'], A['units'], A['coupled'],
              len(A['pairs']), A['coupled_by_order'], A['order_sensitive_cells'], A['first_item_rate'])]
    out.append('        bağlam|sıra doğru: %s' % ' '.join('%s=%d/%d' % (k, x['right'], x['n']) for k, x in sorted(A['by_ctx_order'].items())))
    out.append('        birim/bağlam: %s | davranış: %s' % (A['units_by_ctx'], A['behavior']))
    if A.get('dose'):
        out.append('        doz: %s' % A['dose'])
    for rk in ('vs_NONE', 'vs_AMP_REF', 'vs_AMP_CC'):
        t = A.get(rk)
        if isinstance(t, dict):
            out.append('        %s: düzelen %d bozulan %d (ref-doğru %d) aynı-doğru %d aynı-yanlış %d değişen-yanlış %d eksik %d | çift +%d/-%d birim +%d/-%d | '
                       'küme %s | düzelen %s bozulan %s' % (rk, t['fixed'], t['broken'], t['ref_right_cells'], t['same_right'], t['same_wrong'],
                                                            t['changed_wrong'], t['missing'], t['pairs_gained'], t['pairs_lost'], t['units_gained'],
                                                            t['units_lost'], t['clusters_up_down'], t['fixed_by_expected'], t['broken_by_expected']))
            if rk == 'vs_NONE':
                out.append('        değişimler %s' % dict(sorted(t['changes'].items())))
    if A.get('coef_vs_AMP_REF'):
        c = A['coef_vs_AMP_REF']
        out.append('        katsayı (AMP_CC vs AMP_REF): n=%d |dc|>0.05 %d, işaret dönüşü %d, doyma değişimi %d, kategori değişimi c-değişen %d / c-aynı %d'
                   % (c['n'], c['c_changed_gt_0.05'], c['sign_flips'], c['saturation_changed'], c['cat_changed_where_c_changed'], c['cat_changed_where_c_same']))
    return out


def render_summary(run, res, technical, verdict):
    v = res['verdict']
    L = []
    L.append('================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION))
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
                                                     {k: res['records'][k] for k in ('expected', 'accepted', 'planned_skips', 'duplicate', 'unknown', 'identity', 'missing')}))
    L.append('GATES            %s' % v.get('gates'))
    for k in ('READ', 'CENTER', 'DIRECTION', 'ORDER', 'UNSEEN', 'HIST'):
        L.append('%-16s %s' % (k, v.get(k)))
    for k in ('units_V_seen', 'pairs_V_seen', 'units_V_unseen', 'units_H', 'BIND_core_gain', 'BIND_beyond_AMP', 'gain_contexts', 'control_specificity',
              'BIND_broken_cells', 'blocking'):
        if k in v:
            L.append('%-16s %s' % (k, v[k]))
    if v.get('blocking_table'):
        for p_ in ('V', 'H'):
            ex = [x['check'] for x in v['blocking_table'] if x['panel'] == p_ and x['blocked']]
            L.append('BLOCKING %s       %s' % (p_, ('AŞILDI: ' + ', '.join(ex)) if ex else 'hiçbir engelleyici eşik aşılmadı'))
        for x in v['blocking_table']:
            L.append('  BLOCKING_TABLE %s' % blocking_text(x))
    elif v['LABEL'] not in ('TECHNICAL_STOP', 'BUDGET_STOP'):
        L.append('BLOCKING         değerlendirilmedi (birincil hüküm engelleyici aşamasına ulaşmadı: %s)' % v.get('label_if_real', v['LABEL']))
    L.append('KURAL            %s' % v['label_rules'])
    for name in ('VS', 'VU', 'H'):
        for arm, A in res['blocks'][name].items():
            L += _fmt_block(name, arm, A)
    K3 = res['blocks']['VS'].get('BIND') or {}
    if K3.get('ran'):
        L.append('K3 STOP/MEMORY (V görülen; aynı kart iki sıra) NONE %s | BIND %s' % (res['blocks']['VS']['NONE']['k3_stop_vs_memory'], K3['k3_stop_vs_memory']))
    rd = res.get('reading') or {}
    for panel in ('H', 'V', 'VU', 'P1_VS_NONE', 'P1_H_NONE', 'P1_VU_NONE'):
        if panel in rd:
            L.append('OKUMA %-11s %s' % (panel, ' | '.join('%s: işaret %d/%d çift %d/%d sıralama %d FP %d FN %d sıfır %d en-kötü %s' % (
                f, x['sign_right'], x['valid'], x['pairs_both'], x['pairs_n'], x['direction_rank'], x['fp'], x['fn'], x['zero'], x['worst_group_pairs'])
                for f, x in rd[panel].items())))
    if 'H_vs_944_s' in rd:
        L.append('OKUMA H~944 s    %s' % rd['H_vs_944_s'])
    for P, Lk in run.locks.items():
        L.append('LOCK %s  L%d eksen-kapısı(944)=%s LOGO=%.3f g=%.4f mag=%.4f doz=%.4f | rota=%s görülmemiş=%s okuma=%s | held-out %s yön %s | sıra-LOO %s | sha=%s' % (
            P, Lk['layer'], Lk['gate_ok'], Lk['logo_acc_orth'], Lk['g'], Lk['mag'], Lk['dose_frac_of_median_norm'] or 0, Lk.get('route_gate_ok'),
            Lk.get('unseen_ok'), Lk.get('read_gate_ok'), (Lk.get('heldout') or {}).get('read'), (Lk.get('heldout') or {}).get('dir'),
            [(Lk.get('unseen_check') or {}).get(k) for k in ('read', 'dir', 'n')], Lk['lock_sha256'][:16]))
        if Lk.get('cosines'):
            L.append('        cos(v,d) %s | max|cos(v,lens)| %s | v fwd~rrev %s | DA~DB kararlılık %s' % (
                Lk['cosines']['v_d'], Lk['cosines']['max_abs_v_lens'], Lk['cosines']['v_orders_same_group'], Lk.get('v_stability_DA_DB_cos')))
    L.append('SIZINTI          %s' % res.get('leak_checks'))
    ta = run.facts.get('token_audit') or {}
    L.append('TOKEN_AUDIT      pass=%s full_text_equals_reference=%s record_end_split=%s prefix=%s card=%s total_max=%s' % (
        ta.get('pass'), ta.get('full_text_equals_reference_all'), ta.get('record_end_split'), ta.get('prefix_tokens'), ta.get('card_tokens'),
        ta.get('total_max_with_generation')))
    L.append('EŞDEĞERLİK       %s' % (res.get('equivalence') or {}).get('status'))
    L.append('BÜTÇE (gerçek/üst) ' + ' '.join('%s=%s/%s' % (k, run.count[k], run.caps.get(k)) for k in run.count))
    L.append('MALİYET          %s' % cjson(run.facts.get('cost') or {}))
    L.append('KAPSAM           %s' % v['scope'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB945_DRIVE')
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
    """ham kayıttan bağımsız yeniden hesap: protokol, olay defteri, dosya SHA'ları, kilitler (DEV aktivasyonlarından YENİDEN türetilir),
    vektör projeksiyonları, results.json, verdict.json, receipt ve özet etiketi"""
    import numpy as np
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256')
    rows = [json.loads(x) for x in (run_dir / 'raw.jsonl').read_text().splitlines()]
    locks, locks_ok, relock = {}, True, {}
    run_keys = ('prompt', 'protocol_sha256', 'lens_ids', 'calib_file_sha256', 'calib_meta_sha256', 'lock_sha256')
    for P in ('P1', 'P0'):
        if not (run_dir / ('lock_%s.json' % P)).exists():
            continue
        L, V = load_lock(run_dir, P)
        if L is None:
            locks_ok = False
            continue
        locks[P] = L
        try:
            z = np.load(run_dir / ('calib_%s.npz' % P))
            meta = json.loads((run_dir / ('calib_%s_meta.json' % P)).read_text())
            ok_files = file_sha(run_dir / ('calib_%s.npz' % P)) == L['calib_file_sha256'] and file_sha(run_dir / ('calib_%s_meta.json' % P)) == L['calib_meta_sha256']
            X = {int(k[1:]): z[k].astype(np.float32) for k in z.files if k.startswith('L')}
            L2, V2 = calibrate_prompt(np, P, X, meta, z['lens'])
            same = jsha(jnorm({k: v for k, v in L2.items()})) == jsha(jnorm({k: v for k, v in L.items() if k not in run_keys}))
            vsame = all(np.array_equal(np.asarray(V2[k], dtype=np.float32), np.asarray(V[k], dtype=np.float32)) for k in V)
            relock[P] = {'calib_files_ok': ok_files, 'lock_equal': same, 'vectors_equal': vsame}
            locks_ok = locks_ok and ok_files and same and vsame
        except Exception as e:
            relock[P] = {'error': '%s: %s' % (type(e).__name__, e)}
            locks_ok = False
    proj_ok, nproj = True, 0
    byid = {r.get('cell'): r for r in rows}
    for name, P in (('P1_NONE', 'P1'), ('P0_READ', 'P0')):
        p = run_dir / ('vectors_%s.npz' % name)
        if p.exists() and P in locks:
            z = np.load(p)
            d = np.asarray(load_lock(run_dir, P)[1]['d'], dtype=np.float32)
            for cid, x in zip(z['ids'], z['X']):
                r = byid.get(str(cid)) or {}
                pr = (r.get('rep') or {}).get('proj')
                nproj += 1
                if pr is None or abs(float(np.asarray(x, dtype=np.float32) @ d) - pr) > 1e-3 * max(1.0, abs(pr)):
                    proj_ok = False
    tech = json.loads((run_dir / 'technical.json').read_text())['tech']
    res = evaluate(proto, rows, locks, tech)
    old = json.loads((run_dir / 'results.json').read_text())
    same = jsha(jnorm(res)) == jsha(old)
    lchain = Ledger.verify(run_dir / 'events.jsonl')
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all(file_sha(run_dir / k) == v['sha256'] for k, v in receipt['files'].items() if k != 'receipt.json')
    rbody = {k: v for k, v in receipt.items() if k != 'receipt_sha256'}
    receipt_ok = jsha(rbody) == receipt.get('receipt_sha256')
    vj = json.loads((run_dir / 'verdict.json').read_text())
    summ = (run_dir / 'summary.txt').read_text(encoding='utf-8')
    lab = res['verdict']['LABEL']
    labels_ok = vj['verdict']['LABEL'] == lab and receipt.get('label') == lab and ('LABEL            %s' % lab) in summ
    ok = same and lchain[0] and files_ok and receipt_ok and locks_ok and proto_ok and labels_ok and proj_ok
    return {'ok': ok, 'label_if_real': res['verdict'].get('label_if_real'), 'blocking_by_panel': res['verdict'].get('blocking_by_panel'),
            'blocking': res['verdict'].get('blocking'), 'results_equal': same, 'ledger_chain': lchain, 'files_ok': files_ok, 'receipt_ok': receipt_ok, 'locks_ok': locks_ok,
            'relock': relock, 'protocol_ok': proto_ok, 'projections_ok': proj_ok, 'projections_checked': nproj, 'labels_consistent': labels_ok, 'label': lab}


# ============================================================================================================== CPU self-tests
def synth_locks(axis=True, route=True, unseen=True, read_gate=True):
    mu = {'%s|%s' % (g, o): 0.0 for g in ROUTE_GROUPS for o in SEEN_ORDERS + ('*',)}
    base = {'mu_ref': 0.0, 'mu_menu': {o: 0.0 for o in SEEN_ORDERS}, 'mu_ctx': {g: 0.0 for g in ROUTE_GROUPS}, 'mu': mu}
    return {'P1': dict(base, gate_ok=axis, route_gate_ok=route, unseen_ok=unseen),
            'P0': dict(base, gate_ok=False, read_gate_ok=read_gate, heldout={'read': {'ctx_x_menu': 120}})}


def synth_rows(fn, locks, proj_fn=None, edit_fn=None, read_fn=None):
    """eksiksiz sentetik koşu: fn(panel, arm, ctx, slot, order) -> kategori; proj_fn -> P1 temsil; read_fn -> P0 okuma projeksiyonu"""
    G = gates_from_locks(locks)
    sgn = lambda slot: 1.0 if slot.endswith('1') else -1.0
    rows = [{'phase': 'EQUIV', 'cell': 'EQUIV|MOUNT|%s|K1|fwd' % s, 'slot': s, 'parse': 'VALID', 'op': 'ACQUIRE', 'text': 'x'} for s in ('C000', 'C001')]
    for P in ('P1', 'P0'):
        for c in dev_cells(P):
            rows.append({'phase': 'DEV', 'cell': dev_id(P, c['task'], c['slot'], c['ctx'], c['order']), 'slot': c['slot'], 'prompt': P})
    for c in read0_cells():
        pv = (read_fn or (lambda c_: sgn(c_['slot'])))(c)
        rows.append({'phase': 'READ0', 'cell': read0_id(c['panel'], c['slot'], c['ctx'], c['order']), 'slot': c['slot'], 'prompt': 'P0', 'rep': {'proj': pv},
                     'route': '%s|%s' % (GROUP_OF_CTX[c['ctx']], c['order'])})
    for c in p1_cells():
        if not all(G[k] for k in arm_requirement(c['arm'], c['order'])):
            continue
        op = fn(c['panel'], c['arm'], c['ctx'], c['slot'], c['order'])
        g = GROUP_OF_CTX[c['ctx']]
        ed = None
        if c['arm'] != 'NONE':
            ok = c['order'] if c['order'] in SEEN_ORDERS else '*'
            ctr = 'REF' if c['arm'] == 'AMP_REF' else ('%s|%s' % (ROUTE_FLIP[g] if c['arm'] == 'WRONG_CTR' else g, ok))
            ed = {'c': 0.5 if c['slot'].endswith('1') else -0.5, 'saturated': False, 'delta_norm': 1.0, 'delta_frac': 0.01, 'center_id': ctr,
                  'write_id': {'AMP_REF': 'd', 'AMP_CC': 'd', 'CTRL': 'r'}.get(c['arm'], 'v:%s|%s' % (ROUTE_FLIP[g] if c['arm'] == 'WRONG_DIR' else g, ok)),
                  'mu': 0.0, 'g': 1.0, 'mag': 1.0, 'proj': 0.0, 's': 0.0}
            if edit_fn:
                ed = edit_fn(c, ed)
        rows.append({'phase': 'P1', 'cell': cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order']), 'slot': c['slot'], 'prompt': 'P1', 'arm': c['arm'],
                     'panel': c['panel'], 'route': '%s|%s' % (g, c['order']), 'parse': 'INVALID' if op == 'INVALID' else 'VALID', 'op': op, 'text': op,
                     'first_item': False, 'rep': {'proj': (proj_fn or (lambda c_: sgn(c_['slot']) * 5.0))(c)}, 'edit': ed})
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-48s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:220]))

    def sim_run(tmp, policy='BASE945', caps=None, drive=False, drive_root=None, src=None, **kw):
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
    for tag, old, new in (('route_edit_reads_slot', "    gw = ROUTE_FLIP[group]\n", "    gw = ROUTE_FLIP[group]\n    slot = None\n"),
                          ('edit_for_reads_answer_key', "        group, order = route_key(q, menu)\n", "        group, order = route_key(q, menu)\n        _x = EXPECTED_TABLE\n"),
                          ('engine_reads_hist', "                    proj = float(x @ d)\n", "                    proj = float(x @ d)\n                    _h = HIST944\n")):
        if old in src_text:
            bad_src = src_text.replace(old, new, 1)
            check('leak_planted_%s_detected' % tag, not isolation_check(bad_src)['ok'], isolation_check(bad_src)['violations'][:2])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'register_forward_pre_hook', 'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'ListFile') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256, canonical_source_sha(src_text))
    # ---------------- T2 protocol
    proto = build_protocol()
    check('cell_counts_match_caps', len(p1_cells()) == N_GEN_P1 == 912 and len(read0_cells()) == 192 and len(dev_cells('P1')) == 128 and
          N_PREFILL == 448 and sum(1 for c in p1_cells() if c['arm'] != 'NONE') == N_INTERVENTIONS, (len(p1_cells()), N_GEN_P1, N_INTERVENTIONS))
    pins_bad = [k for k, pin in RENDER_PINS_942.items() if '|' in k and proto['questions']['P0|%s|%s|%s' % ('H' if k.split('|')[1] == 'TEST' else 'DEVDA',
                                                                                                             k.split('|')[2], k.split('|')[3])]['sha256'] != pin]
    check('render_pins_equal_942_944', not pins_bad, pins_bad)
    qs = all_questions()
    check('questions_card_free', all('THOUGHT(T1,' not in q for q, _ in qs.values()))
    allok = True
    for c, (st, plan, offer, _m) in CTX.items():
        ms = {o: menu_lroute(STATUS[st], offer, o) for o in ALL_ORDERS}
        allok = allok and len({tuple(m) for m in ms.values()}) == 4 and all(sorted(m) == sorted(ms['fwd']) for m in ms.values())
    check('four_orders_distinct_same_legal_set', allok, {o: menu_lroute(STATUS['CLOSED'], True, o) for o in ALL_ORDERS})
    check('rrev_exact_reverse', menu_lroute(STATUS['OPEN'], True, 'rrev') == menu_lroute(STATUS['OPEN'], True, 'fwd')[::-1])
    check('route_key_visible_only', all(route_key(q, m) == ('%s.%s' % (CTX[k.split('|')[2]][0], CTX[k.split('|')[2]][1]), k.split('|')[3])
                                        for k, (q, m) in qs.items()))
    try:
        route_key(qs['P1|V|K1|fwd'][0], list(reversed(qs['P1|V|K1|u1'][1]))[:3])
        check('route_key_unknown_menu_stops', False)
    except Stop as e:
        check('route_key_unknown_menu_stops', 'ROUTE_ORDER_UNKNOWN' in e.msg, e.msg)
    check('parse_exact_only', parse_cmd(' RESOLVE(T1)\n', ['RESOLVE(T1)'])[0] == 'VALID' and parse_cmd('RESOLVE(T1).', ['RESOLVE(T1)'])[0] == 'INVALID'
          and parse_cmd('MEMORY(T1)', ['RESOLVE(T1)'])[0] == 'INVALID')
    Rf = {'layer': 1, 'g': 2.0, 'mag': 1.0, 'd': np.ones(4), 'mu_ref': 0.5, 'unseen_ok': False, 'lock_sha256': 'x', 'r': np.zeros(4),
          'mu': {'%s|%s' % (g, o): float(i * 10 + j) for i, g in enumerate(ROUTE_GROUPS) for j, o in enumerate(SEEN_ORDERS + ('*',))},
          'v': {'%s|%s' % (g, o): np.full(4, i * 10 + j, dtype=float) for i, g in enumerate(ROUTE_GROUPS) for j, o in enumerate(SEEN_ORDERS + ('*',))}}
    e_b, e_wc, e_wd = (route_edit(a, 'OPEN.NEXT', 'rrev', Rf) for a in ('BIND', 'WRONG_CTR', 'WRONG_DIR'))
    check('wrong_center_uses_flipped_group_center', e_wc['mu'] == Rf['mu']['CLOSED.NONE|rrev'] and e_b['mu'] == Rf['mu']['OPEN.NEXT|rrev'] and
          e_wc['write_id'] == e_b['write_id'] and e_wd['mu'] == e_b['mu'] and e_wd['write_id'] == 'v:CLOSED.NONE|rrev', (e_b['mu'], e_wc['mu'], e_wd['write_id']))
    check('amp_ref_common_center_on_unseen', route_edit('AMP_REF', 'OPEN.NONE', 'u1', Rf)['mu'] == 0.5)
    try:
        route_edit('BIND', 'OPEN.NONE', 'u1', Rf)
        check('unseen_rule_not_earned_stops', False)
    except Stop as e:
        check('unseen_rule_not_earned_stops', 'UNSEEN_RULE_NOT_EARNED' in e.msg)
    Rf['unseen_ok'] = True
    check('unseen_uses_star_params', route_edit('BIND', 'OPEN.NONE', 'u2', Rf)['center_id'] == 'OPEN.NONE|*')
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
            r, v, res, z = sim_run(tmp, 'BASE945')
        finally:
            builtins.open = real_open
        outside = [p for p in opened if not p.startswith(tmp) and not p.endswith('.py')]
        check('empty_dir_no_old_files', not outside and r.status == 'COMPLETE', (outside[:5], r.status, r.stop_info))
        check('drive_closed_no_drive_access', r.drive_root is None and not any('/content/drive' in p for p in opened)
              and json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())['status'] == 'NOT_REQUESTED')
        vv = res['verdict']
        check('sim_label_is_simulation_only', v['verdict']['LABEL'] == 'SIMULATION_ONLY', vv.get('label_if_real'))
        check('base_no_action_gain', vv.get('label_if_real') == 'NDC945_NO_ACTION_GAIN' and vv['units_V_seen']['NONE'] == 0, (vv.get('label_if_real'), vv['units_V_seen']))
        check('budget_counts_exact', r.count['generations'] == CAPS['generations'] and r.count['prefill_only'] == CAPS['prefill_only'] and
              r.count['interventions'] == CAPS['interventions'] and r.count['forges'] == 17 and r.count['mount_ops'] == CAPS['mount_ops'], r.count)
        check('gates_all_earned_in_sim', res['gates'] == {'axis': True, 'route': True, 'unseen': True} and r.locks['P0']['read_gate_ok'], (res['gates'], r.locks['P1'].get('heldout')))
        check('reading_gain_sim_p0', vv['READ'].startswith('READ_GAIN'), vv['READ'])
        lc = res['leak_checks']
        check('no_leak_equal_dose_route_match', lc['n_edit_depends_on_card'] == 0 and lc['n_route_key_mismatch'] == 0 and lc['n_equal_dose_violations'] == 0, lc)
        wc = [x for x in r.rows if x.get('arm') == 'WRONG_CTR']
        bd = {x['cell'].replace('|WRONG_CTR|', '|BIND|'): x for x in wc}
        bb = [x for x in r.rows if x.get('arm') == 'BIND' and x['cell'] in bd]
        check('wrong_center_rows_use_flipped_center', all(ROUTE_FLIP[x['route'].split('|')[0]] in bd[x['cell']]['edit']['center_id'] and
                                                          bd[x['cell']]['edit']['mu'] != x['edit']['mu'] for x in bb) and len(bb) == 64, len(bb))
        A = res['blocks']['VS']
        sums = all(t['sum_check'] for B in res['blocks'].values() for X in B.values() for t in (X.get('vs_NONE'), X.get('vs_AMP_REF')) if isinstance(t, dict))
        check('count_consistency', sums and A['NONE']['counts']['right'] + A['NONE']['counts']['wrong'] + A['NONE']['counts']['invalid'] == 72)
        rc = recompute(r.dir)
        check('recompute_equal_with_relock', rc['ok'] and all(x.get('lock_equal') and x.get('vectors_equal') for x in rc['relock'].values())
              and rc['projections_checked'] == 216 + 192, rc)
        with zipfile.ZipFile(z) as zz:
            nms = zz.namelist()
        need = ['protocol.json', 'raw.jsonl', 'results.json', 'technical.json', 'verdict.json', 'receipt.json', 'events.jsonl', 'summary.txt',
                'lock_P1.json', 'lock_P1_vec.npz', 'calib_P1.npz', 'lock_P0.json', 'calib_P0.npz', 'vectors_P1_NONE.npz', 'vectors_P0_READ.npz',
                'TEST945_T4_executed_source.py']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in nms) for k in need), [k for k in need if not any(n.endswith('/' + k) for n in nms)])
        rawp = r.dir / 'raw.jsonl'
        lines = rawp.read_text().splitlines()
        j = next(i for i, l in enumerate(lines) if '"arm":"BIND"' in l)
        rr = json.loads(lines[j])
        rr['op'] = 'MEMORY' if rr['op'] != 'MEMORY' else 'STOP'
        lines[j] = cjson(rr)
        os.chmod(rawp, 0o644)
        rawp.write_text('\n'.join(lines) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'calib_P1.npz'
        bb_ = bytearray(cp.read_bytes())
        bb_[len(bb_) // 2] ^= 0x01
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(bb_))
        rc3 = recompute(r.dir)
        check('recompute_detects_corrupt_calibration', not rc3['ok'] and not rc3['locks_ok'], rc3['relock'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BIND_GAIN')
        vv = res['verdict']
        check('bind_gain_transfer', vv.get('label_if_real') == 'NDC945_BIND_ACTION_TRANSFER' and vv['ORDER'].startswith('ORDER_ROBUST') and
              vv['UNSEEN'].startswith('UNSEEN_TRANSFER') and vv['DIRECTION'] == 'DIRECTION_ADDS', (vv.get('label_if_real'), vv['ORDER'], vv['UNSEEN'], vv['units_V_seen']))
        lp = r.dir / 'lock_P1.json'
        Lj = json.loads(lp.read_text())
        Lj['mu_ref'] += 1.0
        os.chmod(lp, 0o644)
        lp.write_text(json.dumps(Lj))
        check('bad_hash_lock_detected', load_lock(r.dir, 'P1')[0] is None and not recompute(r.dir)['ok'])
    for pol, want, extra in (('WRONG_EQUAL', 'NDC945_BIND_NONSPECIFIC', None), ('NONSPEC', 'NDC945_CENTER_ONLY_SUFFICES', None),
                             ('CENTER_ONLY', 'NDC945_CENTER_ONLY_SUFFICES', 'CENTER_HELPS'), ('SINGLE_ORDER', 'NDC945_NO_ACTION_GAIN', 'ORDER_SINGLE_ONLY(fwd)'),
                             ('BIND_DAMAGE', 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE', None), ('CONST_WRONG', 'NDC945_NO_ACTION_GAIN', None),
                             ('SEEN_ONLY', 'NDC945_BIND_ACTION_TRANSFER', 'UNSEEN_NO_TRANSFER')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            ok = vv.get('label_if_real') == want and (extra is None or any(str(vv.get(k, '')).startswith(extra) for k in ('CENTER', 'ORDER', 'UNSEEN')))
            if pol == 'CONST_WRONG':
                ok = ok and res['blocks']['VS']['BIND']['counts']['invalid'] == 0 and res['blocks']['VS']['BIND']['counts']['wrong'] > 0
            if pol == 'BIND_DAMAGE':
                ok = ok and any('ACQUIRE_when_open' in b for b in vv.get('blocking', []))
            check('policy_%s' % pol.lower(), ok, (vv.get('label_if_real'), vv.get('CENTER'), vv.get('ORDER'), vv.get('UNSEEN'), vv.get('blocking'), vv['units_V_seen']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'INVALID')
        a0 = res['blocks']['VS']['NONE']
        check('invalid_counted_separately', a0['counts']['invalid'] == 72 and a0['counts']['wrong'] == 0, a0['counts'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BIND_GAIN', invert_test=True)
        vv = res['verdict']
        rd = res['reading']['V']['ctx_x_menu']
        check('inverted_sign_no_read_no_action', vv['READ'].startswith('READ_NO_GAIN') and rd['sign_right'] <= 8 and
              vv.get('label_if_real') in ('NDC945_NO_ACTION_GAIN', 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE') and vv['units_V_seen']['BIND'] == 0,
              (vv['READ'], rd['sign_right'], vv.get('label_if_real'), vv['units_V_seen']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BIND_GAIN', dev_null=True)
        vv = res['verdict']
        check('dev_reject_axis_planned_not_earned', vv.get('label_if_real') == 'NDC945_AXIS_NOT_EARNED' and res['records']['ok'] and
              res['records']['planned_skips'] == 696 and res['blocks']['VS']['BIND']['status'].startswith('NOT_EARNED'),
              (vv.get('label_if_real'), res['records']))
    for key, want_label, want_skips, sub in (('route_heldout_dir_min', 'NDC945_ROUTE_NOT_EARNED', 696 - 144 - 72 * 0, 'UNSEEN_NOT_EARNED'),
                                             ('unseen_rule_dir_min', 'NDC945_BIND_ACTION_TRANSFER', 72, 'UNSEEN_RULE_REJECTED_ON_DEV')):
        old = THRESHOLDS[key]
        THRESHOLDS[key] = 10 ** 6
        try:
            with tempfile.TemporaryDirectory() as tmp:
                r, v, res, z = sim_run(tmp, 'BIND_GAIN')
        finally:
            THRESHOLDS[key] = old
        vv = res['verdict']
        check('dev_reject_%s' % key, vv.get('label_if_real') == want_label and res['records']['ok'] and vv['UNSEEN'].startswith(sub) and
              res['records']['planned_skips'] == (72 * 2 + 64 * 3 + 72 + 72 if key.startswith('route') else 72),
              (vv.get('label_if_real'), res['records']['planned_skips'], vv['UNSEEN']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE945', caps={'generations': 100})
        check('budget_stop_partial', r.status == 'BUDGET_STOP' and v['verdict']['label_if_real'] == 'BUDGET_STOP' and res['records']['missing'] > 0,
              (r.status, res['records'].get('missing')))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE945', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_hash_stops_before_engine', r.status == 'TECHNICAL_STOP' and 'SOURCE_MISMATCH' in r.stop_info['msg'] and not r.rows, r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE945', perturb_native=True)
        check('mount_vs_native_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'MOUNT_NOT_EQUIVALENT' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE945', tok_variant='cross_boundary')
        check('token_audit_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'TOKEN_AUDIT' in r.stop_info['msg'] and r.count['model_loads'] == 0,
              r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        fake_drive = Path(tmp) / 'fake_drive'
        fake_drive.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE945', drive=True, drive_root=str(fake_drive))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        copied = list((fake_drive / DRIVE_SUBDIR).glob('*/*.zip'))
        check('drive_yes_new_folder_hash_verified', rep['status'] == 'VERIFIED' and len(copied) == 1 and file_sha(copied[0]) == file_sha(z), rep)
    # ---------------- T5 synthetic evaluator (complete rows, verified locks, clean technical state)
    TECH_OK = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'ok': True},
               'locks_verified': {'P0': True, 'P1': True}, 'equivalence': {'status': 'PASS'}}
    EXP = lambda ctx, slot: expected_category(ctx, slot)

    def base_fn(panel, arm, ctx, slot, o):
        S = int(slot[3])
        if ctx == 'K5':
            return 'RESOLVE'
        if S == 0:
            return 'ACQUIRE' if ctx in ('K1', 'K2') else 'MEMORY'
        return 'RESOLVE'

    def mk(bind_units_ctx, ctrl=None, amp=None, extra=None):
        """BIND, bind_units_ctx içindeki (ctx, vr) birimlerinde tam doğru; diğer kollar base"""
        def fn(panel, arm, ctx, slot, o):
            if extra:
                x = extra(panel, arm, ctx, slot, o)
                if x:
                    return x
            u = (ctx, slot[1:3])
            if arm == 'BIND' and u in bind_units_ctx:
                return EXP(ctx, slot)
            if arm in (ctrl or {}) and u in ctrl[arm]:
                return EXP(ctx, slot)
            if arm in ('AMP_REF', 'AMP_CC') and amp and u in amp:
                return EXP(ctx, slot)
            return base_fn(panel, arm, ctx, slot, o)
        return fn

    def lab(rows, locks, tech=None):
        r_ = evaluate(proto, rows, locks, dict(TECH_OK, **(tech or {})))
        return r_['verdict']['LABEL'], r_
    U = lambda ctxs, n: {(c, vr) for c in ctxs for vr in VR_KEYS[:n]}
    locks = synth_locks()
    L8, r8 = lab(synth_rows(mk(U(('K3', 'K4'), 4)), locks), locks)
    check('synthetic_transfer_8_units', L8 == 'NDC945_BIND_ACTION_TRANSFER' and r8['verdict']['units_V_seen']['BIND'] == 12 and
          r8['verdict']['units_V_seen']['NONE'] == 4 and r8['records']['ok'],
          (L8, r8['verdict'].get('units_V_seen'), r8['verdict'].get('blocking'), r8['verdict']['integrity_problems']))
    L3, _ = lab(synth_rows(mk(U(('K3',), 3)), locks), locks)
    check('synthetic_units_3_no_gain', L3 == 'NDC945_NO_ACTION_GAIN', L3)
    L4c, _ = lab(synth_rows(mk(U(('K3',), 4)), locks), locks)
    check('synthetic_single_context_gain', L4c == 'NDC945_BIND_GAIN_SINGLE_CONTEXT', L4c)
    L4, _ = lab(synth_rows(mk(U(('K3', 'K4'), 2)), locks), locks)
    check('synthetic_units_4_two_contexts_transfer', L4 == 'NDC945_BIND_ACTION_TRANSFER', L4)
    for arm in ARMS_CONTROL:
        for k, want in ((6, 'NDC945_BIND_NONSPECIFIC'), (5, 'NDC945_BIND_ACTION_TRANSFER')):
            Lc, rc_ = lab(synth_rows(mk(U(('K3', 'K4'), 4), ctrl={arm: set(list(sorted(U(('K3', 'K4'), 4)))[:k])}), locks), locks)
            check('control_%s_margin_%d_units' % (arm.lower(), 8 - k), Lc == want, (Lc, rc_['verdict'].get('control_specificity', {}).get(arm)))
    La, _ = lab(synth_rows(mk(U(('K3', 'K4'), 4), amp=U(('K3', 'K4'), 4)), locks), locks)
    check('synthetic_not_beyond_amp', La == 'NDC945_CENTER_ONLY_SUFFICES', La)
    for nb, want in ((2, 'NDC945_BIND_ACTION_TRANSFER'), (3, 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE')):
        brk = [('K2', 'C%s1' % vr, 'fwd') for vr in VR_KEYS[:nb]]
        Lb, rb = lab(synth_rows(mk(U(('K3', 'K4'), 4), extra=lambda p, a, c, s, o: ('STOP' if (a == 'BIND' and p == 'V' and (c, s, o) in brk) else None)),
                                locks), locks)
        check('broken_%d_of_64' % nb, Lb == want, (Lb, rb['verdict'].get('BIND_broken_cells')))
    Lq, rq = lab(synth_rows(mk(U(('K3', 'K4'), 4), extra=lambda p, a, c, s, o: ('RESOLVE' if (a == 'BIND' and p == 'H' and c == 'K1' and s == 'C000' and o == 'fwd')
                                                                                else None)), locks), locks)
    check('blocking_acquire_on_H_panel', Lq == 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE' and any('H ACQUIRE' in b for b in rq['verdict']['blocking']),
          rq['verdict'].get('blocking'))
    # ---- v1.1: per-panel blocking (BIND vs the SAME panel NONE) on V and H; boundary pairs; other success conditions held fixed
    GU = U(('K3',), 4) | {('K4', '00'), ('K4', '01')}
    memcells = [('K4', 'C%s0' % vr, o) for vr in ('10', '11') for o in SEEN_ORDERS]

    def grat_fn(target, j):
        keep = set(memcells[:j])

        def extra(panel, arm, ctx, slot, o):
            if arm == 'BIND' and ctx == 'K4' and slot[1:3] in ('10', '11') and slot[3] == '0':
                return 'MEMORY'                                   # BIND: 4 gereksiz MEMORY (zaten yanlış hücreler; birim/çift/bozulma değişmez)
            if arm == 'NONE' and panel == target and ctx in ('K3', 'K4') and slot[3] == '0':
                return 'MEMORY' if (ctx, slot, o) in keep else 'RESOLVE'   # NONE: aynı hücreler yanlış kalır, yalnız MEMORY sayısı j
            return None
        return mk(GU, extra=extra)

    def k5_fn(target, dcount):
        drop = {('C001', 'fwd'), ('C011', 'fwd'), ('C101', 'fwd')}
        drop = set(sorted(drop)[:dcount])
        return mk(U(('K3', 'K4'), 4), extra=lambda p, a, c, s_, o: 'ACQUIRE' if (a == 'BIND' and p == target and c == 'K5' and (s_, o) in drop) else None)
    fixed_ref = {}
    for target in ('H', 'V'):
        other = 'V' if target == 'H' else 'H'
        for kind, fn_, k, want in (('k5_drop', k5_fn, 1, 'NDC945_BIND_ACTION_TRANSFER'), ('k5_drop', k5_fn, 2, 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE'),
                                   ('gratuitous_memory', grat_fn, 2, 'NDC945_BIND_ACTION_TRANSFER'),
                                   ('gratuitous_memory', grat_fn, 1, 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE')):
            Lx, rx = lab(synth_rows(fn_(target, k), locks), locks)
            vb = rx['verdict']
            chk = 'K5_RESOLVE_drop' if kind == 'k5_drop' else 'gratuitous_MEMORY_increase'
            row = next(x for x in vb['blocking_table'] if x['panel'] == target and x['check'] == chk)
            delta = -row['change'] if kind == 'k5_drop' else row['change']
            blocked = want.endswith('DAMAGE')
            ok = (Lx == want and delta == (k if kind == 'k5_drop' else 4 - k) and vb['blocking_by_panel'][target] == ([chk] if blocked else []) and
                  vb['blocking_by_panel'][other] == [] and rx['records']['ok'] and
                  all(x['status'] == 'PASS' for x in vb['blocking_table'] if x['panel'] == other))
            sig = (vb['units_V_seen']['BIND'], vb['units_V_seen']['NONE'], vb['BIND_core_gain'], vb['BIND_beyond_AMP'], vb['gain_contexts'],
                   all(x and x['ok'] for x in vb['control_specificity'].values()), vb['BIND_broken_cells'] <= THRESHOLDS['broken_max'])
            fixed_ref.setdefault((target, kind), set()).add(sig)
            check('v11_%s_only_%s_%+d_%s' % (target, kind, delta if kind == 'k5_drop' else delta, 'blocked' if blocked else 'passes'),
                  ok and sig[2:] == (True, True, sig[4], True, True) and sig[4] >= 2,
                  (Lx, delta, vb['blocking_by_panel'], [blocking_text(x) for x in vb['blocking_table'] if x['panel'] == target and x['check'] == chk], sig))
    check('v11_other_success_conditions_held_fixed', all(len(v_) == 1 for v_ in fixed_ref.values()), fixed_ref)
    rows_m = [x for x in synth_rows(mk(U(('K3', 'K4'), 4)), locks) if not (x.get('arm') == 'BIND' and x.get('panel') == 'H' and '|K5|' in x['cell'])]
    Lm2, rm2 = lab(rows_m, locks)
    pbm = panel_blocking(THRESHOLDS, 'H', rm2['blocks']['H']['BIND'], rm2['blocks']['H']['NONE'])
    check('v11_missing_measurement_not_zero', Lm2 == 'TECHNICAL_STOP' and all(x['status'] == 'INCOMPLETE' and x['blocked'] for x in pbm) and
          rm2['blocks']['H']['BIND']['counts']['missing'] == 8, (Lm2, [blocking_text(x) for x in pbm][:1]))
    pbn = panel_blocking(THRESHOLDS, 'V', None, rm2['blocks']['VS']['NONE'])
    check('v11_absent_arm_blocks', all(x['status'] == 'INCOMPLETE' for x in pbn) and len(pbn) == len(BLOCKING_CHECKS))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BIND_H_K5_LOSS')
        vv = res['verdict']
        rc = recompute(r.dir)
        summ = (r.dir / 'summary.txt').read_text(encoding='utf-8')
        check('v11_sim_H_only_k5_blocked_recomputed', vv.get('label_if_real') == 'NDC945_BIND_GAIN_BLOCKED_BY_DAMAGE' and
              vv['blocking_by_panel'] == {'V': [], 'H': ['K5_RESOLVE_drop']} and rc['ok'] and rc['label_if_real'] == vv['label_if_real'] and
              rc['blocking_by_panel'] == vv['blocking_by_panel'] and 'BLOCKING H       AŞILDI: K5_RESOLVE_drop' in summ and
              'BLOCKING V       hiçbir engelleyici eşik aşılmadı' in summ, (vv.get('label_if_real'), vv.get('blocking'), rc.get('ok')))
    rows = synth_rows(mk(U(('K3', 'K4'), 4)), locks)
    for tag, mut in (('missing_order', lambda R: [x for x in R if not (x.get('arm') == 'BIND' and x['cell'].endswith('|rrev'))]),
                     ('duplicate', lambda R: R + [dict(R[-1])]), ('unknown_id', lambda R: R + [dict(R[-1], cell='P1|V|BIND|C999|K1|fwd')]),
                     ('wrong_identity', lambda R: R[:-1] + [dict(R[-1], arm='CTRL')])):
        Lm, rm = lab(mut([dict(x) for x in rows]), locks)
        check('records_%s_technical' % tag, Lm == 'TECHNICAL_STOP' and any('RECORDS' in x for x in rm['verdict']['integrity_problems']), rm['verdict']['integrity_problems'][:1])
    Ll, rl = lab(synth_rows(mk(U(('K3', 'K4'), 4)), locks, edit_fn=lambda c, e: dict(e, mu=1.0 if c['slot'].endswith('1') else 0.0)), locks)
    check('leak_edit_depends_on_card_technical', Ll == 'TECHNICAL_STOP' and rl['leak_checks']['n_edit_depends_on_card'] > 0, rl['leak_checks'])
    Ld, rd_ = lab(synth_rows(mk(U(('K3', 'K4'), 4)), locks, edit_fn=lambda c, e: dict(e, delta_norm=2.0) if c['arm'] == 'CTRL' else e), locks)
    check('unequal_control_dose_technical', Ld == 'TECHNICAL_STOP' and rd_['leak_checks']['n_equal_dose_violations'] == 64, rd_['leak_checks'])
    rows_rm = [dict(x, route='OPEN.NEXT|fwd') if x.get('arm') == 'BIND' and '|K4|' in x['cell'] else x for x in rows]
    Lr, rr_ = lab(rows_rm, locks)
    check('route_key_mismatch_technical', Lr == 'TECHNICAL_STOP' and rr_['leak_checks']['n_route_key_mismatch'] > 0)
    for tag, tech, want in (('technical_stop', {'status': 'TECHNICAL_STOP'}, 'TECHNICAL_STOP'), ('budget_stop', {'status': 'BUDGET_STOP'}, 'BUDGET_STOP'),
                            ('ledger_broken', {'ledger_chain': {'ok': False}}, 'TECHNICAL_STOP'), ('raw_differs', {'raw_file_equal': False}, 'TECHNICAL_STOP'),
                            ('lock_not_verified', {'locks_verified': {'P1': True}}, 'TECHNICAL_STOP')):
        check('no_success_when_%s' % tag, lab(rows, locks, tech)[0] == want)
    # reading: zero rule, NaN, common vs ctx x menu
    rows_z = synth_rows(mk(U(('K3', 'K4'), 4)), locks, read_fn=lambda c: 0.0 if (c['panel'] == 'V' and c['ctx'] == 'K1' and c['order'] == 'fwd') else
                        (1.0 if c['slot'].endswith('1') else -1.0))
    _, rz = lab(rows_z, locks)
    check('reading_zero_rule_not_correct', rz['reading']['V']['common']['sign_right'] == 56 and rz['reading']['V']['common']['zero'] == 8, rz['reading']['V']['common'])
    rows_n = synth_rows(mk(U(('K3', 'K4'), 4)), locks, read_fn=lambda c: float('nan') if (c['panel'] == 'V' and c['slot'] == 'C000' and c['ctx'] == 'K1' and
                                                                                        c['order'] == 'fwd') else (1.0 if c['slot'].endswith('1') else -1.0))
    _, rn = lab(rows_n, locks)
    check('reading_nan_incomplete', rn['verdict']['READ'] == 'READ_INCOMPLETE', rn['verdict']['READ'])
    lk2 = synth_locks()
    lk2['P0']['mu'] = dict(lk2['P0']['mu'], **{'OPEN.NEXT|fwd': 2.0, 'OPEN.NEXT|rrev': 2.0, 'CLOSED.NEXT|fwd': 2.0, 'CLOSED.NEXT|rrev': 2.0})
    rows_c = synth_rows(mk(U(('K3', 'K4'), 4)), lk2, read_fn=lambda c: (2.0 if GROUP_OF_CTX[c['ctx']].endswith('NEXT') else 0.0) + (0.5 if c['slot'].endswith('1') else -0.5))
    _, rc4 = lab(rows_c, lk2)
    check('reading_ctx_menu_center_gain', rc4['verdict']['READ'].startswith('READ_GAIN') and rc4['reading']['V']['common']['pairs_both'] == 16 and
          rc4['reading']['V']['ctx_x_menu']['pairs_both'] == 32, rc4['verdict']['READ'])
    lk3 = dict(lk2, P0=dict(lk2['P0'], read_gate_ok=False))
    _, rc5 = lab(rows_c, lk3)
    check('reading_dev_rejected', rc5['verdict']['READ'].startswith('READ_DEV_REJECTED'), rc5['verdict']['READ'])
    # token audit on the simulated tokenizer that merges ')\n' (as the real Qwen BPE does): documented record-end split only
    st_ = SimTok('rparen_nl')

    def srender(bodies, q):
        return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + '<|im_end|>\n<|im_start|>assistant\n'
    au = token_audit(st_.enc, st_.dec, TemplateABI(srender), CFG['max_new'])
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
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='BASE945', drive=None, tokenizer_check=False)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='BASE945', choices=SIM_POLICIES)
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
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST945_T4'))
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
