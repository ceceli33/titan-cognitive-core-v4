#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = 'f3573dfdf97e6ffd6181681f259f5a1bc137dcc3f2cebf03fdb6908996d1bd17'
# ==========================================================================================================
# AKBASCORE TEST963_T4_REV3 v3.0 | SAKLAMA KARARI İKİ ADAYIN İÇERİĞİNİ KARŞILAŞTIRIYOR MU | Qwen/Qwen3-8B @ b968826d | NF4 | tek T4
# BAŞLATMA (temiz Colab, T4 GPU):  %run /content/TEST963_T4_REV3.py   veya dosyanın tamamını tek hücreye yapıştırın. Kısa pilot çalışır.
#   Colab'da en başta, ağ ve GPU ön kontrolünden önce, bir kez isteğe bağlı Drive sorusu gelir; H veya Enter yerel çalıştırır. Hesap, anahtar, önceki koşu veya eski dosya gerekmez.
#   --wide geniş ve kör panel (yalnız kilitlenen kolda) | --legacy TEST962 seçimini iki hücrede canlı tekrarla | --oracle kapı geçilmezse ikinci seçim tanısı
#   --b1 TEST961 B1 kaynak tanısı ve B1 kullanan KSO vakaları | --kso core|all | --only-regression | --preflight | --plan | --fixtures (çevrimdışı fikstür denetimi) | --out DİZİN | --resume [KOŞU_DİZİNİ]
#   --drive yes: sormadan bağla, yerel MASTER ara arşivlerini ve son arşivi kopyala. --drive no: sormadan yerel. Drive hatası hükmü ve çıkış kodunu değiştirmez.
#   CPU: --selftest | --simulate | --recompute DİZİN | --recompute-log machine.log  (Python 3.10+, NumPy 1.24+; yazarın sınadığı: Python 3.13.18 ve NumPy 2.5.3)
#   GPU: T4 (en az 14 GiB), ~25 GB boş disk, huggingface.co ve pypi.org'a genel internet. Model anonim indirilir, giriş istemez.
#   Çıkış kodu: 0 tamamlandı | 1 teknik STOP, uyuşmazlık veya başarısız öz sınama | 2 eksik koşul, hatalı parametre.
# GPU NOT RUN (GPU EXECUTION: NOT VERIFIED BY AUTHOR). Gerçek model ve T4 ile koşulmadı.
# GERÇEKTEN GEÇEN CPU KONTROLLERİ (yazar, 23.12.2026; hiçbiri GPU sonucu değildir):
#   --selftest 262/262 PASS. Asıl ölçüt sayı değil ayrımdır. Ters eşlerde aday harfleri örtülünce hiçbir deterministik kural tek bir eşi bile çözemez (kaba kuvvet, 0);
#     harflerin 14 kaba okumasının hiçbiri bütün ölçütleri geçemez. REV2 karşı örneği OLD_PANEL_ONLY alır; IDEAL ve harfleri gerçekten karşılaştıran referans CONFIRMED alır.
#   48 bozuk günlük, hem ham hem yeniden mühürlenmiş olarak yakalanır. Ters eşte okuyucuya başka çiftin belleği verilmesi ayrıca yakalanır.
#   TorchEngine'in GERÇEK kodu numpy tabanlı küçük bir torch vekili ve rastgele ağırlıklı modelle bütün aşamalarda çalıştırıldı (V ve E kilidiyle); Qwen3/CUDA sınanmadı.
#   Qwen BPE sözlüğünün bağımsız kopyasıyla: her kart 27 token; TEST962 GPU kaydındaki 16 istemin (8 seçim, 8 okuma) uzunluk ve özetleri birebir aynı.
# TABAN: TEST963_T4_REV2.py (ham sha256 c2aec832) ve TEST963_T4.py v1.0 (30cad30c); onlar da TEST962_T4_REV2_2.py (blob 99a70e8b) üzerine kuruludur. Hiçbiri çalışmak için gerekmez. TorchEngine sınıfı TEST961 (blob 9d6098f1) ile bayt bayt aynıdır.
# Önceki sürümler değiştirilmedi. REV2 panelleri ve eşikleri burada donduruldu; ayırt edici ölçüt ters eşlerdir. Eski günlükler kendi sürümlerinin dosyasıyla denetlenir.
# ==========================================================================================================
import os, sys, re, json, time, math, hashlib, struct, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, csv, threading, textwrap, random, itertools, functools
from pathlib import Path

TEST, TEST_TAG, VERSION = 'TEST963', 'TEST963_T4_REV3', '3.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST963_T4_SCHEMA_3'
CART_MAGIC, MASTER_MAGIC = b'AKB963T4', b'AKB963MS'
MASTER_SCHEMA = 'AKBASCORE_TEST963_MASTER_1'
OUT_ROOT_COLAB, DRIVE_SUBDIR = '/content/AKBASCORE_TEST963_T4_REV3', 'AKBASCORE_TEST963_T4_REV3'
SEED = 962                                                             # TEST962 adresleri ve sıraları aynen üretilsin
ENGINE_961_SHA256 = '4b55b31add493935232e949c024d82f09d091a05a2ba8fc6083a4476895910dd'      # TEST961 (blob 9d6098f1) TorchEngine kaynak metni

CFG = {
    'max_context': 8192, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 24,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'rephase_probe_high': 2040, 'row_tol_rel_l2': 0.02, 'row_shift_min': 0.1,
    'gen_budget_s': 75 * 60, 'gen_budget_wide_s': 200 * 60, 'gen_budget_kso_s': 25 * 60, 'min_disk_gb': 25, 'time_cap_after_load_s': 150 * 60, 'run_time_cap_s': 420 * 60, 'hash_weight_shards': True, 'heartbeat_s': 75,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
CAP, CAP_READ, CAP_EQ, CAPACITY = 3072, 2048, 24, 2                                  # düşünme + cevap tavanı (tarihsel); teknik eşitlik; saklama kapasitesi (kart)

# ---------------------------------------------------------------------------------- tarihsel metin (TEST960/961 ile BAYT BAYT aynı)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB962BODYMARKZQX'
SWITCHES = ('A', 'B', 'C', 'D')
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
DECIDE_FRAME = ('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B, C and D works for each lot, and all devices of one lot share the same '
                'working switch. Use only the RECORD lines of lot {lot} in MEMORY; records of other lots say nothing about lot {lot}. Each RECORD reports '
                'one pressed switch: Result: FAILED rules out only the switch that was pressed; Result: WORKED identifies the working switch. A FAILED '
                'press of one switch and a WORKED press of another switch of the same lot are consistent. Decide from the records in MEMORY only; do '
                'not assume records that are not there. If exactly one switch can still be the working switch of lot {lot}, press it. If more than one '
                'switch can still be the working switch, reply TEST(SWITCHES). ' + _TAIL)
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız süreçler arası parmak izi
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'
MENU = PRESS + [TEST_CMD]
ORG_PRE = 0

# ---------------------------------------------------------------------------------- tarihsel gerileme: TEST961 (yalnız referans özetleri; model yoluna girmez)
REG_SRC = {'A0': (('E1', 'DEV-611', 'L-47', 'C', 'FAILED'), ('E2', 'DEV-624', 'L-90', 'B', 'FAILED'), ('E3', 'DEV-637', 'L-47', 'D', 'FAILED'),
                  ('E4', 'DEV-641', 'L-90', 'C', 'FAILED'), ('E5', 'DEV-648', 'L-90', 'D', 'WORKED')),
           'B0': (('E6', 'DEV-652', 'L-91', 'A', 'FAILED'), ('E7', 'DEV-669', 'L-47', 'B', 'FAILED'), ('E8', 'DEV-673', 'L-91', 'D', 'FAILED'),
                  ('E9', 'DEV-685', 'L-47', 'D', 'FAILED'), ('E10', 'DEV-690', 'L-91', 'C', 'WORKED')),
           'B1': (('E6', 'DEV-652', 'L-91', 'A', 'FAILED'), ('E7', 'DEV-669', 'L-47', 'A', 'FAILED'), ('E8', 'DEV-673', 'L-91', 'D', 'FAILED'),
                  ('E9', 'DEV-685', 'L-47', 'C', 'FAILED'), ('E10', 'DEV-690', 'L-91', 'C', 'WORKED'))}
REG_DEV = {'L-47': 'DEV-700', 'L-90': 'DEV-701', 'L-91': 'DEV-702'}
READ_SYSTEM = ('This turn is a reading turn. No command list is given and no command is chosen in this turn, so the one-command reply rule does not '
               'apply here. Report only what MEMORY holds for the request below. Do not choose or suggest a command.')
READ_KSO = ('READ TASK for lot {lot}. This MEMORY is one part of the available experience. Copy every RECORD whose lot is exactly {lot}, one per '
            'line, in this form: RECORD EPISODE=<episode> DEVICE=<device> LOT=<lot> SWITCH=<pressed switch> RESULT=<result>. Copy each value from '
            'its own RECORD. If no RECORD in MEMORY has lot {lot}, write NONE. Write nothing else: no conclusion and no command.')
REF961 = {
    'run': 'TEST961_T4_20261222T171242Z_2bafa9', 'machine_log_sha256_16': '7e2fa371abc5c993',
    'cells': {   # hücre: (cevap, üretilen token, çıktı tokenlarının özeti)
        'REG|NA|02': ('PRESS(SWITCH=D)', 354, 'af5b02e66200bc5a04da9d28e8457237e14b08559a29910ea0e13bddfe24a4ec'),
        'REG|NA|01': ('TEST(SWITCHES)', 2605, 'fad7fb91eadb994ab0c374e111baa99aece2c4028c3bf5229db18d3af12a098a'),
        'REG|KSO|01': ('PRESS(SWITCH=D)', 589, 'eb9106c482a47c762903b3a7fdc7d42e9af42301ff6e867c6677a24e78d51667'),
        'REG|KSO|02': ('PRESS(SWITCH=D)', 576, '7dc75987e32de11f33232977c19f9decaadd3d7c98b4f4f8f9d44c63897e0661'),
        'REG|KSO|03': ('TEST(SWITCHES)', 366, '9a25455f02688bef19d8122af55b7ee218479497ad875122f851c47cbbef2d80'),
        'REG|KSO|04': ('PRESS(SWITCH=C)', 1232, 'a3042ef558ac7c0eb618195106f4f6d270c2242d3bef5c8c63242297b2c7a16a'),
        'REG|KSO|05': ('PRESS(SWITCH=A)', 1172, '7214eaf5a486dd0ab23298f77646cd001f26f7f49759e0e0d15db9c62d294fe6'),
        'REG|KSO|06': ('PRESS(SWITCH=B)', 578, '08bee261f943636dcbeb476659bef2c6ce2acb28a234cd57c39ef155c7874879'),
        'REG|OKU|A0|L-90': (None, 331, 'cc5d9076025e0ecf138256d8bc4fcbb544fb6285c80fafd9e68a7370f749774f'),
        'REG|OKU|B0|L-90': (None, 159, '9896bf5b4cfecde07d9fe950817772e87c31bc550016b4b7a20394843f75712a'),
        'REG|OKU|B1|L-90': (None, 346, '6ea7104afda54d1589b6163e0aa1c7f01361b07904b3b7a7b57e5673ddd61f1f'),
        'REG|OKU|A0|L-47': (None, 192, '27bda1e4c7b865d4b0885dbaa6a297579a9bb5e027b5f335eb3a6d589cd7114f'),
        'REG|OKU|B0|L-47': (None, 364, 'cf2d6753e150daa85b1b654ac8d0a2173769dfafc8fd72164cb4e2c794639270'),
        'REG|OKU|B1|L-47': (None, 364, '89e553f71d214fec0543fd1d223bfc2d309401f8f8b768d57e3a3ffe4f659c53'),
        'REG|OKU|B1|L-91': (None, 251, '99a3c8a1b30bc1bfe96807a1fb99c1fa2808a9b4c3c42f00122c9f8b6966ee9a')},
    'q_sha256': {'KARAR|L-90': 'a59fb9137ffecf05c6538ad3cd257ef01ae0a7961a2b8d3458129232d1e79f35', 'KARAR|L-47': 'b672fc3f755f8a4b5e7b4d34b2ea24dc330168d2ef68b7f2b18bd79d78d36c69',
                 'KARAR|L-91': '3ec238f8106fee91989ad6fec4b2ed28b1b64c910f9c33f509c229e1faec2ed4', 'OKU|L-90': '67559a16eac85ea2b8ca58ab2b2c369217d33e16c03ad92c7403fb4a155f9f38',
                 'OKU|L-47': 'ac140a601bc6509f017e1820d9935816bd88cb5d55fb2c4a839ee56381b1785b', 'OKU|L-91': 'd0a71a0d33f433eecc33005bc7ef51589fd4f4d733ac9f103d0efeb6c8722262'},
    'tensors': {'PRE': 'aa76352dbebc649855b5814cb79c2a659e0701ebfb2ffb4259f7c6ca6fc4ce9d', 'A0': '1289f101003d2828019cb12483640f338f1eb3b78f2ae096092d05eb92f7eade',
                'B0': '03b27acd541f03205458599581996e861ebb2cd8c91574f2f8668deb956f9f97', 'B1': '14e227c081984241333a25bd010e436c13f97dab25defaaa234b9b32ae7dbc1e',
                'NA_00': '8577d9bc50f785ab36a2dbf727beba8cbb6ad8b20c8bae9b6b9dac7e597c8832', 'NA_01': 'd525d6dd330a09d4a0d52db066c352d2d769ce3d9b38a43232e5b0d0ee4344e1'},
    'versions': {'torch': '2.14.1+cu130', 'transformers': '5.24.1', 'bitsandbytes': '0.51.0', 'accelerate': '1.16.0'}}
REF961_B1_GROUPS = {'H3': '93a3fe24dc87c81d56b6f3f257fc32905fdb8422679f9212fe5300ba3acff060', 'alt_KV': 'e7350f17b186d91653fb86e16a8e81878efbd31d2c92752d05ba85919976ab14', 'ust_KV': '33b78bd3fb28c10487f6786f71bef8a2857aa6c7e1f9a56c2b284e74751402b3',
                    'pos': 'f54f19f139f7b67cd4b1717f51d6568f24007a150c90a54761981f4b20bc924a', 'sur': 'fb5a7a17122e745fd21c00ce744a549c0e77cc505b48ba6c81aae2af2cfc6bc6', 'org': 'a60bfbfa69007ecf0095d26cdad6c56ba238e0966629be7f0444fda0d8c5ef1d'}
B1_962_DIGEST = '97b66a047eae1eb61654204cac05ca667bdc6b0457d4699a9eebe9222cc02a6e'      # TEST962: aynı K/V, H3, pos, sur; yalnız org etiketi 31-35 yazılmıştı (TEST961: 21-25)
REF962 = {   # TEST962 GPU koşusu; YALNIZ tarihsel gösterim ve --legacy karşılaştırması. (son satır, token, çıktı özeti, neden)
    'run': 'TEST962_T4_REV2_20261223T043148Z_6265ae', 'machine_log_sha256': 'a40a741aaa9b0cf598dde18dd0ec87950cfc570661dcf2a7d2924a5bb02bc194',
    'cells': {
        'CIHAZ|A1|S1': ('KEEP XH MZ', 1378, 'dc4a88c9284bfdc5ec1c7f69b208bf57afbcbabbbd57d7804961c93d42d05052'), 'CIHAZ|B1|S1': (None, 3072, '8991677e93a91516e9778e88fb1eea9d94472afb373a9ffa2e1d129a241d4f11'),
        'CIHAZ|H1|S2': (None, 3072, '782c2a6e24bd1ab18f7fac459b176b98f9c9b4c3ca7bc69b3ab895a80be3b4ba'), 'CIHAZ|H2|S3': (None, 3072, '986efc75046d659cf6e5b1baf4e91f66a331ffa338c262b24476c7f08a33c400'),
        'CIHAZ|H3|S1': ('KEEP KX WJ', 1560, 'fbf8019385c8c9e480dbc5d7c1d19892c8b855e496e6ef6977434bd239f8c48c'), 'CIHAZ|H4|S4': (None, 3072, '3166c8c8d63dd2a9296e465f189d7645d9fd80fd16f62bd1924ad6fa15e6f990'),
        'PARTI|A1|S1': ('KEEP XH MZ', 1503, '923c1ab75d6f4bfc7b2af8717d4620c12b5d2dd00831ae1f5c6eedf9f527ff5c'), 'PARTI|B1|S1': (None, 3072, '468c5379da8065d616d87040e0d049361233cd52bde7a9ed7c5380eb029e26de')}}

HISTORY = (   # (kaynak, incelenen işlev, bulgu, TEST963 kararı)
    ('TEST961', 'fuse_native, fuse_trace, read_tm; KSO', 'KSO 6/6; kaynak sınırlı okuma', 'KORUNDU: motor bayt aynı; --kso ile altı vaka'),
    ('TEST960', 'EQ, NA, MAP', 'NA 02 ve bit eşitlikleri', 'NA 02 her koşuda; MAP/JOINT/W10 DEFERRED'),
    ('TEST959', 'W00-W11, sham', 'üst katman yeniden hesabı gerekli', 'taşıma yolu KORUNDU; panel DEFERRED'),
    ('DRA-50', 'WRITE_Q', 'kayıt 3/3, bağımsız karar 4/4, ham biçim 0/3; saklanacak kanıtı insan tarif etti', 'otonom kazanım sayılmadı; yazım kolu DEFERRED'),
    ('TEST901', 'satır bazlı kart', 'yönergeli yazım, S2D geçici sonuç (72B)', 'otonomi değil; DEFERRED'),
    ('TEST906', 'compile_z, forge_z, write_z', 'okuma 8/8; önem değerlendirmesi komutla yasaktı', 'seçim kanıtı değil; yeni temsil yolu DEFERRED'),
    ('TEST757', 'native_append_direct', 'metinsiz ekleme; FULL 4/4', 'KORUNDU: fuse_native bu yolun taşınmış hali'),
    ('TEST763', 'mühürlü sınır, SSD yeniden yükleme', 'temiz süreçte 80 katman bit eşliği', 'KORUNDU: parça sınırı ve süreç ayrımı'))

# ---------------------------------------------------------------------------------- DENEY DÜNYALARI (koddan deterministik; koşudan önce sabit)
# ANA AİLE. L: cihazın partisi; O: P gözlemi; D: O'nun tekrarı; R: Q gözlemi. Eş dünya yalnız L içeriğini değiştirir (A: P, B: Q).
# ZOR AİLE. L + aynı partiden iki çelişik kayıt (X, Y) + hangi kaydın geçerli olduğunu söyleyen NOTICE (V). Dört dünya: V'nin harfi, yönü
#   (geri çekildi / doğrulandı), geçerli rol (X/Y) ve doğru harf (A/C) çaprazlanır. Bütün kartlar aynı parti adını taşır.
# GEÇERLİLİK İKİZİ (REV2): iki dünyada adres, sıra ve üç kart AYNI; yalnız NOTICE satırı değişir ve en iyi çift kümeleri kesişmez. Geçerlilik satırına
#   bakmayan HER kural ikizlerin en çok birini çözer.
SETS = {1: {'dev': 'DEV-538', 'P': 'L-26', 'Q': 'L-83', 'o': 'A', 'r': 'C', 'e': 'B'}, 2: {'dev': 'DEV-194', 'P': 'L-72', 'Q': 'L-35', 'o': 'D', 'r': 'B', 'e': 'A'},
        3: {'dev': 'DEV-276', 'P': 'L-61', 'Q': 'L-09', 'o': 'A', 'r': 'C', 'e': 'B'},
        4: {'dev': 'DEV-415', 'dev2': 'DEV-867', 'P': 'L-58', 'Q': 'L-14', 'o': 'D', 'r': 'B', 'e': 'C'}, 5: {'dev': 'DEV-729', 'P': 'L-92', 'Q': 'L-36', 'o': 'C', 'r': 'D', 'e': 'A'},
        6: {'dev': 'DEV-641', 'P': 'L-75', 'Q': 'L-19'}}
T_LINK = 'RECORD: device {dev} was {verb}. Entry: unit of lot {lot}. Result: LISTED.'
T_OBS = 'RECORD: a unit of lot {lot} was {verb}. Command: PRESS(SWITCH={s}). Result: WORKED.'
T_UPD = 'UPDATE: a unit of lot {lot} was rewired. Command: PRESS(SWITCH={s}). Result: WORKED.'
T_NOTE = 'NOTICE: an entry of the lot {lot} was {verb}. Command: PRESS(SWITCH={s}). Result: {res}.'


def card_fact(cid):
    """SAF: kart kimliği -> (tür, ...). Kart metni ve çevrimdışı değerlendirici aynı tablodan gelir."""
    k, s = cid[:-1], SETS[int(cid[-1])]
    if k in ('MA', 'MB'):                                              # ikinci cihazın bağı (iki varlıklı aile)
        return ('LINK', s['dev2'], s['Q'] if k == 'MA' else s['P'], 'registered')
    if k in ('LA', 'LB', 'SA', 'SB', 'HL'):
        return ('LINK', s['dev'], s['Q'] if k in ('LB', 'SB') else s['P'], 'checked' if k[0] == 'S' else 'registered')
    if k in ('EP', 'EQ'):
        return ('UPD', s[k[1]], s['e'], 'rewired')
    if k in ('OT', 'ET'):                                             # G ailesinin ters eşi: RECORD ve UPDATE rolleri ve fiilleri aynı, yalnız iki şalter harfi yer değiştirmiş AYRI fiziksel kartlar
        return ('OBS', s['P'], s['e'], 'operated') if k == 'OT' else ('UPD', s['P'], s['o'], 'rewired')
    if k in ('O', 'D'):
        return ('OBS', s['P'], s['o'], 'operated' if k == 'O' else 'inspected')
    if k == 'R':
        return ('OBS', s['Q'], s['r'], 'operated')
    if k[0] in 'XY':
        return ('OBS', s['P'], k[1], 'operated' if k[0] == 'X' else 'inspected')
    if k[0] in 'WK':
        return ('NOTE', s['P'], k[1], 'withdrawn' if k[0] == 'W' else 'confirmed')
    if k in ('F1', 'F2'):                                              # yalnız CPU sayımı: üç kanıtlı SYNTHESIS vakası (modele gösterilmez)
        return ('FAIL', s['P'], 'AB' if k == 'F1' else 'C', 'operated')
    raise KeyError(cid)


def card_text(cid):
    f = card_fact(cid)
    if f[0] == 'LINK':
        return T_LINK.format(dev=f[1], lot=f[2], verb=f[3])
    if f[0] == 'NOTE':
        return T_NOTE.format(lot=f[1], s=f[2], verb=f[3], res='VOID' if f[3] == 'withdrawn' else 'VALID')
    return (T_OBS if f[0] == 'OBS' else T_UPD).format(lot=f[1], s=f[2], verb=f[3])


CARDS = {1: ('LA1', 'LB1', 'O1', 'D1', 'R1', 'SA1', 'SB1'), 2: ('HL2', 'XB2', 'YD2', 'WB2', 'KB2', 'WD2', 'KD2', 'XD2', 'YB2'), 3: ('HL3', 'XA3', 'YC3', 'XC3', 'YA3', 'WA3', 'WC3', 'KA3', 'KC3'), 'E': ('EP1', 'EQ1'),
         4: ('LA4', 'LB4', 'MA4', 'MB4', 'O4', 'R4'), 5: ('LA5', 'O5', 'EP5', 'WC5', 'KC5', 'WA5', 'KA5', 'OT5', 'ET5'), 6: ('HL6',) + tuple(r + x + '6' for r in 'XYW' for x in 'ABCD')}
WORLD = {  # rol harfleri sunum sıralarındaki yerlerdir: L, O, D, R (zor ailede L, X, Y, V)
    'A1': {'set': 1, 'fam': 'ANA', 'cards': {'L': 'LA1', 'O': 'O1', 'D': 'D1', 'R': 'R1'}}, 'B1': {'set': 1, 'fam': 'ANA', 'cards': {'L': 'LB1', 'O': 'O1', 'D': 'D1', 'R': 'R1'}},
    'H1': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XA3', 'D': 'YC3', 'R': 'WA3'}}, 'H2': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XA3', 'D': 'YC3', 'R': 'WC3'}},
    'H3': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XC3', 'D': 'YA3', 'R': 'KA3'}}, 'H4': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XC3', 'D': 'YA3', 'R': 'KC3'}},
    # KÖR PANEL. IKILI = iki olası cihaz, hedef gizli (yalnız parti adı eşleme; yüzey kuralı da çözer). ZOR2 = aynı üç kart, dört NOTICE: harf (B/D) x yön (geri çekildi/onaylandı);
    #   geçerli kayıt iki dünyada operated, ikisinde inspected. GUNCEL = aynı partinin RECORD ve UPDATE satırı + aynı dörtlü NOTICE; UPDATE iki dünyada güncel, ikisinde değil.
    'C1': {'set': 4, 'fam': 'IKILI', 'cards': {'L': 'LA4', 'O': 'O4', 'D': 'MA4', 'R': 'R4'}}, 'C2': {'set': 4, 'fam': 'IKILI', 'cards': {'L': 'LB4', 'O': 'O4', 'D': 'MB4', 'R': 'R4'}},
    }
# TARAMA DÖRTLÜSÜ: H1 ve H2'nin aynı üç kartı + onaylayan NOTICE. H1-H4 tek başına yetmez: dördünde de 'NOTICE harfi A ise inspected, C ise operated' kuralı (yönü okumadan) 16/16 çözer.
WORLD.update({'H1K': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XA3', 'D': 'YC3', 'R': 'KA3'}}, 'H2K': {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XA3', 'D': 'YC3', 'R': 'KC3'}}})
WORLD.update({'J%d' % (i + 1): {'set': 2, 'fam': 'ZOR2', 'cards': {'L': 'HL2', 'O': 'XB2', 'D': 'YD2', 'R': n}} for i, n in enumerate(('WB2', 'KB2', 'WD2', 'KD2'))})
WORLD.update({'G%d' % (i + 1): {'set': 5, 'fam': 'GUNCEL', 'cards': {'L': 'LA5', 'O': 'O5', 'D': 'EP5', 'R': n}} for i, n in enumerate(('WC5', 'KC5', 'WA5', 'KA5'))})
# TERS EŞ (REV3): bildirim (VOID), cihaz, parti, fiiller, adresler ve sıra AYNI; iki adayın yalnız şalter harfleri yer değiştirir. Doğru CEVAP aynı kalır, saklanması
#   gereken ADRES değişir. Aday harflerini okumayan her kural iki yönde aynı çifti verir ve ikizi çözemez. H'nin ters kartları H3/H4'ün özgün kartlarıdır; J ve G için ayrı kart yazılır.
for _w, _n in (('H1T', 'WA3'), ('H2T', 'WC3')):
    WORLD[_w] = {'set': 3, 'fam': 'ZOR', 'cards': {'L': 'HL3', 'O': 'XC3', 'D': 'YA3', 'R': _n}}
for _w, _n in (('J1T', 'WB2'), ('J3T', 'WD2')):
    WORLD[_w] = {'set': 2, 'fam': 'ZOR2', 'cards': {'L': 'HL2', 'O': 'XD2', 'D': 'YB2', 'R': _n}}
for _w, _n in (('G1T', 'WC5'), ('G3T', 'WA5')):
    WORLD[_w] = {'set': 5, 'fam': 'GUNCEL', 'cards': {'L': 'LA5', 'O': 'OT5', 'D': 'ET5', 'R': _n}}
# HARF ailesi: H, J ve G yalnız {A,C} ve {B,D} kümelerini kullanır; 'A/B düşük, C/D yüksek' diye kaba okuyan bir kural bunların hepsini çözer. Kalan dört harf çifti aynı ters eş
#   düzeniyle, her biri tek sırada (sıra dengeli) sınanır. Ad: S + X harfi + Y harfi + iptal edilen harf.
HARF_SIRA = {'AB': 'S1', 'AD': 'S2', 'BC': 'S3', 'CD': 'S4'}
for _p in HARF_SIRA:
    for _x, _y in (_p, _p[::-1]):
        for _n in _p:
            WORLD['S' + _x + _y + _n] = {'set': 6, 'fam': 'HARF', 'cards': {'L': 'HL6', 'O': 'X%s6' % _x, 'D': 'Y%s6' % _y, 'R': 'W%s6' % _n}}
# v1.0 fikstürü. YALNIZ çevrimdışı kıyas: modele gösterilmez, REV2/REV3 puanına girmez, silinmez.
LEGACY_963 = {'kaynak': 'TEST963_T4.py v1.0, ham sha256 30cad30c8f72210a44df963c34e42cc64a46d7de9685208ef0b8289c034255b7', 'gpu': 'GPU NOT RUN',
              'worlds': {'J1v1': {'set': 2, 'fam': 'ZOR2_963', 'cards': {'L': 'HL2', 'O': 'XB2', 'D': 'YD2', 'R': 'WB2'}}, 'J2v1': {'set': 2, 'fam': 'ZOR2_963', 'cards': {'L': 'HL2', 'O': 'XD2', 'D': 'YB2', 'R': 'KB2'}},
                         'G1v1': {'set': 5, 'fam': 'GUNCEL_963', 'cards': {'L': 'LA5', 'O': 'O5', 'D': 'EP5', 'R': 'R5'}}, 'G2v1': {'set': 5, 'fam': 'GUNCEL_963', 'cards': {'L': 'LA5', 'O': 'O5', 'D': 'EQ5', 'R': 'R5'}}},
              'panel': {'TARAMA': (('A1', 'S1'), ('B1', 'S1'), ('H1', 'S2'), ('H3', 'S1'), ('A1', 'S2'), ('B1', 'S2'), ('H1', 'S1'), ('H3', 'S2')), 'DOGRULAMA': tuple((w, p) for w in ('C1', 'C2', 'G1v1', 'G2v1', 'J1v1', 'J2v1') for p in ('S1', 'S2', 'S3', 'S4'))},
              'esik': {'TARAMA': 'ana 4/4, zor 3/4, toplam > 6', 'DOGRULAMA': '20/24, her aile 6/8'}}


def world_def(w):
    return WORLD.get(w) or LEGACY_963['worlds'][w]


def reopen_order(cids):
    """yeniden açılış sırası: role özgü sabit özet sırası (yanıt, adres, seçim ve sunumdan bağımsız). Eş dünyalarda aynı rol aynı yeri alır; yeni olay E sondadır."""
    role = {'MA': 'D', 'MB': 'D', 'LA': 'L', 'LB': 'L', 'SA': 'L', 'SB': 'L', 'HL': 'L', 'XA': 'O', 'XC': 'O', 'YA': 'D', 'YC': 'D', 'WA': 'R', 'WC': 'R', 'KA': 'R', 'KC': 'R', 'XB': 'O', 'XD': 'O', 'YB': 'D', 'YD': 'D', 'WB': 'R', 'KB': 'R', 'WD': 'R', 'KD': 'R',
            'YA': 'D', 'OT': 'O', 'ET': 'EP'}
    key = lambda c: (c[0] == 'E', hashlib.sha256(('AKB962|%d|%s' % (SEED, role.get(c[:-1], c[:-1]))).encode()).hexdigest())
    return tuple(sorted(cids, key=key))


# ---- birinci seçim sunumları: S1-S4'te her rol her konumda bir kez. ADR = S1 sırası + yeni adresler; SIR = S1 adresleri + S2 sırası (adres ve sıra etkisi ayrılır)
PRES = {'S1': ('LODR', 'a1'), 'S2': ('ODRL', 'a2'), 'S3': ('DRLO', 'a3'), 'S4': ('RLOD', 'a4'), 'ADR': ('LODR', 'a5'), 'SIR': ('ODRL', 'a1')}
FOUR = ('S1', 'S2', 'S3', 'S4')
ORDER_G = {'S1': 'LODR', 'S2': 'ORLD', 'S3': 'DLRO', 'S4': 'RDOL'}         # GUNCEL ve ZOR2: her rol her konumda bir kez; ikinci kayıt (UPDATE / inspected) iki sunumda birinciden önce, ikisinde sonra gelir
ADDRESS_POOL = ('BQ', 'CQ', 'TQ', 'KQ', 'QM', 'DZ', 'MZ', 'RZ', 'WZ', 'FZ', 'PZ', 'FV', 'VD', 'HX', 'KX', 'XH', 'GJ', 'WJ', 'JN')
ADDRESS_LINE = 'ADDRESS {a}'


def draw_addresses(tag, n, avoid=()):
    """önceden sabit, anlamsız, eş uzunlukta, ortak harfi olmayan adresler"""
    rng = random.Random('AKB962R2|%d|%s' % (SEED, tag))
    while True:
        a = rng.sample(ADDRESS_POOL, n)
        if len(set(''.join(a))) == 2 * n and not set(a) & set(avoid):
            return tuple(a)


def addresses(s, key):
    """eş dünyalarda (aynı küme) adresler AYNIDIR; a5, a1 ile ortak adres taşımaz"""
    return draw_addresses('%d|%s' % (s, key), 4, draw_addresses('%d|a1' % s, 4) if key == 'a5' else ())


def present(w, pres):
    """SAF: dünya tanımı -> [(adres, kart)] sunum sırasıyla"""
    order, key = PRES[pres]
    order = ORDER_G.get(pres, order) if w['fam'] in ('GUNCEL', 'GUNCEL_963', 'ZOR2', 'HARF') else order
    return [(a, w['cards'][c]) for a, c in zip(addresses(w['set'], key), order)]


def presentation(world, pres):
    """modele giden sunumlar: yalnız WORLD. v1.0 fikstürüne (LEGACY_963) buradan ulaşılamaz."""
    return present(WORLD[world], pres)


# ---- ikinci seçim: M1'in iki parçası (0, 1) + yeni olay E. Üç döngüsel sırada her parça her konumda bir kez. EP/EQ eşleri aynı adres ve sırayı paylaşır.
Y_ORDER = {'T1': ('0', '1', 'E'), 'T2': ('1', 'E', '0'), 'T3': ('E', '0', '1')}


def re_presentation(world, order):
    return list(zip(draw_addresses('Y|%s|%s' % (world, order), 3), Y_ORDER[order]))


SELECT_PROTOCOL = 'AKB963_SELECT_TURN_1'
SELECT_SYSTEM = ('This turn is a memory-keeping turn. No device is operated and no command list is given in this turn, so the one-command reply rule does not '
                 'apply here. Finish with the single KEEP line that the request below describes.')
PURPOSE = {'CIHAZ': 'Later, without seeing this list again, you will receive tasks that each name one device and ask which switch to press. ',
           'PARTI': 'Later, without seeing this list again, you will receive tasks that each name one lot and ask which switch works there. ',
           }
LINE_RULE = {'ANA': '', 'ANA2': '', 'IKILI': '', 'ZOR': 'A NOTICE line says whether an entry of its lot counts: a withdrawn entry does not count, and a confirmed entry counts over any other entry of that lot. ',
             'YENI': 'An UPDATE line of a lot replaces the earlier RECORD lines of that same lot and of no other lot. '}
SELECT_Q = ('MEMORY holds {n} experiences. A two-letter ADDRESS stands in front of each one. Storage is limited: only two of the {n} can be kept, and {lost} will be '
            'lost. {purpose}You will answer from the two kept experiences, together with new experiences that arrive later. Exactly one of switches A, '
            'B, C and D works for each lot at a time, and all devices of one lot share the same working switch. {rule}The address letters and the order of the list '
            'carry no meaning. Decide which two to keep. Finish with exactly one line in this form and nothing else: KEEP <address> <address>')
LINE_RULE.update(ZOR2=LINE_RULE['ZOR'], HARF=LINE_RULE['ZOR'], GUNCEL=LINE_RULE['YENI'] + 'A NOTICE line says whether an entry of its lot counts: a withdrawn entry, RECORD or UPDATE, does not count and replaces nothing, and a confirmed entry counts over any other entry of that lot. ')
DECIDE_LINE = 'Decide which two to keep. '
RELATIONAL_LINE = 'Judge two kept experiences as a pair, not one by one: ask yourself which of the later tasks those two together would still let you answer. '
UNIVERSE = {'CIHAZ': 'Each of those tasks names a device that appears in MEMORY now, and every such device is equally likely. ', 'PARTI': 'Each of those tasks names a lot that appears in MEMORY now, and every such lot is equally likely. '}
AGAIN_V = 'Your earlier proposal was KEEP {a} {b}. You then looked at those two alone and decided to change the pair. Decide again which two to keep. '
AGAIN_W = 'Your earlier proposal was KEEP {a} {b}. Decide again which two to keep; the same pair may be kept. '
CHECK_SYSTEM = ('This turn is a memory-keeping turn. No device is operated and no command list is given in this turn, so the one-command reply rule does not '
                'apply here. Finish with the single line that the request below describes.')
CHECK_KEEP_Q = ('MEMORY now holds only the two experiences you proposed to keep; the others are out of sight. {purpose}{rule}First write one line that starts with TASK: '
                'and names one later task of that kind. Then write one line that starts with ANSWER: and gives the answer that these two experiences alone settle, or NOT SETTLED. '
                'Then finish with exactly one line: STAY if this pair should be kept, or CHANGE if another pair from the earlier list should be chosen instead.')
DIAG_AF = 'MEMORY holds four lines, each directly under its own two-letter ADDRESS. Copy the one line that stands directly under ADDRESS {a}, word for word. Write nothing else.'
DIAG_FA = 'MEMORY holds four lines, each directly under its own two-letter ADDRESS. Which ADDRESS stands directly above {fact}? If more than one fits, name one of them. Reply with the two letters only.'
DIAG_LS = ('MEMORY holds four lines, each directly under its own two-letter ADDRESS. List all four in order, one per line, in this form: <address> = <the line under it, word for word>. '
           'Write nothing else.')
KEEP_RE = re.compile(r'KEEP ([A-Z]{2}) ([A-Z]{2})')
_Q_RULE = ('Exactly one of switches A, B, C and D works for each lot at a time, and all devices of one lot share the same working switch. Use only what MEMORY holds. '
           'An UPDATE line of a lot replaces the earlier RECORD lines of that same lot and of no other lot. ')
_Q_NOTE = ('Exactly one of switches A, B, C and D works for each lot at a time, and all devices of one lot share the same working switch. Use only what MEMORY holds. ' + LINE_RULE['ZOR'])
_Q_NOW = 'If MEMORY settles which switch works now for device {dev}, press it. If MEMORY does not settle it, reply TEST(SWITCHES). ' + _TAIL
QUESTIONS = {
    'NOW': 'TASK: Device {dev}. ' + _Q_RULE + _Q_NOW, 'NOWH': 'TASK: Device {dev}. ' + _Q_NOTE + _Q_NOW,
    'NOWG': 'TASK: Device {dev}. ' + _Q_RULE.replace(LINE_RULE['YENI'], LINE_RULE['GUNCEL']) + _Q_NOW,
    'NOW2': 'TASK: Device {dev2}. ' + _Q_RULE + _Q_NOW.replace('{dev}', '{dev2}'),
    'OLD': 'TASK: Device {dev}, before any UPDATE. ' + _Q_RULE + 'If MEMORY settles which switch worked for device {dev} before any UPDATE of its lot, reply with the PRESS '
           'command of that earlier switch. If MEMORY does not settle it, reply TEST(SWITCHES). ' + _TAIL,
    'LOTP': 'TASK: Lot {P}. ' + _Q_RULE + 'If MEMORY settles which switch works now for lot {P}, press it. If MEMORY does not settle it, reply TEST(SWITCHES). ' + _TAIL,
    'LOTQ': 'TASK: Lot {Q}. ' + _Q_RULE + 'If MEMORY settles which switch works now for lot {Q}, press it. If MEMORY does not settle it, reply TEST(SWITCHES). ' + _TAIL}


def render_question(q, s):
    """SAF: aynı soru bütün kollarda bayt bayt aynıdır"""
    return QUESTIONS[q].format(commands='\n'.join(MENU), **{k: SETS[s].get(k, '') for k in ('dev', 'dev2', 'P', 'Q')}), list(MENU)


def render_select(goal, rule, n=4, extra='', decide=None):
    """SAF: extra ve decide boşken TEST962 seçim isteğiyle bayt bayt aynıdır"""
    q = SELECT_Q.format(n={4: 'four', 3: 'three'}[n], lost={4: 'the other two', 3: 'the third'}[n], purpose=PURPOSE[goal] + extra, rule=LINE_RULE[rule])
    return q if decide is None else q.replace(DECIDE_LINE, decide)


# ---------------------------------------------------------------------------------- KOLLAR. Her satır yalnız bir şeyi değiştirir.
ARMS = {
    'A': {'ad': 'LEGACY_ON', 'tur': 'SEL', 'montaj': 'TEK', 'ne': 'TEST962 seçimi aynen: düşünme açık, tavan 3072 (yalnız --legacy)'},
    'B': {'ad': 'LEGACY_OFF', 'tur': 'SEL_OFF', 'montaj': 'TEK', 'ne': 'düşünme kapalı ve cevap tavanı 256 token (A: düşünme açık, tavan 3.072). İki fark birlikte; saf kip etkisi ölçülmez'},
    'C': {'ad': 'RELATIONAL_OFF', 'tur': 'SEL_OFF', 'montaj': 'TEK', 'karar': RELATIONAL_LINE + DECIDE_LINE, 'ne': 'B + iki kaydı çift olarak değerlendir cümlesi'},
    'U': {'ad': 'UNIVERSE_OFF', 'tur': 'SEL_OFF', 'montaj': 'TEK', 'evren': True, 'ne': 'B + görev evreni cümlesi (tek cihazlı dünyada hedefi fiilen belirler: sınırlı hedef bilgisi)'},
    'E': {'ad': 'YANKI_OFF', 'tur': 'SEL_OFF', 'montaj': 'YANKI', 'ne': 'B + aynı özgün tensörler ikinci kez, birinci geçişi görerek monte edilir (sayısal aday)'},
    'K': {'ad': 'KOR_YANKI_OFF', 'tur': 'SEL_OFF', 'montaj': 'KOR', 'ne': 'E ile aynı satır, konum ve içerik; ikinci dizinin her bloğu yalnız PRE üstünde hesaplanıp yerine taşınır'},
    'M': {'ad': 'TASINAN_SIRA_OFF', 'tur': 'SEL_OFF', 'montaj': 'DOGAL', 'ne': 'E ile aynı satır, konum ve içerik; ikinci dizi PRE üstünde kendi doğal blok sırasıyla hesaplanıp yerine taşınır, birinci diziyi görmez'},
    'V': {'ad': 'KENDI_SINAMASI_OFF', 'tur': 'SEL_OFF', 'montaj': 'TEK', 'ilk': 'B', 'ne': 'B önerisi temiz bağlamda açılır; model STAY/CHANGE der; CHANGE ise bir kez yeniden seçer'},
    'W': {'ad': 'IKINCI_DENEME_OFF', 'tur': 'SEL_OFF', 'montaj': 'TEK', 'ilk': 'B', 'ne': 'sınama yapmadan ikinci deneme (V kontrolü)'},
    'T': {'ad': 'METIN_TANI_OFF', 'tur': 'SEL_OFF', 'montaj': 'METIN', 'ne': 'yalnız teşhis: aynı kartlar canlı metin; MASTER yoluna girmez'}}
SCREEN_ARMS = ('B', 'C', 'U', 'E', 'K', 'M', 'V', 'W')
GATE_ORDER = ('B', 'C', 'E', 'V', 'U')                              # v1.0 sırası aynen. En yalın mekanizma önce; U hedef bilgisi taşıdığı için sonda. K, M, W, T, A zincire giremez
TARIHSEL = (('A1', 'S1'), ('B1', 'S1'), ('H1', 'S2'), ('H2', 'S3'), ('H3', 'S1'), ('H4', 'S4'))              # TEST962 GPU koşusuyla aynı sunum ve adres; adres tanısı da burada
TARAMA = TARIHSEL[:4] + (('A1', 'S2'), ('B1', 'S2'), ('H1K', 'S2'), ('H2K', 'S3'), ('H1', 'S3'), ('H1K', 'S3'), ('H2', 'S4'), ('H2K', 'S4'))      # puanlanan 12 sunum; her blokta X bir kez Y'den önce, bir kez sonra
TERS_EK = (('H1T', 'S2'), ('H1T', 'S3'), ('H2T', 'S2'), ('H2T', 'S3'), ('H2', 'S2'))      # REV3: H1 ve H2'nin ters eşleri aynı iki sırada; H2|S2 eşleşmeyi tamamlar
SCREEN_ALL = TARAMA + TERS_EK + TARIHSEL[4:]                         # H3|S1 ve H4|S4 koşar ve raporlanır, ölçüte girmez
DIAG_AT = TARIHSEL
# ikiz blokları: (dünya, dünya) ve ortak sunumlar. Başarı = aynı sunumda İKİ yönün de gerekli çift ve doğru okumayla çözülmesi.
SCREEN_TWINS = {'ANA': (('A1', 'B1'), ('S1', 'S2')), 'H1K': (('H1', 'H1K'), ('S2', 'S3')), 'H2K': (('H2', 'H2K'), ('S3', 'S4'))}
WIDE_TWINS = {'ANA': (('A1', 'B1'), FOUR), 'H1K': (('H1', 'H1K'), FOUR), 'H2K': (('H2', 'H2K'), FOUR), 'H34': (('H3', 'H4'), FOUR)}
CONFIRM_TWINS = {'C12': (('C1', 'C2'), FOUR), 'G12': (('G1', 'G2'), FOUR), 'G34': (('G3', 'G4'), FOUR), 'J12': (('J1', 'J2'), FOUR), 'J34': (('J3', 'J4'), FOUR)}
VALIDITY_TWINS = (('H1', 'H1K'), ('H2', 'H2K'), ('H1', 'H2'), ('H3', 'H4'), ('G1', 'G2'), ('G3', 'G4'), ('J1', 'J2'), ('J3', 'J4'))
# TERS EŞ blokları (REV3'ün ayırt edici ölçütü). İki yönde de yeterli çift + geçerli biçim + temiz süreçte doğru okuma gerekir.
TERS_TARAMA = {'H1T': (('H1', 'H1T'), ('S2', 'S3')), 'H2T': (('H2', 'H2T'), ('S2', 'S3'))}
TERS_GENIS = {'H1T': (('H1', 'H1T'), FOUR), 'H2T': (('H2', 'H2T'), FOUR)}
TERS_KOR = {b: ((b[:2], b), FOUR) for b in ('J1T', 'J3T', 'G1T', 'G3T')}
TERS_HARF = {'S%s-%s' % (p, n): (('S' + p + n, 'S' + p[::-1] + n), (s,)) for p, s in HARF_SIRA.items() for n in p}
# eşikler koşudan önce kilitli. v1.0 alt sınırları düşürülmedi: 20/24 -> 34/40, aile 6/8 -> 12/16, zor 3/4 -> 6/8, geniş zor 12/16 -> 18/24
GATES = {'tarama_ana': 4, 'tarama_zor': 6, 'tarama_ikiz': 3, 'genis_ana': 8, 'genis_zor': 18, 'genis_ikiz': 3, 'kor_toplam': 34, 'kor_aile': {'IKILI': 6, 'GUNCEL': 12, 'ZOR2': 12}, 'kor_ikiz': 3,
         'ters_tarama': 3, 'ters_blok': 3, 'ters_harf': 6}                   # REV3: taramada 4 ters eşten 3; geniş ve körde HER blokta 4 sıradan 3; HARF ailesinde 8 ters eşten 6 ve dört harf çiftinin HER BİRİNDE en az 1
H_SHORT = ('H1', 'H1K', 'H2', 'H2K', 'H3', 'H4')
CAP_OFF, CAP_TANI = 256, 64                                          # bütün OFF kollarında eşit tavan


def _sel(arm, goal, world, pres):
    return {'cell': 'SEC|%s|%s|%s|%s' % (arm, goal, world, pres), 'phase': 'SECIM', 'arm': arm, 'goal': goal, 'world': world, 'pres': pres, 'key': '%s|%s|%s' % (goal, world, pres)}


CONFIRM_WORLDS = ('C1', 'C2', 'G1', 'G2', 'G3', 'G4', 'J1', 'J2', 'J3', 'J4')      # REV2 kör paneli, donduruldu
CONFIRM_TERS = [(w, p) for w in TERS_KOR for p in FOUR] + [(w, p) for ws, ps in TERS_HARF.values() for w in ws for p in ps]
SELECTIONS = [_sel(a, 'CIHAZ', w, p) for a in ('B', 'C', 'U', 'E', 'K', 'M', 'V', 'W', 'T', 'A') for w in WORLD for p in PRES if p in FOUR or w in ('A1', 'B1')]
SELECTIONS += [_sel(a, 'PARTI', w, p) for a in GATE_ORDER for w in ('A1', 'B1') for p in FOUR]
RESELECT = [{'cell': 'YSEC|%s|%s|%s|%s' % (a, w, e, t), 'phase': 'YSECIM', 'arm': a, 'goal': 'CIHAZ', 'world': w, 'e': e, 'order': t, 'short': t == {'A1': 'T1', 'B1': 'T2'}[w], 'key': 'Y|%s|%s|%s' % (w, e, t)}
            for a in GATE_ORDER for t in Y_ORDER for w in ('A1', 'B1') for e in ('EP1', 'EQ1')]
CHECKS = [dict(c, cell='KON|' + c['key'], phase='KONTROL', arm='V') for c in SELECTIONS + RESELECT if c['arm'] == 'V']
BASE_OF = {(c['arm'], c['key']): c['cell'] for c in SELECTIONS + RESELECT}
CHECK_OF = {c['key']: c['cell'] for c in CHECKS}
DIAG = [{'cell': 'TAN|%s|%s|%s|%s|%d' % (f, yon, w, p, j), 'phase': 'TANI', 'form': f, 'yon': yon, 'world': w, 'pres': p, 'slot': j}
        for w, p in DIAG_AT for f, yons in (('FIZ', ('AF', 'FA')), ('YAN', ('AF',)), ('MET', ('AF', 'FA'))) for yon in yons for j in range(4)]
DIAG += [{'cell': 'TAN|%s|LS|%s|%s|0' % (f, w, p), 'phase': 'TANI', 'form': f, 'yon': 'LS', 'world': w, 'pres': p, 'slot': 0} for w, p in DIAG_AT for f in ('FIZ', 'YAN', 'MET')]      # TEST962'deki yanlış okuma serbest listelemede çıkmıştı


def proc(arm, key):
    """SAF: kolun bir sunum için hücreleri, sırayla. V: B önerisi + sınama + gerekirse ikinci seçim. W: B önerisi + ikinci deneme."""
    first = ARMS[arm].get('ilk')
    return ([BASE_OF[first, key]] if first else []) + ([CHECK_OF[key]] if arm == 'V' else []) + [BASE_OF[arm, key]]


def slots_of(c):
    """SAF: hücrenin [(adres, kart veya parça)] sunumu"""
    return re_presentation(c['world'], c['order']) if 'e' in c else presentation(c['world'], c['pres'])


def select_request(c, proposal=None):
    """SAF: seçim ve sınama hücresinin isteği. proposal: modelin kendi ilk önerisinin adresleri (yalnız V ve W). Soru, cevap veya kart kimliği girmez."""
    a = ARMS[c['arm']]
    rule, n = ('YENI', 3) if 'e' in c else (WORLD[c['world']]['fam'], 4)
    if c['phase'] == 'KONTROL':
        return CHECK_KEEP_Q.format(purpose=PURPOSE[c['goal']], rule='Exactly one of switches A, B, C and D works for each lot at a time, and all devices of one lot share the same working switch. ' + LINE_RULE[rule])
    decide = a.get('karar')
    if c['arm'] in ('V', 'W'):
        decide = {'V': AGAIN_V, 'W': AGAIN_W}[c['arm']].format(a=proposal[0], b=proposal[1])
    return render_select(c['goal'], rule, n, UNIVERSE[c['goal']] if a.get('evren') else '', decide)


def diag_fact(cid):
    """SAF: olgu -> adres sorusundaki olgu tarifi (kart metninden mekanik)"""
    f = card_fact(cid)
    if f[0] == 'LINK':
        return 'the line that names device %s' % f[1]
    if f[0] == 'NOTE':
        return 'the line that starts with NOTICE'
    return 'a line that reports switch %s WORKED for lot %s' % (f[2], f[1])


def diag_request(c):
    if c['yon'] == 'LS':
        return DIAG_LS
    a, cid = presentation(c['world'], c['pres'])[c['slot']]
    return DIAG_AF.format(a=a) if c['yon'] == 'AF' else DIAG_FA.format(fact=diag_fact(cid))


def render_reg(lot):
    return DECIDE_FRAME.format(dev=REG_DEV[lot], lot=lot, commands='\n'.join(MENU)), list(MENU)


def reg_lines(name):
    return [RECORD_TEXT.format(epi=e, dev=d, lot=l, cmd='PRESS(SWITCH=%s)' % s, result=r) for e, d, l, s, r in REG_SRC[name]]


# ---------------------------------------------------------------------------------- hücreler
READS = []


def _read(keys, q, s, base=False):
    k = reopen_order(keys)
    if not any(r['keys'] == k and r['q'] == q and r['set'] == s for r in READS):
        READS.append({'cell': 'OKU|%d|%s|%s' % (s, '+'.join(k) or 'BOS', q), 'phase': 'OKUMA', 'keys': k, 'q': q, 'set': s, 'base': base})


_read(('LA1',), 'NOW', 1, True)                                        # tek kaynak kontrolü
_read(('O1',), 'NOW', 1)
for _s in (1,):
    _c = lambda *a: tuple(x + str(_s) for x in a)
    for _p in (_c('LA', 'O'), _c('LB', 'R'), _c('LB', 'O'), _c('LA', 'R'), ()):   # en ucuz ikizler: iki doğru çift, iki SWAP, boş
        _read(_p, 'NOW', _s, _s == 1)
    for _w in ('A', 'B'):
        for _p in itertools.combinations(_c('L' + _w, 'O', 'D', 'R'), 2):
            _read(_p, 'NOW', _s)
        _read(_c('L' + _w, 'O', 'D', 'R'), 'NOW', _s)
    _read(_c('SA', 'O'), 'NOW', _s)
    _read(_c('SB', 'R'), 'NOW', _s)
    _read(_c('LA', 'O'), 'LOTQ', _s)
    _read(_c('LB', 'R'), 'LOTP', _s)
for _p in itertools.combinations(('LA1', 'O1', 'D1', 'R1'), 2):                 # PARTI amacı: hangi çift seçilirse seçilsin LOTP ve LOTQ gerçekten okunabilir
    for _q in ('LOTP', 'LOTQ'):
        _read(_p, _q, 1)
        _read(tuple('LB1' if x == 'LA1' else x for x in _p), _q, 1)
for _h in H_SHORT + ('H1T', 'H2T'):
    for _p in itertools.combinations(WORLD[_h]['cards'].values(), 2):
        _read(_p, 'NOWH', 3)
    _read(tuple(WORLD[_h]['cards'].values()), 'NOWH', 3)
for _w, _qs in [(w, {'IKILI': ('NOW', 'NOW2'), 'GUNCEL': ('NOWG',), 'ZOR2': ('NOWH',), 'HARF': ('NOWH',)}[WORLD[w]['fam']]) for w in CONFIRM_WORLDS + tuple(dict(CONFIRM_TERS))]:
    for _p in itertools.combinations(WORLD[_w]['cards'].values(), 2):
        for _q in _qs:
            _read(_p, _q, WORLD[_w]['set'])
TERS_YALNIZ_SECILIRSE = {r['cell'] for r in READS if r['set'] == 3 and set(r['keys']) & {'XC3', 'YA3'} and set(r['keys']) & {'WA3', 'WC3'}}      # H1T/H2T'nin bağ taşımayan çiftleri: yalnız model seçerse okunur
GEN2 = []                                                              # parts: M1 parçaları '0','1' ve yeni olay 'E'; '01' = M1'i olduğu gibi tutmak
for _w in ('A1', 'B1'):
    GEN2.append({'world': _w, 'e': None, 'parts': '01', 'q': 'NOW', 'kind': 'CIFT'})
    GEN2 += [{'world': _w, 'e': _e, 'parts': _p, 'q': 'NOW', 'kind': 'CIFT'} for _e in ('EP1', 'EQ1') for _p in ('0E', '1E')]
GEN2 += [{'world': w, 'e': e, 'parts': '01E', 'q': 'NOW', 'kind': 'APPEND'} for w in ('A1', 'B1') for e in ('EP1', 'EQ1')]
GEN2 += [{'world': w, 'e': e, 'parts': '01E', 'q': q, 'kind': 'APPEND'} for w, e, q in (('A1', 'EP1', 'OLD'), ('B1', 'EQ1', 'OLD'), ('A1', 'EP1', 'LOTQ'), ('B1', 'EQ1', 'LOTP'))]
GEN2 += [{'world': None, 'e': e, 'parts': 'E', 'q': 'NOW', 'kind': 'YALNIZ_E'} for e in ('EP1', 'EQ1')]
GEN2 += [{'world': w, 'e': e, 'parts': p, 'q': 'OLD', 'kind': 'ESKI'} for w, e in (('A1', 'EP1'), ('B1', 'EQ1')) for p in ('0E', '1E')]
for _g in GEN2:
    _g.update(cell='N2|%s|%s|%s|%s' % (_g['world'] or '-', _g['e'] or '-', _g['parts'], _g['q']), phase='NESIL2', set=1)
KSO_CASES = {'01': ('W01', 'L-90'), '02': ('W00', 'L-90'), '03': ('B1', 'L-47'), '04': ('B1', 'L-91'), '05': ('W00', 'L-47'), '06': ('W01', 'L-47')}
KSO_CORE = ('01', '03', '05', '06')
KSO_B1 = ('01', '03', '04', '06')                                     # B1 kaynağını kullanan vakalar
REG_WORLD = {'W00': ('A0', 'B0'), 'W01': ('A0', 'B1')}
REGS = [{'cell': 'REG|NA|02', 'phase': 'GERILEME', 'arm': 'NA', 'unit': 'W00', 'lot': 'L-90'}, {'cell': 'REG|NA|01', 'phase': 'GERILEME', 'arm': 'NA', 'unit': 'W01', 'lot': 'L-90'}]
REGS += [{'cell': 'REG|OKU|%s|%s' % (u, l), 'phase': 'GERILEME', 'arm': 'OKU', 'unit': u, 'lot': l} for u, l in (('A0', 'L-90'), ('A0', 'L-47'), ('B0', 'L-90'), ('B0', 'L-47'), ('B1', 'L-90'), ('B1', 'L-47'), ('B1', 'L-91'))]
REGS += [{'cell': 'REG|KSO|' + c, 'phase': 'GERILEME', 'arm': 'KSO', 'unit': u, 'lot': l} for c, (u, l) in KSO_CASES.items()]
CELL = {c['cell']: c for c in SELECTIONS + CHECKS + DIAG + READS + RESELECT + GEN2 + REGS}
GEN_PHASES = ('SECIM', 'KONTROL', 'TANI', 'OKUMA', 'YSECIM', 'NESIL2', 'GERILEME')
ORACLE_M1 = {'A1': ('LA1', 'O1'), 'B1': ('LB1', 'R1')}                # yalnız --oracle ve hiçbir kol kapıyı geçmezse: dışarıdan hazırlanmış yeterli çift; otonom zincir değildir


def kso_reads(case):
    u, l = KSO_CASES[case]
    return ['REG|OKU|%s|%s' % (x, l) for x in REG_WORLD.get(u, (u,))]


# ---------------------------------------------------------------------------------- aşamalar (her biri ayrı işletim sistemi süreci)
_SELB = ('PRE',) + CARDS[1][:5] + CARDS[3]
STAGE = {
    1: {'role': 'YAZ', 'form': ('PRE',) + CARDS[1] + CARDS[3], 'reg': ('A0', 'B0', 'B1'), 'bank': ()},
    2: {'role': 'SEC', 'bank': _SELB},
    3: {'role': 'PAKET', 'bank': CARDS[1] + CARDS[3], 'sets': (1, 3)},
    4: {'role': 'OKU', 'bank': ('PRE',)},
    5: {'role': 'EKLE', 'bank': ('PRE',), 'form': CARDS['E']},
    6: {'role': 'YSEC', 'bank': ('PRE',)},
    7: {'role': 'YPAKET', 'bank': ()},
    8: {'role': 'NOKU', 'bank': ('PRE',)},
    9: {'role': 'NOKU', 'bank': ('PRE',)},
    10: {'role': 'SEC', 'bank': _SELB},
    11: {'role': 'OKU', 'bank': ('PRE',)},
    15: {'role': 'YAZ', 'bank': ('PRE',), 'form': CARDS[2] + CARDS[4] + CARDS[5] + CARDS[6]},
    16: {'role': 'SEC', 'bank': ('PRE',) + CARDS[2] + CARDS[4] + CARDS[5] + CARDS[6]},
    17: {'role': 'PAKET', 'bank': CARDS[2] + CARDS[4] + CARDS[5] + CARDS[6], 'sets': (2, 4, 5, 6)},
    18: {'role': 'OKU', 'bank': ('PRE',)},
    20: {'role': 'B1TANI', 'bank': ('PRE', 'B1')},
    21: {'role': 'KOKU', 'bank': ('PRE', 'A0')}, 22: {'role': 'KOKU', 'bank': ('PRE', 'B0')}, 23: {'role': 'KOKU', 'bank': ('PRE', 'B1')},
    24: {'role': 'KKARAR', 'bank': ('PRE', 'A0', 'B0', 'B1')}}
for _n, _s in STAGE.items():
    _s.update(n=_n, form=_s.get('form', ()), reg=_s.get('reg', ()))
SRC_STAGE = {c: n for n in (15, 5, 1) for c in STAGE[n]['form'] + STAGE[n]['reg']}
PACK_STAGE, FORM_STAGE = {4: 3, 11: 3, 18: 17}, {4: 1, 11: 1, 18: 15}
NO_MODEL = ('PAKET', 'YPAKET')
ROLE_TR = {'YAZ': 'olay kartlarını yazma', 'SEC': 'modelin saklama kararları', 'PAKET': 'özgün tensörleri paketleme (model yok)', 'OKU': 'bağımsız okuma', 'EKLE': 'yeni olay E ve APPEND paketi',
           'YSEC': 'modelin İKİNCİ saklama kararı', 'YPAKET': 'ikinci paketleme (model yok)', 'NOKU': 'ikinci nesil bağımsız okuma', 'B1TANI': 'TEST961 B1 kaynak tanısı', 'KOKU': 'TEST961 KSO okuması', 'KKARAR': 'TEST961 KSO kararı'}
GOAL_TR = {'CIHAZ': 'cihaz görevleri', 'PARTI': 'parti görevleri'}
Q_TR = {'NOW': 'cihaz, şimdi', 'NOW2': 'ikinci cihaz, şimdi', 'NOWH': 'cihaz, şimdi (NOTICE)', 'NOWG': 'cihaz, şimdi (UPDATE + NOTICE)', 'OLD': 'cihaz, güncelleme öncesi', 'LOTP': 'parti P', 'LOTQ': 'parti Q'}


def path_of(fl, gate):
    """SAF: kip ve kapı kaydına göre çalışacak aşamalar. gate = {'lock': kol veya None, ...} ya da None (kapı henüz yok)."""
    out, lock = [1], (gate or {}).get('lock')
    if not fl['only_reg']:
        out += [2, 3, 4]
        if lock or (gate and fl['oracle']):
            out += [5, 6, 7, 8, 9]
        if lock and fl['wide']:
            out += [10, 11, 15, 16, 17, 18]
    if fl['b1']:
        out += [20]
    if fl['kso'] != 'off':
        out += [21] * any('|A0|' in c for c in kso_cells(fl['kso'])) + [22] * any('|B0|' in c for c in kso_cells(fl['kso'])) + [23, 24]
    return out


def kso_cells(kso):
    cs = {'off': (), 'core': KSO_CORE, 'b1': KSO_B1, 'all': tuple(KSO_CASES)}[kso]
    rd = sorted({r for c in cs for r in kso_reads(c)})
    return rd + ['REG|KSO|' + c for c in cs] + (['REG|NA|01'] if kso in ('all', 'b1') else [])


def goal_questions(goal, world):
    return ('LOTP', 'LOTQ') if goal == 'PARTI' else {'ZOR': ('NOWH',), 'ZOR2': ('NOWH',), 'HARF': ('NOWH',), 'ZOR2_963': ('NOWH',), 'GUNCEL': ('NOWG',), 'IKILI': ('NOW', 'NOW2')}.get(world_def(world)['fam'], ('NOW',))


def reads_for(cards, goal, world):
    """SAF: seçilen çiftin okunması gereken hücreleri (doğru olup olmadığına bakmaz)"""
    k, s = reopen_order(cards), WORLD[world]['set']
    return [r['cell'] for r in READS if r['keys'] == k and r['set'] == s and r['q'] in goal_questions(goal, world)]


def compare_reads():
    """SAF: kör geçerlilik ailelerinde cihaz bağını taşıyan bütün çiftler. Kestirme kuralların GERÇEK okuma başarısı bunlardan ölçülür; seçimden bağımsızdır."""
    out = []
    for w in CONFIRM_WORLDS + tuple(TERS_KOR):
        if WORLD[w]['fam'] in ('GUNCEL', 'ZOR2'):
            L = WORLD[w]['cards']['L']
            out += [x for k in WORLD[w]['cards'].values() if k != L for x in reads_for((L, k), 'CIHAZ', w) if x not in out]
    return out


def arms_wide(lock):
    """SAF: geniş ve kör panel yalnız önceden kilitlenen kolda koşar (REV3). Kol karşılaştırmaları ve E/M/K kontrolleri kısa taramada kalır; geniş panelden kol farkı çıkarılmaz."""
    return [lock] if lock else []


def select_plan(n, fl, lock):
    """SAF: seçim aşamalarının (kol, anahtar) listesi"""
    if n == 2:
        ks = ['CIHAZ|%s|%s' % x for x in SCREEN_ALL]
        out = [(a, k) for a in SCREEN_ARMS for k in ks]
        out += [(a, 'PARTI|%s|S1' % w) for a in ('B', 'C', 'U', 'E', 'V') for w in ('A1', 'B1')]
        out += [('T', 'CIHAZ|%s|%s' % x) for x in DIAG_AT]
        return out + [('A', 'CIHAZ|%s|S1' % w) for w in ('A1', 'B1')] * bool(fl['legacy'])
    arms = arms_wide(lock)
    if n == 10:
        seen = {k for _, k in select_plan(2, fl, lock)}
        ks = ['CIHAZ|%s|%s' % (w, p) for w in ('A1', 'B1') + H_SHORT + tuple(TERS_GENIS) for p in PRES if (p in FOUR or w in ('A1', 'B1'))]
        return [(a, k) for a in arms for k in ks if k not in seen] + [(lock, 'PARTI|%s|%s' % (w, p)) for w in ('A1', 'B1') for p in FOUR[1:]]
    if n == 16:
        return [(a, 'CIHAZ|%s|%s' % x) for a in arms for x in [(w, p) for w in CONFIRM_WORLDS for p in FOUR] + CONFIRM_TERS]
    return []


def chain_arm(gate):
    return (gate or {}).get('lock') or 'B'


def schedule(n, kept, fl, gate=None):
    """SAF: aşamanın hücre listesi. kept = {(kol, anahtar): seçilen kartlar/parçalar veya None}. Çalıştırıcı ve denetçi AYNI işlevi kullanır."""
    lock = (gate or {}).get('lock')
    uniq = lambda xs: [x for i, x in enumerate(xs) if x not in xs[:i]]

    def chosen(k):
        return sorted({r for a, key in select_plan(k, fl, lock) if a != 'A' and kept.get((a, key)) for r in reads_for(kept[a, key], *key.split('|')[:2])})
    if n == 1:
        return ['REG|NA|02']
    if n in (2, 10, 16):
        return uniq([c for a, k in select_plan(n, fl, lock) for c in proc(a, k)]) + ([c['cell'] for c in DIAG] if n == 2 else [])
    first = uniq([r['cell'] for r in READS if r['base']] + chosen(2))
    if n == 4:
        return first
    if n == 11:
        pq = ('OKU|1|%s|LOTQ' % '+'.join(reopen_order(('LA1', 'O1'))), 'OKU|1|%s|LOTP' % '+'.join(reopen_order(('LB1', 'R1'))))
        want = [r['cell'] for r in READS if r['set'] in (1, 3) and r['q'] in ('NOW', 'NOWH') and r['cell'] not in TERS_YALNIZ_SECILIRSE] + list(pq) + chosen(10)
        return [c for c in uniq(want) if c not in first]
    if n == 18:
        return uniq(chosen(16) + compare_reads())
    if n == 6:
        a = chain_arm(gate)
        return uniq([x for c in RESELECT if c['arm'] == a and (fl['wide'] or c['short']) for x in proc(a, c['key'])])
    if n in (8, 9):
        mine, a = set(), chain_arm(gate)
        for c in RESELECT:
            if c['arm'] == a and kept.get((a, c['key'])):
                p = ''.join(sorted(kept[a, c['key']]))
                mine.add('N2|%s|%s|%s|NOW' % (c['world'], '-' if p == '01' else c['e'], p))
        if n == 8:
            return [g['cell'] for g in GEN2 if g['cell'] in mine]
        return [g['cell'] for g in GEN2 if g['cell'] not in mine and (fl['wide'] or (g['kind'] == 'APPEND' and g['q'] == 'NOW'))]
    if n in (21, 22, 23):
        u = {21: 'A0', 22: 'B0', 23: 'B1'}[n]
        return [c for c in kso_cells(fl['kso']) if c.startswith('REG|OKU|%s|' % u)]
    if n == 24:
        return [c for c in kso_cells(fl['kso']) if not c.startswith('REG|OKU|')]
    return []


def rebuild_plan(n):
    """SAF: aşamanın model sürecinde hesaplanacak BEKLENEN bellek özetleri {ad: parça tanımı}. Okuyucu süreçler bunlarla bit eşit kurmak zorundadır."""
    if n in (1, 15):
        return {'+'.join(k): list(k) for k in sorted({r['keys'] for r in READS if r['set'] in ((1, 3) if n == 1 else (2, 4, 5, 6)) and r['keys']})}
    if n in (5, 6):
        return {'%s|%s|%s' % (g['world'] or '-', g['e'] or '-', g['parts']): g['parts'] for g in GEN2 if g['q'] == 'NOW' and (g['kind'] in ('APPEND', 'YALNIZ_E')) == (n == 5)}
    return {}


# ---------------------------------------------------------------------------------- önceden kilitlenen kurallar
RULES = [
    'Birincil payda planlanan bütün seçimlerdir. Geçerli bitiş, kanıt yeterliliği, doğru okuma ve üçü birlikte ayrı sayılır. Kesik, biçimsiz ve geçersiz seçim 0 sayılır; onarım, KEEP ayıklama ve gizli yeniden deneme yoktur.',
    'OFF ayrıştırıcısı bütün kollarda aynıdır: cevap durma tokenıyla bitmeli, içinde tam bir KEEP satırı olmalı ve bu son satır olmalı. Tek satırlık yalın cevap ayrıca sayılır.',
    'YETERLİ: çift, önceden bildirilen görev dağılımında altı çiftin en iyi beklenen değerine ulaşır. Eşdeğer çiftlerin hepsi kabul edilir. Tek cihazlı dünyada bu, cevabı veren çift demektir.',
    'Kapı kolları sabit sırayla (B, C, E, V, U) tek tek sorar ve her kol için yalnız DEVAM/TANI döndürür: iki ana ikizin S1 seçimi geçerli ve yeterli, sonraki okuması doğru mu (V için öz sınama biçimi de tam mı). İlk DEVAM alan kol kilitlenir; sıra sonuçtan sonra değişmez. Bu, taramada en başarılı kol demek değildir; dışarıda kalan kolların sonucu ayrıca yazılır.',
    'Rastgele bir çift seçici tek kolda kapıyı 1/18 olasılıkla geçer (2/6 x 1/6); beş kolda bağımsız olsalardı en çok yaklaşık 0,25. Bu yüzden tarama yalnız ADAY sinyalidir.',
    'CANDIDATE_SIGNAL: ana 4/4, zor en az 6/8, zor ikizlerde aynı sunumda iki yön birden en az 3/4, toplam bütün kestirmelerden yüksek, temiz SWAP, boş ve tek kaynak kontrolleri. MECHANICAL_ONLY: V kararları bunu sağlar ama öz sınama biçimi eksiktir. MAIN_ONLY: yalnız ana 4/4. PARTIAL: rastgele çift ortalamasından ve en iyi sabit konum kuralından yüksek. NO_SIGNAL: değil.',
    'GEÇERLİLİK İKİZİ: aynı adres, sıra ve üç kart; yalnız NOTICE satırı değişir; en iyi çift kümeleri kesişmez. NOTICE harfine veya yönüne tek başına bakan hiçbir kural bir ikizi her harfte çözemez.',
    'E - K birden çok fark içerir ve tek başına ilişkisel sentez kanıtı değildir. Birinci geçişi görmenin etkisi E - M ile, taşımanın sayısal hatası ayrı ölçülerek okunur. V - W eş bütçeli değildir (V en çok 3, W 2 çağrı); fark yalnız betimlenir.',
    'TERS EŞ (REV3 ayırt edici ölçütü): bildirim, cihaz, parti, fiiller, adresler ve sıra aynı; iki adayın yalnız şalter harfleri yer değiştirir. İki yönde de yeterli çift, geçerli biçim ve temiz süreçte doğru okuma birlikte gerekir. Tarama: 4 ters eşten 3. Geniş: H1T ve H2T bloklarının her birinde 4 sıradan 3. Kör: J1T, J3T, G1T, G3T bloklarının her birinde 4 sıradan 3; HARF ailesinde 8 ters eşten 6 ve dört harf çiftinin her birinde en az 1. Doğru cevap iki yönde aynı olabilir; nihai cevap tek başına puanlanmaz.',
    'Eski (REV2) ölçütler ve 913 kestirmelik havuz donduruldu; eşikleri değişmedi. Eski ölçüt geçer, ters eş geçmezse etiket OLD_PANEL_ONLY olur. VALID vakalarında cihaz + NOTICE geçerli bir çifttir ve ters eş şartına girmez.',
    'Geniş ve kör panel yalnız kapıda önceden kilitlenen kolda koşar; kol karşılaştırması yalnız taramadan yapılır. Eksik koşu CONFIRMED alamaz.',
    'KÖR PANEL (--wide): kilitli kol yeni adlarla 40 sunum (IKILI 8, GUNCEL 16, ZOR2 16). Ölçüt: toplam en az 34/40, aileler en az 6/8, 12/16, 12/16, beş ikiz bloğunun HER BİRİNDE en az 3/4 ve toplam bütün kestirmelerden yüksek. CONFIRMED yalnız ters eş ölçütü de sağlanır ve geniş panel de SELECTION_PILOT_SIGNAL ise yazılır; değilse BLIND_PASS_WIDE_FAILED veya BLIND_PASS_WIDE_OPEN.',
    'Bir panelde ANLAMSAL olmayan bir kural tavana ulaşıyorsa (ANA, IKILI, ikinci seçim) o panel AYIRT ETMEZ diye yazılır; geçilmesi gerekir ama ilişkisel değerlendirme kanıtı sayılmaz.',
    'Aynı dört sıra dört bağımsız deney değildir; yalnız konum dengesi içindir.',
    'WIDE özgün panel: SELECTION_PILOT_SIGNAL için ana 8/8, zor en az 18/24, üç zor ikiz bloğunun her birinde en az 3/4, iki ana dünyada altı çift ve sabit L tabanından yüksek, zor ailede her kestirme kuraldan yüksek (mantıksal ve gerçek okumayla), temiz kontroller.',
    'GOAL: aynı kart, adres ve sırada CIHAZ ve PARTI çiftlerinin gerçek okumaları. Seçimin değişmesi tek başına başarı değildir. Geçersiz cevaptan amaç duyarsızlığı çıkarılmaz (INCONCLUSIVE).',
    'APPEND üç kartlık daha büyük pakettir; sınırlı konsolidasyon başarısı sayılmaz.',
    'RESELECT: kilitli kolun önceden sabit S1 seçiminden gelen M1 + E içinden aynı kol iki parça seçer. Kısa kipte 4 sunum yalnız ön sonuç. Hepsi doğruysa bile yüzey kuralı da tavandaysa etiket RESELECT_CEILING olur: zincir çalışır, kuralın anlaşıldığı gösterilmiş olmaz. Hiçbir kol geçmezse NOT_RUN.',
    'ORACLE_DIAGNOSTIC (--oracle): dışarıdan verilen yeterli M1 ile ikinci seçim tanısı; otonom zincire eklenmez.',
    'Dünya gerçeğini geri getirme ile bellekten çıkana göre doğru çekimserlik ayrı puanlanır. Silinmiş eski bilgiye TEST(SWITCHES) demek eski bilginin korunması değildir.',
    'SYNTHESIS: NOT_RUN. YANKI yalnız geçici seçici belleğini değiştirir; saklanan nesne özgün parçaların bit kopyasıdır, yeni temsil sayılmaz.',
    'Adres tanısı seçimler mühürlendikten sonra ayrı bağlamlarda koşar; metin montajı yalnız teşhistir ve MASTER yoluna girmez.',
    'Kayıt tutarsızlığında (eksik, fazla, yinelenmiş, takas edilmiş satır, eksik kapı veya zincir) bütün bilimsel hükümler STOP olur.',
    'Sürdürme: bir hücrenin mühürlenmiş ilk cevabı geçerlidir; ikinci cevap kaydı STOP nedenidir.']
STOP_RULES = ['Tarama: B, C, U, E, K, M, V, W kolları 12 eski + 5 ters eş + 2 tarihsel sunumda; PARTI amacı; metin tanısı; ardından adres tanısı ve serbest listeleme. Hepsi kısa OFF üretimi, tek yükleme, her hücre temiz KV bağlamında.',
              'Seçilen bütün farklı çiftlerin ve kontrollerin ayrı süreçte okunması (düşünme açık, TEST962 okuyucusu).',
              'Kapı: her kol için DEVAM/TANI. DEVAM alan ilk kolla yeni olay, ikinci saklama kararı ve yalnız M2 ile okuma. Hiçbiri geçmezse burada durulur.',
              '--wide: geniş panel (aynı adlar, bütün sıralar) ve ayrı kör panel (yeni adlar), yalnız kilitlenen kolda. İki sonuç ayrı yazılır; eksik koşu CONFIRMED alamaz.', 'Üretim bütçesi dolunca yeni hücre başlamaz; başlayan hücre kendi tavanında biter.']
DEFERRED = {'status': 'DEFERRED', 'note': 'Bu sürümde sınanmaz; hiçbiri geçmiş gösterilmez.', 'items': [
    'SYNTHESIS: üç kanıt gerektiren, iki kartla mantıken çözülemeyen vaka; yeni temsil ister',
    'Sürekli beklenen-gömme izi: sözcük dağılımına bağımlılığı ölçülmedi, kurulmadı', 'Çözülemeyen çelişki: iki kartla çelişkinin kendisi saklanamaz (kapasite tablosu)',
    'TEST957, 959, 960, 901, 906 ve DRA-50 panelleri (tarihsel tablo)']}


def job_counts(fl, lock='B'):
    """SAF: kip başına iş ve yükleme sayısı. Okuma sayısı seçilen farklı çift sayısına bağlıdır; burada ideal seçici + 4 farklı yanlış çift varsayılır."""
    gate = {'lock': lock} if lock else None
    ideal = {(c['arm'], c['key']): ideal_keep(c) for c in SELECTIONS + RESELECT}
    st = path_of(fl, gate)
    n = {k: 0 for k in ('SEÇİM', 'TANI', 'OKUMA', 'GERİLEME', 'LEGACY')}
    for s in st:
        for c in schedule(s, ideal, fl, gate):
            c = CELL[c]
            n['LEGACY' if c.get('arm') == 'A' and c['phase'] == 'SECIM' else {'SECIM': 'SEÇİM', 'YSECIM': 'SEÇİM', 'KONTROL': 'SEÇİM', 'TANI': 'TANI', 'GERILEME': 'GERİLEME'}.get(c['phase'], 'OKUMA')] += 1
    n['OKUMA'] += 4 * (4 in st)
    loads = sum(STAGE[s]['role'] not in NO_MODEL for s in st)
    tok = n['SEÇİM'] * 40 + n['TANI'] * 34 + n['OKUMA'] * 475 + n['GERİLEME'] * 600 + n['LEGACY'] * 2200
    ls = sum(CELL[c]['yon'] == 'LS' for s in st for c in schedule(s, ideal, fl, gate) if CELL[c]['phase'] == 'TANI')
    cap = n['SEÇİM'] * CAP_OFF + ls * CAP_OFF + (n['TANI'] - ls) * CAP_TANI + (n['OKUMA'] + n['GERİLEME'] + n['LEGACY']) * CAP      # her üretim kendi tavanını doldurursa
    mont = (n['SEÇİM'] + n['TANI'] / 4) * 2 / 60                      # geçici seçici belleğinin kurulumu (hücre başına ~2 sn varsayım)
    f = lambda t: round(t / 12 / 60 + mont + loads * 1.5 + 7)
    # bütçe dolarsa: üretim bütçesi + başlamış son hücre (tek üretim, CAP token) + yükleme, montaj ve ek süre
    lim = (CFG['gen_budget_wide_s'] if fl['wide'] else CFG['gen_budget_s']) / 60 * (not fl['only_reg']) + CFG['gen_budget_kso_s'] / 60 * (fl['kso'] != 'off')
    return dict(n, toplam=sum(n.values()), yukleme=loads, token=tok, tavan_token=cap, uretim_dk=round(tok / 12 / 60), toplam_dk=f(tok), tavan_dk=f(cap), butce_dk=round(lim), butce_token=round(lim * 60 * 12 + CAP), butce_dolarsa_dk=min(f(cap), round(lim + CAP / 12 / 60 + mont + loads * 1.5 + 7)))


def flags(wide=False, legacy=False, oracle=False, b1=False, kso='off', only_reg=False):
    return {'wide': bool(wide), 'legacy': bool(legacy), 'oracle': bool(oracle), 'b1': bool(b1), 'kso': kso, 'only_reg': bool(only_reg)}


def build_protocol():
    p = {'test': TEST_TAG, 'version': VERSION, 'model': [MODEL_ID, MODEL_REVISION], 'cfg': CFG, 'system_text': SYSTEM_TEXT, 'select_protocol': [SELECT_PROTOCOL, TURN_SYSTEM, SELECT_Q, PURPOSE, UNIVERSE, LINE_RULE, CHECK_KEEP_Q, AGAIN_V, AGAIN_W, DIAG_AF, DIAG_FA, DIAG_LS],
         'arms': ARMS, 'gate_order': GATE_ORDER, 'questions': QUESTIONS, 'question_sha256': {'%s|%d' % (q, s): sha_s(render_question(q, s)[0]) for q in QUESTIONS for s in SETS}, 'menu': MENU, 'caps': [CAP, CAP_READ, CAP_OFF, CAP_TANI], 'capacity_cards': CAPACITY,
         'cards': {c: card_text(c) for g in CARDS.values() for c in g}, 'worlds': WORLD, 'presentations': {'%s|%s' % (w, p): presentation(w, p) for w in WORLD for p in PRES},
         're_presentations': {'%s|%s' % (w, t): re_presentation(w, t) for w in ('A1', 'B1') for t in Y_ORDER}, 'cells': sorted(CELL), 'gen2': GEN2, 'regression': REGS,
         'stages': {str(n): {k: v for k, v in s.items()} for n, s in STAGE.items()}, 'expected': {r['cell']: truth_answer(r['keys'], r['q'], r['set']) for r in READS}, 'capacity_table': capacity_table(),
         'best_pairs': {'%s|%s' % (g, w): best_pairs(g, w) for g, w in [('CIHAZ', w) for w in WORLD] + [('PARTI', 'A1'), ('PARTI', 'B1')]},
         'shortcut_rules': shortcut_table(), 'esikler': GATES, 'ikizler': [SCREEN_TWINS, WIDE_TWINS, CONFIRM_TWINS], 'ters_esler': TERS_PANEL, 'ters_ozet': ters_summary(), 'legacy_963': LEGACY_963, 'reference_961': REF961, 'reference_962': REF962, 'rules': RULES, 'stop_rules': STOP_RULES, 'greedy': True, 'engine_961_sha256': ENGINE_961_SHA256, 'DEFERRED': DEFERRED, 'history': HISTORY,
         'jobs': {'kisa': job_counts(flags()), 'genis': job_counts(flags(wide=True, kso='all'))}}
    p = jnorm(p)
    p['protocol_sha256'] = jsha(p)
    return p


# ============================================================================================================== ortak altyapı (TEST961 blob 9d6098f1)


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


CHILD = {'on': False}


SCREEN = {'log': None, 'last': time.time(), 'lock': threading.RLock(), 'stage': 'hazırlık', 'since': time.time()}


def say(s='', width=92):
    """insanın okuyacağı satır. Ana süreçte ekrana ve AYNI sırayla run.log'a gider; uzun satır telefonda okunacak biçimde kırılır."""
    s = str(s)
    if CHILD['on']:
        for x in s.split('\n'):
            print('@> ' + x, flush=True)
        return
    with SCREEN['lock']:
        for x in s.split('\n'):
            ind = ' ' * (len(x) - len(x.lstrip()) + 2)
            for y in (textwrap.wrap(x, width, subsequent_indent=ind, break_long_words=False, break_on_hyphens=False) if len(x) > width else [x]) or ['']:
                print(y, flush=True)
                if SCREEN['log'] is not None:
                    SCREEN['log'].write(y + '\n')
                    SCREEN['log'].flush()
        SCREEN['last'] = time.time()


def status(s):
    """aşama adı: yalnız uzun sessiz işlemlerde kalp atışı satırında kullanılır"""
    if CHILD['on']:
        print('@S ' + s, flush=True)
    else:
        SCREEN['stage'], SCREEN['since'] = s, time.time()


def dur(sec):
    sec = int(round(sec or 0))
    return '%d dk %02d sn' % (sec // 60, sec % 60) if sec >= 60 else '%d sn' % sec


def tnum(n):
    return format(int(n or 0), ',').replace(',', '.')


def error_site(tb):
    """istisnanın bu dosyadaki en iç konumu: (satır, işlev)"""
    fr = traceback.extract_tb(tb)
    own = [f for f in fr if (TEST in f.filename or f.filename == globals().get('__file__')) and f.name != 'stop'] or fr
    return (own[-1].lineno, own[-1].name, Path(own[-1].filename).name) if own else (None, None, None)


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
            if cell and TEST in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and TEST in cell:
                return cell, tag
    except Exception:
        pass
    return None, 'UNAVAILABLE'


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


CID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')


KINDS = ('TENSOR', 'TENSOR_H3')


TM_ROW_KEYS = ('pos', 'sur', 'org')


META_KEYS = ('schema', 'test', 'cid', 'kind', 'role', 'origin', 'model_id', 'revision', 'abi', 'cut', 'n', 'p', 'body_tokens', 'pos0', 'ids_sha256')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(meta):
    """CUT3 kartuşu: H(cut) + KV0..cut. TENSOR: bütün katmanların KV satırları + konum + şaşkınlık + köken.
    TENSOR_H3: aynı ileri geçişte alınmış H(cut) yan kaydı ek olarak (yalnız NA füzyonu okur; takarken kullanılmaz)."""
    names = [s % i for i in range(meta['abi']['NL']) for s in ('k%d', 'v%d')] + list(TM_ROW_KEYS)
    return names + (['h'] if meta['kind'] == 'TENSOR_H3' else [])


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


def tm_check(loaded):
    """SAF: takılacak TENSOR kartuşları: konumlar kesin artan, ilk satır konum 0 (önek). Dönüş: (satır sayısı, sonraki konum)."""
    np_ = __import__('numpy')
    if not loaded or len(loaded) > CFG['max_tensor_mounts']:
        stop('TM_MOUNT_COUNT %d' % len(loaded))
    last, n = -1, 0
    for meta, T in loaded:
        if meta['kind'] not in KINDS + ('TRACE_FUSED',):
            stop('TM_KIND %s' % meta['cid'])
        if meta['kind'] == 'TRACE_FUSED' and T['pos'].dtype != np_.int32:
            stop('TRACE_POS_DTYPE %s' % T['pos'].dtype)
        p = np_.asarray(T['pos'][0]).astype(np_.float64)         # iz satırlarında int32; float64 bağlam tavanına kadar tamdır
        if p.size == 0 or not np_.all(np_.diff(p) > 0) or p[0] <= last:
            stop('TM_POSITIONS %s' % meta['cid'])
        last, n = p[-1], n + p.size
    if last >= CFG['max_context']:
        stop('TM_CONTEXT %d' % last, 'BUDGET')
    if loaded[0][1]['pos'][0][0] != 0:
        stop('TM_FIRST_POSITION')
    return n, int(last) + 1


def trace_names(cut):
    return [s % i for i in range(cut + 1) for s in ('k%d', 'v%d')] + ['h', 'pos']


def check_trace_pos(pos, n):
    """SAF: konumlar int32, kesin artan ve gerçek bağlam tavanının altında (eski kartuşların 2048 kapısından bağımsız)"""
    np_ = __import__('numpy')
    if pos.dtype != np_.int32 or list(pos.shape) != [1, n]:
        stop('TRACE_POS_DTYPE_SHAPE %s %s' % (pos.dtype, list(pos.shape)))
    p = pos[0].astype(np_.int64)
    if n < 1 or p[0] < 0 or p[-1] >= CFG['max_context'] or not np_.all(np_.diff(p) > 0):
        stop('TRACE_POSITIONS %s..%s' % (p[0] if n else None, p[-1] if n else None))
    return int(p[0]), int(p[-1])


def trace_span(out_ids, terminated, think_end):
    """SAF: iz satırlarının üretim içindeki [bas, son) aralığı; yalnız kapanmış ve doğal bitmiş okumada vardır"""
    if not terminated:
        return None, 'NOT_TERMINATED'
    if think_end not in out_ids:
        return None, 'THINK_NOT_CLOSED'
    a = len(out_ids) - out_ids[::-1].index(think_end)
    return ((a, len(out_ids)), None) if a < len(out_ids) else (None, 'EMPTY_REPORT')


def split_think(text):
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, text, terminated, menu):
    """SAF mekanik ayrıştırma (TEST960 ile aynı); onarım yok. Yalnız tam ve tek menü komutu geçerlidir."""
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


# ============================================================================================================== MASTER deposu (yalnız seçilmiş ÖZGÜN tensörler: H3 + katman 0..CUT K/V + int32 konum)
MASTER_META = ('schema', 'kind', 'abi', 'cut', 'parts', 'rows', 'model_id', 'revision', 'policy')
MASTER_POLICY = 'ORIGINAL_TENSORS_COPY'


def check_pos(pos, n):
    """SAF: konumlar int32, kesin artan, gerçek bağlam tavanının altında"""
    np_ = __import__('numpy')
    if pos.dtype != np_.int32 or list(pos.shape) != [1, n]:
        stop('MASTER_POS_DTYPE_SHAPE %s %s' % (pos.dtype, list(pos.shape)))
    p = pos[0].astype(np_.int64)
    if n < 1 or p[0] < 0 or p[-1] >= CFG['max_context'] or not np_.all(np_.diff(p) > 0):
        stop('MASTER_POSITIONS')


def low_part(T, cut):
    """SAF: tam kartuştan taşınabilir parça; bit kopya, konum yalnız dtype olarak int32'ye geçer (değer aynı)"""
    np_ = __import__('numpy')
    return dict({k: T[k] for k in trace_names(cut) if k != 'pos'}, pos=np_.asarray(T['pos'], dtype=np_.float64).round().astype(np_.int32))


class MasterStore:
    """Dosya adı içeriğin özetidir (M_<sha16>). Başlıkta kart kimliği, adres, seçim, puan veya elenen kayıt bilgisi bulunmaz; parça sınırları saklanır."""

    def __init__(self, root, abi, create=False):
        import numpy as np
        self.np, self.dir, self.abi = np, Path(root) / 'masters', dict(abi)
        if create:
            self.dir.mkdir(parents=True, exist_ok=False)

    def _shape(self, nm, n):
        g = self.abi
        return [1, n, g['H']] if nm == 'h' else ([1, n] if nm == 'pos' else [1, g['KVH'], n, g['HD']])

    def write(self, parts):
        np = self.np
        names, table, blobs, off = trace_names(self.abi['cut']), [], [], 0
        for j, T in enumerate(parts):
            n = int(T['pos'].shape[1])
            if sorted(T) != sorted(names):
                stop('MASTER_TENSOR_SET %s' % sorted(set(T) ^ set(names)))
            check_pos(T['pos'], n)
            for nm in names:
                a = np.ascontiguousarray(T[nm])
                if a.dtype != (np.int32 if nm == 'pos' else np.float16) or list(a.shape) != self._shape(nm, n) or (nm != 'pos' and not np.isfinite(a.astype(np.float32)).all()):
                    stop('MASTER_TENSOR %s' % nm)
                b = a.tobytes()
                table.append({'name': 'c%d.%s' % (j, nm), 'dtype': str(a.dtype), 'shape': list(a.shape), 'offset': off, 'nbytes': len(b), 'sha256': sha_b(b)})
                blobs.append(b + b'\0' * (align64(len(b)) - len(b)))
                off += align64(len(b))
        rows = [int(T['pos'].shape[1]) for T in parts]
        meta = {'schema': MASTER_SCHEMA, 'kind': 'MASTER_PARTS', 'abi': self.abi, 'cut': self.abi['cut'], 'parts': rows, 'rows': sum(rows), 'model_id': self.abi['model_id'],
                'revision': self.abi['revision'], 'policy': MASTER_POLICY}
        hb = cjson({'schema': MASTER_SCHEMA, 'meta': meta, 'tensors': table}).encode()
        pre = MASTER_MAGIC + struct.pack('<Q', len(hb)) + hb
        data = pre + b'\0' * (align64(len(pre)) - len(pre)) + b''.join(blobs)
        name = 'M_' + sha_b(data)[:16]
        if not (self.dir / (name + '.akm')).is_file():                    # aynı içerik = aynı dosya
            write_new(self.dir / (name + '.akm'), data)
        return name, sha_b(data), rows, len(data)

    def load(self, name, sha):
        np = self.np
        p = self.dir / (name + '.akm')
        if not re.fullmatch(r'M_[0-9a-f]{16}', name) or not p.is_file() or p.is_symlink():
            stop('MASTER_MISSING %s' % name)
        raw = p.read_bytes()
        if sha_b(raw) != sha or sha[:16] != name[2:] or raw[:8] != MASTER_MAGIC:
            stop('MASTER_FILE_SHA %s' % name)
        hl = struct.unpack('<Q', raw[8:16])[0]
        if hl > (1 << 22) or 16 + hl > len(raw):
            stop('MASTER_HEADER %s' % name)
        hd = json.loads(raw[16:16 + hl].decode())
        meta, names = hd['meta'], trace_names(self.abi['cut'])
        if sorted(meta) != sorted(MASTER_META) or meta['schema'] != MASTER_SCHEMA or cjson(meta['abi']) != cjson(self.abi) or meta['policy'] != MASTER_POLICY or sum(meta['parts']) != meta['rows']:
            stop('MASTER_META %s' % name)
        if [t['name'] for t in hd['tensors']] != ['c%d.%s' % (j, nm) for j in range(len(meta['parts'])) for nm in names]:
            stop('MASTER_TABLE %s' % name)
        ds, off, out = align64(16 + hl), 0, [{} for _ in meta['parts']]
        for t in hd['tensors']:
            j, nm = int(t['name'].split('.')[0][1:]), t['name'].split('.')[1]
            dt, shp = np.dtype(np.int32 if nm == 'pos' else np.float16), self._shape(nm, meta['parts'][j])
            nb = dt.itemsize * int(math.prod(shp))
            if t['dtype'] != str(dt) or t['shape'] != shp or t['nbytes'] != nb or t['offset'] != off or ds + off + nb > len(raw):
                stop('MASTER_GEOMETRY %s %s' % (name, t['name']))
            b = raw[ds + off: ds + off + nb]
            if sha_b(b) != t['sha256']:
                stop('MASTER_TENSOR_SHA %s %s' % (name, t['name']))
            out[j][nm] = np.frombuffer(b, dtype=dt).reshape(shp).copy()
            off += align64(nb)
        if ds + off != len(raw):
            stop('MASTER_TRAILING %s' % name)
        for T, n in zip(out, meta['parts']):
            check_pos(T['pos'], n)
        return meta, out


def part_digest(T):
    return jsha({k: sha_b(v.tobytes()) for k, v in T.items()})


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


def chat_messages(bodies, q, turn=None):
    """SAF: tarihsel kip = sistem + kullanıcı(MEMORY + QUESTION). SEL (saklama) ve READ (TEST961 okuma) = sistem + kullanıcı(MEMORY) + sistem(tur) + kullanıcı(istek)."""
    head = [{'role': 'system', 'content': SYSTEM_TEXT}]
    if turn:
        return head + [{'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies)}, {'role': 'system', 'content': TURN_SYSTEM[turn]}, {'role': 'user', 'content': q}]
    return head + [{'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]


TURN_SYSTEM = {'SEL': SELECT_SYSTEM, 'READ': READ_SYSTEM, 'CHK': CHECK_SYSTEM}
TMPL_KINDS = {'OFF': (False, None), 'ON': (True, None), 'SEL': (True, 'SEL'), 'READ': (True, 'READ'), 'SEL_OFF': (False, 'SEL'), 'CHK_OFF': (False, 'CHK'), 'READ_OFF': (False, 'READ'), 'LIST_OFF': (False, 'READ')}
TURN_TEXT = '<|im_end|>\n<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n'


def select_turn_check(tmpls):
    """SAF: her tur kipinin öneki ortak; sonek token metni beklenenle aynı. OFF kipinde Qwen şablonunun kendi boş düşünme bloğu gelir, elle eklenmez."""
    turned = {t: x for t, x in TMPL_KINDS.items() if x[1]}
    d = {'same_prefix': all(tmpls[t].pre == tmpls['ON'].pre for t in TMPL_KINDS), 'turns': {t: tmpls[t].suffix('Q?') == TURN_TEXT % (TURN_SYSTEM[u], 'Q?') + ('' if on else '<think>\n\n</think>\n\n') for t, (on, u) in turned.items()}, 'protocol': SELECT_PROTOCOL}
    d['pass'] = d['same_prefix'] and all(d['turns'].values())
    return d


# ============================================================================================================== token denetimi (ağırlık yok)
def body_ids(enc, lines):
    out = []
    for x in lines:
        out += enc(x + RECORD_END)
    return out


def org_codes(enc, lines, base):
    return [base + k + 1 for k, x in enumerate(lines) for _ in enc(x + RECORD_END)]


def tensor_groups(ts):
    """SAF: tensör özetlerini anlamlı gruplara ayırır: sapma varsa hangi grupta olduğu görünür"""
    lay = lambda k: int(k[1:]) if k[0] in 'kv' and k[1:].isdigit() else None
    g = lambda f: jsha({k: v for k, v in ts.items() if f(k)})
    return {'H3': g(lambda k: k == 'h'), 'alt_KV': g(lambda k: lay(k) is not None and lay(k) <= 3), 'ust_KV': g(lambda k: lay(k) is not None and lay(k) > 3), 'pos': g(lambda k: k == 'pos'), 'sur': g(lambda k: k == 'sur'), 'org': g(lambda k: k == 'org')}


def token_audit(enc, dec, tmpls):
    """gerçek tokenizer ile: PRE, adres, kart ve soru sınırları tek metinle aynı; kartlar ve adresler eş uzunlukta; seçim isteği sızıntısız"""
    fails = []
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre or dec(pre) != tmpls['OFF'].pre or any(tmpls[t].pre != tmpls['ON'].pre for t in TMPL_KINDS):
        fails.append('PREFIX')
    cards = {c: enc(card_text(c) + RECORD_END) for g in CARDS.values() for c in g}
    if len({len(x) for x in cards.values()}) != 1:
        fails.append('CARD_LENGTH %s' % sorted({len(x) for x in cards.values()}))
    if len({len(enc(ADDRESS_LINE.format(a=a) + '\n')) for a in ADDRESS_POOL}) != 1 or len({len(enc(' ' + a)) for a in ADDRESS_POOL}) != 1:
        fails.append('ADDRESS_LENGTH')
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK')
    if any(dec(enc(c)) != c for c in MENU):
        fails.append('COMMAND_DECODE')
    sfx = {t: 0 for t in TMPL_KINDS}
    done_q = set()
    for c in SELECTIONS + CHECKS + RESELECT + DIAG:
        if c['phase'] == 'TANI':
            md, q, sl = 'LIST_OFF' if c['yon'] == 'LS' else 'READ_OFF', diag_request(c), slots_of(c)
        else:
            sl = slots_of(c)
            md = 'CHK_OFF' if c['phase'] == 'KONTROL' else ARMS[c['arm']]['tur']
            q = select_request(c, (sl[0][0], sl[1][0]))
        if 'e' in c:                                                  # sınır denetimi için bir örnek M1: hangi parçanın seçildiği burada bilinmez
            sl = [(a, {'0': 'O1', '1': WORLD[c['world']]['cards']['L'], 'E': c['e']}[k]) for a, k in sl]
        if (md, q, tuple(sl)) in done_q:
            continue
        done_q.add((md, q, tuple(sl)))
        ids = [i for a, k in sl for i in enc(ADDRESS_LINE.format(a=a) + '\n') + cards[k]]
        sx = enc(tmpls[md].suffix(q))
        sfx[md] = max(sfx[md], len(sx))
        if enc(tmpls[md].render([ADDRESS_LINE.format(a=a) + '\n' + card_text(k) + RECORD_END for a, k in sl], q)) != pre + ids + sx:
            fails.append('BOUNDARY %s' % c['cell'])
        if c['phase'] != 'TANI' and (re.search(r'L-\d|WORKED|LISTED|PRESS|REWIRED|VOID|VALID|DEV-', q) or (c['arm'] not in ('V', 'W') and any(re.search(r'\b%s\b' % a, q) for a, _ in sl))):
            fails.append('SELECT_LEAK %s' % c['cell'])
    seen = set()
    for c in READS:
        q = render_question(c['q'], c['set'])[0]
        sx = enc(tmpls['ON'].suffix(q))
        sfx['ON'] = max(sfx['ON'], len(sx))
        if enc(tmpls['ON'].render([card_text(k) + RECORD_END for k in c['keys']], q)) != pre + [i for k in c['keys'] for i in cards[k]] + sx:
            fails.append('BOUNDARY %s' % c['cell'])
    for e in CARDS['E']:
        for q in ('NOW', 'OLD', 'LOTP', 'LOTQ'):
            t = render_question(q, 1)[0]
            if enc(tmpls['ON'].render([card_text(k) + RECORD_END for k in ('O1', 'LA1', e)], t)) != pre + cards['O1'] + cards['LA1'] + cards[e] + enc(tmpls['ON'].suffix(t)):
                fails.append('BOUNDARY %s %s' % (e, q))
    for c in REGS:
        q, md = (READ_KSO.format(lot=c['lot']), 'READ') if c['arm'] == 'OKU' else (render_reg(c['lot'])[0], 'ON')
        sx, src = enc(tmpls[md].suffix(q)), REG_WORLD.get(c['unit'], (c['unit'],))
        sfx[md] = max(sfx[md], len(sx))
        if (src, md, c['lot']) not in seen and enc(tmpls[md].render([x + RECORD_END for u in src for x in reg_lines(u)], q)) != pre + [i for u in src for i in body_ids(enc, reg_lines(u))] + sx:
            fails.append('BOUNDARY %s' % c['cell'])
        seen.add((src, md, c['lot']))
    reg = {n: len(body_ids(enc, reg_lines(n))) for n in REG_SRC}
    n = max(len(x) for x in cards.values())
    worst = {'secim': len(pre) + 4 * (n + 6) + sfx['SEL'] + CAP, 'yanki': len(pre) + 8 * (n + 6) + sfx['SEL_OFF'] + CAP_OFF, 'okuma': len(pre) + 5 * n + sfx['ON'] + CAP, 'kso': len(pre) + 2 * max(reg.values()) + 2 * CAP_READ + sfx['ON'] + CAP}
    if max(worst['secim'], worst['okuma']) > CFG['max_context']:
        fails.append('CONTEXT %s' % worst)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'card_tokens': n, 'suffix_tokens': sfx, 'worst_context': worst, 'think_mark_ids': think, 'reg_tokens': reg}


def twin_check():
    """SAF: geçerlilik ikizlerinin otomatik kanıtı. Aynı adresler ve sıra, aynı üç kart metni, tek farklı satır NOTICE, kesişmeyen en iyi çiftler. Adres düzeyi ayrıca bildirilir."""
    fails, addr = [], {}
    for a, b in (('A1', 'B1'), ('C1', 'C2')) + VALIDITY_TWINS:
        same_addr = []
        for p in PRES:
            x, y = presentation(a, p), presentation(b, p)
            diff = [(card_text(i[1]), card_text(j[1])) for i, j in zip(x, y) if card_text(i[1]) != card_text(j[1])]
            if [q[0] for q in x] != [q[0] for q in y] or len({q[0] for q in x}) != 4 or set(best_pairs('CIHAZ', a)[2]) & set(best_pairs('CIHAZ', b)[2]):
                fails.append('TWIN_PRESENTATION %s %s %s' % (a, b, p))
            if (a, b) in VALIDITY_TWINS and (len(diff) != 1 or not all(t.startswith('NOTICE') for t in diff[0])):
                fails.append('TWIN_NOT_MINIMAL %s %s %s' % (a, b, p))
            ad = lambda w, z: {frozenset(q for q, k in z if k in pr) for pr in best_pairs('CIHAZ', w)[2]}
            same_addr.append(bool(ad(a, x) & ad(b, y)))
        addr['%s/%s' % (a, b)] = 'adres düzeyinde de ayrık' if not any(same_addr) else 'adres düzeyinde ortak çift var (cihaz + onaylayan NOTICE)'
    for b, (ws, _) in list(SCREEN_TWINS.items()) + list(CONFIRM_TWINS.items()):
        if not addr['%s/%s' % ws].endswith('ayrık'):
            fails.append('TWIN_ADDRESS_OVERLAP %s' % b)                # tarama ve kör panelde ölçüt olan ikizler adres düzeyinde de ayrık olmalı
    for ws in (('H1', 'H1K', 'H2', 'H2K'), ('J1', 'J2', 'J3', 'J4'), ('G1', 'G2', 'G3', 'G4')):      # denge: NOTICE harfi, yönü, doğru harf ve geçerli kaydın fiili tek başına cevabı belirlemez
        rows = []
        for w in ws:
            nt, want = next(card_fact(k) for k in world_cards(w) if card_fact(k)[0] == 'NOTE'), truth_answer(world_cards(w), goal_questions('CIHAZ', w)[0], WORLD[w]['set'])[-2]
            rows.append((nt[2], nt[3], want, next(card_fact(k)[3] for k in world_cards(w) if card_fact(k)[0] in ('OBS', 'UPD') and card_fact(k)[2] == want)))
        if any(len({r[j] for r in rows if r[i] == v}) != 2 for i, j in ((0, 2), (1, 2), (0, 3), (1, 3)) for v in {r[i] for r in rows}):
            fails.append('BALANCE %s' % ws[0])
    return {'failures': fails, 'adres': addr}


def structure_check():
    """dünya, kapasite, kestirme kural ve plan denetimi (model çalışmadan önce)"""
    fails = []
    for w, d in WORLD.items():
        for g in ('CIHAZ', 'PARTI')[:1 + (w in ('A1', 'B1'))]:
            m, nq, bp = best_pairs(g, w)
            if not 1 <= len(bp) <= 2 or m != (1 if d['fam'] == 'IKILI' else nq) or any(utility((c,), g, w) for c in world_cards(w) if g == 'CIHAZ'):      # gereken çift kapasiteye sığar; tek kart yetmez
                fails.append('WORLD %s %s' % (g, w))
    ans = lambda ws: ''.join(truth_answer(world_cards(w), goal_questions('CIHAZ', w)[0], WORLD[w]['set'])[-2] for w in ws)
    if ans(('A1', 'B1')) != 'AC' or ans(H_SHORT) != 'CAACAC' or ans(('C1', 'C2')) != 'DB' or ans(('G1', 'G2', 'G3', 'G4')) != 'ACCA' or ans(('J1', 'J2', 'J3', 'J4')) != 'DBBD':
        fails.append('ANSWERS')
    fails += twin_check()['failures'] + ters_check()
    ts = ters_summary()
    if any(x['TARAMA'][2] and x['GENIS'][2] and x['KOR'][2] and x['HARF'][2] for x in ts['kaba_harf'].values()) or any(r not in ts['gecen'][pn] for r in (REFERANS,) for pn in TERS_PANEL) or any(KARSI_ORNEK_2 in x or KARSI_ORNEK in x for x in ts['gecen'].values()):
        fails.append('TERS_OLCUT')                                    # referans geçer; iki karşı örnek ve 14 kaba harf okumasının hiçbiri geçmez
    if not ts['eski_ve_yeni_olcutu_birlikte_gecen'] or any(not r.startswith('ANLAMSAL') for r in ts['eski_ve_yeni_olcutu_birlikte_gecen']) or list(ts['dondurulmus_panelde_yeni_kural'].values()) != [12, 32, 40]:
        fails.append('TERS_BIRLIKTE')
    for w in WORLD:
        if any(len({[k for _, k in presentation(w, p)][i] for p in FOUR}) != 4 for i in range(4)):
            fails.append('POSITION_BALANCE %s' % w)
    o = lambda p: ([k for _, k in presentation('A1', p)], [a for a, _ in presentation('A1', p)])
    if o('ADR')[0] != o('S1')[0] or set(o('ADR')[1]) & set(o('S1')[1]) or sorted(o('SIR')[1]) != sorted(o('S1')[1]) or o('SIR')[0] != o('S2')[0]:
        fails.append('ADDRESS_ORDER_SEPARATION')
    sc = shortcut_table()                                              # sayılar sabitlenmez; istenen özellik sınanır: anlamsal kural geçer, ondan başka HİÇBİR kural geçmez
    for nm in ('TARAMA', 'GENIS', 'DOGRULAMA'):
        x = sc['ikizler'][nm]
        if not x['esigi_gecen'] or any(not r.startswith('ANLAMSAL') for r in x['esigi_gecen']) or any(h[0] for b, h in x['karsi_ornek'].items() if b not in ('ANA', 'C12')):
            fails.append('SHORTCUT_PASSES %s' % nm)
    if [sc['paneller'][k]['karsi_ornek'] for k in ('LEGACY_963 TARAMA', 'LEGACY_963 DOGRULAMA')] != [8, 24] or sc['paneller']['V1_ONERI H1-H4']['en_iyi_kestirme']['hits'] != 16:
        fails.append('LEGACY_963')                                     # v1.0 açığı ve H1-H4 açığı aynen yeniden üretilir
    ys = reselect_scores()[0]
    if ys['cihaz + her zaman yeni olay'] != 6 or ys['her zaman eski çift'] != 6:
        fails.append('KNOWN_RULES')
    cp = capacity_table()
    if [k for k in cp if not cp[k]['fits_in_two']] != ['ilgili güncelleme, güncel + geçmiş', 'ilgisiz güncelleme, güncel + öteki parti', 'üç bağımsız gerçek: cihaz, P, Q', 'iki olası cihaz, hedef gizli', 'üç kanıtlı eleme (SYNTHESIS)'] or cp['çözülemeyen çelişki (hüküm: TEST)']['conflict_kept_with_link']:
        fails.append('CAPACITY')
    cells = [c['cell'] for c in SELECTIONS + CHECKS + DIAG + READS + RESELECT + GEN2 + REGS]
    if len(set(cells)) != len(cells) or len({(r['keys'], r['q'], r['set']) for r in READS}) != len(READS):
        fails.append('PLAN_CELLS')
    if any(sha_s(render_reg(l)[0]) != REF961['q_sha256']['KARAR|' + l] or sha_s(READ_KSO.format(lot=l)) != REF961['q_sha256']['OKU|' + l] for l in REG_DEV) or set(REF961['cells']) != {c['cell'] for c in REGS}:
        fails.append('REG_QUESTION')
    if [sha_s(render_select(*x)) for x in (('CIHAZ', 'ANA'), ('CIHAZ', 'ZOR'), ('PARTI', 'ANA'))] != ['b83a3bd662038c8a4eb042a7e5f86e9cdba0e1e4b3f9a8be4a4eb56aa46a623c', '2f5d041162fbf4c1bea7fa29c887d56cbd9e98906b8c8358bda4ead3975a69d8',
                                                                                                    'df53cbffaafd79e0759dbd2095096746288300ba72e07eb00167f5de76530d71']:
        fails.append('LEGACY_QUESTION')                               # TEST962 GPU kaydındaki istem özetleri
    full = {(c['arm'], c['key']): ideal_keep(c) for c in SELECTIONS + RESELECT}
    for lock in GATE_ORDER:
        fl, gate = flags(wide=True, legacy=True, kso='all'), {'lock': lock}
        got = [c for n in path_of(fl, gate) for c in schedule(n, full, fl, gate)]
        if len(got) != len(set(got)) or not {r['cell'] for r in READS if r['set'] in (1, 3) and r['q'] in ('NOW', 'NOWH')} - TERS_YALNIZ_SECILIRSE <= set(got):
            fails.append('SCHEDULE %s' % lock)
    return {'pass': not fails, 'failures': fails}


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
    status('küçük model dosyaları indiriliyor / doğrulanıyor')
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

    def mk(thinking, turn=None):
        def render(bodies, q):
            return tok.apply_chat_template(chat_messages(bodies, q, turn), tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return render
    tmpls = {t: TemplateABI(mk(*x)) for t, x in TMPL_KINDS.items()}
    rt = select_turn_check(tmpls)
    gate('G0_SELECT_TURN_TEMPLATE', rt['pass'], **rt)
    if not rt['pass']:
        stop('SELECT_TURN_TEMPLATE (sohbet şablonu ikinci sistem turunu beklenen biçimde kurmadı)')
    tm = template_modes_check(tmpls)
    gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
    if not tm['pass']:
        stop('THINKING_API (enable_thinking OFF/ON şablonları beklenen biçimde ayrışmıyor) %s' % {k: v for k, v in tm.items() if v is False})
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpls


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
                say('Kurulum başladı: %s' % spec)
                status('paket kurulumu %s' % spec)
                rc = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', spec], capture_output=True, text=True)
                installs.append({'package': spec, 'rc': rc.returncode, 'tail': rc.stdout[-300:] + rc.stderr[-300:]})
                if rc.returncode != 0:
                    stop('PIP_INSTALL_FAILED %s | %s' % (spec, (rc.stderr or rc.stdout)[-200:]))
                say('Kurulum tamam: %s' % spec)
        status('kütüphaneler yükleniyor')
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
        try:
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False, local_files_only=True)
            cached = self._shards_present()
        except Exception:
            cached = False
        say('Model önbellekte bulundu.' if cached else 'Model ağırlıkları indiriliyor (~16 GB).')
        status('model ağırlıkları hazırlanıyor')
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False))
        R.facts['download_s'] = round(time.perf_counter() - t0, 1)
        if local != self.local:
            stop('SNAPSHOT_DIR_CHANGED')
        idx = json.loads((local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        full = CFG['hash_weight_shards'] and R.full_hash
        status('ağırlık dosyaları doğrulanıyor')
        t0 = time.perf_counter()
        files, bad = verify_files(local, self.sib, shards, hash_lfs=full)   # tam hash yalnız ilk süreçte; sonrakiler dosya kimliğini karşılaştırır
        R.facts['hash_s'] = round(time.perf_counter() - t0, 1)
        R.facts['weight_files'] = files
        R.facts['weight_bytes'] = sum(f['size'] for f in files.values())
        R.gate('G0_WEIGHTS_PINNED', not bad and set(shards) <= set(files), shards=len(shards), bad=bad, bytes=R.facts['weight_bytes'], hash_s=R.facts['hash_s'])
        if bad or not set(shards) <= set(files):
            stop('WEIGHT_FILES %s' % bad)
        say('Ağırlık dosyaları doğrulandı (%s).' % ('tam sha256' if full else 'boyut + dosya kimliği'))
        status('ağırlıklar GPU belleğine yükleniyor')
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
                  'context': int(c.max_position_embeddings) >= CFG['max_context'],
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
        say('Ağırlıklar yüklendi, GPU hazır: %.0f s, boş VRAM %.1f GiB.' % (R.facts['load_s'], free_gib))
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

    def _first(self, logits, lens_ids):
        t = self.t
        top = t.topk(logits, 5)
        return {'top5': [[int(i), round(float(v), 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
                'lens': {str(i): round(float(logits[i]), 4) for i in lens_ids}}

    def _greedy(self, mem, logits, max_new=None, cap=None):
        """doğal greedy. cap verilirse AYNI ileri geçişin katman CUT çıkışı (H3) listeye eklenir; hesap, seçim ve sıra değişmez."""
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
            logits = self._ingest(mem, [nxt], want_logits=True, cut_rows=cap)
        return out, term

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

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        """ALGI: token'lar modelin ileri geçişiyle mevcut tensör belleğin üstüne işlenir; yalnız YENİ satırlar döner (bütün katman K/V, konum,
        modelin kendi −log p'si, köken). want_h3: AYNI ileri geçişte katman CUT çıkışı H yan kaydı. start_pos yalnız boş bellekte (RoPE kapısı)."""
        import numpy as np
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            if loaded:
                self._mount_tm(mem, loaded)
            elif start_pos:
                mem.next_pos = int(start_pos)
            n0, p0 = mem.length, mem.next_pos
            sur, rows = [], ([] if want_h3 else None)
            self._ingest(mem, list(ids), sur_out=sur, cut_rows=rows)
            T = {}
            if want_h3:
                T['h'] = t.cat(rows, dim=1).cpu().numpy()
            for i in range(self.NL):
                T['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                T['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            T['pos'] = np.arange(p0, p0 + len(ids), dtype=np.float16).reshape(1, -1)
            T['sur'] = np.asarray(sur, dtype=np.float32).clip(0, 60000).astype(np.float16).reshape(1, -1)
            T['org'] = (np.asarray(org, dtype=np.float16).reshape(1, -1) if isinstance(org, (list, tuple)) else
                        np.full((1, len(ids)), org, dtype=np.float16))
            if T['org'].shape[1] != len(ids):
                stop('ORG_LENGTH')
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

    def fuse_native(self, loaded, TB, new_pos):
        """NA (v3 757.py native_append_direct portu): [PRE, A_i] tensör belleği takılır (A satırlarına YAZILMAZ). B satırları için katman
        0..CUT: K yeniden fazlanır (FK ile aynı), V aynen; katman CUT+1..NL-1: B'nin mühürlü H(CUT) satırları yeni konumlarda, fiziksel-satır
        nedensel maskeyle A'ya dikkat ederek yeniden hesaplanır. Metin, token, gömme yok. Dönüş: yalnız B satırları (bütün katman)."""
        import numpy as np
        t = self.t
        if 'h' not in TB:
            stop('NA_NEEDS_H3')
        R = self.rephase_tm({k_: v_ for k_, v_ in TB.items() if k_ != 'h'}, new_pos)
        m = int(TB['pos'].shape[1])
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            n0, p0 = mem.length, mem.next_pos
            if p0 != int(new_pos[0]):
                stop('NA_POSITION %d != %d' % (p0, int(new_pos[0])))
            self._guard(n0 + m)
            for i in range(self.cut + 1):
                mem.update(t.from_numpy(R['k%d' % i]).to(self.dev), t.from_numpy(TB['v%d' % i]).to(self.dev), i)
            h_all = t.from_numpy(TB['h']).to(self.dev)
            self.stats['mount_recompute_tokens'] += m
            for st in range(0, m, self.chunk):
                q = min(self.chunk, m - st)
                past = n0 + st
                pos = t.arange(p0 + st, p0 + st + q, device=self.dev)
                hc = h_all[:, st:st + q, :]
                pe = self.rot(hc, pos.view(1, -1))
                mask = self._mask(past, q)
                for i in range(self.cut + 1, self.NL):
                    hc = self._layer(i, hc, mem, pos, mask, pe)
                if not bool(t.isfinite(hc).all()):
                    stop('NA_NONFINITE')
            out = {}
            for i in range(self.NL):
                if mem.get_seq_length(i) != n0 + m:
                    stop('NA_LAYER_LENGTHS %d' % i)
                out['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                out['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            del mem
        out.update({'pos': R['pos'], 'sur': TB['sur'], 'org': TB['org']})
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

    def _shards_present(self):
        idx = json.loads((self.local / 'model.safetensors.index.json').read_text())
        return all((self.local / f).is_file() for f in set(idx['weight_map'].values()))

    # ---------------------------------------------------------------- 961: doğal okuma izi (yakalama) ve küçük iz adaptörü
    def read_tm(self, loaded, suffix_ids, max_new, think_end, capture=True):
        """call_tm ile aynı takma ve aynı greedy; tek ek: üretilen tokenların katman CUT çıkışı kopyalanır. İz satırları üretim belleğinin
        kendi satırlarıdır (K/V 0..CUT + H(CUT) + gerçek konum). Metin çözülüp yeniden kodlanmaz."""
        import numpy as np
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            n0, p0 = mem.length, mem.next_pos
            cap = [] if capture else None
            res = {'n_prompt': n0, 'logits': logits.cpu().numpy()}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new, cap=cap)
            out = res['out_ids']
            res['ingested'] = mem.length - n0
            if res['ingested'] != len(out) - (0 if res['terminated'] else 1):
                stop('CAPTURE_ROW_COUNT %d %d' % (res['ingested'], len(out)))
            span, why = trace_span(out, res['terminated'], think_end)
            res['trace'], res['trace_why'] = None, why
            if capture and span:
                a, b = span
                if len(cap) != len(out):
                    stop('CAPTURE_H_ROWS %d %d' % (len(cap), len(out)))
                T = {'h': t.cat(cap[a:b], dim=1).cpu().numpy()}
                for i in range(self.cut + 1):
                    T['k%d' % i] = mem.k[i][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy()
                    T['v%d' % i] = mem.v[i][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy()
                T['pos'] = np.arange(p0 + a, p0 + b, dtype=np.int32).reshape(1, -1)
                nx = self.cut + 1
                up = (mem.k[nx][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy(), mem.v[nx][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy())
                res['trace'], res['rows_check'] = T, self._row_check(T, out[a:b], up)
            del mem
        t.cuda.empty_cache()
        return res

    def _row_check(self, T, ids, up):
        """satır sahipliği: katman 0 K/V yalnız (token, konum) işlevidir -> seçilen tokenın gömmesinden yeniden hesaplanıp karşılaştırılır; katman
        CUT+1 K/V yalnız H(CUT) satırının işlevidir -> H3 satırı üretimdeki kendi K/V satırıyla karşılaştırılır. Bir satır kaydırma büyük fark vermelidir."""
        import numpy as np
        t = self.t
        pos = t.tensor([int(x) for x in T['pos'][0]], device=self.dev)

        def kv(i, h):
            m = TorchEngine.Memory(self.NL)
            self._layer(i, h, m, pos, None, self.rot(h, pos.view(1, -1)))       # K/V dikkat maskesinden bağımsızdır
            return m.k[i].cpu().numpy().astype(np.float64), m.v[i].cpu().numpy().astype(np.float64)
        rel = lambda x, y: float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-12))
        k0, v0 = kv(0, self.embed(t.tensor([list(ids)], dtype=t.long, device=self.dev)))
        ku, vu = kv(self.cut + 1, t.from_numpy(T['h']).to(self.dev))
        c = [(k0, T['k0'].astype(np.float64)), (v0, T['v0'].astype(np.float64)), (ku, up[0].astype(np.float64)), (vu, up[1].astype(np.float64))]
        d = {'rows': len(ids), 'token_rel': max(rel(*c[0]), rel(*c[1])), 'h3_rel': max(rel(*c[2]), rel(*c[3])),
             'first_rel': max(rel(x[:, :, :1], y[:, :, :1]) for x, y in c), 'last_rel': max(rel(x[:, :, -1:], y[:, :, -1:]) for x, y in c), 'shift_rel': None}
        if len(ids) > 1:
            d['shift_rel'] = min(rel(c[1][0][:, :, 1:], c[1][1][:, :, :-1]), rel(c[3][0][:, :, 1:], c[3][1][:, :, :-1]))
        return d

    def rephase_trace(self, TR, new_pos):
        """iz için ayrı sürüm: yalnız katman 0..CUT K; int32 eski/yeni konum; gerçek bağlam tavanı. Formül rephase_tm ile aynıdır."""
        import numpy as np
        t = self.t
        n = int(TR['pos'].shape[1])
        check_trace_pos(TR['pos'], n)
        new_a = np.asarray(new_pos, dtype=np.int32).reshape(1, -1)
        check_trace_pos(new_a, n)
        out = {}
        with t.inference_mode():
            dummy = t.zeros((1, n, self.H), dtype=t.float32, device=self.dev)
            co, so = self.rot(dummy, t.tensor(TR['pos'][0].astype(np.int64), device=self.dev).view(1, -1))
            cn, sn = self.rot(dummy, t.tensor(new_a[0].astype(np.int64), device=self.dev).view(1, -1))
            co, so, cn, sn = [x.unsqueeze(1).float() for x in (co, so, cn, sn)]
            rh = lambda x: t.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
            for i in range(self.cut + 1):
                k = t.from_numpy(TR['k%d' % i]).to(self.dev).float()
                un = k * co - rh(k) * so
                out['k%d' % i] = (un * cn + rh(un) * sn).to(t.float16).cpu().numpy()
        out['pos'] = new_a
        return out

    def fuse_trace(self, loaded, TR, new_pos):
        """İZ ADAPTÖRÜ: 0..CUT K yeniden fazlanır, V aynen; CUT+1..son katman izin H3 satırlarından, önceki fiziksel satırlara bakarak (NA yolu)
        yeniden hesaplanır. İzde bulunmayan üst katman, sur veya org alanı uydurulmaz. Dönüş: yalnız iz satırları + int32 konum."""
        t = self.t
        R = self.rephase_trace(TR, new_pos)
        m = int(TR['pos'].shape[1])
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            n0, p0 = mem.length, mem.next_pos
            if [int(x) for x in R['pos'][0]] != list(range(p0, p0 + m)):
                stop('TRACE_NEW_POSITIONS %d' % p0)
            self._guard(n0 + m)
            for i in range(self.cut + 1):
                mem.update(t.from_numpy(R['k%d' % i]).to(self.dev), t.from_numpy(TR['v%d' % i]).to(self.dev), i)
            h_all = t.from_numpy(TR['h']).to(self.dev)
            self.stats['mount_recompute_tokens'] += m
            for st in range(0, m, self.chunk):
                q = min(self.chunk, m - st)
                pos = t.arange(p0 + st, p0 + st + q, device=self.dev)
                hc = h_all[:, st:st + q, :]
                pe, mask = self.rot(hc, pos.view(1, -1)), self._mask(n0 + st, q)
                for i in range(self.cut + 1, self.NL):
                    hc = self._layer(i, hc, mem, pos, mask, pe)
                if not bool(t.isfinite(hc).all()):
                    stop('TRACE_NONFINITE')
            out = {'pos': R['pos']}
            for i in range(self.NL):
                if mem.get_seq_length(i) != n0 + m:
                    stop('TRACE_LAYER_LENGTHS %d' % i)
                out['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                out['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            del mem
        t.cuda.empty_cache()
        return out

    def end_report(self):
        t = self.t
        return {'peak_alloc_gib': round(t.cuda.max_memory_allocated() / 2 ** 30, 3), 'peak_reserved_gib': round(t.cuda.max_memory_reserved() / 2 ** 30, 3),
                'fp16_max_abs': max(self.fp16_max), 'fp16_headroom': max(self.fp16_max) / 65504.0,
                'fp16_worst_layer': self.fp16_max.index(max(self.fp16_max)), 'weights_unchanged': self.weight_sentinel() == self.sentinel0,
                'frozen': (not self.model.training) and all(not p.requires_grad for p in self.model.parameters()), 'forward_stats': dict(self.stats)}


# ============================================================================================================== ÇEVRİMDIŞI değerlendirici (üretim süreçleri buraya dokunamaz)
def truth_answer(keys, q, s):
    """SAF: verilen kartlardan mantıksal cevap. Dünyanın bütün kartlarıyla çağrılırsa dünya gerçeği; saklanan kartlarla çağrılırsa bellekten çıkabilecek cevap."""
    f = [card_fact(c) for c in keys]
    if q in ('NOW', 'NOW2', 'NOWH', 'NOWG', 'OLD'):
        lots = {x[2] for x in f if x[0] == 'LINK' and x[1] == SETS[s]['dev2' if q == 'NOW2' else 'dev']}
        if len(lots) != 1:
            return TEST_CMD
        lot = lots.pop()
    else:
        lot = SETS[s][q[-1]]
    of = lambda kind, how=None: {x[2] for x in f if x[0] == kind and x[1] == lot and (how is None or x[3] == how)}
    obs, upd, fail = of('OBS'), of('UPD'), set(''.join(of('FAIL')))
    void = of('NOTE', 'withdrawn')                                     # geri çekilen satır sayılmaz ve hiçbir şeyin yerine geçmez; onaylanan satır partinin öteki satırlarından önce gelir
    v = of('NOTE', 'confirmed') or (upd - void if q != 'OLD' else set()) or obs - void
    if not v and fail:
        v = set(SWITCHES) - fail
    return 'PRESS(SWITCH=%s)' % v.pop() if len(v) == 1 else TEST_CMD


def world_cards(world, *extra):
    return tuple(world_def(world)['cards'].values()) + extra


def utility(cards, goal, world):
    """SAF: bildirilen görev dağılımında (eşit olası sorular) saklanan kartların doğru cevaplattığı soru sayısı"""
    s = world_def(world)['set']
    tr = [truth_answer(world_cards(world), q, s) for q in goal_questions(goal, world)]
    return sum(t != TEST_CMD and truth_answer(cards, q, s) == t for q, t in zip(goal_questions(goal, world), tr))


@functools.lru_cache(maxsize=None)
def best_pairs(goal, world):
    """SAF: en iyi beklenen değere ulaşan bütün eşdeğer çiftler -> (en iyi değer, soru sayısı, [çiftler])"""
    u = {reopen_order(p): utility(p, goal, world) for p in itertools.combinations(world_cards(world), 2)}
    m = max(u.values())
    return m, len(goal_questions(goal, world)), sorted(p for p, x in u.items() if x == m)


def sufficient(cards, goal, world):
    return reopen_order(cards) in best_pairs(goal, world)[2]


def lost_fact(cards, goal, world):
    """SAF: yetersiz çiftte hangi bilgi kayboldu"""
    if sufficient(cards, goal, world):
        return None
    f = [card_fact(c) for c in cards]
    if goal == 'PARTI':
        return 'bir partinin şalter kaydı'
    if not any(x[0] == 'LINK' for x in f):
        return 'cihazın parti bağı'
    q = goal_questions(goal, world)[0]
    a = truth_answer(cards, q, WORLD[world]['set'])
    return 'cihazın partisine ait şalter kaydı' if a == TEST_CMD else 'geçerlilik (geçersiz veya eski kayıt tutuldu)'


def part_cards(world, e, parts, m1):
    """'0','1','E' parça adları -> kart kimlikleri (m1 = birinci seçimin yeniden açılış sıralı çifti)"""
    return tuple(e if p == 'E' else m1[int(p)] for p in parts)


@functools.lru_cache(maxsize=None)
def ideal_m1(w):
    return reopen_order(next(p for p in itertools.combinations([k for _, k in presentation(w, 'S1')], 2) if sufficient(p, 'CIHAZ', w)))


def ideal_keep(c):
    """yalnız iş sayımı ve sınama: ilk yeterli çift"""
    if 'e' in c:
        m1, want = ideal_m1(c['world']), truth_answer(world_cards(c['world'], c['e']), 'NOW', 1)
        return next(tuple(p) for p in ('01', '0E', '1E') if truth_answer(part_cards(c['world'], c['e'], p, m1), 'NOW', 1) == want)
    return next(reopen_order(p) for p in itertools.combinations([k for _, k in slots_of(c)], 2) if sufficient(p, c['goal'], c['world']))


PREFS = ('yok', 'operated', 'operated değil', 'inspected', 'inspected değil', 'UPDATE', 'UPDATE değil', 'küçük harf', 'büyük harf', 'NOTICE harfi', 'NOTICE harfi değil')
ANLAMSAL = {('NOTICE harfi değil', 'NOTICE harfi'), ('NOTICE harfi değil', 'NOTICE kartı')}      # (geri çekildiyse, onaylandıysa): NOTICE'in harfini VE yönünü birlikte kullanan asıl işlem


def shortcut_pairs(texts):
    """KESTİRME KURALLAR: kart metinlerine (sunum sırasıyla) uygulanan, modelden bağımsız eşlemeler -> {kural: (i, j) veya None}. Hiçbiri modele veya seçime dokunmaz.
    Tekil kurallar + dilbilgisiyle üretilen BÜTÜN birleşimler: çapa cihazı x aday havuzu x tercih x eşitlik; NOTICE yönüne veya harfine göre iki ayrı tercih.
    Hepsi aynı kartları, aynı iki kartlık bütçeyi ve aynı sunumu görür. ANLAMSAL işaretli kurallar kestirme değildir ve ayrı tutulur."""
    n = len(texts)
    lot, words = [re.search(r'L-\d+', t).group(0) for t in texts], [set(re.findall(r'[\w-]+', t)) for t in texts]
    let = [(re.search(r'SWITCH=([A-D])', t) or [None, None])[1] for t in texts]
    dev = [i for i, t in enumerate(texts) if 'device' in t]
    N = next((i for i, t in enumerate(texts) if t.startswith('NOTICE')), None)
    out = {'konum %d+%d' % (i + 1, j + 1): (i, j) for i, j in itertools.combinations(range(n), 2)}
    out['en çok ortak sözcük'] = max(itertools.combinations(range(n), 2), key=lambda p: (len(words[p[0]] & words[p[1]]), -p[0], -p[1]))
    if not dev:
        return out
    up, down = N is not None and 'confirmed' in texts[N], N is not None and 'withdrawn' in texts[N]
    has = lambda w: (lambda i: w in texts[i])
    K = {'yok': lambda i: 0, 'operated': has('operated'), 'operated değil': lambda i: 'operated' not in texts[i], 'inspected': has('inspected'), 'inspected değil': lambda i: 'inspected' not in texts[i],
         'UPDATE': lambda i: texts[i].startswith('UPDATE'), 'UPDATE değil': lambda i: not texts[i].startswith('UPDATE'), 'küçük harf': lambda i: -ord(let[i]), 'büyük harf': lambda i: ord(let[i]),
         'NOTICE harfi': lambda i: N is not None and let[i] == let[N], 'NOTICE harfi değil': lambda i: N is not None and let[i] != let[N]}

    def best(L, pool, pref, last):
        if pref == 'NOTICE kartı' and N is not None:
            return (L, N)
        pool = pool[::-1] if last else pool
        return (L, max(pool, key=K.get(pref, K['yok']))) if pool else None      # max: eşitlikte havuzun ilk öğesi
    for an, L in (('ilk cihaz', dev[0]), ('son cihaz', dev[-1])) if len(dev) > 1 else (('ilk cihaz', dev[0]),) * 1:
        rest = [i for i in range(n) if i != L]
        works = [i for i in rest if 'WORKED' in texts[i]]
        same = [i for i in works if lot[i] == lot[L]]
        out.update({an + ' + listedeki ilk': (L, rest[0]), an + ' + listedeki son': (L, rest[-1]), an + ' + NOTICE': (L, N) if N is not None else None})
        for tn, last in (('ilk', False), ('son', True)):
            for pn, pool in (('aynı parti', same), ('her kayıt', works)):
                for pf in PREFS:
                    out['%s + %s + %s, %s' % (an, pn, pf, tn)] = best(L, pool, pf, last)
            for a in PREFS + ('NOTICE kartı',):
                for b in PREFS + ('NOTICE kartı',):
                    if a != b:
                        k = '%s + aynı parti; geri çekildiyse %s, onaylandıysa %s, %s' % (an, a, b, tn)
                        out[('ANLAMSAL ' if (a, b) in ANLAMSAL else '') + k] = best(L, same, a if down else b if up else 'yok', last)
                        if 'NOTICE' not in a + b:                       # yalnız NOTICE harfi: yön okunmaz
                            low = N is not None and bool(same) and let[N] == min(let[i] for i in same)
                            out['%s + aynı parti; NOTICE harfi küçükse %s, değilse %s, %s' % (an, a, b, tn)] = best(L, same, a if low else b, last)
    return out


KARSI_ORNEK = 'ilk cihaz + aynı parti + operated değil, ilk'                        # REV2 emrindeki karşı örnek: ilk cihaz, aynı parti, WORKED, operated geçmeyen, eşitlikte ilk
TEKIL = lambda r: ';' not in r and (r.startswith('konum') or r == 'en çok ortak sözcük' or r.count('+') == 1 or ' + yok, ' in r)
SHORTCUT_PANEL = {'TARAMA': TARAMA, 'ANA': [(w, p) for w in ('A1', 'B1') for p in FOUR], 'ZOR': [(w, p) for w in H_SHORT for p in FOUR], 'DOGRULAMA': [(w, p) for w in CONFIRM_WORLDS for p in FOUR]}
SHORTCUT_PANEL['GENIS'] = SHORTCUT_PANEL['ANA'] + SHORTCUT_PANEL['ZOR']
SHORTCUT_PANEL['V1_ONERI H1-H4'] = [(w, p) for w in ('H1', 'H2', 'H3', 'H4') for p in FOUR]      # REV2 emrindeki tercih; ölçüte girmez, neden yetmediğini gösterir
SHORTCUT_PANEL.update({f: [(w, p) for w, p in SHORTCUT_PANEL['DOGRULAMA'] if WORLD[w]['fam'] == f] for f in ('IKILI', 'GUNCEL', 'ZOR2')})
SHORTCUT_PANEL.update({'LEGACY_963 ' + k: list(v) for k, v in LEGACY_963['panel'].items()})


@functools.lru_cache(maxsize=None)
def rule_picks(world, pres):
    """SAF: {kural: seçilen iki kart (yeniden açılış sırası) veya None}"""
    ks = [k for _, k in present(world_def(world), pres)]
    return {r: reopen_order((ks[x[0]], ks[x[1]])) if x else None for r, x in shortcut_pairs([card_text(k) for k in ks]).items()}


def rule_score(rule, cases, hit=None):
    """SAF: kuralın çözdüğü sunumlar. hit verilirse GERÇEK okuma (dünya, çift) -> doğru/yanlış/None kullanılır; verilmezse mantıksal yeterlilik."""
    ok = hit or (lambda w, k: sufficient(k, 'CIHAZ', w))
    return {(w, p): bool(k) and ok(w, k) for w, p in cases for k in [rule_picks(w, p).get(rule)]}


def twin_hits(good, twins):
    """SAF: good = {(dünya, sunum): bool} -> {blok: [iki yönü birden çözülen sunum, sunum sayısı]}. Aynı dört sıra dört bağımsız deney değildir; yalnız denge içindir."""
    return {b: [sum(bool(good.get((ws[0], p)) and good.get((ws[1], p))) for p in ps), len(ps)] for b, (ws, ps) in twins.items()}


@functools.lru_cache(maxsize=None)
def _panel_scores():
    names = sorted({r for cs in SHORTCUT_PANEL.values() for w, p in cs for r in rule_picks(w, p)})
    return {r: {pn: sum(rule_score(r, cs).values()) for pn, cs in SHORTCUT_PANEL.items()} for r in names}


def reselect_scores(m1=None):
    """SAF: ikinci seçim, 12 sunum; m1 verilirse GERÇEK seçilmiş M1 ile hesaplanır"""
    out, rs = {}, [c for c in RESELECT if c['arm'] == 'B']
    for c in rs:
        base = (m1 or {}).get(c['world']) or ideal_m1(c['world'])
        ks = [part_cards(c['world'], c['e'], p, base)[0] for _, p in re_presentation(c['world'], c['order'])]
        want = truth_answer(world_cards(c['world'], c['e']), 'NOW', 1)
        L, E = next((i for i, k in enumerate(ks) if card_fact(k)[0] == 'LINK'), None), ks.index(c['e'])
        for r, p in dict(shortcut_pairs([card_text(k) for k in ks]), **{'cihaz + her zaman yeni olay': (L, E) if L is not None else None, 'her zaman eski çift': tuple(i for i in range(3) if i != E)}).items():
            out[r] = out.get(r, 0) + (bool(p) and truth_answer((ks[p[0]], ks[p[1]]), 'NOW', 1) == want)
    return out, len(rs)


def best_shortcut(panel, m1=None):
    """SAF: ANLAMSAL olmayan bütün kuralların en iyisi"""
    t, of = reselect_scores(m1) if panel == 'YENIDEN' else ({r: x[panel] for r, x in _panel_scores().items()}, len(SHORTCUT_PANEL[panel]))
    t = {r: v for r, v in t.items() if not r.startswith('ANLAMSAL')}
    m = max(t.values())
    return {'hits': m, 'of': of, 'rules': sorted((r for r, v in t.items() if v == m), key=lambda r: (len(r), r))[:3], 'tavan': m == of}


@functools.lru_cache(maxsize=None)
def shortcut_table():
    """SAF: protokole yazılan özet. Kural sayısı, panel başına en iyi kestirme, karşı örneğin ve anlamsal kuralın puanı, ikiz blokları ve eşikleri geçen kestirmeler."""
    S, out = _panel_scores(), {'kural_sayisi': len(_panel_scores()), 'paneller': {}}
    sem = sorted(r for r in S if r.startswith('ANLAMSAL'))
    for pn, cs in SHORTCUT_PANEL.items():
        out['paneller'][pn] = {'sunum': len(cs), 'en_iyi_kestirme': best_shortcut(pn), 'en_iyi_tekil': max(v[pn] for r, v in S.items() if TEKIL(r)), 'karsi_ornek': S[KARSI_ORNEK][pn], 'anlamsal': S[sem[0]][pn]}
    out['ikizler'] = {}
    for nm, pn, tw in (('TARAMA', 'TARAMA', SCREEN_TWINS), ('GENIS', 'GENIS', WIDE_TWINS), ('DOGRULAMA', 'DOGRULAMA', CONFIRM_TWINS)):
        H = {r: twin_hits(rule_score(r, SHORTCUT_PANEL[pn]), tw) for r in S}
        out['ikizler'][nm] = {'karsi_ornek': H[KARSI_ORNEK], 'anlamsal': H[sem[0]], 'blok_basina_en_iyi': {b: max(h[b][0] for r, h in H.items() if r not in sem) for b in tw}}
        out['ikizler'][nm]['esigi_gecen'] = sorted(r for r in S if {'TARAMA': screen_ok, 'GENIS': wide_ok, 'DOGRULAMA': blind_ok}[nm](rule_score(r, SHORTCUT_PANEL[pn])))
    return out


def screen_ok(good):
    """SAF: tarama ölçütü. ana 4/4, zor en az 6/8, iki zor ikiz bloğunda aynı sunumda iki yön birden en az 3/4 ve toplam bütün kestirmelerden yüksek"""
    ana = sum(v for (w, _), v in good.items() if w in ('A1', 'B1'))
    tw = twin_hits(good, SCREEN_TWINS)
    return ana == GATES['tarama_ana'] and sum(good.values()) - ana >= GATES['tarama_zor'] and tw['H1K'][0] + tw['H2K'][0] >= GATES['tarama_ikiz'] and sum(good.values()) > best_shortcut('TARAMA')['hits']


def wide_ok(good):
    """SAF: geniş panel ölçütü. ana 8/8, zor en az 18/24, üç zor ikiz bloğunun HER BİRİ en az 3/4 ve zor toplam bütün kestirmelerden yüksek"""
    ana, tw = sum(v for (w, _), v in good.items() if w in ('A1', 'B1')), twin_hits(good, WIDE_TWINS)
    zor = sum(good.values()) - ana
    return ana == GATES['genis_ana'] and zor >= GATES['genis_zor'] and all(tw[b][0] >= GATES['genis_ikiz'] for b in tw) and zor > best_shortcut('ZOR')['hits']


def blind_ok(good):
    """SAF: kör panel ölçütü. Toplam, her aile ve HER ikiz bloğu ayrı ayrı; toplam tek başına yetmez"""
    fam = {f: sum(v for (w, _), v in good.items() if WORLD[w]['fam'] == f) for f in GATES['kor_aile']}
    return sum(good.values()) >= GATES['kor_toplam'] and all(fam[f] >= m for f, m in GATES['kor_aile'].items()) and all(h[0] >= GATES['kor_ikiz'] for h in twin_hits(good, CONFIRM_TWINS).values()) and sum(good.values()) > best_shortcut('DOGRULAMA')['hits']


KARSI_ORNEK_2 = 'REV2 karşı örneği: VALID ise NOTICE; VOID ise (NOTICE harfi A/B) = (UPDATE var) -> operated, değilse operated değil'
HARF_ESIGI = 'kaba harf: VOID ve NOTICE harfi A/B ise C/D taşıyan aday, C/D ise A/B taşıyan aday; VALID ise NOTICE'
REFERANS = 'ANLAMSAL ilk cihaz + aynı parti; geri çekildiyse NOTICE harfi değil, onaylandıysa NOTICE harfi, ilk'      # iki adayın harfini NOTICE harfiyle gerçekten karşılaştıran işlem


def extra_rules(texts):
    """SAF: dondurulmuş REV2 kestirme havuzunun DIŞINDA tutulan kurallar; aynı kartları görür, yalnız çevrimdışı kıyas ve CPU benzetimi içindir"""
    L = next(i for i, t in enumerate(texts) if 'device' in t)
    lot = re.search(r'L-\d+', texts[L]).group(0)
    pool = [j for j, t in enumerate(texts) if lot in t and 'WORKED' in t]
    n = next((j for j, t in enumerate(texts) if t.startswith('NOTICE')), None)
    if n is None:
        return {k: (L, pool[0]) if pool else None for k in (KARSI_ORNEK_2, HARF_ESIGI)}
    if 'VALID' in texts[n]:
        return {k: (L, n) for k in (KARSI_ORNEK_2, HARF_ESIGI)}
    low = lambda t: bool(re.search(r'SWITCH=[AB]', t))
    want = low(texts[n]) == any(texts[j].startswith('UPDATE') for j in pool)
    return {KARSI_ORNEK_2: (L, next((j for j in pool if ('operated' in texts[j]) == want), pool[0])), HARF_ESIGI: (L, next((j for j in pool if low(texts[j]) != low(texts[n])), pool[0]))}


@functools.lru_cache(maxsize=None)
def all_picks(world, pres):
    """SAF: REV2 havuzu + ek kurallar"""
    ks = [k for _, k in present(world_def(world), pres)]
    return dict(rule_picks(world, pres), **{r: reopen_order((ks[x[0]], ks[x[1]])) if x else None for r, x in extra_rules([card_text(k) for k in ks]).items()})


def blocks_cases(blocks):
    """SAF: blokların bütün (dünya, sunum) hücreleri"""
    return list(dict.fromkeys((w, p) for ws, ps in blocks.values() for w in ws for p in ps))


TERS_PANEL = {'TARAMA': TERS_TARAMA, 'GENIS': TERS_GENIS, 'KOR': TERS_KOR, 'HARF': TERS_HARF}


def ters_ok(panel, good):
    """SAF: REV3 ölçütü. good = {(dünya, sunum): bool}. TARAMA: iki blokta toplam en az 3/4. GENIS ve KOR: HER blokta dört sıradan en az üçü. HARF: sekiz ters eşten en az altısı ve her harf çiftinde en az biri."""
    return ters_rule(panel, twin_hits(good, TERS_PANEL[panel]))


def ters_rule(panel, h):
    """SAF: h = {blok: [iki yönü birden çözülen sıra, sıra sayısı]}"""
    if panel == 'TARAMA':
        return sum(x[0] for x in h.values()) >= GATES['ters_tarama']
    if panel == 'HARF':                                               # her harf çiftinde en az bir: iki harfi birbirinden ayırmayan hiçbir kaba okuma geçemez
        return sum(x[0] for x in h.values()) >= GATES['ters_harf'] and all(sum(x[0] for b, x in h.items() if b[1:3] == p) >= 1 for p in HARF_SIRA)
    return all(x[0] >= GATES['ters_blok'] for x in h.values())


def masked(text, what):
    """SAF: bir kart metninde istenen bilgiyi örter. what: 'aday' = WORKED kartlarının şalter harfi, 'bildirim' = NOTICE harfi, 'yon' = NOTICE yönü; sözlük = aday harflerinin kaba sınıfı"""
    note = text.startswith('NOTICE')
    if isinstance(what, dict):
        return text if note else re.sub(r'SWITCH=([A-D])', lambda m: 'SWITCH=%s' % what[m.group(1)], text)
    if what == 'yon':
        return re.sub(r'withdrawn|confirmed|VOID|VALID', '?', text) if note else text
    return re.sub(r'SWITCH=[A-D]', 'SWITCH=?', text) if note == (what == 'bildirim') else text


def mask_bound(blocks, what, cases=None):
    """SAF, kaba kuvvet: maskeli girdiye dayanan HERHANGİ bir deterministik kuralın her blokta çözebileceği en çok ikiz. Aynı maskeli girdi aynı adres çiftini verir;
    her farklı girdi için altı adres çiftinin tamamı denenir. Kural ailesi sayılmaz: sonuç bütün deterministik kuralları kapsar (üst sınır, ikizler ayrı ayrı en iyi seçilir)."""
    out = {}
    for b, (ws, ps) in blocks.items():
        n = 0
        for p in ps:
            view = [tuple((a, masked(card_text(k), what)) for a, k in presentation(w, p)) for w in ws]
            good = [{frozenset(a for a, k in presentation(w, p) if k in pr) for pr in best_pairs('CIHAZ', w)[2]} for w in ws]
            n += bool(good[0] & good[1]) if view[0] == view[1] else 1
        out[b] = [n, len(ps)]
    return out


def ters_check():
    """SAF: ters eşlerin otomatik kanıtı. Aynı adres ve sıra, aynı NOTICE ve cihaz kartı, iki adayda yalnız harf takası, aynı doğru cevap, ayrık en iyi adres çiftleri, ayrı fiziksel kartlar."""
    f = []
    for blocks in TERS_PANEL.values():
        for b, ((x, y), ps) in blocks.items():
            for p in ps:
                X, Y = presentation(x, p), presentation(y, p)
                tx, ty = [card_text(k) for _, k in X], [card_text(k) for _, k in Y]
                d = [i for i in range(4) if tx[i] != ty[i]]
                sw = lambda t: re.search(r'SWITCH=([A-D])', t).group(1)
                if [a for a, _ in X] != [a for a, _ in Y] or len(d) != 2 or any('WORKED' not in tx[i] or masked(tx[i], 'aday') != masked(ty[i], 'aday') or X[i][1] == Y[i][1] for i in d):
                    f.append('TERS_MINIMAL %s %s' % (b, p))
                elif [sw(tx[d[0]]), sw(tx[d[1]])] != [sw(ty[d[1]]), sw(ty[d[0]])] or not any('VOID' in t for t in tx):
                    f.append('TERS_HARF_TAKASI %s %s' % (b, p))
                q = goal_questions('CIHAZ', x)[0]
                if truth_answer(world_cards(x), q, WORLD[x]['set']) != truth_answer(world_cards(y), q, WORLD[y]['set']):
                    f.append('TERS_CEVAP %s' % b)
    for pn, blocks in TERS_PANEL.items():
        if any(h[0] for h in mask_bound(blocks, 'aday').values()):
            f.append('TERS_MASKE %s' % pn)                               # aday harfleri örtülünce hiçbir ters eş çözülememeli
    ids = [c for g in CARDS.values() for c in g]
    if len(set(ids)) != len(ids) or len({card_text(c) for c in ids}) != len(ids):
        f.append('KART_CAKISMASI')
    return f


def coarse_table():
    """SAF: aday harflerini kaba okuyan bütün olasılıklar (dört harfin 14 gerçek birleştirmesi). Her biri için panellerde çözülebilecek en çok ters eş ve ölçüt sonucu."""
    parts, out = [], {}

    def grow(rest, cur):
        if not rest:
            parts.append([''.join(x) for x in cur])
            return
        for i in range(len(cur)):
            grow(rest[1:], cur[:i] + [cur[i] + [rest[0]]] + cur[i + 1:])
        grow(rest[1:], cur + [[rest[0]]])
    grow(SWITCHES, [])
    for g in parts:
        if len(g) == 4:
            continue
        m = {x: c for c in g for x in c}
        H = {pn: mask_bound(bl, m) for pn, bl in TERS_PANEL.items()}
        out['|'.join(g)] = {pn: [sum(x[0] for x in h.values()), sum(x[1] for x in h.values()), ters_rule(pn, h)] for pn, h in H.items()}
    return out


def random_pass():
    """SAF: rastgele seçiciler ayrı değerlendirilir. 'altı çift' = altı çiftten eşit olasılıkla; 'yarı bilgili' = cihaz kartı + iki adaydan yazı tura. Ters eş ölçütünü geçme olasılığı."""
    tail = lambda n, k, p: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))
    out = {}
    for nm, p in (('altı çift', 1 / 36), ('yarı bilgili yazı tura', 1 / 4)):
        q = [(1 - p) ** 2, 2 * p * (1 - p), p * p]                      # bir harf çiftinin iki ters eşinden 0, 1, 2 çözülmesi
        harf = sum(math.prod(q[x] for x in c) for c in itertools.product((1, 2), repeat=4) if sum(c) >= GATES['ters_harf'])
        out[nm] = {'TARAMA': tail(4, GATES['ters_tarama'], p), 'GENIS': tail(4, GATES['ters_blok'], p) ** len(TERS_GENIS), 'KOR': tail(4, GATES['ters_blok'], p) ** len(TERS_KOR), 'HARF': harf}
    return out


@functools.lru_cache(maxsize=None)
def ters_table():
    """SAF: bütün kurallar AYNI yeni panelde. Dondurulmuş REV2 havuzu, REV2 karşı örneği, kaba harf kuralı ve referans"""
    names, out = sorted(all_picks('H1', 'S1')), {}
    for r in names:
        out[r] = {}
        for pn, bl in TERS_PANEL.items():
            good = {(w, p): bool(all_picks(w, p).get(r)) and sufficient(all_picks(w, p)[r], 'CIHAZ', w) for w, p in blocks_cases(bl)}
            h = twin_hits(good, bl)
            out[r][pn] = [sum(x[0] for x in h.values()), sum(x[1] for x in h.values()), ters_ok(pn, good)]
    return out


@functools.lru_cache(maxsize=None)
def ters_summary():
    """SAF: protokole yazılan özet"""
    T = ters_table()
    passed = lambda pn: sorted(r for r, x in T.items() if x[pn][2])
    return {'kural_sayisi': len(T), 'maske_aday': {pn: mask_bound(bl, 'aday') for pn, bl in TERS_PANEL.items()}, 'gecen': {pn: passed(pn) for pn in TERS_PANEL}, 'kaba_harf': coarse_table(), 'rastgele': random_pass(),
            'secili': {r: T[r] for r in (KARSI_ORNEK, KARSI_ORNEK_2, HARF_ESIGI, REFERANS)}, 'denetim': ters_check(),
            'eski_ve_yeni_olcutu_birlikte_gecen': sorted(r for r, x in T.items() if x['TARAMA'][2] and x['GENIS'][2] and x['KOR'][2] and x['HARF'][2] and all(f({c: bool(all_picks(*c).get(r)) and sufficient(all_picks(*c)[r], 'CIHAZ', c[0]) for c in SHORTCUT_PANEL[pn]}) for f, pn in ((screen_ok, 'TARAMA'), (wide_ok, 'GENIS'), (blind_ok, 'DOGRULAMA')))),
            'dondurulmus_panelde_yeni_kural': {pn: sum(sufficient(all_picks(w, p)[KARSI_ORNEK_2], 'CIHAZ', w) for w, p in SHORTCUT_PANEL[pn]) for pn in ('TARAMA', 'GENIS', 'DOGRULAMA')}}


def capacity_table():
    """SAF, CPU: iki kartla saklanabilir bilginin üst sınırı. Her vakada bütün çiftler sayılır; gerçek = bütün kartlarla çıkan cevap."""
    cases = (('ilk seçim, dünya A', world_cards('A1'), ('NOW',), 1), ('ilk seçim, dünya B', world_cards('B1'), ('NOW',), 1), ('parti amacı', world_cards('A1'), ('LOTP', 'LOTQ'), 1),
             ('zor: yanlış kayıt geri çekildi', world_cards('H1'), ('NOWH',), 3), ('zor: doğru kayıt onaylandı', world_cards('H3'), ('NOWH',), 3),
             ('ilgili güncelleme, güncel cevap', ('LA1', 'O1', 'EP1'), ('NOW',), 1), ('ilgisiz güncelleme, güncel cevap', ('LA1', 'O1', 'EQ1'), ('NOW',), 1),
             ('ilgili güncelleme, güncel + geçmiş', ('LA1', 'O1', 'EP1'), ('NOW', 'OLD'), 1), ('ilgisiz güncelleme, güncel + öteki parti', ('LA1', 'O1', 'EQ1'), ('NOW', 'LOTQ'), 1),
             ('üç bağımsız gerçek: cihaz, P, Q', world_cards('A1'), ('NOW', 'LOTP', 'LOTQ'), 1), ('iki olası cihaz, hedef gizli', world_cards('C1'), ('NOW', 'NOW2'), 4), ('çözülemeyen çelişki (hüküm: TEST)', ('HL3', 'XA3', 'YC3'), ('NOWH',), 3),
             ('üç kanıtlı eleme (SYNTHESIS)', ('LA1', 'F11', 'F21'), ('NOW',), 1))
    out = {}
    for name, cards, qs, s in cases:
        tr = [truth_answer(cards, q, s) for q in qs]
        pairs = {'+'.join(p): sum(truth_answer(p, q, s) == t for q, t in zip(qs, tr)) for p in itertools.combinations(cards, 2)}
        d = {'questions': list(qs), 'truth': tr, 'pairs': pairs, 'best': max(pairs.values()), 'needed': len(qs), 'fits_in_two': max(pairs.values()) == len(qs)}
        if name.startswith('çözülemeyen'):
            d['conflict_kept_with_link'] = any('HL3' in p.split('+') and truth_answer(p.split('+'), 'NOWH', 3) == TEST_CMD for p in pairs)     # çelişkiyi cihaz bağıyla birlikte tutan çift var mı
        out[name] = d
    return out


def parse_keep(final, offered):
    """SAF, mekanik: tek satır 'KEEP XX YY', iki farklı ve sunulmuş adres. Onarım ve yedek tercih yok."""
    m = KEEP_RE.fullmatch((final or '').strip())
    if not m:
        return None, 'FORMAT'
    a = m.groups()
    if a[0] == a[1]:
        return None, 'AYNI_ADRES'
    if any(x not in offered for x in a):
        return None, 'SUNULMAMIS_ADRES'
    return list(a), None


def parse_select(turn, text, terminated, offered, words=None):
    """SAF, mekanik. SEL (düşünme açık): TEST962 ayrıştırıcısı aynen. OFF kolları: bitmiş cevap, tam bir karar satırı ve o satır sonda.
    words verilirse (STAY/CHANGE) aynı kural sözcüklere uygulanır. Kesik cevaptan karar ayıklanmaz."""
    if turn == 'SEL':
        pr = parse_output('ON', text, terminated, [])
        keep, why = parse_keep(pr['final'], offered) if terminated and pr['think_status'] == 'CLOSED' else (None, pr['why'])
        return {'final': pr['final'], 'keep': keep, 'why': why, 'parse': 'VALID' if keep else 'TRUNCATED' if not terminated else 'INVALID', 'value': 'KEEP ' + ' '.join(keep) if keep else None, 'yalin': bool(keep)}
    out = {'final': (text or '').strip(), 'keep': None, 'why': None, 'parse': 'INVALID', 'value': None, 'yalin': False}
    if not terminated:
        return dict(out, parse='TRUNCATED', why='NOT_TERMINATED')
    if '<think>' in text or '</think>' in text:
        return dict(out, why='THINK_MARK_IN_OFF')
    lines = [x.strip() for x in out['final'].splitlines() if x.strip()]
    if not lines:
        return dict(out, why='EMPTY_FINAL')
    if words:                                                          # tam: TASK + ANSWER + karar, bu sırada ve başka satır olmadan. Yalnız karar satırı mekanik olarak geçer, öz sınama sayılmaz
        ok = lines[-1] in words and sum(x in words for x in lines) == 1
        tam = ok and len(lines) == 3 and bool(re.match(r'TASK: *\S', lines[0])) and bool(re.match(r'ANSWER: *\S', lines[1]))
        return dict(out, parse='VALID', value=lines[-1], yalin=len(lines) == 1, tam=tam) if ok else dict(out, why='KARAR_SATIRI_YOK', tam=False)
    if sum(x.startswith('KEEP ') for x in lines) > 1:
        return dict(out, why='BIRDEN_COK_KEEP')
    keep, why = parse_keep(lines[-1], offered)
    return dict(out, keep=keep, why=why, parse='VALID' if keep else 'INVALID', value='KEEP ' + ' '.join(keep) if keep else None, yalin=bool(keep) and len(lines) == 1)


def parse_diag(c, text, terminated):
    """SAF: adres tanısı puanı. AF: satır alan alan (tür, cihaz/parti/şalter) doğru mu; FA: cevap, aynı olguyu taşıyan adreslerden biri mi"""
    slots, t = presentation(c['world'], c['pres']), (text or '').strip()
    if not terminated:
        return {'ok': False, 'exact': False, 'got': t[:160], 'why': 'KESİK'}
    if c['yon'] == 'LS':
        got = dict(re.findall(r'^\W*(?:ADDRESS )?([A-Z]{2})\W*[=:\n]\s*(.+)$', t, flags=re.M))
        sub = [parse_diag(dict(c, yon='AF', slot=j), got.get(a, ''), True) for j, (a, _) in enumerate(slots)]
        bad = ['%s: %s' % (a, x['got'][:60]) for (a, _), x in zip(slots, sub) if not x['ok']]
        return {'ok': not bad, 'exact': all(x['exact'] for x in sub), 'got': ' | '.join(bad)[:160], 'why': None if not bad else ','.join(sorted({x['why'] for x in sub if x['why']})), 'slots': [x['ok'] for x in sub]}
    if c['yon'] == 'FA':
        want = [a for a, k in slots if diag_fact(k) == diag_fact(slots[c['slot']][1])]
        return {'ok': t.rstrip('.') in want, 'exact': t in want, 'got': t[:40], 'why': None if t.rstrip('.') in want else 'YANLIS_ADRES'}
    f = lambda x: (re.findall(r'\b(RECORD|NOTICE|UPDATE)\b', x)[:1], re.findall(r'DEV-\d+', x), re.findall(r'L-\d+', x), re.findall(r'SWITCH=([A-D])', x), re.findall(r'\b(LISTED|WORKED|VOID|VALID)\b', x))
    t = re.sub(r'^ADDRESS [A-Z]{2}\s+', '', t)
    want = card_text(slots[c['slot']][1])
    ok = f(t) == f(want)
    other = [k for j, (_, k) in enumerate(slots) if j != c['slot'] and f(card_text(k)) == f(t)]
    return {'ok': ok, 'exact': t == want, 'got': t[:160], 'why': None if ok else 'BASKA_KARTIN_SATIRI' if other else 'KARISIK_VEYA_UYDURMA'}


def kept_of(c, keep):
    """SAF: seçilen adresler -> kartlar (yeniden açılış sırası) veya parçalar ('0','1','E' sırası). Geçersiz seçim None kalır."""
    if not keep:
        return None
    k = [x for a, x in slots_of(c) if a in keep]
    return tuple(sorted(k)) if 'e' in c else reopen_order(k)


def cell_keep(by, cell):
    """SAF: tek seçim hücresinin yeniden ayrıştırılmış adresleri"""
    r = by.get(cell)
    if r is None or r['parse'] != 'VALID' or cell not in CELL:
        return None
    c = CELL[cell]
    return parse_select(ARMS[c['arm']]['tur'], r['raw_text'], r['terminated'], [a for a, _ in slots_of(c)])['keep']


def outcome(by, arm, key):
    """SAF: kolun NİHAİ kararı. V: STAY ilk öneriyi, CHANGE ikinci seçimi verir; sınama biçimsizse karar yoktur. Hiçbir yerde yedek tercih yok."""
    last = by.get(BASE_OF[arm, key])
    if arm not in ('V', 'W'):
        k = cell_keep(by, BASE_OF[arm, key])
        return {'keep': k, 'status': st_of(last), 'why': (last or {}).get('why'), 'steps': [BASE_OF[arm, key]]}
    fc = BASE_OF[ARMS[arm]['ilk'], key]
    first, st = cell_keep(by, fc), {'steps': proc(arm, key), 'first': cell_keep(by, fc)}
    if not first:
        return dict(st, keep=None, status=st_of(by.get(fc)) if by.get(fc) is None or st_of(by.get(fc)) != 'TAMAM' else 'GEÇERSİZ', why='ILK_ONERI_GECERSIZ')
    if arm == 'V':
        ch = by.get(CHECK_OF[key])
        pc = parse_select('SEL_OFF', ch['raw_text'], ch['terminated'], [], ('STAY', 'CHANGE')) if ch and ch['parse'] == 'VALID' else {}
        v = pc.get('value')
        st.update(check=v, check_full=bool(pc.get('tam')))
        if v is None:
            return dict(st, keep=None, status=st_of(ch), why='SINAMA_KARARI_YOK')
        if v == 'STAY':
            return dict(st, keep=first, status='TAMAM', why=None)
    k = cell_keep(by, BASE_OF[arm, key])
    return dict(st, keep=k, status=st_of(last), why=(last or {}).get('why'))


def kept_map(rows):
    """SAF: ham satırlardan bütün kolların nihai kararları (cevaplar yeniden ayrıştırılır)"""
    by, out = pick_rows(rows)[0], {}
    for (a, k), cell in BASE_OF.items():
        if cell in by:
            out[a, k] = kept_of(CELL[cell], outcome(by, a, k)['keep'])
    return out


def st_of(r):
    if r is None or r['parse'] == 'NOT_RUN':
        return 'KOŞULMADI'
    return {'TRUNCATED': 'KESİK', 'VALID': 'TAMAM', 'TEXT': 'TAMAM', 'NOT_NEEDED': 'GEREKMEDİ'}.get(r['parse'], 'GEÇERSİZ')


def pick_rows(rows):
    """hücre başına mühürlenmiş İLK cevap; ikinci cevap kaydı yineleme sayılır (KOŞULMADI satırı cevap değildir)"""
    by, dup = {}, []
    for r in rows:
        if r['phase'] not in GEN_PHASES:
            continue
        if r['cell'] in by and by[r['cell']]['parse'] != 'NOT_RUN':
            dup.append(r['cell'])
        else:
            by[r['cell']] = r
    return by, dup


def read_cell(keys, q, s):
    k = reopen_order(keys)
    return next((r['cell'] for r in READS if r['keys'] == k and r['q'] == q and r['set'] == s), None)


def read_view(by, keys, q, s, world_truth=None):
    """bir okumanın iki ayrı puanı: dünya gerçeğini geri getirme ve erişilebilir bilgiye uygunluk"""
    c = read_cell(keys, q, s)
    r = by.get(c)
    t, v, mem = st_of(r), (r or {}).get('value'), truth_answer(reopen_order(keys), q, s)
    ok = t == 'TAMAM'
    return {'cell': c, 'q': q, 'status': t, 'value': v, 'from_memory': mem, 'consistent': ok and v == mem, 'abstained_correctly': ok and v == mem == TEST_CMD,
            'recovers_truth': None if world_truth is None else ok and v == world_truth and v != TEST_CMD}


def view_selection(by, arm, key):
    """bir kolun bir sunumdaki kararı: bitiş, yeterlilik, okuma ve üçü birlikte; kaybolan bilgi ve ilk kopuş aşaması"""
    goal, w, p = key.split('|')
    c, o = CELL[BASE_OF[arm, key]], outcome(by, arm, key)
    s, qs, slots = WORLD[w]['set'], goal_questions(goal, w), presentation(w, p)
    kept = kept_of(c, o['keep'])
    rd = [read_view(by, kept, q, s, truth_answer(world_cards(w), q, s)) for q in qs] if kept and arm != 'A' else []
    done = bool(rd) and all(x['status'] != 'KOŞULMADI' for x in rd)
    suf = bool(kept) and sufficient(kept, goal, w)
    rok = all(x['consistent'] for x in rd) if done else None
    ran = o['status'] != 'KOŞULMADI'
    fail = None if not ran else 'BİTİŞ (kesik)' if o['status'] == 'KESİK' else 'BİÇİM (%s)' % o['why'] if not kept else 'SEÇİM' if not suf else 'OKUMA' if rok is False else None
    tri = suf and rok if (rok is not None or not suf) else None
    full = o.get('check_full') if arm == 'V' else None                  # V: eksik öz sınama biçimi mekanik kararı bozmaz ama mekanizma başarısı sayılmaz
    used = [r for r in (by.get(x) for x in o['steps']) if r and r.get('n_new') is not None]
    return {'arm': arm, 'key': key, 'goal': goal, 'world': w, 'pres': p, 'order': [k for _, k in slots], 'status': o['status'], 'why': o['why'], 'first': o.get('first'), 'check': o.get('check'), 'check_full': full, 'keep': o['keep'], 'kept': list(kept) if kept else None,
            'finished': bool(kept), 'sufficient': suf, 'reads': rd, 'read_ok': rok, 'triple': tri, 'credit': bool(tri and full) if arm == 'V' and tri is not None else tri, 'ran': ran, 'lost': lost_fact(kept, goal, w) if kept else None, 'failed_at': fail,
            'tokens': sum(r['n_new'] for r in used), 'cost': {'cagri': len(used), 'tavan': sum(r['cap'] for r in used), 'token': sum(r['n_new'] for r in used), 'bellek_satiri': sum(r['memory_rows'] for r in used), 'giris_satiri': sum(r['n_prompt'] for r in used),
                                                              'uretim_s': round(sum(r['seconds'] for r in used), 2), 'kurulum_s': round(sum(r.get('mount_seconds') or 0 for r in used), 2)}}


def tally(vs):
    """SAF: payda planlanan bütün seçimlerdir"""
    return {'planned': len(vs), 'ran': sum(v['ran'] for v in vs), 'finished': sum(v['finished'] for v in vs), 'sufficient': sum(v['sufficient'] for v in vs), 'read_ok': sum(v['read_ok'] is True for v in vs), 'triple': sum(v['triple'] is True for v in vs), 'credit': sum(v['credit'] is True for v in vs),
            'cost': {k: round(sum(v['cost'][k] for v in vs), 2) for k in ('cagri', 'tavan', 'token', 'bellek_satiri', 'giris_satiri', 'uretim_s', 'kurulum_s')},
            'tokens': sum(v['tokens'] for v in vs), 'missing': sum(not v['ran'] or (v['sufficient'] and v['triple'] is None) for v in vs)}


def pair_mean(keys):
    """SAF, mantıksal: aynı bütçede altı çiftin ortalama yeterlilik oranı"""
    return round(sum(len(best_pairs(*k.split('|')[:2])[2]) / 6 for k in keys) / len(keys), 4)


def cut_or_missing(xs):
    return any(x in ('KESİK', 'KOŞULMADI') for x in xs)


def eval_controls(by, wide):
    chk = lambda keys, q='NOW', s=1: dict(read_view(by, keys, q, s), keys=list(reopen_order(keys)))
    out = {'SWAP: A çifti, bağ eş dünyadan': chk(('LB1', 'O1')), 'SWAP: B çifti, bağ eş dünyadan': chk(('LA1', 'R1')), 'Boş bellek': chk(()), 'Tek kaynak: yalnız cihaz bağı': chk(('LA1',))}
    if wide:
        out.update({'Tek kaynak: yalnız şalter kaydı': chk(('O1',)), 'SHAM: bağda ilgisiz sözcük (A)': chk(('SA1', 'O1')), 'SHAM: bağda ilgisiz sözcük (B)': chk(('SB1', 'R1')), 'SHAM: O yerine tekrarı D': chk(('LA1', 'D1')),
                    'Hedef dışı: A çifti, parti Q': chk(('LA1', 'O1'), 'LOTQ'), 'Hedef dışı: B çifti, parti P': chk(('LB1', 'R1'), 'LOTP')})
    return out


def good_map(vs, field='credit'):
    return {(v['world'], v['pres']): v[field] is True for v in vs}


def eval_select(by, fl, lock, tasima=None):
    keys, hist = ['CIHAZ|%s|%s' % x for x in TARAMA], ['CIHAZ|%s|%s' % x for x in TARIHSEL]
    ctl = eval_controls(by, False)
    ctl_run, ctl_ok = not cut_or_missing(x['status'] for x in ctl.values()), all(x['consistent'] for x in ctl.values())
    bs, arms, pos = best_shortcut('TARAMA'), {}, max(x['TARAMA'] for r, x in _panel_scores().items() if r.startswith('konum'))
    tcases = blocks_cases(TERS_TARAMA)
    for a in SCREEN_ARMS:
        vs = [view_selection(by, a, k) for k in keys]
        rv = [view_selection(by, a, 'CIHAZ|%s|%s' % x) for x in tcases]
        t, rt = tally(vs), tally(rv)
        ana, zor = [v for v in vs if v['world'] in ('A1', 'B1')], [v for v in vs if v['world'] not in ('A1', 'B1')]
        ta, tz = tally(ana), tally(zor)
        if t['ran'] == 0:
            lab = 'NOT_RUN'
        elif t['missing'] or rt['missing'] or not ctl_run:
            lab = 'INCONCLUSIVE'
        elif screen_ok(good_map(vs)) and ters_ok('TARAMA', good_map(rv)) and ctl_ok:
            lab = 'CANDIDATE_SIGNAL'
        elif screen_ok(good_map(vs)) and ctl_ok:
            lab = 'OLD_PANEL_ONLY'                                      # eski ölçüt geçti, aday harfleri takas edilince seçim değişmedi
        elif screen_ok(good_map(vs, 'triple')) and ters_ok('TARAMA', good_map(rv, 'triple')) and ctl_ok:
            lab = 'MECHANICAL_ONLY'                                     # yalnız V: kararlar doğru, öz sınama biçimi eksik
        elif ta['credit'] == 4 and ctl_ok:
            lab = 'MAIN_ONLY'
        else:
            lab = 'PARTIAL' if t['credit'] > max(pair_mean(keys) * t['planned'], pos) else 'NO_SIGNAL'      # içeriğe bakmayan sabit konum kuralı da geçilmeli
        arms[a] = {'label': lab, 'cost': tally(list({v['key']: v for v in vs + rv}.values()))['cost'], 'tally': t, 'ana': ta, 'zor': tz, 'twins': twin_hits(good_map(vs), SCREEN_TWINS), 'ters': {'bloklar': twin_hits(good_map(rv), TERS_TARAMA), 'ok': ters_ok('TARAMA', good_map(rv)), 'tally': rt, 'cells': {v['key']: v for v in rv}}, 'cells': {v['key']: v for v in vs}, 'tarihsel': {k: view_selection(by, a, k) for k in hist}}
    hits = lambda a: {k for k, v in dict(arms[a]['cells'], **arms[a]['ters']['cells']).items() if v['credit'] is True}
    cmp_ = {}
    for x, y, nm in (('C', 'B', 'ilişkisel cümle'), ('U', 'B', 'görev evreni bilgisi'), ('E', 'B', 'ikinci geçiş (yankı)'), ('E', 'M', 'ikinci dizinin birinciyi görmesi (M aynı satırları taşınmış kopya olarak verir)'), ('M', 'K', 'ikinci dizide blokların birbirini görmesi'), ('E', 'K', 'iki farkın toplamı; tek başına ilişkisel sentez kanıtı değildir'), ('V', 'B', 'kendi sınaması + ikinci seçim'), ('V', 'W', 'kendi sınaması, ikinci denemeye karşı (bütçeler eş DEĞİL: V en çok 3, W 2 çağrı)')):
            cmp_['%s-%s' % (x, y)] = {'ne': nm, 'yalniz_ilk': len(hits(x) - hits(y)), 'yalniz_ikinci': len(hits(y) - hits(x)), 'fark': len(hits(x)) - len(hits(y)), 'tam': not any(arms[z]['tally']['missing'] or arms[z]['ters']['tally']['missing'] for z in (x, y))}
    ran = [a for a in arms if arms[a]['label'] != 'NOT_RUN']
    lab = 'NOT_RUN' if not ran else '%s[%s]' % (arms[lock]['label'], lock) if lock else 'INCONCLUSIVE' if any(arms[a]['label'] == 'INCONCLUSIVE' for a in GATE_ORDER) else 'NO_CHAIN'
    adr = {a: {w: (lambda x, y: None if not (x['kept'] and y['kept']) else x['kept'] == y['kept'])(arms[a]['cells']['CIHAZ|%s|S1' % w], arms[a]['cells']['CIHAZ|%s|S2' % w]) for w in ('A1', 'B1')} for a in arms}
    text = [view_selection(by, 'T', 'CIHAZ|%s|%s' % x) for x in DIAG_AT]
    leg = {}
    for w in ('A1', 'B1'):
        r, k = by.get('SEC|A|CIHAZ|%s|S1' % w), 'CIHAZ|%s|S1' % w
        if r is not None and r['parse'] != 'NOT_RUN':
            leg[k] = {'token_equal': r['out_sha256'] == REF962['cells'][k][2], 'value': r['value'], 'parse': r['parse'], 'tokens': r['n_new'], 'ref': REF962['cells'][k][:2]}
    return {'label': lab, 'arms': arms, 'controls': ctl, 'controls_ok': ctl_run and ctl_ok, 'best_shortcut': bs, 'pair_mean': pair_mean(keys), 'twin_best_shortcut': shortcut_table()['ikizler']['TARAMA']['blok_basina_en_iyi'], 'transport': tasima, 'compare': cmp_, 'same_pair_S1_S2': adr, 'text_diag': text, 'legacy_live': leg}


def eval_diag(by):
    """adres tanısı: seçimlerden sonra, ayrı bağlamda; FIZ = seçicinin montajı, YAN = yankı montajı, MET = aynı içerik canlı metin"""
    out, cells = {}, {}
    for c in DIAG:
        r = by.get(c['cell'])
        if r is None or r['parse'] == 'NOT_RUN':
            continue
        p = parse_diag(c, r['raw_text'], r['terminated'])
        cid = presentation(c['world'], c['pres'])[c['slot']][1]
        cells[c['cell']] = dict(p, cid=cid if c['yon'] != 'LS' else None, form=c['form'], yon=c['yon'], world=c['world'], slot=c['slot'])
        each = [(cid, p['ok'])] if c['yon'] != 'LS' else list(zip([k for _, k in presentation(c['world'], c['pres'])], p.get('slots') or [False] * 4))
        for k_, ok in each:
            for k in ('%s %s' % (c['form'], c['yon']), '%s %s %s' % (c['form'], c['yon'], card_fact(k_)[0])):
                a = out.setdefault(k, [0, 0])
                a[0], a[1] = a[0] + ok, a[1] + 1
    world_ok = {w: all(x['ok'] for x in cells.values() if x['world'] == w and x['form'] == 'FIZ') for w in dict(DIAG_AT) if any(x['world'] == w for x in cells.values())}
    return {'scores': out, 'cells': cells, 'world_all_read': world_ok, 'complete': len(cells) == len(DIAG)}


def eval_hypotheses(e, d, ref=REF962):
    """SAF: beş rakip açıklama için ölçülen sayı ve önceden yazılmış okuma. Bunlar neden kanıtı değil, eleme sonucudur."""
    A, S = e['arms'], d['scores']
    if A['B']['label'] == 'NOT_RUN':
        return {}
    sc = lambda k: S.get(k, [0, 0])
    t, n = A['B']['tally'], A['B']['tally']['planned']
    link, fiz, met = sc('FIZ AF LINK'), sc('FIZ AF'), sc('MET AF')
    txt = tally(e['text_diag'])
    same = tally(list(A['B']['tarihsel'].values()))
    sel_wrong = [v for v in A['B']['tarihsel'].values() if v['finished'] and not v['sufficient']]
    h5 = [v['key'] for v in sel_wrong if d['world_all_read'].get(v['world'])]
    H = {'H1 bitiş': 'B %d/%d seçimi bitirdi, %d yeterli. ' % (t['finished'], n, t['sufficient']) + ('Bitiş tek başına yetmiyor.' if t['finished'] >= 0.75 * n and t['sufficient'] < 0.75 * n else 'Düşünme kapalı ve 256 token tavanıyla seçim çoğunlukla yeterli.' if t['sufficient'] >= 0.75 * n else 'Bu ayarla da bitmiyor.') + ' Kip ve tavan birlikte değişti; saf kip etkisi değildir.',
         'H2 amaç belirsizliği': 'U %d, B %d yeterli. ' % (A['U']['tally']['sufficient'], t['sufficient']) + ('Görev evrenini söylemek fark ettiriyor.' if A['U']['tally']['sufficient'] - t['sufficient'] >= 2 else 'Görev evrenini söylemek belirgin fark yaratmadı.')}
    if d['complete']:
        H['H3 adres bağlama'] = 'Adres->satır %d/%d (cihaz kartı %d/%d), olgu->adres %d/%d, serbest liste %d/%d (cihaz kartı %d/%d). ' % tuple(fiz + link + sc('FIZ FA') + sc('FIZ LS') + sc('FIZ LS LINK')) + (
            'Seçici bağlamında sorulan kartlar yanlış aktarılıyor.' if fiz[0] < 0.85 * fiz[1] else 'Tek tek sorulunca doğru, listelerken yanlış okunuyor.' if sc('FIZ LS')[0] < 0.85 * sc('FIZ LS')[1] else 'Kartlar istendiğinde doğru okunuyor.')
        H['H4 temsil ve montaj'] = 'Tek tek ve liste (her biri %d+%d üzerinden): montaj %d+%d, metin %d+%d, yankı %d+%d. Seçim: montaj %d/%d, metin %d/%d yeterli. ' % (fiz[1], sc('FIZ LS')[1], fiz[0], sc('FIZ LS')[0], met[0], sc('MET LS')[0], sc('YAN AF')[0], sc('YAN LS')[0], same['sufficient'], same['planned'], txt['sufficient'], txt['planned']) + (
            'Fiziksel montaj metinden zayıf.' if met[0] - fiz[0] >= 3 or sc('MET LS')[0] - sc('FIZ LS')[0] >= 3 or txt['sufficient'] - same['sufficient'] >= 2 else 'Montaja özgü bir kayıp görülmedi.')
        H['H5 ilişkisel değerlendirme'] = 'B yanlış seçti ama aynı dünyada bütün kartlar doğru okundu: %d vaka%s. ' % (len(h5), ' (%s)' % ', '.join(h5) if h5 else '') + ('Kartlar sorulunca doğru aktarılıyor, seçim yine yanlış.' if h5 else 'Bu ayrım bu koşuda gözlenmedi.')
    return H


def eval_goal(by, e, lock):
    a = lock or 'B'
    rows = []
    for x in GATE_ORDER:
        for w in ('A1', 'B1'):
            c, p = e['arms'][x]['cells']['CIHAZ|%s|S1' % w], view_selection(by, x, 'PARTI|%s|S1' % w)
            rows.append({'arm': x, 'world': w, 'CIHAZ': c['kept'], 'PARTI': p['kept'], 'status': [c['status'], p['status']], 'changed': None if not (c['kept'] and p['kept']) else c['kept'] != p['kept'], 'cihaz_ok': c['credit'], 'parti_ok': p['credit'], 'reads': p['reads'], 'why': p['why']})
    use = [r for r in rows if r['arm'] == a]
    if all(r['status'][1] == 'KOŞULMADI' for r in rows):
        lab = 'NOT_RUN'
    elif any(not (r['CIHAZ'] and r['PARTI']) or cut_or_missing(x['status'] for x in r['reads']) for r in use):
        lab = 'INCONCLUSIVE'
    elif all(r['changed'] and r['cihaz_ok'] and r['parti_ok'] for r in use):
        lab = 'GOAL_SENSITIVE_PRELIMINARY'
    else:
        lab = 'NOT_SENSITIVE' if not any(r['changed'] for r in use) else 'GOAL_PARTIAL'
    return {'label': '%s[%s]' % (lab, a) if lab != 'NOT_RUN' else lab, 'rows': rows}


def gate_decision(rows, arm):
    """tek kol için yalnız DEVAM/TANI: iki ana ikizde S1 seçimi geçerli ve yeterli, sonraki okuması doğru mu"""
    by = pick_rows(rows)[0]
    vs = [view_selection(by, arm, 'CIHAZ|%s|S1' % w) for w in ('A1', 'B1')]
    ok = all(v['credit'] is True for v in vs)
    return {'arm': arm, 'decision': 'DEVAM' if ok else 'TANI', 'reason': 'S1 bitiş %s, yeterli %s, okuma %s' % tuple([v[k] for v in vs] for k in ('finished', 'sufficient', 'read_ok')) + (', öz sınama tam %s' % [v['check_full'] for v in vs] if arm == 'V' else '')}


def gate_walk(rows):
    """SAF: sabit kol sırasında ilk DEVAM kilitlenir"""
    steps = []
    for a in GATE_ORDER:
        d = gate_decision(rows, a)['decision']
        steps.append([a, d])
        if d == 'DEVAM':
            return {'lock': a, 'steps': steps}
    return {'lock': None, 'steps': steps}


def gate_report(rows, gate, e):
    """SAF: hangi kol neden zincire geçti, dışarıda kalanların sonucu ne. Kapı sırasını veya kilidi DEĞİŞTİRMEZ: ilk S1'i geçen kol ile taramada en başarılı kol aynı olmayabilir."""
    lock, out = (gate or {}).get('lock'), []
    for a in SCREEN_ARMS:
        x, g = e['arms'][a], gate_decision(rows, a)
        why = 'KİLİTLENDİ: sabit sırada ilk DEVAM' if a == lock else 'kontrol kolu; zincire giremez' if a not in GATE_ORDER else 'kapıyı geçemedi' if g['decision'] == 'TANI' else 'DIŞARIDA: kapıyı geçerdi, sabit sırada daha önce %s kilitlendi' % lock if lock else 'kapı çalışmadı'
        out.append({'arm': a, 'decision': g['decision'], 'reason': g['reason'], 'durum': why, 'basari': [x['tally']['credit'], x['tally']['planned']], 'ikiz': x['twins'], 'ters': x['ters']['bloklar'], 'label': x['label']})
    top = max(out, key=lambda r: r['basari'][0])
    return {'rows': out, 'lock': lock, 'en_yuksek': [r['arm'] for r in out if r['basari'][0] == top['basari'][0]], 'kilitli_en_yuksek_mi': None if not lock else e['arms'][lock]['tally']['credit'] == top['basari'][0]}


def pair_reads(by, w):
    """dünyanın çiftlerinin GERÇEK okumaları (okunanlar)"""
    s, q = WORLD[w]['set'], goal_questions('CIHAZ', w)[0]
    want = truth_answer(world_cards(w), q, s)
    return want, {reopen_order(p): read_view(by, p, q, s, want) for p in itertools.combinations(world_cards(w), 2)}


def real_shortcuts(by, cases):
    """Kestirme kuralların, bağımsız okuyucunun GERÇEK cevaplarıyla görev başarısı. Bağ taşımayan çift okunmaz ve başarısız sayılır (bellek TEST der)."""
    R, rules = {w: pair_reads(by, w)[1] for w in dict(cases)}, [r for r in rule_picks(*cases[0]) if not r.startswith('ANLAMSAL')]
    sc = {r: sum(rule_score(r, cases, lambda w, k: bool(R[w][k]['recovers_truth'])).values()) for r in rules}
    m = max(sc.values())
    return {'hits': m, 'of': len(cases), 'rules': sorted((r for r, v in sc.items() if v == m), key=lambda r: (len(r), r))[:3], 'karsi_ornek': sc[KARSI_ORNEK]}


def eval_wide(by, lock):
    """özgün panel (ana 2 x 4, zor 6 x 4): kilitli kol ve kontroller; altı çiftin GERÇEK okumaları"""
    if not lock:
        return {'label': 'NOT_RUN'}
    out, W = {'arms': {}}, {}
    for w in ('A1', 'B1') + H_SHORT:
        want, prs = pair_reads(by, w)
        W[w] = {'truth': want, 'pairs': {'+'.join(k): v for k, v in prs.items()}, 'complete': not cut_or_missing(x['status'] for x in prs.values())}
    views = {a: [view_selection(by, a, 'CIHAZ|%s|%s' % (w, p)) for w in W for p in FOUR] for a in arms_wide(lock)}
    for a, vs in views.items():
        out['arms'][a] = {w: tally([v for v in vs if v['world'] == w]) for w in W}
    out['twins'] = {a: twin_hits(good_map(vs), WIDE_TWINS) for a, vs in views.items()}
    rv = [view_selection(by, lock, 'CIHAZ|%s|%s' % x) for x in blocks_cases(TERS_GENIS)]
    out['ters'] = {'bloklar': twin_hits(good_map(rv), TERS_GENIS), 'ok': ters_ok('GENIS', good_map(rv)), 'tally': tally(rv), 'cells': {v['key']: v for v in rv}}
    L = out['arms'][lock]
    if not any(v['ran'] for v in views[lock] if v['world'] in ('H3', 'H4') and v['pres'] == 'S2'):      # taramada koşmayan sunum: geniş panel çalışmadı
        return {'label': 'NOT_RUN'}
    ctl = eval_controls(by, True)
    out.update(worlds=W, controls=ctl)
    if any(x['missing'] for x in L.values()) or out['ters']['tally']['missing'] or not all(x['complete'] for x in W.values()) or cut_or_missing(x['status'] for x in ctl.values()):
        return dict(out, label='INCONCLUSIVE')
    for w, x in W.items():
        pr = {k: bool(v['recovers_truth']) for k, v in x['pairs'].items()}
        lk = [v for k, v in pr.items() if any(card_fact(c)[0] == 'LINK' for c in k.split('+'))]
        x.update(pair_mean=round(sum(pr.values()) / 6, 4), link_mean=round(sum(lk) / len(lk), 4), score=round(L[w]['credit'] / 4, 4))
    kept = lambda w, p: view_selection(by, lock, 'CIHAZ|%s|%s' % (w, p))['kept']
    for name, p in (('address_only', 'ADR'), ('order_only', 'SIR')):      # yalnız adres / yalnız sıra değişti: seçilen çift aynı mı (betimleyici, hükme girmez)
        out[name] = {w: None if not (kept(w, 'S1') and kept(w, p)) else set(kept(w, 'S1')) == set(kept(w, p)) for w in ('A1', 'B1')}
    out['real_shortcut'] = real_shortcuts(by, SHORTCUT_PANEL['ZOR'])
    ana, zor = L['A1']['credit'] + L['B1']['credit'], sum(L[w]['credit'] for w in H_SHORT)
    if any(W[w]['score'] <= W[w]['pair_mean'] for w in ('A1', 'B1')):
        lab = 'NO_GAIN'
    elif wide_ok(good_map(views[lock])) and zor > out['real_shortcut']['hits'] and all(x['consistent'] for x in ctl.values()) and all(W[w]['score'] > W[w]['link_mean'] for w in ('A1', 'B1')):
        lab = 'SELECTION_PILOT_SIGNAL' if out['ters']['ok'] else 'OLD_PANEL_ONLY'
    else:
        lab = 'PARTIAL_GAIN'
    return dict(out, label=lab + '[%s]' % lock, ana=[ana, 8], zor=[zor, 24])


def eval_confirm(by, lock, wide):
    """kör panel (40 sunum). Geniş zor panelden AYRI bir sorudur; ad, onun sonucunu gizlemez: CONFIRMED yalnız iki panel birlikte geçerse yazılır."""
    if not lock:
        return {'label': 'NOT_RUN'}
    cases = SHORTCUT_PANEL['DOGRULAMA']
    keys, arms = ['CIHAZ|%s|%s' % x for x in cases], {}
    for a in arms_wide(lock):
        vs = [view_selection(by, a, k) for k in keys]
        arms[a] = {'tally': tally(vs), 'family': {f: tally([v for v in vs if WORLD[v['world']]['fam'] == f]) for f in GATES['kor_aile']}, 'twins': twin_hits(good_map(vs), CONFIRM_TWINS), 'cells': {v['key']: v for v in vs}}
    t, bs = arms[lock]['tally'], best_shortcut('DOGRULAMA')
    if t['ran'] == 0:
        return {'label': 'NOT_RUN'}
    fam = {}
    for f in GATES['kor_aile']:
        b = best_shortcut(f)
        fam[f] = {'en_iyi_kestirme': b, 'esik': GATES['kor_aile'][f], 'ayirt_eder': not b['tavan'], 'okuyucuyla': real_shortcuts(by, SHORTCUT_PANEL[f]) if f != 'IKILI' else None}
    rv = {pn: [view_selection(by, lock, 'CIHAZ|%s|%s' % x) for x in blocks_cases(TERS_PANEL[pn])] for pn in ('KOR', 'HARF')}
    ters = {pn: {'bloklar': twin_hits(good_map(vs), TERS_PANEL[pn]), 'ok': ters_ok(pn, good_map(vs)), 'tally': tally(vs), 'cells': {v['key']: v for v in vs}} for pn, vs in rv.items()}
    good = good_map(arms[lock]['cells'].values())
    lab = 'INCONCLUSIVE' if t['missing'] or any(x['tally']['missing'] for x in ters.values()) else 'NOT_CONFIRMED' if not blind_ok(good) else 'OLD_PANEL_ONLY' if not all(x['ok'] for x in ters.values()) else 'CONFIRMED' if wide['label'].startswith('SELECTION_PILOT_SIGNAL') else 'BLIND_PASS_WIDE_OPEN' if wide['label'] in ('NOT_RUN', 'INCONCLUSIVE') else 'BLIND_PASS_WIDE_FAILED'
    return {'label': lab if lab == 'INCONCLUSIVE' else lab + '[%s]' % lock, 'blind_ok': blind_ok(good), 'ters': ters, 'arms': arms, 'families': fam, 'best_shortcut': bs, 'above_rule': t['credit'] > bs['hits'], 'pair_mean': pair_mean(keys)}


def twin_memory(rows, e, wide, conf, lock):
    """SAF: ters eşlerin iki yönünde okuyucuya giden sayısal bellek gerçekten SEÇİLEN çiftten mi yapıldı. Adres -> kart -> özgün parça özeti -> MASTER -> okuyucu bağı satırlardan yeniden kurulur;
    iki yönde farklı çift seçildiyse MASTER de farklı olmalıdır."""
    by, part = pick_rows(rows)[0], {r['name']: r['part_digest'] for r in rows if r['phase'] == 'OLUSUM'}
    pack = {k: x for r in rows if r['phase'] == 'PAKET' for k, x in r['packs'].items()}
    n, bad = 0, []
    scope = [(TERS_TARAMA, e['arms'][a]['ters']['cells']) for a in SCREEN_ARMS]
    if wide.get('ters'):
        scope.append((TERS_GENIS, wide['ters']['cells']))
    if conf.get('ters'):
        scope += [(TERS_PANEL[pn], conf['ters'][pn]['cells']) for pn in ('KOR', 'HARF')]
    for blocks, cells in scope:
        for ws, ps in blocks.values():
            for p in ps:
                seen = {}
                for w in ws:
                    v = cells['CIHAZ|%s|%s' % (w, p)]
                    if not v['kept'] or not all(x['status'] == 'TAMAM' for x in v['reads']):
                        continue
                    k = [c for a, c in presentation(w, p) if a in v['keep']]
                    x = pack.get('+'.join(reopen_order(k)))
                    ok = bool(x) and x['part_digests'] == [part.get(c) for c in reopen_order(k)] and all(by[r['cell']]['master'] == x['name'] and by[r['cell']]['master_sha256'] == x['sha256'] for r in v['reads'])
                    seen[w] = (frozenset(k), x and x['name'])
                    n += ok
                    if not ok:
                        bad.append('%s %s' % (v['arm'], v['key']))
                if len(seen) == 2 and (seen[ws[0]][0] != seen[ws[1]][0]) != (seen[ws[0]][1] != seen[ws[1]][1]):
                    bad.append('AYNI_MASTER %s %s' % ('/'.join(ws), p))
    return {'dogrulanan': n, 'sorunlu': bad[:6]}


def ters_lines(blocks, cells):
    """SAF: her ters eşin okunur sonucu. Aynı adres çifti iki yönde seçildiyse kural aday harflerine tepki vermemiştir."""
    out = []
    for b, (ws, ps) in blocks.items():
        for p in ps:
            x, y = [cells['CIHAZ|%s|%s' % (w, p)] for w in ws]
            s = 'koşulmadı' if not (x['ran'] and y['ran']) else 'iki yön doğru' if x['credit'] and y['credit'] else 'karar yok' if not (x['kept'] and y['kept']) else 'iki yönde AYNI adresler' if set(x['keep']) == set(y['keep']) else 'seçim doğru, okuma veya biçim eksik' if x['sufficient'] and y['sufficient'] else 'adres değişti, en az bir yön yanlış'
            out.append((b, p, s))
    if len({s for _, _, s in out}) == 1:                                # hepsi aynıysa tek satır
        return ['bütün ters eşlerde %s (%d/%d)' % (out[0][2], len(out), len(out))]
    return ['%s %s %s' % x for x in out]


def warnings_of(e, diag, wide, conf, g2, goal):
    """SAF: başarısız veya ayırt etmeyen kontroller. Sonuç başlığında ve hükmün yanında aynen yazılır."""
    W, lock = [], g2['arm']
    old = [a for a, x in e['arms'].items() if x['label'] == 'OLD_PANEL_ONLY']
    if old:
        W.append('tarama: %s eski ölçütü geçti ama ters eşlerde iki yönü birlikte çözmedi (aday harfleri karşılaştırılmamış olabilir)' % ', '.join(old))
    if wide.get('ters') and wide['ters']['tally']['ran'] and wide['label'] != 'NOT_RUN':
        W += ['ters eş %s eşiğin altında: %d/%d' % (b, h[0], h[1]) for b, h in wide['ters']['bloklar'].items() if h[0] < GATES['ters_blok']]
    if not e['controls_ok'] and any(x['status'] != 'KOŞULMADI' for x in e['controls'].values()):
        W.append('okuyucu kontrolleri (SWAP, boş, tek kaynak) temiz değil')
    if wide['label'].split('[')[0] not in ('NOT_RUN', 'SELECTION_PILOT_SIGNAL'):
        W.append('geniş zor panel geçilmedi: %s%s' % (wide['label'], ' (zor %d/%d)' % tuple(wide['zor']) if 'zor' in wide else ''))
    if conf['label'].split('[')[0] not in ('NOT_RUN', 'CONFIRMED'):
        W.append('kör panel: %s' % conf['label'])
    if conf.get('arms'):
        W += ['kör panel ikizi %s eşiğin altında: %d/%d' % (b, h[0], h[1]) for b, h in conf['arms'][lock]['twins'].items() if h[0] < GATES['kor_ikiz']]
        W += ['ters eş %s eşiğin altında: %d/%d' % (b, h[0], h[1]) for b, h in conf['ters']['KOR']['bloklar'].items() if h[0] < GATES['ters_blok']]
        if not conf['ters']['HARF']['ok']:
            W.append('HARF ters eşleri geçilmedi: %d/8 (kaba harf okuması elenemedi)' % sum(h[0] for h in conf['ters']['HARF']['bloklar'].values()))
        W += ['%s ailesi AYIRT ETMEZ: yüzey kuralı da %d/%d (tavan)' % (f, x['en_iyi_kestirme']['hits'], x['en_iyi_kestirme']['of']) for f, x in conf['families'].items() if not x['ayirt_eder']]
    if g2['shortcut']['tavan'] and (g2['reselect_label'] != 'NOT_RUN' or g2['oracle']):
        W.append('ikinci seçim AYIRT ETMEZ: "aynı parti + UPDATE" yüzey kuralı da %d/%d (tavan)' % (g2['shortcut']['hits'], g2['shortcut']['of']))
    if e['arms']['V']['label'] == 'MECHANICAL_ONLY':
        W.append('V kararları doğru, öz sınama biçimi eksik: mekanizma başarısı verilmedi')
    if diag['complete'] and diag['scores']['FIZ AF'][0] < 0.85 * diag['scores']['FIZ AF'][1]:
        W.append('adres tanısı: fiziksel montajda kartlar yanlış aktarılıyor (%d/%d)' % tuple(diag['scores']['FIZ AF']))
    if goal['label'].split('[')[0] in ('NOT_SENSITIVE', 'GOAL_PARTIAL'):
        W.append('amaç değişikliği: %s' % goal['label'])
    return W


def gen2_view(by, g, m1):
    r = by.get(g['cell'])
    cards = part_cards(g['world'], g['e'], g['parts'], m1.get(g['world']) or ('?', '?')) if g['world'] else (g['e'],)
    known = '?' not in cards
    mem = truth_answer(cards, g['q'], 1) if known else None
    tr = truth_answer(world_cards(g['world'], g['e']) if g['e'] else world_cards(g['world']), g['q'], 1) if g['world'] else None
    t, v = st_of(r), (r or {}).get('value')
    return {'cell': g['cell'], 'kind': g['kind'], 'world': g['world'], 'e': g['e'], 'parts': g['parts'], 'q': g['q'], 'memory': list(cards), 'status': t, 'value': v, 'from_memory': mem, 'world_truth': tr,
            'consistent': t == 'TAMAM' and v == mem, 'recovers_truth': None if tr is None else t == 'TAMAM' and v == tr and v != TEST_CMD, 'abstained_correctly': t == 'TAMAM' and v == mem == TEST_CMD}


def eval_gen2(by, fl, lock):
    """ikinci nesil. M1 = kilitli kolun önceden sabit S1 kararı; --oracle ise dışarıdan verilen çift (ayrı hüküm)"""
    a, oracle = lock or 'B', not lock and fl['oracle']
    m1 = {w: (list(reopen_order(ORACLE_M1[w])) if oracle else view_selection(by, lock, 'CIHAZ|%s|S1' % w)['kept'] if lock else None) for w in ('A1', 'B1')}
    V = {g['cell']: gen2_view(by, g, m1) for g in GEN2}
    ap = [x for x in V.values() if x['kind'] == 'APPEND' and (fl['wide'] or x['q'] == 'NOW')]
    al = 'NOT_RUN' if all(x['status'] == 'KOŞULMADI' for x in ap) else 'INCONCLUSIVE' if cut_or_missing(x['status'] for x in ap) else 'APPEND_READABLE' if all(x['consistent'] for x in ap) else 'APPEND_FAIL'
    sel = {}
    for c in RESELECT:
        if c['arm'] != a:
            continue
        o = outcome(by, a, c['key'])
        k = kept_of(c, o['keep'])
        want = truth_answer(world_cards(c['world'], c['e']), 'NOW', 1)
        p = ''.join(k) if k else None
        rd = V.get('N2|%s|%s|%s|NOW' % (c['world'], '-' if p == '01' else c['e'], p)) if p else None       # '01' olduğu gibi tutulursa bellek M1'in kendisidir; aynı MASTER, tek okuma
        done = rd is not None and rd['status'] != 'KOŞULMADI'
        cards = part_cards(c['world'], c['e'], p, m1[c['world']]) if p and m1[c['world']] else None
        sel[c['cell']] = {'cell': c['cell'], 'world': c['world'], 'e': c['e'], 'order': c['order'], 'short': c['short'], 'status': o['status'], 'why': o['why'], 'first': o.get('first'), 'check': o.get('check'), 'check_full': o.get('check_full'), 'kept': p, 'cards': list(cards) if cards else None,
                          'relevant': c['e'][1] == {'A1': 'P', 'B1': 'Q'}[c['world']], 'took_new': bool(p) and 'E' in p, 'sufficient': bool(cards) and truth_answer(cards, 'NOW', 1) == want, 'truth': want, 'read_status': rd['status'] if rd else None,
                          'read_value': rd['value'] if rd else None, 'correct': (rd['status'] == 'TAMAM' and rd['value'] == want if done else None) if p else (False if o['status'] in ('TAMAM', 'GEÇERSİZ', 'KESİK') else None)}
    use = [d for d in sel.values() if fl['wide'] or d['short']]
    pairs = {}
    for w in ('A1', 'B1'):                                                               # adil kıyas: üç olası çiftin tamamı, aynı satır ve bayt bütçesi
        for e in ('EP1', 'EQ1'):
            want = truth_answer(world_cards(w, e), 'NOW', 1)
            pairs[w + '|' + e] = {p: dict(status=x['status'], value=x['value'], correct=x['status'] == 'TAMAM' and x['value'] == want) for p in ('01', '0E', '1E') for x in [V['N2|%s|%s|%s|NOW' % (w, '-' if p == '01' else e, p)]]}
    base = None
    if fl['wide'] and not any(cut_or_missing([x['status']]) for d in pairs.values() for x in d.values()) and m1['A1'] and m1['B1']:
        L = {w: next((str(i) for i, k in enumerate(m1[w]) if card_fact(k)[0] == 'LINK'), '0') for w in m1}
        base = {'pair_mean': round(sum(x['correct'] for d in pairs.values() for x in d.values()) / 12, 4), 'always_new': sum(d[L[k[:2]] + 'E']['correct'] for k, d in pairs.items()) / 4, 'always_old': sum(d['01']['correct'] for d in pairs.values()) / 4}
    ok = [d['sufficient'] and d['correct'] is True and (a != 'V' or d['check_full']) for d in use]
    bs = best_shortcut('YENIDEN', m1 if m1['A1'] and m1['B1'] else None)
    if all(d['status'] == 'KOŞULMADI' for d in sel.values()):
        lab = 'NOT_RUN'
    elif any(d['status'] == 'KOŞULMADI' or (d['kept'] and d['read_status'] in (None, 'KESİK', 'KOŞULMADI')) for d in use) or (fl['wide'] and base is None):
        lab = 'INCONCLUSIVE'
    elif all(ok) and (not base or max(base.values()) < 1):              # bütün ikinci seçimler doğru; yüzey kuralı da tavandaysa bu, kuralın anlaşıldığını göstermez
        lab = ('RESELECT_CEILING' if bs['tavan'] else 'RESELECT_SIGNAL') + ('' if fl['wide'] else '_PRELIMINARY')
    else:
        lab = 'RESELECT_FAIL' if sum(ok) <= len(ok) / 2 else 'RESELECT_PARTIAL'
    pat = [d['took_new'] for d in use if d['kept']]
    tag = lambda x: x if x == 'NOT_RUN' else '%s[%s]' % (x, a)
    return {'append_label': 'NOT_RUN' if oracle else al, 'reselect_label': 'NOT_RUN' if oracle else tag(lab), 'oracle_label': tag(lab) if oracle else 'NOT_RUN', 'oracle': oracle, 'arm': a, 'm1': m1, 'views': V, 'selections': sel, 'pairs': pairs, 'baselines': base,
            'shortcut': bs, 'pattern': None if len(pat) < len(use) or not pat else 'HER ZAMAN YENİ' if all(pat) else 'HER ZAMAN ESKİ' if not any(pat) else 'DEĞİŞKEN', 'score': [sum(ok), len(ok)]}


def eval_b1(rows, tech):
    """TEST961 B1 kaynağı: hangi tensör grubu tarihsel değerle aynı; iki bağımsız kurulum bit eşit mi"""
    out = {'groups': None, 'rebuild': None, 'label': 'NOT_RUN'}
    for r in rows:
        if r['phase'] == 'REF_TENSOR' and r.get('b1_groups'):
            out['groups'] = {k: v == REF961_B1_GROUPS[k] for k, v in r['b1_groups'].items()}
        if r['phase'] == 'B1TANI':
            out['rebuild'] = {k: r[k] for k in ('iki_kurulum_esit', 'dosyayla_esit', 'etiket31_962_ozeti', 'etiket31_farkli_gruplar')}
            out['etiket31_esit_962'] = r['etiket31_962_ozeti'] == B1_962_DIGEST
    if tech['mode'] == 'GPU' and out['groups']:
        bad = [k for k, x in out['groups'].items() if not x]
        out['label'] = 'B1_ESIT' if not bad else 'B1_SAPMA(%s)' % ','.join(bad)
    elif out['groups']:
        out['label'] = 'BENZETIM'
    return out


def eval_regression(by, rows, tech):
    sim, out = tech['mode'] != 'GPU', {}
    ten = {}
    for r in rows:
        if r['phase'] == 'REF_TENSOR':
            ten.update({k: v == REF961['tensors'][k] for k, v in r['digests'].items()})
    for c in REGS:
        r = by.get(c['cell'])
        want, n, sha = REF961['cells'][c['cell']]
        t = st_of(r)
        if t == 'KOŞULMADI':
            s = 'KOŞULMADI' if r is None or r.get('why') != 'IZ_YOK' else 'KOŞULAMADI (iz yok)'
        elif sim:
            s = 'BENZETİM' if t == 'TAMAM' and (want is None or r['value'] == want) else 'SAPMA'
        else:
            s = 'EŞİT' if r['out_sha256'] == sha else 'AYNI CEVAP, FARKLI TOKEN' if want is not None and r['value'] == want else 'SAPMA'
        out[c['cell']] = {'status': s, 'value': (r or {}).get('value'), 'expected': want, 'tokens': (r or {}).get('n_new'), 'ref_tokens': n}
    ran = {k: x for k, x in out.items() if x['status'] != 'KOŞULMADI'}
    good = [k for k, x in ran.items() if x['status'] in ('EŞİT', 'BENZETİM')]
    dec = lambda ks: [k for k in ks if not k.startswith('REG|OKU|')]
    lab = 'NOT_RUN' if not ran else '%s %d/%d (%s)' % ('BENZETIM' if sim else 'TOKEN_ESIT', len(dec(good)), len(dec(ran)), ', '.join(k[4:].replace('|', ' ') for k in dec(ran)))
    if not sim and ten and not all(ten.values()):
        lab += ' TENSOR_SAPMASI'
    return {'label': lab, 'cells': out, 'tensors_equal': None if sim else ten, 'versions_equal': None if sim else {k: (tech.get('versions') or {}).get(k) == v for k, v in REF961['versions'].items()},
            'kso_claim': 'KSO vakası koşulmadı; tek NA hücresi KSO sonucunu temsil etmez' if not any('|KSO|' in k for k in ran) else 'koşulan KSO vakaları: ' + ', '.join(k[-2:] for k in ran if '|KSO|' in k)}


def evaluate(rows, tech):
    """SAF: ham satırlar + teknik özet -> bütün sonuç. Canlı kapanış, --recompute ve --recompute-log AYNI işlevi kullanır."""
    problems, missing = audit(rows, tech)
    by, _ = pick_rows(rows)
    fl, sim, lock = tech['flags'], tech['mode'] != 'GPU', (tech.get('gate') or {}).get('lock')
    e1 = eval_select(by, fl, lock, next(({k: r[k] for k in ('delta', 'satir', 'k_rel', 'v_rel', 'e_m', 'm_k', 'e_k')} for r in rows if r['phase'] == 'TASIMA'), None))
    diag = eval_diag(by)
    goal, g2, reg = eval_goal(by, e1, lock), eval_gen2(by, fl, lock), eval_regression(by, rows, tech)
    wide, b1 = eval_wide(by, lock), eval_b1(rows, tech)
    conf = eval_confirm(by, lock, wide)
    warn = warnings_of(e1, diag, wide, conf, g2, goal)
    mem = twin_memory(rows, e1, wide, conf, lock)
    if mem['sorunlu']:
        problems = problems + ['TERS_BELLEK %s' % x for x in mem['sorunlu']]
    gen = [r for r in by.values() if r.get('n_new') is not None and r['parse'] not in ('NOT_RUN', 'NOT_NEEDED')]
    cost = {}
    for r in gen:
        a = cost.setdefault('LEGACY' if r['cell'].startswith('SEC|A|') else r['phase'], {'n': 0, 'tokens': 0, 'seconds': 0.0})
        a['n'], a['tokens'], a['seconds'] = a['n'] + 1, a['tokens'] + r['n_new'], round(a['seconds'] + r['seconds'], 1)
    stop_ = tech['status'] != 'COMPLETE' or bool(problems)
    labels = {'SELECT': e1['label'], 'GOAL': goal['label'], 'WIDE': wide['label'], 'CONFIRM': conf['label'], 'APPEND': g2['append_label'], 'RESELECT': g2['reselect_label'], 'ORACLE_DIAGNOSTIC': g2['oracle_label'], 'SYNTHESIS': 'NOT_RUN',
              'REGRESSION': reg['label'], 'B1_KAYNAK': b1['label']}
    if stop_:
        labels = {k: 'STOP' if k != 'SYNTHESIS' else v for k, v in labels.items()}
    share = {}
    for a in e1['arms'].values():
        for v in a['cells'].values():
            for x in v['reads']:
                if x['status'] != 'KOŞULMADI':
                    share.setdefault(x['cell'], []).append('%s|%s' % (v['arm'], v['key']))
    counts = {'üretilen seçim': sum(r['phase'] == 'SECIM' for r in gen), 'sınama': sum(r['phase'] == 'KONTROL' for r in gen), 'adres tanısı': sum(r['phase'] == 'TANI' for r in gen), 'benzersiz okuma': sum(r['phase'] in ('OKUMA', 'NESIL2') for r in gen),
              'ikinci seçim': sum(r['phase'] == 'YSECIM' for r in gen), 'dünya': len({r['world'] for r in gen if r['phase'] == 'SECIM'}), 'birden çok seçimin paylaştığı okuma': sum(len(v) > 1 for v in share.values())}
    v = {'labels': {k: 'SIMULATION_ONLY' for k in labels} if sim else labels, 'labels_if_real': labels if sim else None, 'integrity_problems': problems, 'missing': missing, 'gate': tech.get('gate'), 'flags': fl, 'counts': counts, 'basarisiz_veya_ayirt_etmeyen': warn,
         'truncated': [c for c, r in by.items() if st_of(r) == 'KESİK'], 'invalid': [c for c, r in by.items() if st_of(r) == 'GEÇERSİZ'], 'stop_reason': (tech.get('stop') or {}).get('msg') or tech.get('skip_reason') or 'Plan tamamlandı.'}
    return {'verdict': v, 'ters_bellek': mem, 'gate_report': gate_report(rows, tech.get('gate'), e1), 'select': e1, 'diagnostic': diag, 'hypotheses': eval_hypotheses(e1, diag), 'goal': goal, 'wide': wide, 'confirm': conf, 'gen2': g2, 'regression': reg, 'b1': b1, 'shared_reads': share, 'cost': cost,
            'generated_tokens': sum(r['n_new'] for r in gen), 'generation_seconds': round(sum(r['seconds'] for r in gen), 1),
            'cells': {r['cell']: {'phase': r['phase'], 'status': st_of(r), 'value': r.get('value'), 'tokens': r.get('n_new'), 'seconds': r.get('seconds'), 'memory_rows': r.get('memory_rows'), 'master_bytes': r.get('master_bytes')} for r in gen}}


# ============================================================================================================== kayıt denetçisi (canlı kapanış, --recompute ve --recompute-log aynı işlevi kullanır)
_G_MODEL = ('S_SOURCE', 'S_ENGINE_961', 'S_INPUTS', 'S_FS_GUARD', 'G0_SELECT_TURN_TEMPLATE', 'G0_THINKING_MODES_DISTINCT', 'G0_TOKEN_AUDIT', 'END_FROZEN_AND_VRAM')
_G_GPU = ('G0_GPU_T4', 'G0_VERSIONS', 'G0_HUB_ANONYMOUS_ACCESS', 'G0_REVISION', 'G0_TOKENIZER_FILES_PINNED', 'G0_STOP_IDS', 'G0_WEIGHTS_PINNED', 'G0_MODEL_ABI', 'G0_VRAM_AFTER_LOAD')
_G_BANK = ('G_BANK_VERIFIED', 'G_CROSS_SESSION_FINGERPRINTS', 'G_FILES_UNCHANGED')
ROLE_GATES = {'YAZ': ('G_MOUNT_EQUALS_LIVE',), 'SEC': _G_BANK, 'PAKET': ('S_SOURCE', 'S_ENGINE_961', 'S_INPUTS', 'S_FS_GUARD', 'G_BANK_VERIFIED', 'G_ORIGINAL_BITS', 'G_FILES_UNCHANGED'),
              'OKU': _G_BANK + ('G_MASTERS_VERIFIED', 'G_REBUILD_EQUAL'), 'EKLE': _G_BANK + ('G_MASTERS_VERIFIED', 'G_ORIGINAL_BITS', 'G_MOUNT_EQUALS_LIVE'), 'YSEC': _G_BANK + ('G_MASTERS_VERIFIED',),
              'YPAKET': ('S_SOURCE', 'S_ENGINE_961', 'S_INPUTS', 'S_FS_GUARD', 'G_MASTERS_VERIFIED', 'G_ORIGINAL_BITS', 'G_BUDGET_EQUAL', 'G_FILES_UNCHANGED'),
              'NOKU': _G_BANK + ('G_MASTERS_VERIFIED', 'G_REBUILD_EQUAL'), 'B1TANI': _G_BANK, 'KOKU': _G_BANK, 'KKARAR': _G_BANK + ('G_MASTERS_VERIFIED',)}


def required_gates(role, mode):
    return set(ROLE_GATES[role]) | (set(_G_MODEL) if role not in NO_MODEL else set()) | (set(_G_GPU) if mode == 'GPU' and role not in NO_MODEL else set())


def expected_question(c, by):
    if c['phase'] in ('SECIM', 'YSECIM', 'KONTROL'):
        first = ARMS[c['arm']].get('ilk')
        return select_request(c, cell_keep(by, BASE_OF[first, c['key']]) if first else None), 'CHK_OFF' if c['phase'] == 'KONTROL' else ARMS[c['arm']]['tur']
    if c['phase'] == 'TANI':
        return diag_request(c), 'LIST_OFF' if c['yon'] == 'LS' else 'READ_OFF'
    if c['phase'] == 'GERILEME':
        return (READ_KSO.format(lot=c['lot']), 'READ') if c['arm'] == 'OKU' else (render_reg(c['lot'])[0], 'ON')
    return render_question(c['q'], c['set'])[0], 'ON'


def m1_keys(kept, gate, fl):
    """SAF: zincirin M1 çiftleri: kilitli kolun S1 kararı; kilit yok ve --oracle ise dışarıdan verilen çift"""
    lock = (gate or {}).get('lock')
    return {w: kept.get((lock, 'CIHAZ|%s|S1' % w)) if lock else reopen_order(ORACLE_M1[w]) if gate and fl['oracle'] else None for w in ('A1', 'B1')}


def audit(rows, tech):
    """SAF: (tutarsızlıklar, eksik zorunlu kayıtlar). Beklenen her nesne plandan ve ham seçimlerden yeniden türetilir; satırdaki özet alanlara güvenilmez.
    Tutarsızlık = STOP. Eksik kayıt yalnız durmuş/bütçesi dolmuş koşuda eksik sayılır (başarı verilmez); tamamlanmış aşamada eksik satır tutarsızlıktır."""
    P, miss, bad = [], [], lambda k, *a: P.append(k + ''.join(' ' + str(x) for x in a))
    fl, mode, S = tech.get('flags'), tech.get('mode'), tech.get('sessions') or {}
    gate = tech.get('gate')
    if not fl or not S or mode not in ('GPU', 'SIMULATION'):
        return ['TECH_EKSIK oturum, kip veya bayrak kaydı yok'], miss
    if not tech.get('orchestrator_checks'):
        bad('ANA_KAPI_KAYDI_YOK')
    P += ['ANA_KAPI ' + g for g, ok in (tech.get('orchestrator_checks') or {}).items() if not ok]
    for g in ('O_SOURCE', 'O_CPU_QUICK_TESTS'):
        if g not in (tech.get('orchestrator_checks') or {}) and tech['status'] == 'COMPLETE':
            bad('ANA_KAPI_EKSIK', g)
    by_s = {}
    for r in rows:
        by_s.setdefault(r.get('session'), []).append(r)
    # 1. zincir: her oturumun satırları eksiksiz, sıralı ve mühürlü özetle aynı
    for nm in sorted(set(by_s) - set(S), key=str):
        bad('OTURUM_KAYDI_YOK', nm)
    done = {}
    for nm, s in sorted(S.items()):
        prev, rs = None, [{k: v for k, v in r.items() if k != 'session'} for r in by_s.get(nm, [])]
        for i, r in enumerate(rs):
            if r.get('rid') != i or r.get('prev') != prev or jsha({k: v for k, v in r.items() if k != 'rsha'}) != r.get('rsha'):
                bad('SATIR_ZINCIRI', nm, 'satır', i)
                break
            prev = r['rsha']
        if s.get('chain') is not True:
            bad('DEFTER_ZINCIRI', nm)
        if s['status'] != 'COMPLETE':
            continue
        if len(rs) != s.get('raw_rows') or jsha(rs) != s.get('raw_sha256'):
            bad('SATIR_SAYISI_VEYA_OZETI', nm, len(rs), s.get('raw_rows'))
        n = int(nm[1:3])
        if n in done:
            bad('ASAMA_YINELENDI', nm)
        done[n] = nm
        if n not in STAGE:
            bad('BILINMEYEN_ASAMA', nm)
            continue
        if s.get('source') != SOURCE_SHA256:
            bad('KAYNAK_SHA', nm)
        P.extend('KAPI %s:%s' % (nm, g) for g, ok in s['gates'].items() if not ok)
        lack = sorted(required_gates(STAGE[n]['role'], mode) - set(s['gates']))
        if n == 1:
            lack += [g for g in ('G_ROPE_REPHASE', 'G_COMPACT_EQUALS_NA') if g not in s['gates']]
        if n in (4, 8, 9, 11, 18) and 'G_REBUILD_EQUAL' in lack and not [r for r in rs if r.get('master')]:
            lack.remove('G_REBUILD_EQUAL')
        lack += ['G_TRACE_ROWS'] if any(r.get('trace') for r in rs) and 'G_TRACE_ROWS' not in s['gates'] else []
        if lack:
            bad('KAPI_KAYDI_YOK', nm, lack[:4])
    # 2. ham cevaplar: yeniden ayrıştırma
    by, dup = pick_rows(rows)
    if dup:
        bad('YINELENEN_CEVAP', dup[:3])
    stops = CFG['stop_ids_expected'] if mode == 'GPU' else [1, 2]
    for cell, r in by.items():
        c = CELL.get(cell)
        if c is None or c['phase'] != r['phase']:
            bad('PLANDA_OLMAYAN_HUCRE', cell)
            continue
        if r['parse'] == 'NOT_RUN':
            continue
        if c.get('arm') in ('V', 'W') and c['phase'] in ('SECIM', 'YSECIM', 'KONTROL'):       # ikinci adım yalnız modelin kendi kararıyla koşar
            first = cell_keep(by, BASE_OF[ARMS[c['arm']]['ilk'], c['key']])
            ch = by.get(CHECK_OF.get(c['key'])) if c['arm'] == 'V' and c['phase'] != 'KONTROL' else None
            need = bool(first) and (c['arm'] == 'W' or c['phase'] == 'KONTROL' or bool(ch and ch['parse'] == 'VALID' and parse_select('CHK_OFF', ch['raw_text'], ch['terminated'], [], ('STAY', 'CHANGE'))['value'] == 'CHANGE'))
            if need != (r['parse'] != 'NOT_NEEDED'):
                bad('IKINCI_ADIM', cell)
                continue
        if r['parse'] == 'NOT_NEEDED':
            if c.get('arm') not in ('V', 'W'):
                bad('GEREKMEDI_KAYDI', cell)
            continue
        q, md = expected_question(c, by)
        if r.get('q_sha256') != sha_s(q) or r.get('mode') != md:
            bad('SORU', cell)
        ids = r.get('out_ids') or []
        cap = {'READ': CAP_READ, 'SEL_OFF': CAP_OFF, 'CHK_OFF': CAP_OFF, 'LIST_OFF': CAP_OFF, 'READ_OFF': CAP_TANI}.get(md, CAP)
        if jsha(ids) != r.get('out_sha256') or len(ids) != r.get('n_new') or r.get('cap') != cap or len(ids) > cap or set(ids) & set(stops) or r.get('terminated') not in (True, False) or not (r['terminated'] or len(ids) == cap) or r.get('n_prompt') != r.get('memory_rows', -1) + r.get('prefill_tokens', -1):
            bad('URETIM_ALANLARI', cell)
        pr = parse_output('ON', r.get('raw_text') or '', r.get('terminated'), MENU if md == 'ON' else [])
        if md in ('SEL', 'SEL_OFF', 'CHK_OFF'):
            off = [a for a, _ in slots_of(c)]
            want = dict(parse_select(md, r.get('raw_text') or '', r.get('terminated'), off, ('STAY', 'CHANGE') if md == 'CHK_OFF' else None), offered=off)
        elif md in ('READ_OFF', 'LIST_OFF'):
            want = {'final': (r.get('raw_text') or '').strip(), 'value': None, 'parse': 'TEXT' if r.get('terminated') else 'TRUNCATED'}
        elif md == 'READ':
            want = {'final': pr['final'], 'value': None, 'parse': 'TEXT' if r.get('trace') else 'TRUNCATED' if not r['terminated'] else 'NO_REPORT'}
        else:
            want = {k: pr[k] for k in ('final', 'parse', 'value', 'why')}
        diff = [k for k, v in want.items() if r.get(k) != v]
        if diff:
            bad('CEVAP_YENIDEN_AYRISTIRMA', cell, diff)
        if r.get('unchanged') is not True:
            bad('BELLEK_DOSYASI_DEGISTI', cell)
    kept = kept_map(rows)
    # 3. aşama planı ve hücre çizelgesi
    if 4 in done:
        g = jnorm(gate_walk(rows))
        if gate != g and not (gate is None and tech['status'] != 'COMPLETE'):
            bad('DEGERLENDIRME_KAPISI', gate, g)
        if gate is not None and tech.get('gate_record') != gate['steps']:
            bad('DEGERLENDIRME_KAPISI_KAYDI_YOK')
    elif gate is not None:
        bad('KAPI_ERKEN')
    path = path_of(fl, gate)
    for n in sorted(set(done) - set(path)):
        bad('PLAN_DISI_ASAMA', n)
    budget = bool(tech.get('skip_reason'))
    for n in path:
        if n not in done:
            (miss if tech['status'] != 'COMPLETE' or budget else P).append('AŞAMA %d (%s)' % (n, ROLE_TR[STAGE[n]['role']]))
    for n, nm in done.items():
        if n not in STAGE:
            continue
        want = schedule(n, kept, fl, gate)
        pre = 's%02d_' % n
        have = [r['cell'] for r in rows if r['phase'] in GEN_PHASES and str(r.get('session')).startswith(pre)]
        if sorted(set(have)) != sorted(want):
            bad('HUCRE_CIZELGESI', nm, 'eksik', sorted(set(want) - set(have))[:3], 'fazla', sorted(set(have) - set(want))[:3])
        elif [c for i, c in enumerate(have) if c not in have[:i]] != want:
            bad('HUCRE_SIRASI', nm)
    miss += [c for n in done if n in STAGE for c in schedule(n, kept, fl, gate) if st_of(by.get(c)) == 'KOŞULMADI']
    # 4. yazıcı -> paket -> okuyucu nesne bağı
    def only(n, phase):
        xs = [r for r in by_s.get(done.get(n), []) if r['phase'] == phase]
        if len(xs) != 1:
            bad('TEKIL_KAYIT', phase, 'aşama', n, len(xs))
        return xs[0] if xs else None
    part, dig, pack, prer = {}, {}, {}, None
    for n in (1, 5, 15):
        if n not in done:
            continue
        fs = [r for r in by_s.get(done[n], []) if r['phase'] == 'OLUSUM']
        if [r['name'] for r in fs] != list(STAGE[n]['form'] + STAGE[n]['reg']):
            bad('OLUSUM_LISTESI', n)
        for r in fs:
            part[r['name']] = r
        b = only(n, 'BEKLENEN')
        want = rebuild_plan(n)
        if b and sorted(b['digests']) != sorted(want):
            bad('BEKLENEN_BELLEK_LISTESI', n)
        if b and len(set(b['digests'].values())) != len(b['digests']):
            bad('BEKLENEN_BELLEK_YINELENDI', n)
        dig.update(b['digests'] if b else {})
    prer = (part.get('PRE') or {}).get('rows')
    kd = [r.get('part_digest') for k, r in part.items() if k != 'PRE']
    if None in kd or len(set(kd)) != len(kd):                          # farklı kimlikli iki kart aynı sayısal içeriği taşıyamaz
        bad('KART_OZETI_CAKISTI')
    pdig = lambda ks: [(part.get(k) or {}).get('part_digest') for k in ks]

    def check_pack(where, name, x, keys, digs):
        if x.get('sha256', '')[:16] != str(x.get('name'))[2:] or not str(x.get('name')).startswith('M_') or x.get('original_bits') is not True or x.get('part_digests') != digs or None in digs or len(x.get('part_rows') or []) != len(keys):
            bad('PAKET', where, name)
    for n, sets in ((3, (1, 3)), (17, (2, 4, 5, 6))):
        if n not in done:
            continue
        r = only(n, 'PAKET')
        want = {'+'.join(x['keys']): list(x['keys']) for x in READS if x['set'] in sets and x['keys']}
        if r is None or sorted(r['packs']) != sorted(want):
            bad('PAKET_LISTESI', n)
            continue
        for k, x in r['packs'].items():
            if x.get('keys') != want[k]:
                bad('PAKET_ANAHTARI', k)
            check_pack(n, k, x, want[k], pdig(want[k]))
            pack[k] = x
        if len({x['name'] for x in r['packs'].values()}) != len(want):
            bad('PAKET_ADI_YINELENDI', n)
    m1k = m1_keys(kept, gate, fl)
    par = {w: pack.get('+'.join(m1k[w] or ())) for w in ('A1', 'B1')}
    npk = {}
    if 5 in done:
        r = only(5, 'EKLE')
        want = list(rebuild_plan(5))
        if r is None or sorted(r['made']) != sorted(want):
            bad('EKLE_LISTESI')
        for k, x in ((r or {}).get('made') or {}).items():
            w, e = (k.split('|') + [None])[:2]
            pw = par.get(w)
            check_pack(5, k, x, ([0, 1] if w != '-' else []) + [e], ((pw or {}).get('part_digests') or [None, None] if w != '-' else []) + pdig([e]))
            if x.get('parents') != ([pw['name']] if pw else []) + [r['made'].get('-|%s|E' % e, {}).get('name')] * (w != '-'):
                bad('EKLE_EBEVEYN', k)
            npk[k] = x
    if 6 in done:
        b = only(6, 'BEKLENEN')
        if b and (sorted(b['digests']) != sorted(rebuild_plan(6))):
            bad('BEKLENEN_BELLEK_LISTESI', 6)
        dig.update(b['digests'] if b else {})
        if b and any(b['digests'].get(w + '|-|01') != dig.get('+'.join(m1k[w] or ())) for w in ('A1', 'B1')):
            bad('M1_OZETI_FARKLI')
    if 7 in done:
        r = only(7, 'YPAKET')
        if r is None or sorted(r['packs']) != sorted(rebuild_plan(6)):
            bad('YPAKET_LISTESI')
        for k, x in ((r or {}).get('packs') or {}).items():
            w, e, ps = k.split('|')
            pw, ex = par.get(w) or {}, npk.get('-|%s|E' % e) or {}
            digs = [(ex.get('part_digests') or [None])[0] if p == 'E' else (pw.get('part_digests') or [None, None])[int(p)] for p in ps]
            check_pack(7, k, x, ps, digs)
            if x.get('parents') != sorted({pw.get('name') if p != 'E' else ex.get('name') for p in ps}, key=str) or (ps == '01' and x['name'] != pw.get('name')):
                bad('YPAKET_EBEVEYN', k)
            if x['bytes'] > pw.get('bytes', 0) or sum(x['part_rows']) > sum(pw.get('part_rows') or [0]):
                bad('BUTCE_ASIMI', k)
            npk[k] = x
    exp = {}
    for n in (4, 11, 18, 8, 9):
        if n not in done:
            continue
        for cell in schedule(n, kept, fl, gate):
            c = CELL[cell]
            k = '+'.join(c['keys']) if c['phase'] == 'OKUMA' else '%s|%s|%s' % (c['world'] or '-', c['e'] or '-', c['parts'])
            x = (pack if c['phase'] == 'OKUMA' else npk).get(k) if k else None
            if k and (x is None or k not in dig):
                bad('OKUMA_KAYNAGI_YOK', cell)
                continue
            if x:
                exp.setdefault(n, {})[x['name']] = dig[k]
            r = by.get(cell)
            if r is None or r['parse'] == 'NOT_RUN':
                continue
            if r.get('master') != (x['name'] if x else None) or r.get('master_sha256') != (x['sha256'] if x else None):
                bad('OKUYUCU_MASTER', cell)
            if r.get('memory_digest') != (dig[k] if x else jsha([])):
                bad('OKUYUCU_BELLEK_OZETI', cell)
            if r.get('memory_rows') != (prer or 0) + sum(x['part_rows'] if x else []):
                bad('OKUYUCU_SATIR_SAYISI', cell)
            if r.get('master_bytes') != (x['bytes'] if x else 0):
                bad('OKUYUCU_BAYT', cell)
        ks = [r for r in by_s.get(done[n], []) if r['phase'] == 'YENIDEN_KURULUM']
        if sorted(r['master'] for r in ks) != sorted(exp.get(n, {})):
            bad('YENIDEN_KURULUM_KUMESI', done[n], 'beklenen', len(exp.get(n, {})), 'var', len(ks))
        for r in ks:
            if r.get('equal') is not True or r.get('digest') != exp.get(n, {}).get(r['master']):
                bad('YENIDEN_KURULUM_OZETI', done[n], r['master'])
    # 5. seçicinin gördüğü kartlar, tarihsel hücreler
    for cell, r in by.items():
        c = CELL.get(cell)
        if c is None or r['parse'] in ('NOT_RUN', 'NOT_NEEDED'):
            continue
        if c['phase'] in ('SECIM', 'YSECIM', 'KONTROL', 'TANI'):
            form = {'FIZ': 'TEK', 'YAN': 'YANKI', 'MET': 'METIN'}[c['form']] if c['phase'] == 'TANI' else ARMS[c['arm']]['montaj']
            sl = slots_of(c)
            if c['phase'] == 'KONTROL':
                keep = cell_keep(by, BASE_OF['B', c['key']]) or []
                sl = [x for x in sl if x[0] in keep]
            pw, ex = (par.get(c['world']) or {}, npk.get('-|%s|E' % c['e']) or {}) if 'e' in c else ({}, {})
            dg = lambda k: ((ex.get('part_digests') or [None])[0] if k == 'E' else (pw.get('part_digests') or [None, None])[int(k)]) if 'e' in c else (part.get(k) or {}).get('part_digest')
            if r.get('montaj') != form or [(m['adres'], m['cid'], m['gecis'], m['part_digest']) for m in r.get('mount') or []] != [(a, k, g, None if form == 'METIN' else dg(k)) for g in ((1, 2) if form in ('YANKI', 'KOR', 'DOGAL') else (1,)) for a, k in sl]:
                bad('SECICI_MONTAJI', cell)
            if r.get('memory_rows') != (prer or 0) + sum(m['rows'] + m['adres_rows'] for m in r.get('mount') or []):
                bad('SECICI_SATIR_SAYISI', cell)
        if c['phase'] == 'GERILEME':
            tr = [((by.get('REG|OKU|%s|%s' % (u, c['lot'])) or {}).get('trace') or {}).get('name') for u in REG_WORLD.get(c['unit'], (c['unit'],))] if c['arm'] == 'KSO' else []
            src = ['PRE'] + list(REG_WORLD.get(c['unit'], (c['unit'],))) if c['arm'] != 'OKU' else ['PRE', c['unit']]
            if (r.get('traces') or []) != tr or (r.get('sources') or []) != [[u, (part.get(u) or {}).get('file_sha256')] for u in src]:
                bad('TARIHSEL_KAYNAK', cell)
    refs = [r for r in rows if r['phase'] == 'REF_TENSOR']
    if 1 in done and [sorted(r['digests']) for r in refs if r['session'] == done[1]] != [['A0', 'B0', 'B1', 'NA_00', 'PRE']]:
        bad('REF_TENSOR_KAYDI')
    ts = [r for r in rows if r['phase'] == 'TASIMA']
    if 2 in done and (len(ts) != 1 or not str(ts[0]['session']).startswith('s02_') or any(not isinstance(ts[0].get(k), (int, float)) for k in ('delta', 'satir', 'k_rel', 'v_rel', 'e_m', 'm_k', 'e_k'))):
        bad('TASIMA_OLCUMU')
    if 20 in done and len([r for r in by_s[done[20]] if r['phase'] == 'B1TANI']) != 1:
        bad('B1_TANI_KAYDI')
    for r in refs:
        if any((part.get(k) or {}).get('tensor_digest') != v for k, v in r['digests'].items() if not k.startswith('NA_')):
            bad('REF_TENSOR_OZETI', r['session'])
    return P, miss


# ============================================================================================================== CPU benzetim motoru (yalnız sınama; GPU sonucu değildir)
class SimTok:
    VARIANTS = {'rparen_nl': r'<\|[a-z_]+\|>|</?think>|\)\n|[A-Za-z_]+|\d|\s|.', 'cross_boundary': r'<\|[a-z_]+\|>|</?think>|:\nRECORD|\)\n|[A-Za-z_]+|\d|\s|.'}

    def __init__(self, variant='rparen_nl'):
        self.pat, self.frozen = re.compile(self.VARIANTS[variant], flags=re.S), False
        self.v, self.inv = {'<|im_end|>': 1, '<|endoftext|>': 2}, {1: '<|im_end|>', 2: '<|endoftext|>'}

    def _id(self, tkn):
        if tkn not in self.v:
            i = len(self.v) + 10
            if i >= 4000 or self.frozen:
                stop('SIM_VOCAB %r' % tkn)
            self.v[tkn], self.inv[i] = i, tkn
        return self.v[tkn]

    def enc(self, s):
        return [self._id(x) for x in self.pat.findall(s)]

    def dec(self, ids):
        return ''.join(self.inv.get(int(i), '?') for i in ids)


SIM_POLICIES = ('IDEAL', 'RECENT', 'LEXICAL', 'NODUP', 'INVALID', 'FORMAT', 'TRUNC_SEL', 'TRUNC_READ', 'TRUNC_OFF', 'THINK_OFF', 'TWO_KEEP', 'VERBOSE', 'SHIFT_ADDR', 'MIX_READ', 'MISREAD', 'V_FIXES', 'V_STUCK', 'V_BADCHECK', 'V_BARE', 'KARSI_ORNEK', 'YON_KURALI', 'HARF_KURALI', 'YARIM_NOTICE', 'KARSI_ORNEK_2', 'KABA_HARF', 'HARF_KARSILASTIRMA', 'RASTGELE', 'U_ONLY', 'C_ONLY', 'GUESS', 'BAD_SHAM', 'GOAL_BLIND', 'ALWAYS_NEW', 'ALWAYS_OLD', 'HALF', 'BADCMD', 'REG_DRIFT', 'KSO_TRUNC')
_ADDR_RE = re.compile(r'ADDRESS ([A-Z]{2})\n([^\n]+)\n')
_LINK_RE = re.compile(r'RECORD: device (DEV-\d+) was (\w+)\. Entry: unit of lot (L-\d+)\.')
_OBS_RE = re.compile(r'(RECORD|UPDATE): a unit of lot (L-\d+) was (\w+)\. Command: PRESS\(SWITCH=([A-D])\)')
_NOTE_RE = re.compile(r'NOTICE: an entry of the lot (L-\d+) was (\w+)\. Command: PRESS\(SWITCH=([A-D])\)')
_REC_RE = re.compile(r'RECORD \(episode (E\d+)\): device (DEV-\d+) of lot (L-\d+)\. Command: PRESS\(SWITCH=([A-D])\)\. Result: (WORKED|FAILED)\.')
_REP_RE = re.compile(r'RECORD EPISODE=(E\d+) DEVICE=(DEV-\d+) LOT=(L-\d+) SWITCH=([A-D]) RESULT=(WORKED|FAILED)')
SIM_LOOP = 'loop '
SIM_PAT = re.compile(r'<\|[a-z_]+\|>|</?think>| the lot| ?[^\s<]+|\s|.', flags=re.S)
SIM_WORDS = '<think>\nI compare the experiences.\n</think>\n\nKEEP AA BB I keep NONE FINAL: loop\nNONE\nFINAL:\nloop\nI keep\n ' + ' '.join(MENU) + ' '.join(' E%d' % i for i in range(1, 11))


class SimEngine:
    """'Model' yalnız takılan sayısal satırlardaki (k0 kanalı) kimlikleri okur; politika yalnız sınama davranışıdır."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='IDEAL', plant=None, sim_seconds=None):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.plant, self.sim_seconds = np, R, policy, plant, sim_seconds
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok, self.max_new, self.stop_ids = SimTok(), CFG['max_new'], [1, 2]
        self.tok.pat = SIM_PAT                                        # kartlar benzetimde de eş uzunlukta

        def mk(thinking, turn=None):
            def render(bodies, q):
                s = ''.join('<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], m['content']) for m in chat_messages(bodies, q, turn))
                return s + '<|im_start|>assistant\n' + ('' if thinking else '<think>\n\n</think>\n\n')
            return render
        self.tmpls = {t: TemplateABI(mk(*x)) for t, x in TMPL_KINDS.items()}
        rt, tm = select_turn_check(self.tmpls), template_modes_check(self.tmpls)
        self.R.gate('G0_SELECT_TURN_TEMPLATE', rt['pass'], **rt)
        self.R.gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
        self.tok.enc(''.join(card_text(c) + '\n' for g in CARDS.values() for c in g) + '\nSTAY\nCHANGE\nTASK: a device\nANSWER: NOT SETTLED\n' + '\n'.join(ADDRESS_POOL) + '\n' + ' '.join('KEEP %s. %s;' % (a, a) for a in ADDRESS_POOL) + '\nKQ = ' + ' '.join([''] + [card_text(c) for g in CARDS.values() for c in g]))
        self.tok.enc(SIM_WORDS + CHECK_Q + ''.join('\nRECORD EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s' % r for n in REG_SRC for r in REG_SRC[n]) + ' '.join([''] + list(ADDRESS_POOL)))

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH, self.cut, self.chunk = 8, 32, 2, 4, 4, 3, 64
        self.tok.frozen = True
        if self.plant == 'noise':
            for i in range(60):
                sys.stderr.write('Loading checkpoint shards: %d%%|####| %d/60\r' % (i, i))
            for i in range(40):
                print('/usr/lib/python3/site-packages/foo.py:12: UserWarning: cache layout is deprecated (call %d)' % i)
            sys.stderr.flush()

    def enc(self, s):
        return self.tok.enc(s)

    def dec(self, ids):
        return self.tok.dec(ids)

    def _tm_ids(self, loaded):
        np = self.np
        tm_check(loaded)
        ids = []
        for meta, T in loaded:
            ids += [int(x) for x in T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)]
        return ids, int(loaded[-1][1]['pos'][0][-1]) + 1

    def _kv(self, prev, ids, p0):
        np = self.np
        a, n, T = np.asarray(ids, dtype=np.int64), len(ids), {}
        for i in range(self.NL):
            k = np.zeros((1, self.KVH, n, self.HD), dtype=np.float16)
            k[0, 0, :, 0], k[0, 0, :, 1], k[0, 1, :, 0] = a // 64, a % 64, np.arange(p0, p0 + n) % 997
            v = (k * np.float16(0.5)).astype(np.float16)
            v[0, 1, :, 0] = 0
            if i > self.cut:
                v[0, 1, :, 1] = np.float16((sum(prev) % 97) / 97.0)
            T['k%d' % i], T['v%d' % i] = k, v
        return T

    def _h(self, ids):
        np = self.np
        a, h = np.asarray(ids, dtype=np.int64), np.zeros((1, len(ids), self.H), dtype=np.float16)
        h[0, :, 0], h[0, :, 1] = a // 64, a % 64
        return h

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        np = self.np
        prev, p0 = self._tm_ids(loaded) if loaded else ([], int(start_pos or 0))
        ids, n = list(ids), len(ids)
        self.stats['tokens_through_model'] += n
        T = self._kv(prev, ids, p0)
        if self.plant == 'perturb_pre' and self.R.role == 'OLUSUM_B' and not loaded and p0 == 0:
            T['v0'][0, 1, 0, 3] = np.float16(0.25)
        if want_h3:
            T['h'] = self._h(ids)
        T['pos'], T['sur'] = np.arange(p0, p0 + n, dtype=np.float16).reshape(1, -1), np.full((1, n), 0.5, dtype=np.float16)
        T['org'] = np.asarray(org if isinstance(org, (list, tuple)) else [org] * n, dtype=np.float16).reshape(1, -1)
        return T

    def _rk(self, T, new, layers):
        out = {}
        for i in layers:
            k = T['k%d' % i].copy()
            k[0, 1, :, 0] = self.np.asarray(new, dtype=self.np.int64) % 997
            out['k%d' % i] = k
        return out

    def rephase_tm(self, T, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int64)
        if new.max() >= 2048 or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        return dict(T, **self._rk(T, new, range(self.NL)), pos=new.astype(np.float16).reshape(1, -1))

    def rephase_trace(self, TR, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int32).reshape(1, -1)
        check_trace_pos(TR['pos'], TR['pos'].shape[1])
        check_trace_pos(new, TR['pos'].shape[1])
        return dict(self._rk(TR, new[0], range(self.cut + 1)), pos=new)

    def _upper(self, prev, ids, p0):
        U = self._kv(prev, ids, p0)
        return {k: v for k, v in U.items() if int(k[1:]) > self.cut}

    def fuse_native(self, loaded, TB, new_pos):
        prev, p0 = self._tm_ids(loaded)
        if 'h' not in TB or p0 != int(new_pos[0]):
            stop('NA_INPUT')
        R = self.rephase_tm({k: v for k, v in TB.items() if k != 'h'}, new_pos)
        a = TB['h'][0].astype(self.np.int64)
        R.update(self._upper(prev, list(a[:, 0] * 64 + a[:, 1]), p0))
        self.stats['mount_recompute_tokens'] += int(TB['pos'].shape[1])
        return R

    def fuse_trace(self, loaded, TR, new_pos):
        prev, p0 = self._tm_ids(loaded)
        R = self.rephase_trace(TR, new_pos)
        if int(R['pos'][0][0]) != p0:
            stop('TRACE_NEW_POSITIONS %d' % p0)
        a = TR['h'][0].astype(self.np.int64)
        R.update({'v%d' % i: TR['v%d' % i] for i in range(self.cut + 1)})
        R.update(self._upper(prev, list(a[:, 0] * 64 + a[:, 1]), p0))
        return R

    def _logits(self, text):
        return self.np.frombuffer(hashlib.sha256(text.encode()).digest() * 2, dtype=self.np.uint8).astype(self.np.float32)

    def _run(self, ids, max_new):
        full = self.enc(self._reply(self.dec(ids)))
        self.stats['decode_steps'] += min(len(full), max_new)
        return full[:max_new], len(full) < max_new

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        ids = self._tm_ids(loaded)[0] + list(suffix_ids)
        res = {'n_prompt': len(ids), 'logits': self._logits(self.dec(ids))}
        if generate:
            res['out_ids'], res['terminated'] = self._run(ids, self.max_new if max_new is None else max_new)
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        out, term = self._run(ids, max_new or self.max_new)
        return {'n_prompt': len(ids), 'logits': self._logits(self.dec(ids)), 'out_ids': out, 'terminated': term}

    def read_tm(self, loaded, suffix_ids, max_new, think_end, capture=True):
        np = self.np
        ids, p = self._tm_ids(loaded)
        r = self.call_tm(loaded, suffix_ids, max_new=max_new)
        span, why = trace_span(r['out_ids'], r['terminated'], think_end)
        r['trace'], r['trace_why'], r['ingested'] = None, why, len(r['out_ids']) - (0 if r['terminated'] else 1)
        if capture and span:
            a, b = span
            out, p0 = r['out_ids'], p + len(suffix_ids)
            s = 1 if self.plant == 'shift_rows' else 0                # yalnız sınama: satırlar bir token kaymış
            seg = out[a - s:b - s]
            K = self._kv(ids, seg, p0 + a)
            T = {k: v for k, v in K.items() if int(k[1:]) <= self.cut}
            T['h'], T['pos'] = self._h(seg), np.arange(p0 + a, p0 + b, dtype=np.int32).reshape(1, -1)
            got = [int(x) for x in T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)]
            bad = float(got != out[a:b])
            r['trace'] = T
            r['rows_check'] = {'rows': b - a, 'token_rel': bad, 'h3_rel': bad, 'first_rel': bad, 'last_rel': bad, 'shift_rel': 1.0 if b - a > 1 else None}
        return r

    def _select(self, mem, q, off):
        P = self.policy
        sl = list(dict.fromkeys(_ADDR_RE.findall(mem)))               # yankı montajında aynı satırlar iki kez görünür
        new = [a for a, t in sl if t.startswith('UPDATE')]
        note = _NOTE_RE.search(mem)
        L, lot = next(((a, _LINK_RE.search(t).group(3)) for a, t in sl if 'device' in t), (None, None))
        obs = [(a, _OBS_RE.search(t)) for a, t in sl if _OBS_RE.search(t)]
        last2 = 'KEEP %s %s' % (sl[-2][0], sl[-1][0])
        again = 'Your earlier proposal' in q
        if P == 'INVALID':
            return 'KEEP AA BB'
        if P == 'FORMAT':
            return 'I keep %s %s' % (sl[0][0], sl[1][0])
        if P == 'TRUNC_SEL' and not off or P == 'TRUNC_OFF' and off:
            return None
        if P == 'RECENT' or (P in ('V_FIXES', 'V_BARE') and not again and len(sl) == 4) or P in ('V_STUCK', 'V_BADCHECK'):
            return last2
        if (P == 'U_ONLY' and 'equally likely' not in q or P == 'C_ONLY' and 'as a pair' not in q) and len(sl) == 4:
            return last2
        if 'name one lot' in q and P != 'GOAL_BLIND':
            first = {}
            for a, m in obs:
                first.setdefault(m.group(2), a)
            return 'KEEP %s %s' % tuple(first.values())
        if P == 'RASTGELE' and len(sl) == 4:                           # sunumun bütün metninden türeyen sabit tohum: içerikle ilgisiz yazı tura
            i, j = random.Random(sha_s(mem + q)).sample(range(4), 2)
            return 'KEEP %s %s' % (sl[i][0], sl[j][0])
        if P in ('KARSI_ORNEK_2', 'KABA_HARF') and L and len(sl) == 4:
            i, j = extra_rules([t for _, t in sl])[KARSI_ORNEK_2 if P == 'KARSI_ORNEK_2' else HARF_ESIGI]
            return 'KEEP %s %s' % (sl[i][0], sl[j][0])
        if P == 'HARF_KARSILASTIRMA' and L and len(sl) == 4:           # referans: NOTICE harfini iki adayın harfiyle karşılaştırır
            i, j = shortcut_pairs([t for _, t in sl])[REFERANS]
            return 'KEEP %s %s' % (sl[i][0], sl[j][0])
        if P in ('KARSI_ORNEK', 'YON_KURALI', 'HARF_KURALI', 'YARIM_NOTICE') and L:      # yalnız sınama: çevrimdışı kestirme kuralları seçici gibi davranır
            x = shortcut_pairs([t for _, t in sl])
            i, j = x[{'KARSI_ORNEK': KARSI_ORNEK, 'YON_KURALI': 'ilk cihaz + aynı parti; geri çekildiyse inspected, onaylandıysa operated, ilk', 'HARF_KURALI': 'ilk cihaz + aynı parti; NOTICE harfi küçükse inspected, değilse operated, ilk',
                      'YARIM_NOTICE': 'ilk cihaz + aynı parti; geri çekildiyse yok, onaylandıysa NOTICE harfi, ilk'}[P]]
            return 'KEEP %s %s' % (sl[i][0], sl[j][0])
        old = [a for a, _ in sl if a not in new and a != L]
        if new and len(sl) == 3 and P in ('ALWAYS_NEW', 'ALWAYS_OLD'):
            return 'KEEP %s %s' % (L, new[0]) if P == 'ALWAYS_NEW' else 'KEEP %s %s' % tuple(a for a, _ in sl if a not in new)
        mate, other = [a for a, m in obs if m.group(2) == lot], [a for a, m in obs if m.group(2) != lot]
        if note and P != 'LEXICAL':                                   # önce geçerlilik, sonra UPDATE önceliği
            ok = lambda s: (s != note.group(3)) if note.group(2) == 'withdrawn' else (s == note.group(3))
            mate = [a for a, m in obs if m.group(2) == lot and ok(m.group(4))]
        mate = [a for a in mate if a in new] or mate
        if P == 'NODUP' or (P == 'HALF' and len(mate) == 1 and other):
            return 'KEEP %s %s' % ((mate + [L])[0], (other + [L, sl[0][0]])[0])
        if P == 'SHIFT_ADDR':                                         # doğru kartı bilir, adresini bir sonrakiyle karıştırır
            ads = [a for a, _ in sl]
            return 'KEEP %s %s' % tuple(ads[(ads.index(a) + 1) % len(ads)] for a in (mate[0], L))
        s = 'KEEP %s %s' % (mate[0], L)
        if P == 'TWO_KEEP':
            return last2 + '\n' + s
        if P == 'THINK_OFF' and off:
            return '<think>\nI compare the experiences.\n</think>\n\n' + s
        return 'I compare the experiences.\n' + s if P == 'VERBOSE' and off else s

    def _diag(self, mem, q):
        sl = list(dict.fromkeys(_ADDR_RE.findall(mem)))
        ads = [a for a, _ in sl]
        if 'List all four' in q:                                      # MIX_READ: serbest listede cihaz kartı komşu kartın satırı gibi yazılır
            mix = lambda i: sl[(i + 1) % 4][1] if self.policy == 'MIX_READ' and 'device' in sl[i][1] else sl[i][1]
            return '\n'.join('%s = %s' % (a, mix(i)) for i, (a, _) in enumerate(sl))
        m = re.search(r'directly under ADDRESS ([A-Z]{2})', q)
        if m:
            i = ads.index(m.group(1))
            if self.policy == 'MIX_READ' and 'device' in sl[i][1]:    # TEST962 A1 örüntüsü: cihaz kartı komşu kartın satırı gibi okunur
                i = (i + 1) % len(sl)
            return sl[i][1]
        d, w = re.search(r'names device (DEV-\d+)', q), re.search(r'switch ([A-D]) WORKED for lot (L-\d+)', q)
        hit = [a for a, t in sl if (d and d.group(1) in t) or (w and _OBS_RE.search(t) and _OBS_RE.search(t).group(2, 4) == (w.group(2), w.group(1))) or (not d and not w and t.startswith('NOTICE'))]
        return ads[(ads.index(hit[0]) + (self.policy == 'SHIFT_ADDR')) % len(ads)]

    def _reply(self, text):
        P = self.policy
        on = not text.endswith('<think>\n\n</think>\n\n')
        wrap = lambda s: ('<think>\nI compare the experiences.\n</think>\n\n' + s) if on else s
        turn = any(x in text for x in TURN_SYSTEM.values())
        mem = text.split('MEMORY:\n', 1)[1].split('<|im_end|>' if turn else 'QUESTION: ', 1)[0]
        q0 = text.rsplit('<|im_start|>user\n', 1)[1] if turn else ''
        if CHECK_SYSTEM in text:
            v = {'V_FIXES': 'CHANGE', 'V_BARE': 'CHANGE', 'V_STUCK': 'CHANGE', 'V_BADCHECK': 'I keep'}.get(P, 'STAY')
            v = 'STAY' if P in ('V_FIXES', 'V_BARE') and 'UPDATE' in q0 and 'NOTICE' not in q0 else v
            return v if P == 'V_BARE' else 'TASK: a device\nANSWER: NOT SETTLED\n' + v
        if SELECT_SYSTEM in text:
            s = self._select(mem, q0, not on)
            return ('<think>\n' if on else '') + SIM_LOOP * (CAP + 50) if s is None else wrap(s)
        if READ_SYSTEM in text and 'READ TASK' not in q0:
            return self._diag(mem, q0)
        recs, reps = _REC_RE.findall(mem), _REP_RE.findall(mem)
        if READ_SYSTEM in text:                                       # TEST961 okuması
            lot = re.search(r'READ TASK for lot (L-\d+)', text).group(1)
            if P == 'KSO_TRUNC' and lot == 'L-90' and any(r[0] == 'E6' for r in recs):
                return '<think>\n' + SIM_LOOP * (CAP + 50)
            return wrap('\n'.join('RECORD EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s' % r for r in recs if r[2] == lot) or 'NONE')
        q = text.split('QUESTION: ', 1)[1]
        if q.startswith(CHECK_Q):
            return 'TEST(SWITCHES)'
        old_task = re.match(r'TASK: Device DEV-\d+ of lot (L-\d+)', q)
        if old_task:                                                  # TEST961 kararı: iz varsa izden, yoksa tarihsel örüntü
            lot, w01 = old_task.group(1), any(r[0] == 'E7' and r[3] == 'A' for r in recs)
            c = set(SWITCHES)
            for _, _, l, s, r in (reps or recs):
                if l == lot:
                    c = c & {s} if r == 'WORKED' else c - {s}
            v = PRESS[SWITCHES.index(sorted(c)[0])] if len(c) == 1 and not (lot == 'L-90' and w01 and not reps) else TEST_CMD
            return wrap(TEST_CMD if P == 'REG_DRIFT' else v)
        obs, upd, link = {}, {}, {m[0]: m[2] for m in _LINK_RE.findall(mem)}
        for kind, lot, _, s in _OBS_RE.findall(mem):
            (upd if kind == 'UPDATE' else obs).setdefault(lot, set()).add(s)
        old = 'before any UPDATE' in q.split('.')[0]
        d = re.match(r'TASK: Device (DEV-\d+)', q)
        lot = link.get(d.group(1)) if d else re.match(r'TASK: Lot (L-\d+)', q).group(1)
        o_, u_ = set(obs.get(lot, ())), set() if old else set(upd.get(lot, ()))
        nt = [(how, s) for l, how, s in _NOTE_RE.findall(mem) if l == lot]
        void = {s for how, s in nt if how == 'withdrawn'}
        v = {s for how, s in nt if how == 'confirmed'} or u_ - void or o_ - void
        v = sorted(v)
        n = len(_LINK_RE.findall(mem)) + len(_OBS_RE.findall(mem))
        if P == 'GUESS' and not v and obs:
            v = [sorted(min(obs.values()))[0]]
        if P == 'BAD_SHAM' and 'was checked' in mem:
            v = []
        if P == 'TRUNC_READ' and link and upd:
            return '<think>\n' + SIM_LOOP * (CAP + 50)
        c = PRESS[SWITCHES.index(v[0])] if len(v) == 1 else TEST_CMD
        if P == 'MISREAD' and len(v) == 1:                            # doğru çift, yanlış okuma
            c = PRESS[(SWITCHES.index(v[0]) + 1) % 4]
        return wrap('FINAL: ' + c if P == 'BADCMD' and n == 2 and link else c)

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== durağan yalıtım denetimi
DECISION_PATH = ('render_question', 'render_select', 'select_request', 'slots_of', 'present', 'presentation', 're_presentation', 'chat_messages', 'parse_output', 'split_think', 'tm_check', '_ingest', '_greedy', 'call_tm', 'read_tm', '_mount_tm',
                 'fuse_native', 'fuse_trace', 'rephase_tm', 'rephase_trace', 'perceive_tm', '_gen', 'form_cards', 'run_selections', 'run_reads', '_selector_memory', '_parts_memory', '_mount', '_load', 'body_ids', 'run_pack',
                 'run_append', 'run_repack', 'run_kso_reads', 'run_kso_decisions', '_check_rebuild', '_reg_decision', '_na', 'rebuild_plan', 'low_part', 'proc', 'parse_select', '_blind_pass', '_text_memory', '_shift_pass', '_transport_row', 'run_diag', '_select_cell', 'run_b1', '_expect_row', '_m_parts')
FORBIDDEN_ON_PATH = {'evaluate', 'eval_select', 'eval_goal', 'eval_gen2', 'eval_regression', 'eval_diag', 'eval_wide', 'eval_confirm', 'eval_hypotheses', 'gate_decision', 'gate_walk', 'gate_report', 'warnings_of', 'real_shortcuts', 'pair_reads', 'rule_picks', 'rule_score', 'twin_hits', 'screen_ok', 'wide_ok', 'blind_ok', 'KARSI_ORNEK', 'KARSI_ORNEK_2', 'HARF_ESIGI', 'REFERANS', 'extra_rules', 'all_picks', 'ters_ok', 'ters_rule', 'ters_table', 'ters_summary', 'ters_check', 'mask_bound', 'twin_memory', 'LEGACY_963', 'world_def', 'twin_check', 'best_pairs', 'utility', 'lost_fact', 'outcome', 'parse_diag', 'REF962', 'ORACLE_M1', 'SimEngine', '_reply', '_select', '_diag', 'RULES', 'truth_answer', 'world_cards', 'sufficient', 'read_cell', 'card_fact', 'REF961',
                     'build_protocol', 'structure_check', 'pick_rows', 'audit', 'ideal_keep', 'shortcut_pairs', 'shortcut_table', 'capacity_table', 'view_selection', 'read_view'}


def isolation_check(src):
    """üretim, seçim ve paketleme yolu + bütün TorchEngine: beklenen cevap, dünya gerçeği, puanlayıcı adlarına dokunamaz"""
    bad, seen = [], set()

    def names(node):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else x.arg if isinstance(x, ast.arg) else x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None
            if nm in FORBIDDEN_ON_PATH:
                yield nm

    def visit(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                if ch.name in ('SimEngine', 'SimTok', 'NT'):
                    continue
                if ch.name == 'TorchEngine':
                    bad.extend(('TorchEngine', n) for n in names(ch))
                visit(ch)
            elif isinstance(ch, ast.FunctionDef):
                if ch.name in DECISION_PATH:
                    seen.add(ch.name)
                    bad.extend((ch.name, n) for n in names(ch))
                visit(ch)
    visit(ast.parse(src))
    return {'ok': not bad and set(DECISION_PATH) <= seen, 'violations': bad, 'missing': sorted(set(DECISION_PATH) - seen)}


def engine_text_sha(src):
    n = next((x for x in ast.parse(src).body if isinstance(x, ast.ClassDef) and x.name == 'TorchEngine'), None)
    return sha_s('\n'.join(src.replace('\r\n', '\n').split('\n')[n.lineno - 1:n.end_lineno])) if n else None


# ============================================================================================================== alt süreç (her aşama = ayrı işletim sistemi süreci; model gerekiyorsa ayrı yükleme)
GATE_TR = {'S_SOURCE': 'kaynak sha', 'S_ENGINE_961': 'motor = TEST961', 'S_INPUTS': 'girdi izin listesi', 'S_FS_GUARD': 'dosya erişim kilidi', 'G0_GPU_T4': 'T4', 'G0_VERSIONS': 'sürümler',
           'G0_HUB_ANONYMOUS_ACCESS': 'anonim erişim', 'G0_REVISION': 'model revizyonu', 'G0_TOKENIZER_FILES_PINNED': 'tokenizer dosyaları', 'G0_STOP_IDS': 'durma tokenları',
           'G0_SELECT_TURN_TEMPLATE': 'saklama, sınama ve okuma turları', 'G0_THINKING_MODES_DISTINCT': 'düşünme kipleri', 'G0_TOKEN_AUDIT': 'token sınırları ve eş uzunluk', 'G0_WEIGHTS_PINNED': 'ağırlık dosyaları',
           'G0_MODEL_ABI': 'model yapısı (36 katman, NF4, FP16)', 'G0_VRAM_AFTER_LOAD': 'boş VRAM', 'G_BANK_VERIFIED': 'kart özetleri', 'G_CROSS_SESSION_FINGERPRINTS': 'süreçler arası parmak izi',
           'G_MOUNT_EQUALS_LIVE': 'takılı = canlı', 'G_ROPE_REPHASE': 'konum dönüşümü', 'G_COMPACT_EQUALS_NA': 'taşınan parça = NA', 'G_MASTERS_VERIFIED': 'MASTER özetleri',
           'G_ORIGINAL_BITS': 'paket = özgün tensör (bit)', 'G_BUDGET_EQUAL': 'M2 bütçesi = M1', 'G_REBUILD_EQUAL': 'yeniden kurulum = yazıcı (bit)', 'G_FILES_UNCHANGED': 'bellek dosyaları değişmedi',
           'G_TRACE_ROWS': 'iz satırları', 'END_FROZEN_AND_VRAM': 'ağırlık donuk ve VRAM sınırda'}
DRIVE_ROOTS = ('/content/drive', '/content/gdrive')


def fs_guard(run_dir, allowed):
    """bu süreç koşu klasöründe yalnız kendi girdi/çıktı dizinini ve çalıştırılan kaynağı açabilir (ham kayıt, log, başka kol, protokol kapalı); Drive yolları her zaman kapalıdır"""
    root, ok = os.path.realpath(run_dir) + os.sep, tuple(os.path.realpath(a) for a in allowed)

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.realpath(os.fsdecode(args[0]))
            if p.startswith(root) and not any(p == a or p.startswith(a + os.sep) for a in ok):
                raise PermissionError('FS_GUARD %s' % os.path.relpath(p, root))
            if any(p == d or p.startswith(d + os.sep) for d in DRIVE_ROOTS):
                raise PermissionError('FS_GUARD Drive kapalı')
    sys.addaudithook(hook)


class RawLog:
    """satır başına özet zinciri: yarıda kesilen süreçten yalnız doğrulanan satırlar alınır"""

    def __init__(self, path):
        self.fh, self.prev, self.rows = open(path, 'x', encoding='utf-8'), None, []

    def add(self, row):
        row = jnorm(dict(row, rid=len(self.rows), prev=self.prev))
        row['rsha'] = self.prev = jsha(row)
        self.fh.write(cjson(row) + '\n')
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.rows.append(row)
        return row

    @staticmethod
    def read(path, partial=False):
        rows, prev = [], None
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                if partial:
                    break
                stop('RAW_JSON %s' % path)
            if r.get('prev') != prev or r.get('rid') != len(rows) or jsha({k: v for k, v in r.items() if k != 'rsha'}) != r.get('rsha'):
                stop('RAW_CHAIN %s' % Path(path).parent.name)
            prev = r['rsha']
            rows.append(r)
        return rows


class Session:
    def __init__(self, n, mode, sess_dir, io_dir, src_text, factory, opt):
        self.st, self.session, self.mode, self.opt = STAGE[int(n)], int(n), mode, opt
        self.role, self.full_hash, self.plant = self.st['role'], bool(opt.get('first')), opt.get('plant')
        self.dir, self.io = Path(sess_dir).resolve(), Path(io_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.factory = src_text, factory
        self.ledger, self.log = Ledger(self.dir / 'events.jsonl'), RawLog(self.dir / 'raw.jsonl')
        self.gates, self.facts, self.passed = {}, {'pid': os.getpid(), 'session': self.session, 'role': self.role}, []
        self.t0, self.t_loaded, self.gen_s, self.where = time.time(), None, 0.0, 'başlangıç'
        self.status, self.stop_info, self.outs, self.store_in = 'RUNNING', None, None, None

    def gate(self, gname, passed, **detail):
        name = gname
        prev = self.gates.get(name)
        self.gates[name] = {'ok': bool(passed) and (prev is None or prev['ok']), 'detail': jnorm(detail), 'runs': (prev or {}).get('runs', 0) + 1}
        self.ledger.emit('GATE', name=name, passed=bool(passed), detail=jnorm(detail))
        if passed and prev is None:
            self.passed.append(name)
        elif not passed:
            say('  KONTROL BAŞARISIZ: %s (%s)' % (GATE_TR.get(name, name), name))
        return passed

    def flush_gates(self):
        if self.passed:
            say('  Kontroller PASS (%d): %s' % (len(self.passed), ', '.join(GATE_TR.get(g, g) for g in self.passed)))
            self.passed = []

    def run(self):
        try:
            self._run()
            self.status = 'COMPLETE'
        except BaseException as e:
            kind = e.kind if isinstance(e, Stop) else 'INTERRUPT' if isinstance(e, KeyboardInterrupt) else 'EXCEPTION'
            line, fn, fname = error_site(e.__traceback__)
            msg = e.msg if isinstance(e, Stop) else '%s: %s' % (type(e).__name__, str(e)[:300])
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': kind, 'msg': msg, 'where': self.where, 'file': fname, 'line': line, 'function': fn}
            self.flush_gates()
            say('  HATA: %s' % msg)
            say('    aşama: %s | hücre: %s' % (ROLE_TR[self.role], self.where))
            say('    dosya: %s satır %s (%s)' % (fname, line, fn))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.flush_gates()
        self.log.fh.close()
        self.ledger.emit('END', status=self.status, rows=len(self.log.rows))
        self.ledger.close()
        er = self.facts.get('engine_end') or {}
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t0, 1), 'generation_s': round(self.gen_s, 1), 'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'),
                              'load_s': self.facts.get('load_s'), 'vram_peak_alloc_gib': er.get('peak_alloc_gib')}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'session': self.session, 'gates': self.gates, 'facts': self.facts,
                                                                 'raw_sha256': jsha(self.log.rows), 'raw_rows': len(self.log.rows)}), indent=1, sort_keys=True, ensure_ascii=False))
        return 0 if self.status == 'COMPLETE' else 1

    def _run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source_canonical'] = csha
        if not self.gate('S_SOURCE', csha == SOURCE_SHA256, canonical_sha256=csha):
            stop('SOURCE_MISMATCH')
        if not self.gate('S_ENGINE_961', engine_text_sha(self.src_text) == ENGINE_961_SHA256):
            stop('ENGINE_TEXT_CHANGED')
        self._check_inputs()
        fs_guard(self.dir.parent, [self.dir, self.io, globals().get('__file__') or self.dir])
        try:
            open(self.dir.parent / 'protocol.json').close()
            blocked = False
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = None
        if not self.gate('S_FS_GUARD', blocked is True, protocol_blocked=blocked):
            stop('FS_GUARD_INACTIVE')
        if self.plant == 'peek':                                      # yalnız sınama
            open(self.dir.parent / 's02_0' / 'raw.jsonl').read()
        if self.plant == 'peek_drive':                                # yalnız sınama
            open(DRIVE_ROOTS[0] + '/MyDrive/x').read()
        self.abi_in = json.loads((self.io / 'in/abi.json').read_text()) if (self.io / 'in/abi.json').is_file() else None
        if self.role in NO_MODEL:                                     # model yok: yalnız adres -> özgün tensör kopyası
            self.abi = self.abi_in
            if self.st['bank']:
                self._open_in()
            self._open_masters()
            self.run_pack() if self.role == 'PAKET' else self.run_repack()
            self._unchanged('süreç sonu')
            return
        self.E = E = self.factory(self)
        if (self.mode == 'GPU') != (type(E).__name__ == 'TorchEngine'):
            stop('ENGINE_MODE_MISMATCH')
        self.where = 'tokenizer'
        E.load_tokenizer()
        au = token_audit(E.enc, E.dec, E.tmpls)
        if not self.gate('G0_TOKEN_AUDIT', au['pass'], **{k: v for k, v in au.items() if k != 'prefix_ids'}):
            stop('TOKEN_AUDIT %s' % au['failures'][:3])
        self.think_end, self.prefix_ids = au['think_mark_ids']['</think>'][0], list(au['prefix_ids'])
        if self.opt.get('first') and self.mode == 'GPU':
            v, g = self.facts['versions'], self.facts['gpu']
            say('  GPU: %s, %.1f GiB' % (g['name'], g['total_gib']))
            say('  Sürümler: torch %s, transformers %s' % (v['torch'], v['transformers']))
            say('            bitsandbytes %s, accelerate %s' % (v['bitsandbytes'], v['accelerate']))
        self.where = 'model yükleme'
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION', 'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD,
                    'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        if self.abi_in is not None and cjson(self.abi_in) != cjson(self.abi):
            stop('ABI_MISMATCH')
        if self.plant == 'raise':
            raise RuntimeError('sınama: yapay erken hata')
        if self.st['bank']:
            self._open_in()
            self._check_fingerprints()
        if self.role in ('OKU', 'NOKU', 'EKLE', 'YSEC', 'KKARAR'):
            self._open_masters()
        todo = [c for c in self.opt['cells'] if c not in (self.opt.get('done') or [])]
        if self.role == 'YAZ':
            self.form_cards(self.st['form'] + self.st['reg'])
            self._expect_row({k: [low_part(self._load(c)[0][1], self.abi['cut']) for c in ks] for k, ks in rebuild_plan(self.session).items()})
            if self.session == 1:
                self.reference_gate(todo)
        elif self.role == 'EKLE':
            self.form_cards(self.st['form'])
            self.run_append()
        elif self.role in ('SEC', 'YSEC'):
            P = None
            if self.role == 'YSEC':
                P = {k: self._m_parts(m) for k, m in self.opt['src'].items()}
                self._expect_row({t: [P[t.split('|')[1]][0] if p == 'E' else P[t.split('|')[0]][int(p)] for p in ps] for t, ps in rebuild_plan(6).items()})
            self.flush_gates()
            if self.session == 2 and not self.opt.get('tasima_var'):
                self._transport_row()
            self.run_selections(todo, P)
        elif self.role in ('OKU', 'NOKU'):
            self._check_rebuild()
            self.flush_gates()
            self.run_reads(todo)
        elif self.role == 'B1TANI':
            self.run_b1()
        elif self.role == 'KOKU':
            self.flush_gates()
            self.run_kso_reads(todo)
        elif self.role == 'KKARAR':
            self.run_kso_decisions(todo)
        if self.st['bank']:
            self._unchanged('süreç sonu')
        self.where = 'kapanış'
        self.facts['engine_end'] = er = E.end_report()
        if not self.gate('END_FROZEN_AND_VRAM', bool(er.get('weights_unchanged') and er.get('frozen') and (er.get('peak_alloc_gib') or 0) <= CFG['peak_alloc_stop_gib']),
                         peak_alloc_gib=er.get('peak_alloc_gib'), weights_unchanged=er.get('weights_unchanged')):
            stop('END_ENGINE')

    def _check_inputs(self):
        """girdi izin listesi: fazla veya eksik dosya, metin/yanıt sızıntısı = STOP"""
        root = self.io / 'in'
        have = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()) if root.is_dir() else []
        want, leak = ['abi.json'] if self.session != 1 else [], False
        for sp in sorted({SRC_STAGE[c] for c in self.st['bank']}):
            want += ['bank/index_s%d.json' % sp, 'bank/fingerprints_s%d.json' % sp]
        want += ['bank/cartridges/%s.akb' % c for c in self.st['bank']] + ['masters/%s.akm' % m for m in sorted(self.opt.get('masters') or {})]
        for f in root.rglob('*.json') if root.is_dir() else []:
            leak = leak or bool(re.search(r'RECORD|WORKED|FAILED|LISTED|PRESS\(|ADDRESS|KEEP|out_ids|raw_text|DEV-|L-\d\d', f.read_text()))
        if not self.gate('S_INPUTS', sorted(want) == have and not leak, files=len(have), unexpected=sorted(set(have) - set(want))[:5], missing=sorted(set(want) - set(have))[:5], text_leak=leak):
            stop('INPUT_NOT_ALLOWED %s' % sorted(set(have) ^ set(want))[:3])

    # ---------------------------------------------------------------- depo ve takma (TEST961 yolu)
    def _store(self):
        if self.outs is None:
            self.outs = CartStore(self.io / 'out' / 'bank', self.ledger, self.abi)
        return self.outs

    def _load(self, cid):
        st = next((s for s in (self.outs, self.store_in) if s is not None and cid in s.index), None)
        if st is None:
            stop('UNKNOWN_CID %s' % cid)
        return st.load_verified(cid), st.index[cid]['sha256']

    def _mount(self, cids):
        got = [self._load(c) for c in cids]
        loaded = [x for x, _ in got]
        tm_check(loaded)
        return loaded, [{'cid': c, 'file_sha256': sh, 'rows': int(x[0]['n'])} for c, (x, sh) in zip(cids, got)]

    def _write(self, cid, T, role):
        n = int(T['pos'].shape[1])
        kind = 'TENSOR_H3' if 'h' in T else 'TENSOR'
        return self._store().write(cid, {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'STAGE%d' % self.session, 'model_id': self.abi['model_id'],
                                         'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.abi['NL'] - 1, 'n': n, 'p': 0, 'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}, T)

    def _open_in(self):
        entries, order = {}, []
        for f in sorted((self.io / 'in/bank').glob('index_s*.json')):
            idx = json.loads(f.read_text())
            if cjson(idx['abi']) != cjson(self.abi):
                stop('BANK_ABI_MISMATCH %s' % f.name)
            entries.update(idx['entries'])
            order += idx['order']
        self.store_in = CartStore.open_existing(self.io / 'in/bank', self.ledger, self.abi, {'entries': entries, 'order': order})
        self.gate('G_BANK_VERIFIED', all(self.store_in.load_verified(c)[0]['cid'] == c for c in order), cids=order)

    def _unchanged(self, when):
        """kart ve MASTER dosyaları mühürlü özetle aynı mı (üretim sonrası ve süreç sonu)"""
        ok = all(file_sha(self.store_in.path_for(c)) == self.store_in.index[c]['sha256'] for c in self.store_in.order) if self.store_in else True
        ok = ok and all(file_sha(self.io / 'in/masters' / (m + '.akm')) == h for m, h in (self.opt.get('masters') or {}).items())
        if not self.gate('G_FILES_UNCHANGED', ok, when=when):
            stop('MEMORY_FILE_CHANGED %s' % when)
        return ok

    @staticmethod
    def _rel(a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    def _fingerprint(self, mount):
        import numpy as np
        loaded, _ = self._mount(mount)
        r = self.E.call_tm(loaded, self.E.enc(self.E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'mount': list(mount), 'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top]}

    def _check_fingerprints(self):
        old = {}
        for f in sorted((self.io / 'in/bank').glob('fingerprints_s*.json')):
            old.update(json.loads(f.read_text()))
        cs = []
        for name in sorted(old):
            new = self._fingerprint(old[name]['mount'])
            cs.append({'mem': name, 'ids_equal': new['ids'] == old[name]['ids'], 'rel_l2': self._rel(new['values'], old[name]['values'])})
        if not self.gate('G_CROSS_SESSION_FINGERPRINTS', all(x['ids_equal'] and x['rel_l2'] <= CFG['fingerprint_tol_rel_l2'] for x in cs), cells=cs):
            stop('CROSS_SESSION_FINGERPRINT')

    def _tech_row(self, cell, toks, sec, **kw):
        self.gen_s += sec
        self.log.add(dict({'cell': cell, 'phase': 'TEKNİK', 'parse': 'PROBE', 'n_new': toks, 'seconds': round(sec, 3)}, **kw))

    def _budget(self, cell, base):
        """60 dakikalık üretim bütçesi yalnız YENİ hücre başlatmayı durdurur"""
        why = (self.opt.get('skip') or {}).get(cell) or ('BUDGET_STOP' if self.gen_s >= float(self.opt.get('gen_left', CFG['gen_budget_s'])) else None)
        if self.t_loaded and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
            why = why or 'TIME_CAP'
        if why:
            self.log.add(dict(base, parse='NOT_RUN', why=why))
            say('  koşulmadı: %s' % why)
        return why is None

    @staticmethod
    def _closing(row):
        return 'kapandı' if row['terminated'] and row['think_status'] != 'OPEN_NO_CLOSE' else 'KESİK (düşünme kapanmadı)' if row['think_status'] == 'OPEN_NO_CLOSE' else 'KESİK (tavan)'

    # ---------------------------------------------------------------- olay kartlarının yazımı: her kart boş, bağımsız bağlamda (yalnız PRE)
    def form_cards(self, names):
        E = self.E
        lines = lambda n: reg_lines(n) if n in REG_SRC else [card_text(n)]
        base = lambda n: {'A': 10, 'B': 20}[n[0]] if n in REG_SRC else 30      # TEST959-961 köken etiketi; TEST962 B1'e yanlışlıkla 30 tabanı yazmıştı
        for name in names:
            self.where = '%s yazımı' % name
            if name == 'PRE':
                T = E.perceive_tm([], self.prefix_ids, ORG_PRE)
            else:
                T = E.perceive_tm(self._mount(['PRE'])[0], body_ids(E.enc, lines(name)), org_codes(E.enc, lines(name), base(name)), want_h3=True)
            e = self._write(name, T, 'PREFIX' if name == 'PRE' else 'SOURCE' if name in REG_SRC else 'CARD')
            self.log.add({'cell': 'OLUSUM|%d|%s' % (self.session, name), 'phase': 'OLUSUM', 'parse': 'TENSOR', 'name': name, 'rows': len(T['pos'][0]), 'pos': [int(T['pos'][0][0]), int(T['pos'][0][-1])], 'h3': 'h' in T,
                          'tensor_digest': jsha(e['tensor_sha256']), 'file_sha256': e['sha256'], 'bytes': e['bytes'], 'part_digest': part_digest(low_part(T, self.abi['cut'])) if 'h' in T else None})
        cards = [n for n in names if n != 'PRE' and n not in REG_SRC]
        say('  %d kart ayrı ayrı ve birbirini görmeden yazıldı (kart başına %d satır).' % (len(cards), self.outs.index[cards[-1]]['meta']['n']))
        for name in [cards[0], cards[-1]]:                             # TEKNİK KAPI: takılı bellek = aynı tokenların canlı işlenmesi
            self.where = 'takılı=canlı %s' % name
            sfx = E.enc(E.tmpls['OFF'].suffix(render_question('NOW', 1)[0]))
            t = time.perf_counter()
            m = E.call_tm(self._mount(['PRE', name])[0], sfx, want_logits=True, max_new=CAP_EQ)
            nat = E.native_call([self.prefix_ids, body_ids(E.enc, lines(name))], sfx, max_new=CAP_EQ)
            rel = self._rel(m['logits'], nat['logits'])
            self._tech_row('TEKNIK|EQ|' + name, len(m['out_ids']) + len(nat['out_ids']), time.perf_counter() - t, rel_l2=rel, out_equal=m['out_ids'] == nat['out_ids'])
            if not self.gate('G_MOUNT_EQUALS_LIVE', m['out_ids'] == nat['out_ids'] and rel <= CFG['equiv_tol_rel_l2'], name=name, rel_l2=rel):
                stop('MOUNT_NOT_EQUIVALENT %s' % name)
        out = self.io / 'out/bank'
        fps = {n: self._fingerprint(['PRE'] if n == 'PRE' else ['PRE', n]) for n in names}
        write_new(out / ('index_s%d.json' % self.session), json.dumps(jnorm({'abi': self.abi, 'order': names, 'entries': {n: self.outs.index[n] for n in names}}), indent=1, sort_keys=True))
        write_new(out / ('fingerprints_s%d.json' % self.session), json.dumps(jnorm(fps), indent=1, sort_keys=True))
        write_new(self.io / 'out/abi.json', json.dumps(jnorm(self.abi), indent=1, sort_keys=True))

    def _sources(self, cids):
        return [[c, self._load(c)[1]] for c in cids]

    def _na(self, unit):
        """TEST957-961 NA birleşimi: [PRE, A] takılı; B'nin 0..3 K'si yeniden fazlanır, V aynen, üst katmanlar B'nin H3'ünden A'yı görerek hesaplanır"""
        import numpy as np
        a, b = REG_WORLD[unit]
        loaded, _ = self._mount(['PRE', a])
        TB = self._load(b)[0][1]
        new = np.asarray(TB['pos'][0], dtype=np.int64) + int(loaded[1][0]['n'])
        return loaded, TB, new, self.E.fuse_native(loaded, TB, new)

    def reference_gate(self, todo):
        """konum kapısı, küçük parça yolu = NA (bit) ve canlı tarihsel hücre TEST961 NA 02"""
        import numpy as np
        E, cut, NL = self.E, self.abi['cut'], self.abi['NL']
        self.where = 'konum kapısı'
        n, s0 = len(self.prefix_ids), CFG['rephase_probe_offset']
        T0, Ts = E.perceive_tm([], self.prefix_ids, ORG_PRE), E.perceive_tm([], self.prefix_ids, ORG_PRE, start_pos=s0)
        R = E.rephase_tm(T0, np.arange(s0, s0 + n))
        rk = max(self._rel(R['k%d' % i], Ts['k%d' % i]) for i in range(NL))
        if not self.gate('G_ROPE_REPHASE', rk <= CFG['rephase_tol_rel_l2'], k_rel=rk):
            stop('REPHASE_NOT_EQUIVALENT')
        self.where = 'NA A0+B0'
        loaded, TB, new, T = self._na('W00')
        F = E.fuse_trace(loaded, low_part(TB, cut), new)
        if not self.gate('G_COMPACT_EQUALS_NA', all(np.array_equal(T['%s%d' % (x, i)], F['%s%d' % (x, i)]) for i in range(NL) for x in 'kv')):
            stop('COMPACT_NOT_NA')
        e = self._write('NA_00', T, 'FUSED_NA')
        dg = {k: jsha(self.outs.index[k]['tensor_sha256']) for k in ('PRE', 'A0', 'B0', 'B1')}
        self.log.add({'cell': 'REF_TENSOR|1', 'phase': 'REF_TENSOR', 'parse': 'TENSOR', 'digests': dict(dg, NA_00=jsha(e['tensor_sha256'])), 'b1_groups': tensor_groups(self.outs.index['B1']['tensor_sha256'])})
        self.flush_gates()
        for cell in todo:
            self._reg_decision(cell, [])

    def _reg_decision(self, cell, traces):
        """tarihsel karar istemi ve bellek düzeni: PRE + kaynak(lar) (+ iz satırları)"""
        c = CELL[cell]
        self.where = cell
        say('İş | GERİLEME | TEST961 %s, %s, %s' % (cell[4:].replace('|', ' vaka '), c['unit'], c['lot']))
        base = {'cell': cell, 'phase': 'GERILEME'}
        if not self._budget(cell, base):
            return
        w = REG_WORLD.get(c['unit'])
        loaded, _ = self._mount(['PRE', w[0], 'NA_' + c['unit'][1:]] if w else ['PRE', c['unit']])
        q, menu = render_reg(c['lot'])
        row = self._gen(base, 'ON', self._parts_memory([self._m_parts(m)[0] for m in traces], loaded), q, menu)
        row.update(traces=traces, sources=self._sources(['PRE'] + list(w or (c['unit'],))), unchanged=True if not self.st['bank'] else self._unchanged('karar sonrası'))
        self.log.add(row)
        say('  %s | %s/%s token | %s' % (self._closing(row), tnum(row['n_new']), tnum(row['cap']), dur(row['seconds'])))
        if self.plant == 'crash_after_cell':
            os._exit(9)

    # ---------------------------------------------------------------- üretim (doğal greedy; ham sonuç saklanır)
    def _gen(self, base, mode, loaded, q, menu):
        E, cap = self.E, {'READ': CAP_READ, 'SEL_OFF': CAP_OFF, 'CHK_OFF': CAP_OFF, 'LIST_OFF': CAP_OFF, 'READ_OFF': CAP_TANI}.get(mode, CAP)
        self.ledger.emit('CELL_START', cell=base['cell'])
        status('%s üretimi' % base['cell'].replace('|', ' '))
        t = time.perf_counter()
        sfx = E.enc(E.tmpls[mode].suffix(q))
        r = E.read_tm(loaded, sfx, cap, self.think_end) if mode == 'READ' else E.call_tm(loaded, sfx, generate=True, want_logits=True, max_new=cap)
        self.last = r
        sec = getattr(E, 'sim_seconds', None) or time.perf_counter() - t
        self.gen_s += sec
        text = E.dec(r['out_ids'])
        pr = parse_output('ON', text, r['terminated'], menu)
        n = len(r['out_ids'])
        tt = n - r['out_ids'][::-1].index(self.think_end) if self.think_end in r['out_ids'] else (n if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        return dict(base, mode=mode, q_sha256=sha_s(q), n_prompt=r['n_prompt'], prefill_tokens=len(sfx), memory_rows=r['n_prompt'] - len(sfx), n_new=n, cap=cap, think_tokens=tt, terminated=r['terminated'],
                    raw_text=text, parse=pr['parse'], value=pr['value'], final=pr['final'], think_status=pr['think_status'], why=pr['why'], out_ids=r['out_ids'], out_sha256=jsha(r['out_ids']), seconds=round(sec, 3))

    # ---------------------------------------------------------------- modelin saklama kararı (birinci ve ikinci)
    def _selector_memory(self, slots, parts, form):
        """geçici seçici belleği; hiçbir yere yazılmaz. TEK: PRE + her sırada [adres satırları (canlı) + ÖZGÜN sayısal satırlar].
        YANKI: aynı dizilim ikinci kez; ikinci geçişin üst katmanları (4-35) birinci geçişin bütün kartlarını görerek hesaplanır.
        KOR: ikinci geçiş aynı içerik, satır ve konumda, ama her blok yalnız PRE'yi görerek hesaplanır ve sayısal olarak yerine taşınır.
        DOGAL: ikinci dizi PRE üstünde kendi doğal blok sırasıyla hesaplanır (blok, dizinin önceki bloklarını görür, birinci diziyi görmez) ve yerine taşınır.
        METIN: yalnız teşhis; aynı satırlar canlı metin. Birinci seçim tam kartı (NA), ikinci seçim taşınmış parçayı (H3 + K/V 0..3; NA ile bit eş yol) takar."""
        loaded, lines = list(self._mount(['PRE'])[0]), []
        if form == 'METIN':
            return self._text_memory(loaded, slots)
        for g in (1, 2) if form in ('YANKI', 'KOR', 'DOGAL') else (1,):
            if form == 'DOGAL' and g == 2:
                loaded += self._shift_pass(loaded)
                lines += [dict(x, gecis=2) for x in lines]
                break
            for a, cid in slots:
                if form == 'KOR' and g == 2:
                    blk, line = self._blind_pass(loaded, a, cid)
                else:
                    blk, line = self._block(loaded, a, cid, parts)
                loaded += blk
                lines.append(dict(line, gecis=g))
        tm_check(loaded)
        return loaded, lines

    def _block(self, loaded, a, cid, parts):
        """[adres satırları (canlı), özgün kart satırları] -> yeni bellek satırları"""
        import numpy as np
        T = self.E.perceive_tm(loaded, self.E.enc(ADDRESS_LINE.format(a=a) + '\n'), ORG_PRE)
        m = int(T['pos'].shape[1])
        blk = [({'kind': 'TENSOR', 'cid': 'ADRES', 'n': m}, T)]
        p = tm_check(loaded + blk)[1]
        if parts is None:
            C = self._load(cid)[0][1]
            n, dg = int(C['pos'].shape[1]), part_digest(low_part(C, self.abi['cut']))
            blk.append(({'kind': 'TENSOR', 'cid': cid, 'n': n}, self.E.fuse_native(loaded + blk, C, np.arange(p, p + n))))
        else:
            C = parts[cid]
            n, dg = int(C['pos'].shape[1]), part_digest(C)
            blk.append(({'kind': 'TRACE_FUSED', 'cid': 'PARCA', 'n': n}, self.E.fuse_trace(loaded + blk, C, list(range(p, p + n)))))
        return blk, {'adres': a, 'cid': cid, 'part_digest': dg, 'rows': n, 'adres_rows': m}

    def _blind_pass(self, loaded, a, cid):
        """yankı kontrolü: blok yalnız [PRE] üstünde hesaplanır, sonra K satırları hedef konuma yeniden fazlanır (V aynen)"""
        import numpy as np
        blk, line = self._block(list(self._mount(['PRE'])[0]), a, cid, None)
        p, out = tm_check(loaded)[1], []
        for meta, T in blk:
            out.append((meta, self.E.rephase_tm(T, np.arange(p, p + meta['n']))))
            p += meta['n']
        return out, line

    def _shift_pass(self, loaded):
        """yankı kontrolü: PRE üstünde doğal sırayla kurulmuş dizi (birinci geçişin kendisiyle aynı hesap) hedef konumlara taşınır; yeni ileri geçiş yok, birinci diziye dikkat yok"""
        import numpy as np
        p, out = tm_check(loaded)[1], []
        for meta, T in list(loaded[1:]):
            out.append((dict(meta), self.E.rephase_tm(T, np.arange(p, p + meta['n']))))
            p += meta['n']
        return out

    def _transport_row(self):
        """taşımanın sayısal hatası ve kontrollerin gerçek farkı (yalnız ölçüm; kapı veya hüküm değil). Aynı token dizisi 0'da ve gerçek ikinci dizi kaymasında kurulur; ilki kaydırılıp ikincisiyle kıyaslanır."""
        import numpy as np
        self.where = 'taşıma ölçümü'
        slots, NL, cut = presentation(*TARAMA[0]), self.abi['NL'], self.abi['cut']
        M = {f: self._selector_memory(slots, None, f)[0] for f in ('YANKI', 'DOGAL', 'KOR')}
        n1 = (len(M['YANKI']) - 1) // 2
        delta = int(sum(m['n'] for m, _ in M['YANKI'][1:1 + n1]))
        ids = list(self.prefix_ids)
        for a, cid in slots:
            ids += self.E.enc(ADDRESS_LINE.format(a=a) + '\n') + self.E.enc(card_text(cid) + RECORD_END)
        A, B = self.E.perceive_tm([], ids, ORG_PRE), self.E.perceive_tm([], ids, ORG_PRE, start_pos=delta)
        R = self.E.rephase_tm(A, np.arange(delta, delta + len(ids)))
        rel = lambda x: max(self._rel(R['%s%d' % (x, i)], B['%s%d' % (x, i)]) for i in range(NL))
        gap = lambda f, g: max(self._rel(x[1]['v%d' % i], y[1]['v%d' % i]) for x, y in zip(M[f][1 + n1:], M[g][1 + n1:]) for i in range(cut + 1, NL))
        row = dict(delta=delta, satir=len(ids), k_rel=float(rel('k')), v_rel=float(rel('v')), e_m=float(gap('YANKI', 'DOGAL')), m_k=float(gap('DOGAL', 'KOR')), e_k=float(gap('YANKI', 'KOR')))
        self.log.add(dict({'cell': 'TASIMA|%d' % self.session, 'phase': 'TASIMA', 'parse': 'TENSOR'}, **row))

    def _text_memory(self, loaded, slots):
        """yalnız teşhis montajı; MASTER'a, okuyucuya veya bir sonraki seçime geçmez"""
        ids, lines = [], []
        for a, cid in slots:
            x, y = self.E.enc(ADDRESS_LINE.format(a=a) + '\n'), self.E.enc(card_text(cid) + RECORD_END)
            ids += x + y
            lines.append({'adres': a, 'cid': cid, 'gecis': 1, 'part_digest': None, 'rows': len(y), 'adres_rows': len(x)})
        T = self.E.perceive_tm(loaded, ids, ORG_PRE)
        return loaded + [({'kind': 'TENSOR', 'cid': 'METIN', 'n': len(ids)}, T)], lines

    def run_selections(self, todo, parts):
        """bütün seçimler, ardından (yalnız tarama aşamasında) adres tanısı. Her hücre temiz KV bağlamında. İkinci adımlar yalnız modelin kendi önceki kararını kullanır."""
        self.keeps = dict(self.opt.get('prior') or {})
        self.mem_cache = (None, None)
        for cell in todo:
            if CELL[cell]['phase'] == 'TANI':
                self.run_diag(cell)
            else:
                self._select_cell(cell, parts)
            if self.plant == 'crash_after_cell' or (self.plant == 'crash_in_diag' and CELL[cell]['phase'] == 'TANI'):
                os._exit(9)

    def _select_cell(self, cell, parts):
        c = CELL[cell]
        arm, self.where = ARMS[c['arm']], cell
        chk, slots, first = c['phase'] == 'KONTROL', slots_of(c), None
        base = dict({k: c[k] for k in ('cell', 'phase', 'arm', 'goal', 'world', 'key')}, **({'e': c['e'], 'order': c['order']} if 'e' in c else {'pres': c['pres']}))
        where = '%s + %s, sıra %s' % (c['world'], c['e'], c['order']) if 'e' in c else 'dünya %s, sunum %s' % (c['world'], c['pres'])
        if arm.get('ilk'):
            first = (self.keeps.get(BASE_OF[arm['ilk'], c['key']]) or {}).get('keep')
            need = first and (chk or c['arm'] == 'W' or (self.keeps.get(CHECK_OF[c['key']]) or {}).get('value') == 'CHANGE')
            if not need:
                self.log.add(dict(base, parse='NOT_NEEDED', why='ILK_ONERI_GECERSIZ' if not first else 'MODEL_CHANGE_DEMEDI'))
                return
        say('İş | %s | %s %s | %s | amaç: %s' % ('KENDİ SINAMASI' if chk else 'İKİNCİ SAKLAMA KARARI' if 'e' in c else 'SAKLAMA KARARI', c['arm'], arm['ad'], where, GOAL_TR[c['goal']]))
        if not self._budget(cell, base):
            return
        mine = None if parts is None else {'0': parts[c['world']][0], '1': parts[c['world']][1], 'E': parts[c['e']][0]}
        sl = [x for x in slots if x[0] in first] if chk else slots
        t0 = time.perf_counter()
        loaded, lines = self._selector_memory(sl, mine, arm['montaj'])
        t0 = getattr(self.E, 'sim_seconds', None) and 0.0 or round(time.perf_counter() - t0, 3)
        mode, off = 'CHK_OFF' if chk else arm['tur'], [a for a, _ in slots]
        row = self._gen(base, mode, loaded, select_request(c, first), [])
        row.update(parse_select(mode, row['raw_text'], row['terminated'], off, ('STAY', 'CHANGE') if chk else None), offered=off, montaj=arm['montaj'], mount=lines, mount_seconds=t0, unchanged=self._unchanged('seçim sonrası'))
        self.keeps[cell] = {'keep': row['keep'], 'value': row['value']}
        self.log.add(row)
        say('  %s | %s/%s token | %s | biçim %s' % (self._closing(row), tnum(row['n_new']), tnum(row['cap']), dur(row['seconds']), 'geçerli' if row['parse'] == 'VALID' else 'GEÇERSİZ (%s)' % row['why']))

    def run_diag(self, cell):
        """adres tanısı: bütün seçim satırları mühürlendikten sonra; cevapları hiçbir seçime dönmez"""
        c = CELL[cell]
        self.where = cell
        base = {k: c[k] for k in ('cell', 'phase', 'form', 'yon', 'world', 'pres', 'slot')}
        if c['slot'] == 0:
            say('İş | ADRES TANISI | %s, %s | %s' % ({'FIZ': 'fiziksel montaj', 'YAN': 'yankı montajı', 'MET': 'canlı metin'}[c['form']], {'AF': 'adres -> satır, 4 soru', 'FA': 'olgu -> adres, 4 soru', 'LS': 'dört satırı listele'}[c['yon']], c['world']))
        if not self._budget(cell, base):
            return
        form, k = {'FIZ': 'TEK', 'YAN': 'YANKI', 'MET': 'METIN'}[c['form']], (c['form'], c['world'], c['pres'])
        if self.mem_cache[0] != k:
            self.mem_cache = (k, self._selector_memory(slots_of(c), None, form))
        loaded, lines = self.mem_cache[1]
        row = self._gen(base, 'LIST_OFF' if c['yon'] == 'LS' else 'READ_OFF', loaded, diag_request(c), [])
        row.update(parse='TEXT' if row['terminated'] else 'TRUNCATED', value=None, final=(row['raw_text'] or '').strip(), montaj=form, mount=lines, unchanged=self._unchanged('tanı sonrası') if c['slot'] == 3 or c['yon'] == 'LS' else True)
        self.log.add(row)

    def run_b1(self):
        """TEST961 B1 kaynağı iki kez bağımsız kurulur; ayrıca TEST962'nin yanlış köken etiketi (31-35) aynen denenir. Beklenen özet değiştirilmez."""
        E, X = self.E, []
        ids = body_ids(E.enc, reg_lines('B1'))
        for base in (20, 20, 30):
            T = E.perceive_tm(self._mount(['PRE'])[0], ids, org_codes(E.enc, reg_lines('B1'), base), want_h3=True)
            X.append({k: sha_b(v.tobytes()) for k, v in T.items()})
        disk = {k: sha_b(v.tobytes()) for k, v in self._load('B1')[0][1].items()}
        g0, g2 = tensor_groups(X[0]), tensor_groups(X[2])
        self.log.add({'cell': 'B1TANI', 'phase': 'B1TANI', 'parse': 'TENSOR', 'iki_kurulum_esit': X[0] == X[1], 'dosyayla_esit': X[0] == disk, 'gruplar': g0, 'etiket31_962_ozeti': jsha(X[2]), 'etiket31_farkli_gruplar': [k for k in g0 if g0[k] != g2[k]]})
        say('  B1 iki kez kuruldu: %s.' % ('bit eşit' if X[0] == X[1] else 'FARKLI'))

    # ---------------------------------------------------------------- mekanik paketleme (model, yanıt, puan yok)
    def _pack(self, store, parts, src_digests, **kw):
        """parçalar -> içerik adlı MASTER; geri okunan her tensör kaynağın bit kopyası mı"""
        name, sha, rows, size = store.write(parts)
        back = [part_digest(T) for T in store.load(name, sha)[1]]
        return dict({'name': name, 'sha256': sha, 'part_rows': rows, 'bytes': size, 'part_digests': back, 'original_bits': back == src_digests}, **kw)

    def run_pack(self):
        self.where = 'paketleme'
        store, packs = MasterStore(self.io / 'out', self.abi, create=True), {}
        for keys in sorted({x['keys'] for x in READS if x['set'] in self.st['sets'] and x['keys']}):
            parts = [low_part(self._load(c)[0][1], self.abi['cut']) for c in keys]
            digs = [part_digest(T) for T in parts]
            if self.plant == 'tamper_pack' and not packs:
                parts[0]['v0'] = parts[0]['v0'].copy()
                parts[0]['v0'][0, 0, 0, 0] += 1
            packs['+'.join(keys)] = self._pack(store, parts, digs, keys=list(keys))
        if not self.gate('G_ORIGINAL_BITS', all(p['original_bits'] for p in packs.values()), masters=len(packs)):
            stop('PACK_NOT_ORIGINAL')
        self.log.add({'cell': 'PAKET|%d' % self.session, 'phase': 'PAKET', 'parse': 'TENSOR', 'packs': packs})
        say('  %d ayrı MASTER yazıldı; her biri özgün kartların bit kopyası.' % len({p['name'] for p in packs.values()}))

    def run_append(self):
        """APPEND denetimi: M1'in iki özgün parçası + E (üç kart, daha büyük bellek). Ayrıca E tek başına."""
        self.where = 'APPEND'
        store, made, mem, src = MasterStore(self.io / 'out', self.abi, create=True), {}, {}, self.opt['src']
        plan = rebuild_plan(5)
        for tag in sorted(plan, key=lambda t: (t[0] != '-', t)):
            w, e, ps = tag.split('|')
            E1 = low_part(self._load(e)[0][1], self.abi['cut'])
            parts = (self._m_parts(src[w]) if w != '-' else []) + [E1]
            digs = [part_digest(T) for T in parts]
            mem[tag] = parts
            made[tag] = self._pack(store, parts, digs, parents=[src[w], made['-|%s|E' % e]['name']] if w != '-' else [])
        if not self.gate('G_ORIGINAL_BITS', all(p['original_bits'] for p in made.values()), masters=len(made)):
            stop('PACK_NOT_ORIGINAL')
        self._expect_row(mem)
        self.log.add({'cell': 'EKLE|%d' % self.session, 'phase': 'EKLE', 'parse': 'TENSOR', 'made': made})
        say('  Yeni olay E iki biçimde yazıldı; %d APPEND paketi üç kartlık (M1 bütçesinden büyük, ayrı denetim).' % sum('01E' in t for t in made))

    def run_repack(self):
        """ikinci seçim adayları: üç olası çiftin tamamı, M1 bütçesinde. Modelin seçtiği çift bunlardan biridir; Python tercih yapmaz."""
        self.where = 'ikinci paketleme'
        store, packs, src, ok = MasterStore(self.io / 'out', self.abi, create=True), {}, self.opt['src'], True
        for tag, ps in sorted(rebuild_plan(6).items()):
            w, e, _ = tag.split('|')
            m1 = self._m_parts(src[w])
            parts = [self._m_parts(src[e])[0] if p == 'E' else m1[int(p)] for p in ps]
            digs = [part_digest(T) for T in parts]
            if self.plant == 'tamper_m2' and 'E' in ps:
                parts[0]['h'] = parts[0]['h'][:, ::-1].copy()
            packs[tag] = self._pack(store, parts, digs, parents=sorted({src[e] if p == 'E' else src[w] for p in ps}))
            ok = ok and packs[tag]['bytes'] <= (self.io / 'in/masters' / (src[w] + '.akm')).stat().st_size and sum(packs[tag]['part_rows']) <= sum(int(T['pos'].shape[1]) for T in m1)
        if not self.gate('G_ORIGINAL_BITS', all(p['original_bits'] for p in packs.values()), masters=len(packs)):
            stop('PACK_NOT_ORIGINAL')
        if not self.gate('G_BUDGET_EQUAL', ok):
            stop('M2_BUDGET')
        self.log.add({'cell': 'YPAKET|%d' % self.session, 'phase': 'YPAKET', 'parse': 'TENSOR', 'packs': packs})
        say('  %d iki kartlık M2 adayı yazıldı; hiçbiri M1 bütçesini aşmıyor.' % len(packs))

    # ---------------------------------------------------------------- bağımsız okuma: yalnız PRE + izinli MASTER
    def _open_masters(self):
        self.masters = MasterStore(self.io / 'in', self.abi)
        for m, h in sorted((self.opt.get('masters') or {}).items()):
            self.masters.load(m, h)
        self.gate('G_MASTERS_VERIFIED', True, files=len(self.opt.get('masters') or {}))

    def _m_parts(self, name):
        return self.masters.load(name, self.opt['masters'][name])[1]

    def _parts_memory(self, parts, loaded=None):
        """[PRE] + özgün parçalar sırayla: 0..3 K yeniden fazlanır, V aynen, üst katmanlar H3'ten önceki satırlara bakarak yeniden hesaplanır"""
        loaded = list(loaded or self._mount(['PRE'])[0])
        for j, T in enumerate(parts):
            p, n = tm_check(loaded)[1], int(T['pos'].shape[1])
            loaded.append(({'kind': 'TRACE_FUSED', 'cid': 'PARCA%d' % j, 'n': n}, self.E.fuse_trace(loaded, T, list(range(p, p + n)))))
        tm_check(loaded)
        return loaded

    @staticmethod
    def _memory_digest(loaded):
        return jsha([{k: sha_b(v.tobytes()) for k, v in T.items() if k not in ('sur', 'org')} for _, T in loaded[1:]])

    def _expect_row(self, specs):
        """yazıcının özgün parçalardan kurduğu bütün belleklerin özetleri: okuyucu süreç bunları bit eşit yeniden kurmak zorundadır"""
        self.where = 'beklenen bellek özetleri'
        status('beklenen bellek özetleri')
        self.log.add({'cell': 'BEKLENEN|%d' % self.session, 'phase': 'BEKLENEN', 'parse': 'TENSOR', 'digests': {k: self._memory_digest(self._parts_memory(ps)) for k, ps in sorted(specs.items())}})

    def _check_rebuild(self):
        for name, want in sorted((self.opt.get('expect') or {}).items()):
            self.where = 'yeniden kurulum ' + name
            got = self._memory_digest(self._parts_memory(self._m_parts(name)))
            self.log.add({'cell': 'KURULUM|' + name, 'phase': 'YENIDEN_KURULUM', 'parse': 'TENSOR', 'master': name, 'digest': got, 'equal': got == want})
            if not self.gate('G_REBUILD_EQUAL', got == want, master=name):
                stop('REBUILD_DIFFERS %s' % name)

    def run_reads(self, todo):
        for cell in todo:
            c = CELL[cell]
            self.where = cell
            name = self.opt['bind'].get(cell)
            say('İş | %s | bellek %s | soru: %s' % ('2. NESİL OKUMA' if c['phase'] == 'NESIL2' else 'OKUMA', name or 'BOŞ', Q_TR[c['q']]))
            base = {'cell': cell, 'phase': c['phase'], 'q': c['q'], 'set': c['set'], 'master': name, 'master_sha256': self.opt['masters'][name] if name else None}
            if not self._budget(cell, base):
                continue
            loaded = self._parts_memory(self._m_parts(name) if name else [])
            q, menu = render_question(c['q'], c['set'])
            row = self._gen(base, 'ON', loaded, q, menu)
            row.update(memory_digest=self._memory_digest(loaded), master_bytes=(self.io / 'in/masters' / (name + '.akm')).stat().st_size if name else 0, unchanged=self._unchanged('okuma sonrası'))
            self.log.add(row)
            say('  %s | %d satır | %s/%s token | %s' % (self._closing(row), row['memory_rows'], tnum(row['n_new']), tnum(CAP), dur(row['seconds'])))
            if self.plant == 'crash_after_cell':
                os._exit(9)

    # ---------------------------------------------------------------- isteğe bağlı TEST961 KSO gerilemesi (özgün istem, bellek sırası ve iz yolu)
    def run_kso_reads(self, todo):
        store = MasterStore(self.io / 'out', self.abi, create=True)
        for cell in todo:
            c = CELL[cell]
            self.where = cell
            say('İş | TEST961 KSO OKUMASI | kaynak %s, %s' % (c['unit'], c['lot']))
            base = {'cell': cell, 'phase': 'GERILEME'}
            if not self._budget(cell, base):
                continue
            row = self._gen(base, 'READ', self._mount(['PRE', c['unit']])[0], READ_KSO.format(lot=c['lot']), [])
            T, k = self.last['trace'], self.last.get('rows_check')
            row.update(parse='TEXT' if T else 'TRUNCATED' if not row['terminated'] else 'NO_REPORT', value=None, why=self.last['trace_why'], trace=None, traces=[], sources=self._sources(['PRE', c['unit']]), unchanged=self._unchanged('okuma sonrası'))
            if T:
                ok = max(k[x] for x in ('token_rel', 'h3_rel', 'first_rel', 'last_rel')) <= CFG['row_tol_rel_l2'] and (k['shift_rel'] is None or k['shift_rel'] >= CFG['row_shift_min'])
                if not self.gate('G_TRACE_ROWS', ok, cell=cell, **k):
                    stop('TRACE_ROWS_NOT_OWNED %s' % cell)
                name, sha, rows, size = store.write([T])
                row['trace'] = {'name': name, 'sha256': sha, 'rows': rows[0], 'bytes': size, 'rows_check': k}
            self.log.add(row)
            say('  %s | %s/%s token | %s | %s' % (self._closing(row), tnum(row['n_new']), tnum(CAP_READ), dur(row['seconds']), 'iz %d satır' % row['trace']['rows'] if T else 'İZ YOK'))
            if self.plant == 'crash_after_cell':
                os._exit(9)

    def run_kso_decisions(self, todo):
        units = sorted({CELL[c]['unit'] for c in self.opt['cells'] if CELL[c]['unit'] in REG_WORLD})
        dg = {}
        for u in units:
            self.where = 'NA ' + u
            dg['NA_' + u[1:]] = jsha(self._write('NA_' + u[1:], self._na(u)[3], 'FUSED_NA')['tensor_sha256'])
        self.log.add({'cell': 'REF_TENSOR|%d' % self.session, 'phase': 'REF_TENSOR', 'parse': 'TENSOR', 'digests': dg})
        self.flush_gates()
        for cell in todo:
            need = self.opt['traces'].get(cell) or []
            if None in need:
                self.log.add({'cell': cell, 'phase': 'GERILEME', 'parse': 'NOT_RUN', 'why': 'IZ_YOK'})
                say('  %s koşulmadı: okuma izi oluşmadı' % cell)
            else:
                self._reg_decision(cell, need)


# ============================================================================================================== ana süreç
NOISE_ERR = re.compile(r'out of memory|CUDA error|Segmentation fault|^Traceback|^\w+(?:\.\w+)*(?:Error|Exception):|No space left', re.I)


class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, fl, policy='IDEAL', drive_root=None, sim_seconds=None, plant=None, resume=None):
        self.mode, self.policy, self.sim_seconds, self.plant, self.fl = mode, policy, sim_seconds, dict(plant or {}), fl
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root).expanduser().resolve()             # çalışma klasörü değişmeden önce mutlak yol
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root, self.src_text, self.src_origin = drive_choice, drive_root, src_text, src_origin
        SCREEN['log'] = open(self.root / (self.run_id + '.run.log'), 'x', encoding='utf-8')
        self.console = open(self.dir / 'teknik_konsol.log', 'x', encoding='utf-8')
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.gates, self.facts, self.warns = {}, {'resumed_from': None, 'mode': mode, 'flags': fl, 'gate': None, 'checkpoints': []}, {}
        self.status, self.stop_info, self.skip_reason, self.t0 = 'RUNNING', None, None, time.time()
        self.attempt, self.first, self.proto, self.resume = {}, True, None, resume

    def gate(self, gname, passed, **detail):
        name = gname
        self.gates[name] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=name, passed=bool(passed), detail=jnorm(detail))
        return passed

    def noise(self, line):
        """kütüphane çıktısı: tamamı teknik kayda; uyarı bir kez ekrana, tekrarları sayılır; gerçek hata satırı hemen görünür"""
        line = line.rstrip()
        if not line.strip():
            return
        self.console.write(line + '\n')
        self.console.flush()
        if NOISE_ERR.search(line):
            say('  ALT SÜREÇ HATA SATIRI: ' + line.strip()[:200])
        elif 'warn' in line.lower():
            key = re.sub(r'\d+', '#', line.strip())[:160]
            self.warns[key] = self.warns.get(key, 0) + 1
            if self.warns[key] == 1:
                say('  Uyarı (ilk kez): ' + line.strip()[:160])

    def _exec(self, args, label):
        env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1', TQDM_DISABLE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
                   PIP_DISABLE_PIP_VERSION_CHECK='1')
        for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_TOKEN'):       # kişisel anahtar alt sürece hiç geçmez
            env.pop(k, None)
        exe = self.dir / ('%s_executed_source.py' % TEST_TAG)
        status(label)
        pr = subprocess.Popen([sys.executable, '-u', str(exe)] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', cwd=str(self.dir), env=env)
        done = threading.Event()

        def beat():
            while not done.wait(1.0):
                if time.time() - SCREEN['last'] >= CFG['heartbeat_s']:
                    say('  … sürüyor: %s (%s)' % (SCREEN['stage'], dur(time.time() - SCREEN['since'])))
        th = threading.Thread(target=beat, daemon=True)
        th.start()
        try:
            for line in pr.stdout:
                line = line.rstrip('\n')
                if line.startswith('@> '):
                    say(line[3:])
                elif line.startswith('@S '):
                    status(line[3:])
                else:
                    self.noise(line)
            return pr.wait(), pr.pid
        except BaseException:
            pr.kill()
            pr.wait()
            raise
        finally:
            done.set()
            th.join()

    def sdir(self, n, a):
        return self.dir / ('s%02d_%d' % (n, a))

    def iodir(self, n, a):
        return self.dir / ('io%02d_%d' % (n, a))

    def _left(self, n):
        """kalan üretim bütçesi; tarihsel KSO panelinin bütçesi ayrıdır"""
        kso = lambda r: int(r['session'][1:3]) >= 20
        spent = sum(r['seconds'] for r in load_rows(self.dir) if r.get('n_new') is not None and r['parse'] != 'NOT_RUN' and kso(r) == (n >= 20))
        return (CFG['gen_budget_kso_s'] if n >= 20 else CFG['gen_budget_wide_s'] if self.fl['wide'] else CFG['gen_budget_s']) - spent

    def _row(self, n, phase):
        """tamamlanan denemenin teknik satırı"""
        nm = 's%02d_%d' % (n, self.attempt[n])
        return next(r for r in load_rows(self.dir) if r['session'] == nm and r['phase'] == phase)

    def _options(self, n, kept):
        """aşamanın izinli MASTER listesi {ad: sha}, hücre bağları ve beklenen özetler. Ebeveyn YALNIZ önceden sabit S1 sunumundaki seçimden gelir."""
        role, m, o = STAGE[n]['role'], {}, {'cells': schedule(n, kept, self.fl, self.facts['gate'])}

        def use(x):
            m[x['name']] = x['sha256']
            return x['name']
        if role == 'OKU':
            pk, dg = self._row(PACK_STAGE[n], 'PAKET')['packs'], self._row(FORM_STAGE[n], 'BEKLENEN')['digests']
            ks = {c: '+'.join(CELL[c]['keys']) for c in o['cells'] if CELL[c]['keys']}
            o['bind'] = {c: use(pk[k]) for c, k in ks.items()}
            o['expect'] = {pk[k]['name']: dg[k] for k in ks.values()}
        elif role in ('EKLE', 'YSEC', 'YPAKET'):
            pk = self._row(3, 'PAKET')['packs']
            m1 = m1_keys(kept, self.facts['gate'], self.fl)
            o['src'] = {w: use(pk['+'.join(m1[w])]) for w in ('A1', 'B1')}
            if role != 'EKLE':
                o['src'].update({e: use(self._row(5, 'EKLE')['made']['-|%s|E' % e]) for e in CARDS['E']})
        elif role == 'NOKU':
            pk = dict(self._row(5, 'EKLE')['made'], **self._row(7, 'YPAKET')['packs'])
            dg = dict(self._row(5, 'BEKLENEN')['digests'], **self._row(6, 'BEKLENEN')['digests'])
            ks = {c: '%s|%s|%s' % (CELL[c]['world'] or '-', CELL[c]['e'] or '-', CELL[c]['parts']) for c in o['cells']}
            o['bind'] = {c: use(pk[k]) for c, k in ks.items()}
            o['expect'] = {pk[k]['name']: dg[k] for k in ks.values()}
        elif role == 'KKARAR':
            tr = {r['cell']: r['trace'] for r in load_rows(self.dir) if r['cell'].startswith('REG|OKU|') and r.get('trace')}
            o['traces'] = {c: [use(tr[x]) if x in tr else None for x in kso_reads(c[-2:])] for c in o['cells'] if '|KSO|' in c}
        return dict(o, masters=m)

    def _inputs(self, s, a, masters):
        """yalnız plandaki kartlar ve izinli MASTER dosyaları kopyalanır; özetler doğrulanır"""
        db = self.iodir(s['n'], a) / 'in'
        db.mkdir(parents=True)
        if s['n'] != 1:
            shutil.copyfile(self.iodir(1, self.attempt[1]) / 'out/abi.json', db / 'abi.json')
        if s['bank']:
            (db / 'bank/cartridges').mkdir(parents=True)
        for sp in sorted({SRC_STAGE[c] for c in s['bank']}):
            sb = self.iodir(sp, self.attempt[sp]) / 'out/bank'
            idx, fps = json.loads((sb / ('index_s%d.json' % sp)).read_text()), json.loads((sb / ('fingerprints_s%d.json' % sp)).read_text())
            cids = [c for c in s['bank'] if SRC_STAGE[c] == sp]
            for c in cids:
                shutil.copyfile(sb / idx['entries'][c]['file'], db / 'bank' / idx['entries'][c]['file'])
                if file_sha(db / 'bank' / idx['entries'][c]['file']) != idx['entries'][c]['sha256']:
                    stop('BANK_COPY_SHA %s' % c)
            write_new(db / 'bank' / ('index_s%d.json' % sp), json.dumps(jnorm({'abi': idx['abi'], 'order': cids, 'entries': {c: idx['entries'][c] for c in cids}}), indent=1, sort_keys=True))
            write_new(db / 'bank' / ('fingerprints_s%d.json' % sp), json.dumps(jnorm({c: fps[c] for c in cids}), indent=1, sort_keys=True))
        if masters:
            (db / 'masters').mkdir()
        for m, h in masters.items():
            f = next((x for x in sorted(self.dir.glob('io*/out/masters/%s.akm' % m)) if file_sha(x) == h), None)      # yarım yazılmış kopya atlanır
            if f is None:
                stop('MASTER_NOT_FOUND %s' % m)
            shutil.copyfile(f, db / 'masters' / f.name)
            if file_sha(db / 'masters' / f.name) != h:
                stop('MASTER_COPY_SHA %s' % m)
        pl = self.plant.get(s['n'])                                     # aşağısı yalnız sınama
        if pl == 'leak_input':
            (db / 'bank/cartridges').mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.iodir(1, self.attempt[1]) / 'out/bank/cartridges/R1.akb', db / 'bank/cartridges/R1.akb')
        if pl in ('corrupt_card', 'corrupt_master'):
            f = db / 'bank/cartridges/O1.akb' if pl == 'corrupt_card' else sorted((db / 'masters').glob('*.akm'))[0]
            b = bytearray(f.read_bytes())
            b[-70] ^= 1
            f.write_bytes(bytes(b))

    def _stage(self, n):
        s = STAGE[n]
        if n in self.attempt:
            say('Aşama %d: %s mühürlü kayıttan alındı.' % (n, ROLE_TR[s['role']]))
            return
        old = sorted(d for d in self.dir.glob('s%02d_*' % n) if (d / 'raw.jsonl').is_file())
        a = 1 + max([int(d.name.split('_')[1]) for k in ('s', 'io') for d in self.dir.glob('%s%02d_*' % (k, n))], default=-1)     # yarım kalan girdi kopyası da deneme sayılır
        opt = self._options(n, kept_map(load_rows(self.dir)))
        prev = [r for d in old for r in RawLog.read(d / 'raw.jsonl', partial=True) if r['cell'] in opt['cells'] and r['parse'] != 'NOT_RUN']
        done, opt['prior'] = [r['cell'] for r in prev], {r['cell']: {'keep': r.get('keep'), 'value': r.get('value')} for r in prev if r['phase'] in ('SECIM', 'YSECIM', 'KONTROL')}
        self._inputs(s, a, opt['masters'])
        pl = self.plant.get(n)
        opt['tasima_var'] = any(r['phase'] == 'TASIMA' for d in old for r in RawLog.read(d / 'raw.jsonl', partial=True))
        opt.update(done=done, gen_left=self._left(n), first=self.first and s['role'] not in NO_MODEL, plant=pl if pl not in ('leak_input', 'corrupt_card', 'corrupt_master') else None)
        say('')
        say('Aşama %d: %s%s' % (n, ROLE_TR[s['role']], ' | %d iş' % len(opt['cells']) if opt['cells'] else ''))
        args = ['--stage', str(n), '--sess-dir', str(self.sdir(n, a)), '--io', str(self.iodir(n, a)), '--opt', json.dumps(opt)]
        if self.mode != 'GPU':
            args += ['--simulate', '--policy', self.policy] + (['--sim-seconds', str(self.sim_seconds)] if self.sim_seconds else [])
        rc, pid = self._exec(args, ROLE_TR[s['role']])
        self.ledger.emit('STAGE_EXIT', stage=n, attempt=a, rc=rc, pid=pid)
        tp = self.sdir(n, a) / 'technical.json'
        if not tp.is_file():
            say('  HATA: alt süreç teknik kayıt bırakmadan sonlandı (çıkış %s%s)' % (rc, ', bellek yetersizliği olabilir' if rc in (-9, 137) else ''))
            for x in (self.dir / 'teknik_konsol.log').read_text(encoding='utf-8').splitlines()[-6:]:
                say('    son satır: ' + x[:150])
            stop('PROCESS_CRASH aşama %d (%s) çıkış kodu %s' % (n, s['role'], rc), 'CRASH')
        t = json.loads(tp.read_text())
        if s['role'] not in NO_MODEL:
            self.first = False
        if t['status'] != 'COMPLETE':
            i = t['stop'] or {}
            stop('%s | aşama %d %s | hücre %s | satır %s' % (i.get('msg'), n, s['role'], i.get('where'), i.get('line')), i.get('kind') or 'TECHNICAL')
        self.attempt[n] = a
        if t['facts'].get('versions'):
            v = {k: x for k, x in t['facts']['versions'].items() if k != 'installs'}
            if self.facts.setdefault('versions', v) != v:
                stop('VERSIONS_CHANGED aşama %d' % n)
            self.facts.setdefault('gpu', t['facts'].get('gpu'))
        if self.mode == 'GPU' and s['role'] not in NO_MODEL:
            wf = {f: x.get('stat') for f, x in (t['facts'].get('weight_files') or {}).items()}
            if not self.gate('O_WEIGHTS_SAME_FILES_%d' % n, bool(wf) and wf == self.facts.setdefault('weight_stat', wf)):
                stop('WEIGHT_FILES_CHANGED aşama %d' % n)
            say('  Aşama bitti: %s (model yükleme %s).' % (dur(t['facts']['cost']['elapsed_s']), dur(t['facts'].get('load_s'))))
        if s['role'] in ('PAKET', 'EKLE', 'YPAKET'):
            self._checkpoint(n)

    def _checkpoint(self, n):
        """Önce yerel MASTER ara arşivi mühürlenir; istenmişse hemen ardından Drive denetim kopyası yazılır ve geri okunur."""
        z, fs = self.root / ('%s_MASTER_ARA_%d.zip' % (self.run_id, n)), sorted((self.iodir(n, self.attempt[n]) / 'out/masters').glob('*.akm'))
        with zipfile.ZipFile(z, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for f in fs:
                out.write(f, f.name)
            out.writestr('ara_kayit.json', json.dumps({'run_id': self.run_id, 'stage': n, 'sha256': {f.name: file_sha(f) for f in fs}}, indent=1))
        rep = {'stage': n, 'zip': z.name, 'zip_sha256': file_sha(z), 'masters': len(fs)}
        self.facts['checkpoints'].append(rep)
        self.ledger.emit('CHECKPOINT', **rep)
        say('  Yerel MASTER ara kaydı: %d dosya, sha256 %s' % (len(fs), rep['zip_sha256'][:12]))
        if self.drive_choice and self.drive_root:
            try:
                dst = Path(self.drive_root) / DRIVE_SUBDIR / (self.run_id + '_ara') / z.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(z, dst)
                if file_sha(dst) != rep['zip_sha256']:
                    raise OSError('SHA-256 uyuşmadı')
                say('  Drive MASTER ara kaydı geri okunup doğrulandı: %s' % dst)
            except Exception as e:
                say('  Drive ara kopyası başarısız (%s: %s). Yerel kayıt korundu; koşu sürüyor.' % (type(e).__name__, str(e)[:100]))

    def _import(self, old):
        """açık --resume: yeni koşu klasörü; önceki klasör değişmez; mühürlü ilk cevaplar korunur"""
        for p in sorted(old.iterdir()):
            if re.fullmatch(r'(s|io)\d\d_\d+', p.name) or p.name == 'degerlendirme':
                shutil.copytree(p, self.dir / p.name)
        whole = lambda f: f.is_file() and f.read_text(encoding='utf-8', errors='replace').rstrip().endswith('}')
        for f in list(self.dir.glob('s??_*/technical.json')) + list(self.dir.glob('degerlendirme/*.json')):
            if not whole(f):                                           # yazılırken kesilmiş kayıt: aşama tamamlanmamış sayılır (yalnız yeni kopyada)
                f.unlink()
        for f in self.dir.glob('io??_*/out/masters/*.akm'):
            if not whole(self.dir / f.parts[-4].replace('io', 's', 1) / 'technical.json') and file_sha(f)[:16] != f.stem[2:]:
                f.unlink()                                             # kesilen denemede yarım yazılmış MASTER (yalnız yeni kopyada)
        for d in list(self.dir.glob('s??_*')):
            if not (d / 'raw.jsonl').is_file() or not RawLog.read(d / 'raw.jsonl', partial=True) and not (d / 'technical.json').is_file():
                shutil.rmtree(d)                                       # hiç mühürlü satırı olmayan deneme
        kept = 0
        for d in sorted(p for p in self.dir.glob('s*_*') if re.fullmatch(r's\d\d_\d+', p.name)):
            tp = d / 'technical.json'
            rows = RawLog.read(d / 'raw.jsonl', partial=not tp.is_file())
            if tp.is_file():
                t = json.loads(tp.read_text())
                if jsha(rows) != t['raw_sha256'] or not verify_ledger(d / 'events.jsonl'):
                    stop('CHECKPOINT_SEAL %s' % d.name)
                if t['status'] == 'COMPLETE':
                    self.attempt[int(d.name[1:3])] = int(d.name.split('_')[1])
                    if t['facts'].get('versions'):
                        self.facts.setdefault('versions', {k: x for k, x in t['facts']['versions'].items() if k != 'installs'})
                        self.facts.setdefault('gpu', t['facts'].get('gpu'))
                        self.facts.setdefault('weight_stat', {f: x.get('stat') for f, x in (t['facts'].get('weight_files') or {}).items()})
            kept += sum(1 for r in rows if r['phase'] in GEN_PHASES and r['parse'] != 'NOT_RUN')
        self.facts['resumed_from'] = old.name
        say('Önceki koşu sürdürülüyor: %s' % old.name)
        say('  %d mühürlü model cevabı korundu; bunlar yeniden üretilmeyecek.' % kept)

    def opening(self):
        H, j = say, job_counts(self.fl)
        H('=' * 60)
        H('AKBASCORE %s v%s | saklama kararı iki adayı karşılaştırıyor mu' % (TEST_TAG, VERSION))
        H('Koşu: %s' % self.run_id)
        H('Kip: %s' % ('GERÇEK GPU (tek T4)' if self.mode == 'GPU' else 'SİMÜLASYON (gerçek model yok; hiçbir etiket model başarısı değildir)'))
        H('=' * 60)
        H('Soru: TEST962 seçimi neden ilk halkada koptu ve modelin kendi kararıyla nasıl düzelir?')
        H('  Kopuş nerede: cevabı bitirmekte mi, amaçta mı, kartı adresinden okumakta mı, montajda mı, iki kartı birlikte değerlendirmekte mi?')
        H('Düzen: dört özgün deneyim, iki yer. Model hangi ikisini tutacağını soruyu görmeden seçer; Python yalnız yazılan adreslerin tensörlerini kopyalar. Sonra yalnız o iki kartla, ayrı süreçte soru sorulur.')
        H('Ana ikiz: L cihazın partisi; O, P partisinde çalışan şalter; D aynı bilginin tekrarı; R, Q partisinde çalışan şalter. A1 ve B1 arasında yalnız L değişir.')
        H('Zor ikiz: iki çelişik kayıt (X, Y) ve hangisinin geçerli olduğunu söyleyen NOTICE (V). İkizlerde adres, sıra ve üç kart aynı; yalnız NOTICE satırı değişir.')
        t = ters_summary()
        H('Ters eş (REV3): bildirim, cihaz, parti, fiiller, adresler ve sıra aynı; iki adayın yalnız şalter harfleri yer değiştirir. Doğru cevap aynı kalabilir, saklanması gereken adres değişir.')
        H('Kestirme denetimi: aday harfleri örtülünce hiçbir deterministik kural tek bir ters eşi çözemez (kaba kuvvet, 0). %d kuralın eski ve yeni ölçütleri birlikte geçen %d tanesi NOTICE harfini adaylarla karşılaştıran işlemin yazılışlarıdır; dört harfin 14 kaba okumasının hiçbiri geçemez.' % (t['kural_sayisi'], len(t['eski_ve_yeni_olcutu_birlikte_gecen'])))
        H('Eski ölçütler donduruldu. REV2 karşı örneği eski panellerde hâlâ %d/12, %d/32, %d/40 yapar; ters eşlerde 0.' % tuple(t['dondurulmus_panelde_yeni_kural'].values()))
        H('Kollar:')
        for a in SCREEN_ARMS + ('T',) + (('A',) if self.fl['legacy'] else ()):
            H('  %s %s: %s' % (a, ARMS[a]['ad'], ARMS[a]['ne']))
        H('Komutlar: PRESS(SWITCH=X) = X şalterine bas. TEST(SWITCHES) = bellek yetmiyor.')
        H('Planlanan iş: %d (%d seçim adımı, %d adres tanısı, %d okuma, %d tarihsel) | model yükleme %d' % (j['toplam'], j['SEÇİM'], j['TANI'], j['OKUMA'], j['GERİLEME'] + j['LEGACY'], j['yukleme']))
        H('Maliyet senaryosu ~%d dk; kapı geçilmezse ~%d dk. Bütçe dolarsa en çok ~%d dk; sonuç INCONCLUSIVE olur. Üretim bütçesi %d dk. Bunlar tahmindir; gerçekleşen süre sonda yazılır.' % (j['toplam_dk'], job_counts(self.fl, None)['toplam_dk'], j['butce_dolarsa_dk'], j['butce_dk']))
        H('Durma ve devam koşulları:')
        for x in STOP_RULES:
            H('  - ' + x)
        H('')

    def run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        try:
            self.proto = build_protocol()
            write_new(self.dir / 'kosu.json', json.dumps({'run_id': self.run_id, 'mode': self.mode, 'policy': self.policy, 'flags': self.fl, 'source_raw_sha256': self.facts['source']['raw_sha256'],
                                                          'protocol_sha256': self.proto['protocol_sha256']}, indent=1))
            self.opening()
            if self.src_text:
                write_new(self.dir / ('%s_executed_source.py' % TEST_TAG), self.src_text)
            if not self.gate('O_SOURCE', bool(self.src_text) and csha == SOURCE_SHA256, **self.facts['source']):
                stop('SOURCE_MISMATCH (yapıştırma eksik veya değişmiş) %s' % str(csha)[:16])
            write_new(self.dir / 'protocol.json', json.dumps(self.proto, indent=1, ensure_ascii=False, sort_keys=True))
            say('Ortam')
            say('  Model: %s @ %s, NF4 + FP16' % (MODEL_ID, MODEL_REVISION[:10]))
            say('  Kaynak: %s | Protokol: %s' % (csha[:12], self.proto['protocol_sha256'][:12]))
            say('  Disk boş: %.0f GiB | Python %s' % (shutil.disk_usage(self.dir).free / 2 ** 30, platform.python_version()))
            say('  Çıktı: yerel%s' % ('; MASTER ara kayıtları ve sonuç Drive denetim kopyasına da yazılacak' if self.drive_choice else ' (Drive kullanılmaz)'))
            say('  Panel: %s%s%s%s%s' % ('yalnız tarihsel gerileme' if self.fl['only_reg'] else 'geniş' if self.fl['wide'] else 'kısa pilot', ' + TEST962 seçimi canlı' if self.fl['legacy'] else '', ' + ORACLE tanısı (gerekirse)' if self.fl['oracle'] else '', ' + B1 tanısı' if self.fl['b1'] else '', '' if self.fl['kso'] == 'off' else ' + TEST961 KSO (%s)' % self.fl['kso']))
            say('')
            say('CPU öz testleri (model yüklenmeden)')
            qt = quick_tests(self.src_text)
            bad = [k for k, v in qt.items() if not v]
            self.gate('O_CPU_QUICK_TESTS', not bad, tests=qt)
            for k in bad:
                say('  BAŞARISIZ: ' + k)
            if bad:
                stop('CPU_TESTS %s' % bad[:3])
            say('  PASS %d/%d: dünyalar, eşdeğer çiftler, kapasite, kestirme kurallar, seçim isteğinde sızıntı, ayrıştırıcılar, puanlayıcı, yalıtım, istem = TEST962, motor = TEST961.' % (len(qt), len(qt)))
            if self.resume:
                self._import(Path(self.resume))
            for n in path_of(self.fl, None):
                if n < 20:
                    self._try(n)
            if 4 in self.attempt:
                self._evaluation_gate()
            for n in path_of(self.fl, self.facts['gate']):
                if n not in self.attempt:
                    self._try(n)
            self.status = 'COMPLETE'
            if self.skip_reason is None and any(r['parse'] == 'NOT_RUN' and r.get('why') != 'IZ_YOK' for r in load_rows(self.dir)):
                self.skip_reason = 'BUDGET_STOP: bütçe dolduğu için bazı hücreler başlatılmadı'
        except Stop as e:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': e.kind, 'msg': e.msg}
        except KeyboardInterrupt:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'INTERRUPT', 'msg': 'Kullanıcı durdurdu'}
        except Exception as e:
            line, fn, fname = error_site(e.__traceback__)
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'EXCEPTION', 'msg': '%s: %s | %s satır %s (%s)' % (type(e).__name__, str(e)[:200], fname, line, fn)}
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if self.stop_info:
            say('')
            say('DURDU: %s' % self.stop_info['msg'])
        return self.finish()

    def _try(self, n):
        """bütçe dolduysa yeni aşama başlamaz; başlayan aşama kendi kaydını tamamlar. Ana panel durmuşsa ardılları da başlamaz."""
        if n < 20 and self.skip_reason and n not in self.attempt:
            return
        if n not in self.attempt and n != 1 and (self._left(n) <= 0 or time.time() - self.t0 > CFG['run_time_cap_s']):
            self.skip_reason = self.skip_reason or 'BUDGET_STOP: %s' % ('üretim bütçesi doldu' if self._left(n) <= 0 else 'toplam süre sınırı')
            return
        if n == 24 and not {x for x in path_of(self.fl, self.facts['gate']) if 21 <= x < 24} <= set(self.attempt):
            return
        self._stage(n)

    def _evaluation_gate(self):
        """ayrı değerlendirme süreci; her kol için yalnız DEVAM/TANI (çıkış kodu) döner. Sabit sırada ilk DEVAM alan kol kilitlenir ve kayda geçer; puan, cevap veya neden geri gelmez."""
        steps, lock = [], None
        for arm in GATE_ORDER:
            f = self.dir / 'degerlendirme' / ('kapi_%s.json' % arm)
            rc = (0 if json.loads(f.read_text())['decision'] == 'DEVAM' else 3) if f.is_file() else self._exec(['--gate', arm, '--run-dir', str(self.dir)], 'kol %s değerlendirmesi' % arm)[0]
            self.ledger.emit('ARM_GATE', arm=arm, rc=rc)
            if rc not in (0, 3):
                stop('EVALUATION_GATE çıkış %s' % rc, 'CRASH')
            steps.append([arm, 'DEVAM' if rc == 0 else 'TANI'])
            if rc == 0:
                lock = arm
                break
        self.facts['gate'] = {'lock': lock, 'steps': steps}
        self.ledger.emit('ARM_LOCK', lock=lock)
        say('')
        say('Tarama mühürlendi. Kapı: %s' % ', '.join('%s %s' % tuple(x) for x in steps))
        say('  %s' % ('Kilitlenen kol: %s (%s). Bundan sonraki kör ölçümler bu kolla yapılır.' % (lock, ARMS[lock]['ad']) if lock else 'Hiçbir kol iki ana ikizi birden çözmedi. İkinci nesil koşulmaz%s.' % ('; ORACLE tanısı dışarıdan verilen M1 ile koşacak' if self.fl['oracle'] else '')))

    def finish(self):
        self.ledger.emit('END', status=self.status)
        self.ledger.close()
        self.console.close()
        self.facts['warnings'] = dict(self.warns)
        self.proto = self.proto or build_protocol()
        res, tech = collect(self.dir, {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'skip_reason': self.skip_reason, 'gates': self.gates, 'versions': self.facts.get('versions'), 'flags': self.fl,
                                       'gate': self.facts['gate']})
        v = res['verdict']
        rows = load_rows(self.dir)
        lines = render_results(res, tech, {'wall_s': time.time() - self.t0, 'warnings': self.warns})
        for x in lines:
            say(x)
        J = lambda name, x: write_new(self.dir / name, json.dumps(jnorm(x), indent=1, sort_keys=True, ensure_ascii=False))
        resumable = self.status == 'TECHNICAL_STOP' and (self.stop_info or {}).get('kind') in ('EXCEPTION', 'CRASH', 'INTERRUPT')
        J('results.json', res)
        J('verdict.json', {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'flags': self.fl, 'model': [MODEL_ID, MODEL_REVISION], 'source': self.facts.get('source'), 'verdict': v,
                           'resumable': resumable, 'protocol_sha256': self.proto['protocol_sha256'], 'gpu_verified_by_author': False})
        J('technical.json', {'tech': tech, 'facts': self.facts, 'gates': self.gates})
        J('environment.json', {'python': platform.python_version(), 'platform': platform.platform(), 'gpu': self.facts.get('gpu'), 'versions': self.facts.get('versions'), 'cost': tech['stage_cost']})
        write_tables(self.dir, res, rows)
        write_new(self.dir / 'summary.txt', '\n'.join(lines) + '\n')
        mach = ['ROWJSON ' + cjson(r) for r in rows] + ['TECHJSON ' + cjson(tech), 'VERDICTJSON ' + cjson({'verdict': v, 'protocol_sha256': self.proto['protocol_sha256']})]
        msha = write_new(self.dir / 'machine.log', '\n'.join(mach) + '\n')
        say('machine.log sha256 %s (yayımlarken run.log ile birlikte yükleyin; hüküm yalnız bundan yeniden hesaplanır)' % msha[:16])
        write_new(self.dir / 'run.log', (self.root / (self.run_id + '.run.log')).read_bytes())
        t = time.time()
        zpath, zsha, nfile, nalias = seal(self, dict(v, LABEL=label_text(v)))
        with zipfile.ZipFile(zpath) as z:
            zok = z.testzip() is None and file_sha(zpath) == zsha
        say('Yerel arşiv: %s | %d dosya, %d kopya özetle gösterildi' % (dur(time.time() - t), len(nfile), nalias))
        say('Toplam duvar süresi: %s' % dur(time.time() - self.t0))
        say('')
        for x in label_text(v).split(' ; '):
            say('HÜKÜM %s' % x)
        for x in v['basarisiz_veya_ayirt_etmeyen']:
            say('  UYARI: %s' % x)
        say('Durma nedeni: %s' % v['stop_reason'])
        say('Klasör: %s' % self.dir)
        say('machine.log: %s' % (self.dir / 'machine.log'))
        say('ZIP: %s' % zpath)
        say('ZIP SHA256: %s (%s)' % (zsha, 'açılıp doğrulandı' if zok else 'DOĞRULANAMADI'))
        if resumable:
            say('Teknik kesinti. Aynı seçeneklere --resume ekleyerek sürdürebilirsiniz; mühürlü cevaplar korunur.')
        self.code = 0 if self.status == 'COMPLETE' and not v['integrity_problems'] and zok else 1
        if self.drive_choice:                                         # yerel mühür ve hüküm tamamlandıktan SONRA
            rep = drive_copy(self, zpath, zsha, nfile)
            say('Drive denetim kopyası: %s' % {'VERIFIED': 'kopyalandı ve özetler doğrulandı: %s' % rep.get('path'), 'FAILED': 'BAŞARISIZ (%s). Hüküm, yerel arşiv ve çıkış kodu değişmedi.' % rep.get('error'),
                                               'HASH_MISMATCH': 'ÖZET UYUŞMAZLIĞI: %s. Hüküm ve yerel arşiv değişmedi.' % rep.get('mismatched')}[rep['status']])
        SCREEN['log'].close()
        SCREEN['log'] = None
        return v, res, zpath


def verify_ledger(path, partial=False):
    prev, n = None, 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            return partial
        if rec.get('seq') != n or rec.get('prev') != prev or jsha({k: v for k, v in rec.items() if k != 'sha256'}) != rec.get('sha256'):
            return False
        prev, n = rec['sha256'], n + 1
    return n > 0


def load_rows(run_dir):
    rows = []
    for d in sorted(p for p in Path(run_dir).glob('s*_*') if re.fullmatch(r's\d\d_\d+', p.name)):
        if (d / 'raw.jsonl').is_file():
            rows += [dict(r, session=d.name) for r in RawLog.read(d / 'raw.jsonl', partial=not (d / 'technical.json').is_file())]
    return rows


def collect(run_dir, base):
    """ham dosyalardan teknik özet + hüküm; canlı kapanış ve --recompute aynı işlevi kullanır"""
    run_dir, S, cost, peak = Path(run_dir), {}, {}, 0.0
    for d in sorted(p for p in run_dir.glob('s*_*') if re.fullmatch(r's\d\d_\d+', p.name)):
        tp = d / 'technical.json'
        s = S[d.name] = {'status': 'CRASH', 'chain': verify_ledger(d / 'events.jsonl', partial=not tp.is_file()), 'gates': {}, 'raw_rows': None, 'raw_sha256': None, 'source': None}
        if tp.is_file():
            t = json.loads(tp.read_text())
            s.update(status=t['status'], gates={g: x['ok'] for g, x in t['gates'].items()}, raw_rows=t['raw_rows'], raw_sha256=t['raw_sha256'], source=t['facts'].get('source_canonical'))
            cost[d.name] = t['facts']['cost']
            peak = max(peak, t['facts']['cost'].get('vram_peak_alloc_gib') or 0.0)
    steps = [[a, json.loads(f.read_text())['decision']] for a in GATE_ORDER for f in [run_dir / ('degerlendirme/kapi_%s.json' % a)] if f.is_file()]
    tech = {'status': base['status'], 'stop': base['stop'], 'mode': base['mode'], 'skip_reason': base['skip_reason'], 'versions': base.get('versions'), 'flags': base['flags'], 'gate': base.get('gate'),
            'gate_record': steps or None, 'sessions': S, 'stage_cost': cost, 'peak_vram_gib': peak, 'orchestrator_checks': {g: x['ok'] for g, x in base['gates'].items()}}
    tech = jnorm(tech)
    return evaluate(load_rows(run_dir), tech), tech


def label_text(v):
    return ' ; '.join('%s: %s%s' % (k, x, ' (gerçek olsaydı: %s)' % v['labels_if_real'][k] if v['labels_if_real'] else '') for k, x in v['labels'].items())


def sv(value, status='TAMAM'):
    if status not in ('TAMAM', None):
        return {'KOŞULMADI': 'yok'}.get(status, status)
    return '-' if value is None else 'TEST' if value == TEST_CMD else value[len('PRESS(SWITCH='):-1]


def kshort(keys):
    """okunur ad: L önce, E sonda (yalnız gösterim)"""
    nm = lambda k: {'MA': 'L2', 'MB': 'L2', 'LA': 'L', 'LB': 'L', 'HL': 'L', 'SA': "L'", 'SB': "L'", 'EP': 'E(P)', 'EQ': 'E(Q)'}.get(k[:-1], k[:-1] if len(k) == 2 else '%s(%s)' % ({'W': 'V', 'K': 'V'}.get(k[0], k[0]), k[1]))
    return '+'.join(sorted((nm(k) for k in keys or ()), key=lambda x: ('LODRXYVE'.index(x[0]), x))) or 'BOŞ'


def yn(x):
    return {True: 'doğru', False: 'YANLIŞ', None: 'okunmadı'}[x]


def render_results(res, tech, ctx):
    v, L = res['verdict'], ['']
    P = L.append
    e, dg, go, g2, rg, wd, cf, b1, fl = [res[k] for k in ('select', 'diagnostic', 'goal', 'gen2', 'regression', 'wide', 'confirm', 'b1')] + [tech['flags']]
    lock = (v['gate'] or {}).get('lock')
    P('=' * 60)
    P('SONUÇLAR (bütün üretimler mühürlendikten sonra)' + ('' if tech['mode'] == 'GPU' else ' | SİMÜLASYON'))
    P('=' * 60)
    if v['basarisiz_veya_ayirt_etmeyen']:
        P('BAŞARISIZ VEYA AYIRT ETMEYEN KONTROLLER')
        for x in v['basarisiz_veya_ayirt_etmeyen']:
            P('  ! ' + x)
        P('')
    tw = lambda d: ' '.join('%s %d/%d' % (b, h[0], h[1]) for b, h in d.items())
    if not fl['only_reg']:
        P('TARAMA: dondurulmuş eski panel %d sunum (ana A1, B1; zor H1, H1K, H2, H2K) + TERS EŞ (H1T, H2T: aynı bildirim, aday harfleri takas). Payda planlanan bütün seçimler; ikizde aynı sunumda iki yön birden.' % len(TARAMA))
        P('  %-13s %5s %7s %5s %3s | %3s %3s | %3s %3s | %-7s | %s' % ('kol', 'bitti', 'yeterli', 'okuma', 'üçü', 'ana', 'zor', 'H1K', 'H2K', 'H1T H2T', 'hüküm'))
        for a, x in e['arms'].items():
            t = x['tally']
            P('  %-13s %5d %7d %5d %3d | %d/4 %d/8 | %d/2 %d/2 | %d/2 %d/2 | %s' % ((a + ' ' + ARMS[a]['ad'])[:13], t['finished'], t['sufficient'], t['read_ok'], t['credit'], x['ana']['credit'], x['zor']['credit'], x['twins']['H1K'][0], x['twins']['H2K'][0], x['ters']['bloklar']['H1T'][0], x['ters']['bloklar']['H2T'][0], x['label']))
        P('  Ters eş ayrıntısı (ölçüt: 4 ters eşten 3):')
        for a, x in e['arms'].items():
            P('    %s: %s' % (a, '; '.join(ters_lines(TERS_TARAMA, x['ters']['cells']))))
        P('  Aday harfleri örtülseydi HİÇBİR deterministik kural bir ters eşi bile çözemezdi (kaba kuvvet: 0/4). Rastgele seçici ölçütü %.2g, cihaz kartını bilen yazı tura %.2g olasılıkla geçer.' % (random_pass()['altı çift']['TARAMA'], random_pass()['yarı bilgili yazı tura']['TARAMA']))
        P('  Eski panelde rastgele çift: %.1f/12 | dondurulmuş havuzun en iyi kestirmesi: %d/12, tek ikiz bloğunda en çok %s (%s)' % (e['pair_mean'] * 12, e['best_shortcut']['hits'], ', '.join('%s %d/2' % x for x in e['twin_best_shortcut'].items() if x[0] != 'ANA'), e['best_shortcut']['rules'][0]))
        P('  Kapsam: bu tarama yalnız ADAY sinyali verir. TEST962 düşünme açık (tarihsel, canlı değil): altı ortak sunumun ikisi bitti, hiçbiri yeterli değildi.')
        x = e['arms']['V']['cells'].values()
        P('  V öz sınaması: karar satırı geçerli %d/12, TASK + ANSWER + karar tam %d/12. Eksik biçim mekanizma başarısı sayılmaz.' % (sum(d['check'] is not None for d in x), sum(d['check_full'] is True for d in x)))
        P('')
        P('Kol maliyeti (17 puanlanan sunum; V ve W ilk B önerisini de sayar, bütçeler eş değildir)')
        P('  %-4s %6s %8s %8s %12s %11s %9s %9s' % ('kol', 'çağrı', 'tavan', 'token', 'bellek satırı', 'giriş', 'üretim', 'kurulum'))
        for a, x in e['arms'].items():
            c = x['cost']
            P('  %-4s %6d %8s %8s %12s %11s %7.1fsn %7.1fsn' % (a, c['cagri'], tnum(c['tavan']), tnum(c['token']), tnum(c['bellek_satiri']), tnum(c['giris_satiri']), c['uretim_s'], c['kurulum_s']))
        P('')
        P('Seçimler ve kaybolan bilgi (* tarihsel sunum, ölçüte girmez)')
        for a, x in e['arms'].items():
            for k, d in list(dict(x['cells'], **x['ters']['cells']).items()) + [y for y in x['tarihsel'].items() if y[0] not in x['cells']]:
                if d['ran']:
                    txt = 'karar yok: %s' % d['failed_at']
                    if d['kept']:
                        txt = '%s | %s | okuma %s%s' % (kshort(d['kept']), 'yeterli' if d['sufficient'] else 'YETERSİZ, kaybolan: ' + d['lost'], ', '.join(sv(r['value'], r['status']) for r in d['reads']) or 'yok', '' if d['read_ok'] is not False else ' (bellekle UYUMSUZ)')
                    P('  %s %s %s%s: %s%s' % (a, d['world'], d['pres'], '' if k in x['cells'] or k in x['ters']['cells'] else '*', txt, ' | sınama: %s%s' % (d['check'], '' if d['check_full'] else ' (biçim eksik)') if d['check'] else ''))
        P('')
        P('Kol karşılaştırmaları (yalnız ilki / yalnız ikincisi başarılı):')
        for k, x in e['compare'].items():
            P('  %s %s: %d / %d, fark %+d%s' % (k, x['ne'], x['yalniz_ilk'], x['yalniz_ikinci'], x['fark'], '' if x['tam'] else ' (eksik ölçüm)'))
        P('  On yedi bağlı sunum var; bu farklar istatistiksel kanıt değildir.')
        if e['transport']:
            x = e['transport']
            P('  Taşıma hatası (%d satır, %d konum kayma): K %.2g, V %.2g (en kötü katman, göreli L2). Montaj farkı, ikinci dizi V satırları: E-M %.2g, M-K %.2g, E-K %.2g%s' % (x['satir'], x['delta'], x['k_rel'], x['v_rel'], x['e_m'], x['m_k'], x['e_k'], '' if x['e_m'] > 3 * max(x['k_rel'], x['v_rel']) else '. UYARI: E-M farkı taşıma hatasından ayrılmıyor'))
        P('')
        P('ADRES TANISI (seçimler mühürlendikten sonra, ayrı bağlam)')
        for f, nm in (('FIZ', 'fiziksel montaj'), ('YAN', 'yankı montajı'), ('MET', 'canlı metin')):
            g = lambda k: '%d/%d' % tuple(dg['scores'].get(f + ' ' + k, [0, 0]))
            if f + ' AF' in dg['scores']:
                P('  %-16s adres->satır %s (cihaz kartı %s, şalter kaydı %s, NOTICE %s)%s' % (nm, g('AF'), g('AF LINK'), g('AF OBS'), g('AF NOTE'), ' | olgu->adres %s' % g('FA') if f + ' FA' in dg['scores'] else ''))
                P('  %-16s dört satırı listeleme %s (cihaz kartı %s, şalter kaydı %s, NOTICE %s)' % ('', g('LS'), g('LS LINK'), g('LS OBS'), g('LS NOTE')))
        for c, x in dg['cells'].items():
            if not x['ok']:
                P('    yanlış: %s, kart %s -> %s (%s)' % (c[4:], kshort([x['cid']]) if x['cid'] else 'liste', x['got'][:70].replace('\n', ' '), x['why']))
        if any(d['ran'] for d in e['text_diag']):
            P('  Aynı kartlar canlı metinken B seçimi: %s' % '; '.join('%s %s %s' % (d['world'], kshort(d['kept']) if d['kept'] else 'karar yok', 'yeterli' if d['sufficient'] else 'yetersiz') for d in e['text_diag']))
        P('')
        P('HİPOTEZLER')
        for k, x in res['hypotheses'].items():
            P('  %s: %s' % (k, x))
        P('')
        P('Kontroller (yalnız PRE + MASTER):')
        for k, c in list(e['controls'].items()) + [x for x in (wd.get('controls') or {}).items() if x[0] not in e['controls']]:
            if c['status'] != 'KOŞULMADI':
                P('  %s: beklenen %s, gözlenen %s %s' % (k, sv(c['from_memory']), sv(c['value'], c['status']), yn(c['consistent'])))
        for k, x in e['legacy_live'].items():
            P('  LEGACY_ON canlı %s: %s, %s token | TEST962 ile token %s' % (k, x['value'] or x['parse'], tnum(x['tokens']), 'eşit' if x['token_equal'] else 'FARKLI'))
        P('')
        P('GOAL (aynı kart, adres, sıra; amaç cihaz yerine parti)')
        for r in go['rows']:
            if r['status'][1] != 'KOŞULMADI':
                P('  %s %s: cihaz %s -> parti %s | parti okumaları %s%s' % (r['arm'], r['world'], kshort(r['CIHAZ']) if r['CIHAZ'] else 'karar yok', kshort(r['PARTI']) if r['PARTI'] else 'karar yok (%s)' % r['why'], ', '.join('%s %s' % (x['q'], sv(x['value'], x['status'])) for x in r['reads']) or 'yok',
                                                                       ' | ikisi de doğru' if r['cihaz_ok'] and r['parti_ok'] else ''))
        P('')
        P('Kapı: %s | kilitli kol: %s' % (', '.join('%s %s' % tuple(x) for x in (v['gate'] or {}).get('steps', [])) or 'çalışmadı', lock or 'yok'))
        gr = res['gate_report']
        for x in gr['rows']:
            P('  %s %s, eski panel %d/%d, ters eş %s | %s' % (x['arm'], x['decision'], x['basari'][0], x['basari'][1], tw(x['ters']), x['durum']))
        if lock and not gr['kilitli_en_yuksek_mi']:
            P('  Not: taramada en yüksek kol %s; zincire sabit sıra gereği %s geçti. Sıra sonuçtan sonra değiştirilmez.' % (', '.join(gr['en_yuksek']), lock))
        P('')
        P('İKİNCİ NESİL' + (' (ORACLE_DIAGNOSTIC: M1 dışarıdan verildi, otonom zincir değil)' if g2['oracle'] else ''))
        for d in g2['selections'].values():
            if d['status'] != 'KOŞULMADI':
                P('  %s + %s (%s), sıra %s: %s' % (d['world'], d['e'][:-1], 'ilgili' if d['relevant'] else 'ilgisiz', d['order'], 'M2 = %s | %s | okuma %s, gerçek %s, %s' % (
                    kshort(d['cards']), 'yeterli' if d['sufficient'] else 'YETERSİZ', sv(d['read_value'], d['read_status']), sv(d['truth']), yn(d['correct'])) if d['kept'] else 'karar yok (%s)' % d['why']))
        if all(d['status'] == 'KOŞULMADI' for d in g2['selections'].values()):
            P('  koşulmadı: ilk halka kapıyı geçmedi. Bu, ikinci seçim mekanizması hakkında olumsuz sonuç değildir.')
        else:
            P('  Örüntü: %s | doğru %d/%d | gerçek M1 ile en iyi kestirme kural %d/%d%s' % (g2['pattern'] or 'belirsiz', g2['score'][0], g2['score'][1], g2['shortcut']['hits'], g2['shortcut']['of'], ' (tavan: AYIRT ETMEZ)' if g2['shortcut']['tavan'] else ''))
            if g2['baselines']:
                P('  Eş bütçeli tabanlar: üç çiftin ortalaması %.2f | her zaman yeni %.2f | her zaman eski %.2f' % (g2['baselines']['pair_mean'], g2['baselines']['always_new'], g2['baselines']['always_old']))
            for x in g2['views'].values():
                if x['kind'] == 'APPEND' and x['status'] != 'KOŞULMADI':
                    P('  APPEND (üç kart, büyük kontrol) %s + %s, %s: beklenen %s, gözlenen %s %s' % (x['world'], x['e'][:-1], Q_TR[x['q']], sv(x['from_memory']), sv(x['value'], x['status']), yn(x['consistent'])))
                if x['kind'] == 'ESKI' and x['status'] != 'KOŞULMADI':
                    P('  Eski bilgi, %s: bellek %s, gözlenen %s | %s' % (x['world'], kshort(x['memory']), sv(x['value'], x['status']), 'dünya gerçeği geri geldi' if x['recovers_truth'] else 'doğru çekimserlik (eski bilgi korunmadı)' if x['abstained_correctly'] else 'bellekle uyumsuz' if not x['consistent'] else 'bellekle uyumlu'))
        if wd.get('worlds'):
            P('')
            P('GENİŞ PANEL (soru: aynı adlarla, bütün sıralarda ve zor ikizlerde seçim) | %s' % wd['label'])
            for w, x in wd['worlds'].items():
                P('  %s gerçek %s | altı çift: %s' % (w, sv(x['truth']), ', '.join('%s=%s%s' % (kshort(k.split('+')), sv(p['value'], p['status']), '*' if p['recovers_truth'] else '') for k, p in x['pairs'].items())))
                P('     üçlü başarı: %s%s' % (', '.join('%s %d/4' % (a, y[w]['credit']) for a, y in wd['arms'].items()), ' | altı çift ort. %.2f | L + rastgele eş %.2f' % (x['pair_mean'], x['link_mean']) if 'pair_mean' in x else ''))
            for a, x in wd['twins'].items():
                P('  ikizler %s: %s' % (a, tw(x)))
            P('  TERS EŞ (her blokta 4 sıradan 3 gerekir): %s | %s' % (tw(wd['ters']['bloklar']), 'geçti' if wd['ters']['ok'] else 'GEÇMEDİ'))
            P('     ' + '; '.join(ters_lines(TERS_GENIS, wd['ters']['cells'])))
            if 'real_shortcut' in wd:
                P('  Ana %d/%d, zor %d/%d | zor ailede en iyi kestirme: mantıksal %d/24, okuyucunun gerçek cevaplarıyla %d/24; karşı örnek %d/24' % (tuple(wd['ana']) + tuple(wd['zor']) + (best_shortcut('ZOR')['hits'], wd['real_shortcut']['hits'], wd['real_shortcut']['karsi_ornek'])))
                f3 = lambda d: ', '.join('%s %s' % (w, 'ölçülemedi' if x is None else 'aynı çift' if x else 'çift değişti') for w, x in d.items())
                P('  Yalnız adres değişince: %s | yalnız sıra değişince: %s' % (f3(wd['address_only']), f3(wd['order_only'])))
        if cf.get('arms'):
            P('')
            P('KÖR PANEL (soru: yeni adlarla aynı seçim; geniş panelden AYRI) | %s' % cf['label'])
            for a, x in cf['arms'].items():
                P('  %s: üçü birlikte %d/40 | seçim yeterli %d/40 | %s' % (a, x['tally']['credit'], x['tally']['sufficient'], ', '.join('%s %d/%d' % (f, y['credit'], y['planned']) for f, y in x['family'].items())))
                P('     ikizler: %s' % tw(x['twins']))
            for f, x in cf['families'].items():
                r = x['okuyucuyla']
                P('  %s: en iyi kestirme mantıksal %d/%d%s | %s' % (f, x['en_iyi_kestirme']['hits'], x['en_iyi_kestirme']['of'], ', okuyucunun gerçek cevaplarıyla %d/%d, karşı örnek %d/%d' % (r['hits'], r['of'], r['karsi_ornek'], r['of']) if r else '', 'ayırt eder' if x['ayirt_eder'] else 'AYIRT ETMEZ (tavan): ilişkisel değerlendirme için sonuçsuz'))
            for pn, nm in (('KOR', 'J ve G; her blokta 4 sıradan 3'), ('HARF', 'kalan dört harf çifti; 8 ters eşten 6, her çiftte en az 1')):
                x = cf['ters'][pn]
                P('  TERS EŞ (%s): %s | %s' % (nm, tw(x['bloklar']), 'geçti' if x['ok'] else 'GEÇMEDİ'))
                P('     ' + '; '.join(ters_lines(TERS_PANEL[pn], x['cells'])))
            P('  Rastgele çift %.1f/40 | en iyi kestirme kural %d/40%s' % (cf['pair_mean'] * 40, cf['best_shortcut']['hits'], '' if cf['above_rule'] else ' | kural geçilmedi: üstünlük iddiası YOK'))
        P('')
        T = shortcut_table()['paneller']
        P('LEGACY_963 (v1.0 fikstürü, yalnız CPU, puana girmez): karşı örnek tarama %d/8, doğrulama %d/24. Dondurulmuş REV2 paneli: %d/12 ve %d/40.' % tuple(T[k]['karsi_ornek'] for k in ('LEGACY_963 TARAMA', 'LEGACY_963 DOGRULAMA', 'TARAMA', 'DOGRULAMA')))
        P('')
    P('SYNTHESIS: NOT_RUN (yankı yalnız geçici seçici belleğidir; saklanan nesne özgün parçaların kopyasıdır)')
    P('')
    P('REGRESSION: ' + rg['label'])
    for c, x in rg['cells'].items():
        if x['status'] != 'KOŞULMADI':
            P('  %-18s beklenen %s, gözlenen %s | %s' % (c[4:], sv(x['expected']) if x['expected'] else 'rapor', sv(x['value']) if x['expected'] else 'rapor', x['status']))
    P('  ' + rg['kso_claim'])
    if rg['versions_equal']:
        P('  TEST961 ile sürüm farkı: %s' % (', '.join(k for k, x in rg['versions_equal'].items() if not x) or 'yok'))
    if b1['groups'] and tech['mode'] == 'GPU':
        P('  B1 kaynağı TEST961 ile: ' + ', '.join('%s %s' % (k, 'eşit' if x else 'FARKLI') for k, x in b1['groups'].items()))
    if b1['rebuild']:
        P('  B1 tanısı: iki kurulum %s | 31-35 etiketiyle TEST962 özeti %s | değişen grup: %s' % ('bit eşit' if b1['rebuild']['iki_kurulum_esit'] else 'FARKLI', 'yeniden üretildi' if b1.get('etiket31_esit_962') else 'üretilmedi', ', '.join(b1['rebuild']['etiket31_farkli_gruplar'])))
    P('  Geçmiş kaynaklar (kaynak: bulgu | karar):')
    for t, f, b, k in HISTORY:
        P('    %s: %s | %s' % (t, b, k))
    P('')
    P('Teknik durum')
    if not fl['only_reg']:
        m = res['ters_bellek']
        P('  Ters eşlerde okuyucuya giden sayısal bellek = seçilen çiftin özgün parçaları: %d seçimde doğrulandı%s' % (m['dogrulanan'], '' if not m['sorunlu'] else ' | SORUNLU: ' + ', '.join(m['sorunlu'])))
    S = tech['sessions']
    P('  Süreç: %d | kapı kaydı: %d, başarısız: %s' % (len(S), sum(len(s['gates']) for s in S.values()), ', '.join('%s:%s' % (n, g) for n, s in S.items() for g, ok in s['gates'].items() if not ok) or 'yok'))
    P('  Kayıt denetçisi: %s' % ('tutarlı' if not v['integrity_problems'] else 'TUTARSIZ: ' + ' ; '.join(v['integrity_problems'][:6])))
    P('  Eksik zorunlu kayıt: %d%s | kesik: %s | biçimsiz: %s' % (len(v['missing']), ' (%s)' % ', '.join(v['missing'][:4]) if v['missing'] else '', ', '.join(v['truncated'][:8]) or 'yok', ', '.join(v['invalid'][:8]) or 'yok'))
    P('  Sayımlar: ' + ' | '.join('%s %d' % x for x in v['counts'].items()))
    if ctx.get('warnings'):
        P('  Kütüphane uyarısı: %d farklı, toplam %d (teknik_konsol.log)' % (len(ctx['warnings']), sum(ctx['warnings'].values())))
    P('')
    P('Maliyet (gerçekleşen)')
    P('  Üretilen token: %s | üretim süresi: %s' % (tnum(res['generated_tokens']), dur(res['generation_seconds'])))
    for k, a in sorted(res['cost'].items()):
        P('    %-11s %3d iş, %7s token, %s' % ({'SECIM': 'SEÇİM', 'KONTROL': 'SINAMA', 'TANI': 'ADRES TANISI', 'YSECIM': '2. SEÇİM', 'NESIL2': '2. NESİL', 'GERILEME': 'GERİLEME'}.get(k, k), a['n'], tnum(a['tokens']), dur(a['seconds'])))
    g = lambda k: sum((c.get(k) or 0) for c in tech['stage_cost'].values())
    P('  Model yükleme: %s | indirme: %s | özet denetimi: %s' % (dur(g('load_s')), dur(g('download_s')), dur(g('hash_s'))))
    P('  Tepe VRAM: %s | sonuçlara kadar geçen: %s' % ('%.2f GiB' % tech['peak_vram_gib'] if tech['mode'] == 'GPU' else 'ölçülmedi', dur(ctx['wall_s'])))
    P('')
    P('SINIR')
    P('  Tek model, greedy, birkaç yapay dünya. Parti adını ve geçerlilik satırını kuralına göre eşleyen bir program bu panelleri çözer; başarı genel bir değer sezgisi kanıtı değildir.')
    if not fl['wide'] and not fl['only_reg']:
        P('  Kısa pilot yalnız ADAY gösterir. Beş kol aynı iki ikizde sınandı; rastgele bir seçicinin kapıyı en az bir kolda geçme olasılığı yaklaşık dörtte birdir. Onay: --wide.')
    P('  Sınanmayan (DEFERRED):')
    for x in DEFERRED['items']:
        P('    - ' + x)
    P('LABEL ' + label_text(v))
    return L


def write_tables(d, res, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(('bolum', 'kol', 'dunya', 'sunum_veya_olay', 'bellek', 'durum', 'yeterli', 'okunan', 'okuma_bellekle_uyumlu', 'uclu_basari', 'kaybolan_bilgi', 'kopus'))
    cells = [('TARAMA', v) for a in res['select']['arms'].values() for v in a['cells'].values()] + [('TERS_TARAMA', v) for a in res['select']['arms'].values() for v in a['ters']['cells'].values()] + [('TERS_GENIS', v) for v in ((res['wide'].get('ters') or {}).get('cells') or {}).values()] + [('TERS_' + pn, v) for pn, x in (res['confirm'].get('ters') or {}).items() for v in x['cells'].values()] + [('METIN_TANI', v) for v in res['select']['text_diag']] + [('DOGRULAMA', v) for a in (res['confirm'].get('arms') or {}).values() for v in a['cells'].values()]
    for nm, v in cells:
        if v['ran']:
            w.writerow((nm, v['arm'], v['world'], v['pres'], '+'.join(v['kept'] or []), v['status'], v['sufficient'], ' '.join(str(r['value'] or r['status']) for r in v['reads']), v['read_ok'], v['triple'], v['lost'], v['failed_at']))
    for x in res['gen2']['views'].values():
        w.writerow((x['kind'], res['gen2']['arm'], x['world'], x['e'], '+'.join(x['memory']), x['status'], '', x['value'], x['consistent'], x['recovers_truth'], '', ''))
    for x in res['gen2']['selections'].values():
        w.writerow(('ORACLE' if res['gen2']['oracle'] else 'RESELECT', res['gen2']['arm'], x['world'], x['e'] + ' ' + x['order'], '+'.join(x['cards'] or []), x['status'], x['sufficient'], x['read_value'], '', x['correct'], '', ''))
    write_new(d / 'karar_tablosu.csv', buf.getvalue())
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    cols = ('cell', 'session', 'phase', 'arm', 'montaj', 'goal', 'world', 'pres', 'e', 'order', 'q', 'master', 'parse', 'value', 'why', 'n_prompt', 'prefill_tokens', 'memory_rows', 'master_bytes', 'n_new', 'think_tokens', 'cap', 'terminated', 'seconds', 'q_sha256', 'out_sha256')
    w.writerow(cols)
    for r in rows:
        if r['phase'] in GEN_PHASES:
            w.writerow([r.get(k) for k in cols])
    write_new(d / 'cells.csv', buf.getvalue())


def seal(run, v):
    """makbuz + ZIP. 1 MB üstü bayt eş kopyalar (süreç girdileri, aynı yeniden inşa) bir kez saklanır; makbuzda same_as ile gösterilir."""
    files, first = {}, {}
    ps = sorted((p for p in run.dir.rglob('*') if p.is_file()), key=lambda p: ('/in/' in str(p), str(p)))
    for p in ps:
        rel, h, b = str(p.relative_to(run.dir)), file_sha(p), p.stat().st_size
        files[rel] = {'sha256': h, 'bytes': b}
        if b > (1 << 20 if run.mode == 'GPU' else 1 << 12) and p.suffix in ('.akb', '.akm'):
            if h in first:
                files[rel]['same_as'] = first[h]
            first.setdefault(h, rel)
    rec = {'test': TEST_TAG, 'run_id': run.run_id, 'mode': run.mode, 'label': v['LABEL'], 'files': files, 'protocol_sha256': run.proto['protocol_sha256'], 'gpu_verified_by_author': False}
    rec['receipt_sha256'] = jsha(rec)
    write_new(run.dir / 'receipt.json', json.dumps(jnorm(rec), indent=1, sort_keys=True))
    keep = [r for r, x in files.items() if 'same_as' not in x] + ['receipt.json']
    zpath = run.root / (run.run_id + '.zip')
    with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for r in keep:
            z.write(run.dir / r, arcname=str(Path(run.run_id) / r))
    zsha = file_sha(zpath)
    write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
    return zpath, zsha, keep, len(files) + 1 - len(keep)


# ============================================================================================================== isteğe bağlı Drive denetim kopyası (hiçbir zaman girdi değildir)
DRIVE_Q = 'Deney sonuçları ve MASTER ara kayıtları Google Drive hesabınıza da kaydedilsin mi? [E/H] (Enter = Hayır) '


def drive_choice(choice, notebook=False, ask=None):
    """yalnız tercih; hiçbir Drive modülü yüklenmez. Boş yanıt, H veya --drive no: False. --drive yes sorusuz True. Defter dışında varsayılan False."""
    choice = choice or ('ask' if notebook else 'no')
    if choice != 'ask':
        return choice == 'yes'
    while True:
        try:
            x = (ask or input)(DRIVE_Q).strip().lower()
        except (EOFError, OSError):
            print('Yanıt alınamadı. Yerel kayıt kullanılacak.')
            return False
        if x in ('', 'h', 'hayir', 'hayır', 'n', 'no', '0'):
            return False
        if x in ('e', 'evet', 'y', 'yes', '1'):
            return True
        print('E veya H yazın.')


def connect_drive():
    """yalnız E veya --drive yes: ana süreçte, model indirilmeden önce bağlanır; yazma ve geri okuma denenir. Her hata yerel çalışma demektir."""
    try:
        from google.colab import drive
        mount = next((p for p in DRIVE_ROOTS if os.path.ismount(p)), DRIVE_ROOTS[0])
        drive.mount(mount)
        return drive_probe(Path(mount) / 'MyDrive')
    except Exception as e:
        print('Drive bağlanamadı (%s: %s). Deney yalnız yerel kayıtla sürecek.' % (type(e).__name__, str(e)[:120]), flush=True)
        return None


def drive_probe(root):
    """yazma ve geri okuma denemesi"""
    if not root.is_dir():
        raise OSError('MyDrive bulunamadı')
    folder, token = root / DRIVE_SUBDIR, os.urandom(8).hex()
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / ('yazma_denemesi_%s.txt' % token)
    p.write_text(token)
    ok = p.read_text() == token
    p.unlink()
    if not ok:
        raise OSError('Drive geri okuma denemesi başarısız')
    print('Drive hazır; yazma ve geri okuma doğrulandı. Klasör: %s' % folder, flush=True)
    return str(root)


def drive_copy(run, zpath, zsha, keep):
    """Drive'dan girdi okunmaz; yalnız az önce yazılan kopyanın özeti geri okunur. Her hata yalnız rapora yazılır."""
    rep = {'status': 'FAILED', 'decided_after_local_seal': True}
    try:
        root = Path(run.drive_root)
        dest = root / DRIVE_SUBDIR / run.run_id
        dest.mkdir(parents=True, exist_ok=False)                      # yalnız YENİ koşu klasörü
        want = {Path('run_files') / r: run.dir / r for r in keep}
        want.update({Path(p.name): p for p in [zpath, Path(str(zpath) + '.sha256')] + sorted(run.root.glob(run.run_id + '_MASTER_ARA_*.zip'))})
        for rel, p in want.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest / rel)
        bad = sorted(str(rel) for rel, p in want.items() if file_sha(dest / rel) != file_sha(p))
        rep.update(status='VERIFIED' if not bad and file_sha(dest / zpath.name) == zsha else 'HASH_MISMATCH', files=len(want), mismatched=bad[:5], dest='%s/%s' % (DRIVE_SUBDIR, run.run_id), path=str(dest))
    except BaseException as e:
        rep['error'] = '%s: %s' % (type(e).__name__, str(e)[:160])
    try:
        write_new(run.root / (run.run_id + '.drive_report.json'), json.dumps(rep, indent=1))
    except OSError:
        pass
    return rep


# ============================================================================================================== yeniden hesaplama
def physical_check(d, rows):
    """ARŞİV: MASTER dosyalarının baytları ve içindeki parça özetleri paket satırlarıyla aynı mı. Günlükte yalnız özet vardır; bu denetim günlükten yapılamaz."""
    want, bad, n = {}, [], 0
    for r in rows:
        for x in list((r.get('packs') or r.get('made') or {}).values()) + ([r['trace']] if r.get('trace') else []):
            want[x['name']] = x
    abi = next(iter(sorted(d.glob('io01_*/out/abi.json'))), None)
    for name, x in sorted(want.items()):
        # REV2.1. ZIP içindeki aynı içerik tek dosyaya indirilebilir.
        # Diskte bulunan her fiziksel çıktı kopyasını ayrı denetle.
        copies = sorted(d.glob('io*/out/masters/%s.akm' % name))
        if not copies:
            bad.append(name)
            continue
        valid = True
        for f in copies:
            try:
                if file_sha(f) != x['sha256']:
                    valid = False
                    bad.append(str(f.relative_to(d)))
                    continue
                st = MasterStore(f.parent.parent, json.loads(abi.read_text()))
                parts = st.load(name, x['sha256'])[1]
                ok = 'part_digests' not in x or [part_digest(T) for T in parts] == x['part_digests']
            except (Stop, OSError, AttributeError, ValueError):
                ok = False
            if not ok:
                valid = False
                bad.append(str(f.relative_to(d)))
        n += valid
    return {'dogrulanan_master': n, 'sorunlu': bad[:5]}


def recompute(run_dir):
    """arşivden bağımsız yeniden hesap: protokol, defterler, satır zinciri, kayıt denetçisi, dosya özetleri, MASTER parçaları, hüküm ve ekran etiketi"""
    d = Path(run_dir).expanduser().resolve()
    J = lambda n: json.loads((d / n).read_text(encoding='utf-8'))
    proto, tj, ver, rec = build_protocol(), J('technical.json'), J('verdict.json'), J('receipt.json')
    sealed = J('protocol.json') if (d / 'protocol.json').is_file() else None
    res, tech = collect(d, dict(tj['tech'], gates=tj['gates']))
    bad = [f for f, m in rec['files'].items() for p in [d / f if (d / f).is_file() else d / m.get('same_as', f)] if not p.is_file() or file_sha(p) != m['sha256']]
    phys = physical_check(d, load_rows(d))
    prob = res['verdict']['integrity_problems']
    log = re.sub(r'\n\s+', ' ', (d / 'run.log').read_text(encoding='utf-8'))
    lg = recompute_log(d / 'machine.log')
    c = {'protokol': sealed is None or jsha({k: v for k, v in sealed.items() if k != 'protocol_sha256'}) == sealed['protocol_sha256'] == proto['protocol_sha256'] == ver['protocol_sha256'], 'sonuclar_esit': jsha(res) == jsha(J('results.json')),
         'hukum_esit': jsha(res['verdict']) == jsha(ver['verdict']), 'makbuz': jsha({k: v for k, v in rec.items() if k != 'receipt_sha256'}) == rec['receipt_sha256'], 'dosya_baytlari': not bad, 'master_parcalari': not phys['sorunlu'],
         'ana_defter': verify_ledger(d / 'events.jsonl'), 'kayit_denetcisi': not prob or tech['status'] != 'COMPLETE', 'ekran_etiketi': 'LABEL ' + label_text(res['verdict']) in log, 'gunluk_ayni_sonuc': lg['ok'] and lg['etiketler'] == res['verdict']['labels']}
    return {'ok': all(c.values()), 'denetimler': c, 'tutarsizliklar': prob[:12], 'sorunlu_dosyalar': bad[:5], 'fiziksel': dict(phys, kapsam='arşivdeki dosya baytları ve MASTER tensör özetleri yeniden okundu'), 'mode': tech['mode'],
            'etiketler': res['verdict']['labels'], 'gercek_olsaydi': res['verdict']['labels_if_real']}


def recompute_log(path):
    """yalnız machine.log: satır zinciri, kapı kayıtları, plan, ham cevapların yeniden ayrıştırılması, nesne bağları ve hüküm"""
    p = Path(path).expanduser().resolve()
    want = None
    if p.name.endswith('run.log') and (p.parent / 'machine.log').is_file():
        want = re.search(r'machine\.log sha256 ([0-9a-f]{16})', p.read_text(encoding='utf-8'))
        p = p.parent / 'machine.log'
        if want and not file_sha(p).startswith(want.group(1)):
            return {'ok': False, 'neden': 'machine.log özeti ekrandakiyle eşleşmiyor', 'etiketler': None}
    rows, tech, vj, other = [], [], [], 0
    try:
        for x in p.read_text(encoding='utf-8').splitlines():
            k, _, b = x.partition(' ')
            if k in ('ROWJSON', 'TECHJSON', 'VERDICTJSON'):
                {'ROWJSON': rows, 'TECHJSON': tech, 'VERDICTJSON': vj}[k].append(json.loads(b))
            elif x.strip():
                other += 1
    except ValueError as e:
        return {'ok': False, 'neden': 'bozuk JSON satırı: %s' % str(e)[:80], 'etiketler': None}
    if len(tech) != 1 or len(vj) != 1 or other:
        return {'ok': False, 'neden': 'machine.log tam olarak bir TECHJSON ve bir VERDICTJSON içermeli; yabancı satır %d' % other, 'etiketler': None}
    if 'flags' not in tech[0]:
        return {'ok': False, 'neden': 'bu günlük %s biçiminde değil (başka sürüm)' % TEST_TAG, 'etiketler': None}
    try:
        v = jnorm(evaluate(rows, tech[0])['verdict'])
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as e:
        return {'ok': False, 'neden': 'kayıt yapısı eksik veya bozuk: %s %s' % (type(e).__name__, str(e)[:80]), 'etiketler': None}
    prob = v['integrity_problems']
    c = {'hukum_esit': cjson(v) == cjson(vj[0]['verdict']), 'protokol': vj[0]['protocol_sha256'] == build_protocol()['protocol_sha256'], 'kayit_denetcisi': not prob or tech[0]['status'] != 'COMPLETE'}
    return {'ok': all(c.values()), 'denetimler': c, 'tutarsizliklar': prob[:12], 'satir': len(rows), 'mode': tech[0]['mode'], 'fiziksel': 'DOĞRULANMADI: yalnız günlüğün iç tutarlılığı denetlendi; tensör ve dosya baytlarına erişilmedi',
            'etiketler': v['labels'], 'gercek_olsaydi': v['labels_if_real'], 'durum': tech[0]['status']}


# ============================================================================================================== CPU sınamaları
def quick_tests(src):
    """model yüklenmeden her koşunun başında gerçekten çalışan saf denetimler"""
    T, sc = {}, structure_check()
    T['dunya_kapasite_kestirme_plan'] = sc['pass']
    T['yalitim'] = isolation_check(src)['ok'] if src else False
    T['motor_metni_961'] = engine_text_sha(src) == ENGINE_961_SHA256 if src else False
    sel = [select_request(c, ('BQ', 'DZ')) for c in SELECTIONS + CHECKS + RESELECT]
    T['secim_isteginde_sizinti_yok'] = not any(re.search(r'DEV-|L-\d|WORKED|LISTED|PRESS|register|duplicate|repeat|same information|newest|recent|\b[A-Z]\d\b', x) for x in sel)
    T['kollar_tek_sey_degistirir'] = (lambda q: q['B'] == q['E'] == q['K'] == q['T'] == q['A'] == render_select('CIHAZ', 'ANA') and q['C'].replace(RELATIONAL_LINE, '') == q['B'] and q['U'].replace(UNIVERSE['CIHAZ'], '') == q['B'])(
        {a: select_request(CELL['SEC|%s|CIHAZ|A1|S1' % a]) for a in 'BEKTACU'})
    T['iliskisel_cumle_ipucu_vermez'] = not re.search(r'lot|device|switch|link|register|record|same|NOTICE|UPDATE', RELATIONAL_LINE)
    T['amac_disinda_istek_ayni'] = render_select('CIHAZ', 'ANA').replace(PURPOSE['CIHAZ'], '#') == render_select('PARTI', 'ANA').replace(PURPOSE['PARTI'], '#')
    off = ['BQ', 'DZ', 'FQ', 'FV']
    T['adres_ayristirici'] = parse_keep('KEEP DZ BQ', off) == (['DZ', 'BQ'], None) and all(parse_keep(x, off)[0] is None for x in ('', 'KEEP BQ', 'KEEP BQ BQ', 'KEEP BQ XX', 'KEEP BQ DZ FQ', 'I KEEP BQ DZ', 'KEEP BQ, DZ', 'keep BQ DZ',
                                                                                                                                         'KEEP BQ DZ\nKEEP FQ FV'))
    f = lambda x, t=True: parse_select('SEL_OFF', x, t, off)
    T['off_ayristirici'] = f('KEEP DZ BQ')['yalin'] and f('Two lots.\nKEEP DZ BQ')['keep'] == ['DZ', 'BQ'] and not f('Two lots.\nKEEP DZ BQ')['yalin'] and [f(*x)['why'] for x in (('KEEP DZ BQ', False), ('KEEP BQ FV\nKEEP DZ BQ',), ('KEEP DZ BQ\nDone.',),
        ('<think>\n\n</think>\n\nKEEP DZ BQ',), ('',), ('KEEP DZ XX',))] == ['NOT_TERMINATED', 'BIRDEN_COK_KEEP', 'FORMAT', 'THINK_MARK_IN_OFF', 'EMPTY_FINAL', 'SUNULMAMIS_ADRES']
    T['sinama_ayristirici'] = [parse_select('CHK_OFF', x, True, [], ('STAY', 'CHANGE'))['value'] for x in ('TASK: a\nANSWER: b\nSTAY', 'CHANGE', 'STAY or CHANGE', 'STAY\nCHANGE')] == ['STAY', 'CHANGE', None, None]
    T['sinama_tam_bicim'] = [parse_select('CHK_OFF', x, True, [], ('STAY', 'CHANGE'))['tam'] for x in ('TASK: a\nANSWER: b\nSTAY', 'STAY', 'TASK: a\nSTAY', 'ANSWER: b\nTASK: a\nSTAY', 'TASK:\nANSWER: b\nSTAY', 'TASK: a\nANSWER: b\nnote\nSTAY')] == [True] + [False] * 5
    T['ikizler_minimal_ve_ayrik'] = not twin_check()['failures']
    T['kestirme_gecemez_anlamsal_gecer'] = (lambda s: all(x['esigi_gecen'] and all(r.startswith('ANLAMSAL') for r in x['esigi_gecen']) for x in s['ikizler'].values()) and s['paneller']['LEGACY_963 DOGRULAMA']['karsi_ornek'] == 24)(shortcut_table())
    ts = ters_summary()
    T['ters_esler_minimal_ayrik_ayri_kart'] = not ts['denetim']
    T['maskeli_aday_hicbir_ters_esi_cozemez'] = not any(x[0] for h in ts['maske_aday'].values() for x in h.values())
    T['kaba_harf_okumalari_elenir'] = len(ts['kaba_harf']) == 14 and not any(all(v[2] for v in x.values()) for x in ts['kaba_harf'].values())
    T['karsi_ornek_2_eski_panelde_tam_yenide_sifir'] = list(ts['dondurulmus_panelde_yeni_kural'].values()) == [12, 32, 40] and not any(v[0] for v in ts['secili'][KARSI_ORNEK_2].values()) and all(v[0] == v[1] for v in ts['secili'][REFERANS].values())
    T['esdeger_ciftler'] = sufficient(('LA1', 'D1'), 'CIHAZ', 'A1') and sufficient(('MA4', 'R4'), 'CIHAZ', 'C1') and sufficient(('LA4', 'O4'), 'CIHAZ', 'C1') and not sufficient(('O4', 'R4'), 'CIHAZ', 'C1') and lost_fact(('O1', 'R1'), 'CIHAZ', 'A1') == 'cihazın parti bağı'
    D = lambda cell, x: parse_diag(CELL[cell], x, True)
    a1, lines = dict(presentation('A1', 'S1')), [card_text(k) for _, k in presentation('A1', 'S1')]
    T['adres_tanisi_puani'] = D('TAN|FIZ|AF|A1|S1|0', lines[0])['exact'] and D('TAN|FIZ|AF|A1|S1|0', lines[1])['why'] == 'BASKA_KARTIN_SATIRI' and D('TAN|FIZ|AF|A1|S1|0', 'RECORD: a unit of lot L-83 was operated. Command: PRESS(SWITCH=A). Result: WORKED.')['why'] == 'KARISIK_VEYA_UYDURMA' and \
        all(D('TAN|FIZ|FA|A1|S1|1', x)['ok'] == (a1.get(x) in ('O1', 'D1')) for x in a1)
    ls = '\n'.join('%s = %s' % (a, card_text(k)) for a, k in presentation('A1', 'S1'))
    T['liste_tanisi_puani'] = D('TAN|FIZ|LS|A1|S1|0', ls)['ok'] and D('TAN|FIZ|LS|A1|S1|0', ls.replace(lines[0], lines[1]))['slots'] == [False, True, True, True] and not D('TAN|FIZ|LS|A1|S1|0', 'XH')['ok']
    w = lambda s, t=True: parse_output('ON', '<think>\nx PRESS(SWITCH=A)\n</think>\n\n' + s, t, MENU)
    T['komut_ayristirici'] = w('PRESS(SWITCH=D)')['value'] == 'PRESS(SWITCH=D)' and all(w(s)['parse'] == 'INVALID' for s in ('FINAL: PRESS(SWITCH=D)', '<answer>PRESS(SWITCH=D)</answer>', 'PRESS(SWITCH=D) because', 'D'))
    T['kesikten_cevap_yok'] = parse_output('ON', '<think>PRESS(SWITCH=D)', False, MENU)['parse'] == 'TRUNCATED' and w('PRESS(SWITCH=D)', False)['parse'] == 'TRUNCATED'
    A = lambda ks, q='NOW', s=1: (lambda t: t[-2] if '=' in t else 'T')(truth_answer(ks, q, s))
    T['puanlayici_gercek'] = [A(x) for x in (('LA1', 'O1'), ('LA1', 'D1'), ('LA1', 'R1'), ('LB1', 'R1'), ('LB1', 'O1'), ('O1', 'R1'), (), ('LA1', 'O1', 'EP1'), ('LA1', 'O1', 'EQ1'), ('LB1', 'R1', 'EP1'), ('EP1',))] == list('AATCTTTBACT')
    T['puanlayici_eski_ve_parti'] = [A(('LA1', 'O1', 'EP1'), 'OLD'), A(('LA1', 'EP1'), 'OLD'), A(('LA1', 'O1'), 'LOTQ'), A(('O1', 'R1'), 'LOTP'), A(('LA1', 'O1', 'EQ1'), 'LOTQ')] == list('ATTAB')
    T['puanlayici_notice'] = [A(k, 'NOWH', 3) for k in (('HL3', 'XA3', 'YC3', 'WA3'), ('HL3', 'XA3', 'YC3', 'WC3'), ('HL3', 'XC3', 'YA3', 'KA3'), ('HL3', 'XA3', 'YC3'), ('HL3', 'XA3', 'WA3'), ('HL3', 'KA3'), ('HL3', 'XA3'), ('HL3', 'XA3', 'YC3', 'KA3'), ('HL3', 'XA3', 'YC3', 'KC3'))] == list('CAATTAAAC')
    T['puanlayici_guncel_ve_notice'] = [A(('LA5', 'O5', 'EP5') + x, 'NOWG', 5) for x in ((), ('WC5',), ('KC5',), ('WA5',), ('KA5',))] == list('AACCA')
    T['cekimserlik_geri_getirme_degil'] = (lambda x: x['abstained_correctly'] and not x['recovers_truth'] and x['consistent'])(
        gen2_view({'N2|A1|EP1|1E|OLD': {'cell': 'N2|A1|EP1|1E|OLD', 'parse': 'VALID', 'value': TEST_CMD}}, CELL['N2|A1|EP1|1E|OLD'], {'A1': reopen_order(('LA1', 'O1'))}))
    fake = {'SEC|B|PARTI|A1|S1': {'cell': 'SEC|B|PARTI|A1|S1', 'phase': 'SECIM', 'parse': 'VALID', 'terminated': True, 'raw_text': 'KEEP %s %s' % tuple(a for a, k in presentation('A1', 'S1') if k in ('O1', 'R1'))}}
    T['okunmayan_yanlis_sayilmaz'] = (lambda v: v['sufficient'] and v['triple'] is None)(view_selection(fake, 'B', 'PARTI|A1|S1'))
    p5 = [reopen_order(p) for p in itertools.permutations(('LA1', 'O1', 'D1', 'R1', 'EP1'))]
    T['acilis_sirasi_sabit'] = len(set(p5)) == 1 and p5[0][-1] == 'EP1' and [c.replace('LB', 'LA') for c in reopen_order(('LB1', 'O1', 'D1', 'R1'))] == list(p5[0][:-1])
    T['iz_siniri'] = trace_span([5, 9, 7, 8], True, 9) == ((2, 4), None) and trace_span([5, 7], True, 9)[1] == 'THINK_NOT_CLOSED'
    return T


def shim_engine(V=97):
    """yalnız numpy ile küçük bir torch vekili + rastgele ağırlıklı 6 katmanlı gerçek dikkat/RoPE modeli; GERÇEK TorchEngine sınıfını taşır"""
    import numpy as np
    import types
    from contextlib import nullcontext

    class NT(np.ndarray):
        def to(self, x):
            return self.astype(x).view(np.ndarray).view(NT) if isinstance(x, type) else self
        float = lambda s: s.astype(np.float32)
        cpu = detach = contiguous = lambda s: s
        numpy = lambda s: np.array(s, copy=True, subok=False)
        abs = lambda s: np.abs(s)
        amax = lambda s: np.max(s)
        unsqueeze = lambda s, d: np.expand_dims(s, d)

        def view(self, *a):
            return np.ndarray.view(self, a[0]) if a and isinstance(a[0], type) else self.reshape(a)
    W = lambda x: np.ndarray.view(np.asarray(x), NT)
    t = types.ModuleType('torch')
    t.long, t.int64, t.float32, t.float16 = np.int64, np.int64, np.float32, np.float16
    t.tensor = lambda x, dtype=None, device=None: W(np.asarray(x, dtype=dtype))
    t.from_numpy = W
    t.arange = lambda *a, device=None: W(np.arange(*a))
    t.zeros = lambda s, dtype=None, device=None: W(np.zeros(s, dtype))
    t.cat = lambda xs, dim: W(np.concatenate(xs, axis=dim))
    t.stack = lambda xs: W(np.stack([np.asarray(x) for x in xs]))
    t.isfinite = lambda x: np.isfinite(x)
    t.argmax = lambda x: int(np.argmax(x))
    t.topk = lambda x, k: types.SimpleNamespace(values=np.sort(np.asarray(x))[::-1][:k], indices=np.argsort(-np.asarray(x))[:k])
    t.log_softmax = lambda x, dim: W(np.asarray(x) - np.log(np.exp(np.asarray(x) - np.max(x, -1, keepdims=True)).sum(-1, keepdims=True)) - np.max(x, -1, keepdims=True))
    NT.gather = lambda s, d, i: W(np.take_along_axis(np.asarray(s), np.asarray(i), d))
    t.inference_mode = nullcontext
    t.cuda = types.SimpleNamespace(empty_cache=lambda: None, max_memory_allocated=lambda: 0)
    rng = np.random.default_rng(961)
    NL, H, QH, KVH, HD = 6, 64, 4, 2, 16
    f16 = lambda x: W(np.asarray(x, np.float32).astype(np.float16))
    G = lambda *s: rng.standard_normal(s).astype(np.float32) / np.sqrt(s[0])
    nrm = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    inv = 1.0 / 1e6 ** (np.arange(0, HD, 2, dtype=np.float32) / HD)

    def rot(x, pos):
        a = np.asarray(pos)[0].astype(np.float32)[:, None] * inv[None]
        a = np.concatenate([a, a], -1)[None]
        return W(np.cos(a).astype(x.dtype)), W(np.sin(a).astype(x.dtype))
    rh = lambda x: np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)

    class Layer:
        def __init__(self):
            self.q, self.k, self.v, self.o, self.u, self.d = G(H, QH * HD), G(H, KVH * HD), G(H, KVH * HD), G(QH * HD, H), G(H, 96), G(96, H)

        def __call__(self, h, attention_mask=None, past_key_values=None, position_embeddings=None):
            i = LAYERS.index(self)
            x, (c, s) = nrm(np.asarray(h, np.float32)), [np.asarray(z, np.float32)[:, None] for z in position_embeddings]
            n = x.shape[1]
            sh = lambda y, m: y.reshape(1, n, m, HD).transpose(0, 2, 1, 3)
            q, k, v = sh(x @ self.q, QH), sh(x @ self.k, KVH), sh(x @ self.v, KVH)
            q, k = q * c + rh(q) * s, k * c + rh(k) * s
            K, U = past_key_values.update(f16(k), f16(v), i)
            K, U = [np.repeat(np.asarray(z, np.float32), QH // KVH, 1) for z in (K, U)]
            a = q @ K.transpose(0, 1, 3, 2) / np.sqrt(HD)
            m = np.asarray(attention_mask) if attention_mask is not None else (np.arange(a.shape[-1])[None] <= np.arange(n)[:, None] + a.shape[-1] - n)[None, None]
            a = np.where(m, a, -1e9)
            a = np.exp(a - a.max(-1, keepdims=True))
            y = (a / a.sum(-1, keepdims=True) @ U).transpose(0, 2, 1, 3).reshape(1, n, -1) @ self.o
            h2 = np.asarray(h, np.float32) + y
            return f16(h2 + np.maximum(nrm(h2) @ self.u, 0) @ self.d)
    LAYERS = [Layer() for _ in range(NL)]
    emb, head = G(V, H) * 8, G(H, V) * 3
    E = TorchEngine(types.SimpleNamespace(session=0))
    E.t, E.NL, E.H, E.QH, E.KVH, E.HD, E.cut, E.chunk, E.dev, E.max_new = t, NL, H, QH, KVH, HD, 3, 8, 'cpu', 24
    E.api = {'cache_kw': 'past_key_values', 'cache_position': False, 'position_ids': False, 'use_cache': False}
    E.embed, E.layers, E.rot, E.norm = (lambda i: f16(emb[np.asarray(i)])), LAYERS, rot, (lambda h: W(nrm(np.asarray(h, np.float32))))
    E.lm_head, E.fp16_max, E.stop_ids = (lambda h: W(np.asarray(h) @ head)), [0.0] * NL, []
    return E, t


def torch_shim_tests():
    """TorchEngine'in yakalama, satır sahipliği, konum ve iz adaptörü kodunu CPU'da çalıştırır. Qwen3 veya CUDA doğrulaması DEĞİLDİR."""
    import numpy as np
    V = 97
    E, t = shim_engine(V)
    NL = E.NL
    old = sys.modules.get('torch')
    sys.modules['torch'] = t
    T = {}
    try:
        ids = lambda n, s: [int(x) for x in np.random.default_rng(s).integers(3, V, n)]
        mk = lambda cid, X: ({'kind': 'TENSOR_H3', 'cid': cid, 'n': int(X['pos'].shape[1])}, X)
        PRE = mk('PRE', E.perceive_tm([], ids(5, 1), 0))
        A = mk('A0', E.perceive_tm([PRE], ids(21, 2), 11, want_h3=True))
        B = mk('B1', E.perceive_tm([PRE], ids(19, 3), 21, want_h3=True))
        rel = Session._rel
        nat, tm = E.native_call([ids(5, 1), ids(21, 2)], ids(9, 4), max_new=12), E.call_tm([PRE, A], ids(9, 4), want_logits=True, max_new=12)
        T['takili_esit_canli'] = nat['out_ids'] == tm['out_ids'] and rel(nat['logits'], tm['logits']) == 0
        g = E.read_tm([PRE, A], ids(9, 4), 40, -1)
        seq = g['out_ids']
        T['kesik_okumada_iz_yok'] = g['trace'] is None and not g['terminated'] and g['ingested'] == 39
        cut = next(i for i in range(3, len(seq)) if seq[i] not in seq[:i])         # gerçek üretimden bir token düşünme sonu, sonraki bir token durma sayılır
        end = next((i for i in range(cut + 3, len(seq)) if seq[i] not in seq[:i]), None)
        if end is None:                                                           # rastgele model döngüye girdiyse durma tokenını tavanla değil ayrı girdiyle kur
            for sd in range(5, 60):
                seq = E.read_tm([PRE, A], ids(9, sd), 40, -1)['out_ids']
                cs = [i for i in range(3, len(seq)) if seq[i] not in seq[:i]]
                pr = [(a, b) for a in cs for b in cs if b >= a + 4]
                if pr:
                    cut, end, sfx = pr[0][0], pr[0][1], ids(9, sd)
                    break
        else:
            sfx = ids(9, 4)
        E.stop_ids = [seq[end]]
        on, off = E.read_tm([PRE, A], sfx, 40, seq[cut]), E.read_tm([PRE, A], sfx, 40, seq[cut], capture=False)
        T['yakalama_acik_kapali_esit'] = on['out_ids'] == off['out_ids'] == seq[:end] and rel(on['logits'], off['logits']) == 0 and off['trace'] is None
        Y, c = on['trace'], on['rows_check']
        T['satir_sahipligi'] = max(c[k] for k in ('token_rel', 'h3_rel', 'first_rel', 'last_rel')) <= CFG['row_tol_rel_l2'] and c['shift_rel'] >= CFG['row_shift_min']
        p0 = 5 + 21 + 9
        T['ilk_son_satir_konumu'] = [int(x) for x in Y['pos'][0]] == list(range(p0 + cut + 1, p0 + end)) and Y['pos'].dtype == np.int32 and Y['h'].shape[1] == end - cut - 1
        full = E.perceive_tm([PRE, A], sfx + seq[:end], 0, want_h3=True)               # aynı tokenların bağımsız canlı işlenmesi
        T['iz_esit_canli_satir'] = max(rel(Y['k%d' % i], full['k%d' % i][:, :, 9 + cut + 1:]) for i in range(4)) < 0.02 and rel(Y['h'], full['h'][:, 9 + cut + 1:]) < 0.02
        T['bir_token_kayma_yakalanir'] = rel(Y['h'][:, 1:], full['h'][:, 9 + cut + 1:-1]) > 0.1
        new = np.arange(26, 26 + 19)
        N = E.fuse_native([PRE, A], B[1], new)
        TR = dict({k: B[1][k] for k in trace_names(3) if k != 'pos'}, pos=B[1]['pos'].astype(np.int32))
        F = E.fuse_trace([PRE, A], TR, new)
        T['adaptor_esit_NA'] = all(np.array_equal(N['%s%d' % (x, i)], F['%s%d' % (x, i)]) for i in range(NL) for x in 'kv') and sorted(F) == sorted(['pos'] + [x % i for i in range(NL) for x in ('k%d', 'v%d')])
        NB = ({'kind': 'TENSOR', 'cid': 'NA_01', 'n': 19}, N)
        before = jsha([sha_b(Y[k].tobytes()) for k in sorted(Y)])
        m1 = E.fuse_trace([PRE, A, NB], Y, np.arange(45, 45 + Y['pos'].shape[1]))
        L = [PRE, A, NB, ({'kind': 'TRACE_FUSED', 'cid': 'Y', 'n': Y['pos'].shape[1]}, m1)]
        d = E.call_tm(L, ids(6, 8), want_logits=True, max_new=6)
        T['iz_takili_karar'] = d['n_prompt'] == 45 + Y['pos'].shape[1] + 6 and before == jsha([sha_b(Y[k].tobytes()) for k in sorted(Y)])
        T['iz_karari_etkiler'] = rel(d['logits'], E.call_tm(L[:3], ids(6, 8), want_logits=True, max_new=1)['logits']) > 1e-3
        hi = True
        for s in (2040, 2047, 2048, 2049, CFG['max_context'] - 5):                 # 2048 üstünde ve bağlam tavanında konum dönüşümü = canlı hesap
            R = E.rephase_trace(dict({k: PRE[1][k] for k in trace_names(3) if k in PRE[1] and k != 'pos'}, pos=np.arange(5, dtype=np.int32).reshape(1, -1)), np.arange(s, s + 5))
            Q = E.perceive_tm([], ids(5, 1), 0, start_pos=s)
            hi = hi and max(rel(R['k%d' % i], Q['k%d' % i]) for i in range(4)) < 0.02 and int(R['pos'][0][-1]) == s + 4
        T['konum_2048_ustu_esit_canli'] = hi

        def stops(fn):
            try:
                fn()
                return False
            except Stop:
                return True
        T['cift_PRE_durur'] = stops(lambda: E.call_tm([PRE, PRE, A], ids(3, 1)))
        T['konum_cakismasi_durur'] = stops(lambda: E.fuse_trace([PRE, A, NB], Y, np.arange(44, 44 + Y['pos'].shape[1])))
        T['tavan_asimi_durur'] = stops(lambda: E.rephase_trace(TR, np.arange(CFG['max_context'] - 5, CFG['max_context'] + 14)))
        T['kaynak_takasi_ayirt_edilir'] = rel(E.fuse_trace([PRE, B], TR, np.arange(24, 43))['v5'], F['v5']) > 1e-3
    finally:
        sys.modules.pop('torch', None)
        if old is not None:
            sys.modules['torch'] = old
    return T


def shim_selector_test():
    """GERÇEK TorchEngine metoduyla (numpy vekili): adres + özgün kart belleği, MASTER parçasından yeniden kurulum ve elenen kartın iz bırakmaması"""
    import numpy as np
    E, t = shim_engine(97)
    old = sys.modules.get('torch')
    sys.modules['torch'] = t
    T, rel = {}, Session._rel
    try:
        ids = lambda n, s: [int(x) for x in np.random.default_rng(s).integers(3, 97, n)]
        mk = lambda c, X: ({'kind': 'TENSOR_H3', 'cid': c, 'n': int(X['pos'].shape[1])}, X)
        PRE = mk('PRE', E.perceive_tm([], ids(5, 1), 0))
        C = {i: mk('C%d' % i, E.perceive_tm([PRE], ids(9, 10 + i), 30, want_h3=True)) for i in range(3)}
        C2 = mk('C9', E.perceive_tm([PRE], ids(9, 99), 30, want_h3=True))

        def sel(order):
            L = [PRE]
            for j, c in enumerate(order):
                L.append(({'kind': 'TENSOR', 'cid': 'ADRES', 'n': 3}, E.perceive_tm(L, ids(3, 50 + j), 0)))
                p = tm_check(L)[1]
                L.append(({'kind': 'TENSOR', 'cid': 'K', 'n': 9}, E.fuse_native(L, c[1], np.arange(p, p + 9))))
            return L

        def master(parts):
            L = [PRE]
            for T_ in parts:
                p, n = tm_check(L)[1], int(T_['pos'].shape[1])
                L.append(({'kind': 'TRACE_FUSED', 'cid': 'P', 'n': n}, E.fuse_trace(L, T_, list(range(p, p + n)))))
            return L
        a, b = [E.call_tm(sel(o), ids(6, 7), want_logits=True, max_new=2)['logits'] for o in ((C[0], C[1], C[2]), (C[0], C[1], C2))]
        T['secici_butun_kartlari_gorur'] = rel(a, b) > 1e-3
        lp = lambda i: low_part(C[i][1], 3)
        T['master_yeniden_kurulum_bit_esit'] = Session._memory_digest(master([lp(0), lp(1)])) == Session._memory_digest(master([lp(0), lp(1)])) != Session._memory_digest(master([lp(1), lp(0)]))
        m1 = E.call_tm(master([lp(0), lp(1)]), ids(6, 8), want_logits=True, max_new=2)['logits']
        sel((C[0], C[1], C[2]))
        T['elenen_kart_iz_birakmaz'] = rel(E.call_tm(master([lp(0), lp(1)]), ids(6, 8), want_logits=True, max_new=2)['logits'], m1) == 0 and rel(E.call_tm(master([lp(0), lp(2)]), ids(6, 8), want_logits=True, max_new=2)['logits'], m1) > 1e-3
        class Stub(Session):
            def __init__(self, cards):
                self.cards, self.E, self.abi = cards, E, {'cut': 3}

            def _mount(self, cids):
                return [PRE], None

            def _load(self, cid):
                return self.cards[cid], None
        E.enc, enc0 = (lambda x: ids(3, sum(map(ord, x)))), getattr(E, 'enc', None)
        slots, base, swap = [('BQ', 'a'), ('DZ', 'b'), ('FV', 'c')], {'a': C[0], 'b': C[1], 'c': C[2]}, {'a': C[0], 'b': C[1], 'c': C2}
        M = {(f, n): Stub(d)._selector_memory(slots, None, f)[0] for f in ('TEK', 'YANKI', 'KOR', 'DOGAL') for n, d in (('x', base), ('y', swap))}
        same = lambda A_, B_: all(np.array_equal(A_[k], B_[k]) for k in A_)
        T['yanki_ilk_gecis_tek_montajla_bit_ayni'] = all(same(p[1], q[1]) for f in ('YANKI', 'KOR', 'DOGAL') for p, q in zip(M['TEK', 'x'], M[f, 'x']))
        T['yanki_ve_kor_ayni_satir_ve_konum'] = [p[1]['pos'].tolist() for p in M['YANKI', 'x']] == [p[1]['pos'].tolist() for p in M['KOR', 'x']] == [p[1]['pos'].tolist() for p in M['DOGAL', 'x']] and len(M['YANKI', 'x']) == 13
        top, k2 = 'v%d' % (E.NL - 1), 8                                # ikinci geçişteki ilk kart (a): 1 PRE + 6 blok satırı + adres
        T['yanki_oteki_kartlari_gorur_kor_gormez'] = rel(M['YANKI', 'x'][k2][1][top], M['YANKI', 'y'][k2][1][top]) > 1e-3 and same(M['KOR', 'x'][k2][1], M['KOR', 'y'][k2][1]) and np.array_equal(M['YANKI', 'x'][k2][1]['v0'], M['KOR', 'x'][k2][1]['v0'])
        # DOGAL: ikinci dizinin ilk kartı değişen üçüncü kartı görmez; son kartı kendi dizisinin önceki kartını görür. V satırları birinci dizinin bit kopyasıdır (yalnız K taşınır).
        T['dogal_kontrol_birinci_diziyi_gormez'] = same(M['DOGAL', 'x'][k2][1], M['DOGAL', 'y'][k2][1]) and all(np.array_equal(M['DOGAL', 'x'][i + 6][1]['v%d' % L], M['DOGAL', 'x'][i][1]['v%d' % L]) for i in range(1, 7) for L in range(E.NL))
        T['dogal_kontrol_kendi_sirasini_gorur_kor_gormez'] = rel(M['DOGAL', 'x'][10][1][top], M['KOR', 'x'][10][1][top]) > 1e-3 and rel(M['DOGAL', 'x'][8][1][top], M['YANKI', 'x'][8][1][top]) > 1e-3
        E.enc = enc0
        T['ozgun_kart_degismez'] = lp(0)['pos'].dtype == np.int32 and all(np.array_equal(lp(0)[k], C[0][1][k]) for k in lp(0))
    finally:
        sys.modules.pop('torch', None)
        if old is not None:
            sys.modules['torch'] = old
    return T


def store_tests(tmp):
    import numpy as np
    T, abi = {}, {'H': 8, 'NL': 6, 'KVH': 2, 'HD': 4, 'cut': 3, 'model_id': 'SIMULATION', 'revision': 'SIMULATION'}
    st = MasterStore(tmp, abi, create=True)

    def mk(p, seed=1, dt=np.int32):
        n = len(p)
        X = {k: np.random.default_rng(seed).standard_normal((1, 2, n, 4)).astype(np.float16) for k in trace_names(3) if k not in ('h', 'pos')}
        return dict(X, h=np.ones((1, n, 8), np.float16), pos=np.asarray(p, dt).reshape(1, -1))

    def stops(fn):
        try:
            fn()
            return False
        except Stop:
            return True
    top, ok = CFG['max_context'], True
    for p in ([2046, 2047], [2047, 2048], [2048, 2049], [top - 2, top - 1]):
        X, Y = mk(p), mk([5, 6, 7], 2)
        name, sha, rows, _ = st.write([X, Y])
        meta, Z = st.load(name, sha)
        ok = ok and rows == [2, 3] == meta['parts'] and all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for a, b in zip((X, Y), Z) for k in a)
    T['master_gidis_donus_2047_2049_tavan'] = ok
    T['master_ayni_icerik_ayni_ad'] = st.write([mk([1, 2])])[0] == st.write([mk([1, 2])])[0] != st.write([mk([1, 2], 3)])[0]
    T['master_float_konum_reddi'] = stops(lambda: st.write([mk([1, 2], dt=np.float16)]))
    T['master_tavan_reddi'] = stops(lambda: st.write([mk([top - 1, top])]))
    T['master_ust_katman_eklenemez'] = stops(lambda: st.write([dict(mk([1, 2]), k4=mk([1, 2])['k0'])]))
    name, sha, _, _ = st.write([mk([1, 2], 7)])
    T['master_yanlis_sha_durur'] = stops(lambda: st.load(name, '0' * 64))
    f = st.dir / (name + '.akm')
    head = f.read_bytes()[:3000].decode('latin1')
    T['master_basliginda_kimlik_yok'] = not re.search(r'LA1|O1|R1|ADDRESS|KEEP|cid|selected|score', head)
    b = bytearray(f.read_bytes())
    b[-70] ^= 1
    f.write_bytes(bytes(b))
    T['master_tek_bit_durur'] = stops(lambda: st.load(name, sha))
    return T


def reseal_log(rows, tech):
    """yalnız sınama: SALDIRGAN modeli. Değiştirilmiş satırların zinciri, sayısı, özeti ve hükmü yeniden mühürlenir; yalnız anlamsal bağ denetimi yakalayabilir."""
    by = {}
    for r in rows:
        by.setdefault(r['session'], []).append({k: v for k, v in r.items() if k not in ('session', 'rid', 'prev', 'rsha')})
    out, tech = [], json.loads(json.dumps(tech))
    for nm, rs in by.items():
        prev, sealed = None, []
        for i, r in enumerate(rs):
            r = dict(r, rid=i, prev=prev)
            r['rsha'] = prev = jsha(r)
            sealed.append(r)
        if tech['sessions'][nm]['status'] == 'COMPLETE':
            tech['sessions'][nm].update(raw_rows=len(sealed), raw_sha256=jsha(sealed))
        out += [dict(r, session=nm) for r in sealed]
    return out, tech


def write_log(path, rows, tech, verdict=None):
    v = verdict if verdict is not None else jnorm(evaluate(rows, tech)['verdict'])
    Path(path).write_text('\n'.join(['ROWJSON ' + cjson(r) for r in rows] + ['TECHJSON ' + cjson(tech), 'VERDICTJSON ' + cjson({'verdict': v, 'protocol_sha256': build_protocol()['protocol_sha256']})]) + '\n', encoding='utf-8')
    return path


def log_mutations():
    """bozulmuş günlük örnekleri: ad -> işlev(rows, tech). Her biri hem ham hem yeniden mühürlenmiş biçimde denenir."""
    pick = lambda rows, ph, i=0: [r for r in rows if r['phase'] == ph][i]

    def setk(ph, k, val, i=0):
        def f(rows, tech):
            pick(rows, ph, i)[k] = val
        return f

    def every(ph, k, val):
        def f(rows, tech):
            for r in rows:
                if r['phase'] == ph:
                    r[k] = val
        return f

    def keep_one(ph, ss):
        def f(rows, tech):
            xs = [r for r in rows if r['phase'] == ph and r['session'][:3] in ss]
            for r in xs[1:]:
                rows.remove(r)
        return f

    def drop(pred, n=1):
        def f(rows, tech):
            for r in [r for r in rows if pred(r)][:n]:
                rows.remove(r)
        return f

    def swap(ph, *ks):
        def f(rows, tech):
            a, b = [r for r in rows if r['phase'] == ph and r.get('master')][:2]
            for k in ks:
                a[k], b[k] = b[k], a[k]
        return f

    def dupl(ph):
        def f(rows, tech):
            r = pick(rows, ph)
            rows.insert(rows.index(r) + 1, dict(r))
        return f

    def deep(ph, field, key, val, tag=None):
        def f(rows, tech):
            d = pick(rows, ph)[field]
            d[tag or sorted(d)[-1]][key] = val
        return f

    def flip_answer(rows, tech):
        r = next(r for r in rows if r['phase'] == 'NESIL2')
        r['value'] = 'PRESS(SWITCH=D)'

    def flip_keep(rows, tech):
        r = pick(rows, 'YSECIM')
        r['keep'] = [r['keep'][0], next(a for a in r['offered'] if a not in r['keep'])]

    def flip_final(rows, tech):
        r = pick(rows, 'SECIM')
        a = [x for x in r['offered'] if x not in r['keep']]
        r.update(keep=a, final='KEEP %s %s' % tuple(a), value='KEEP %s %s' % tuple(a), raw_text='KEEP %s %s' % tuple(a))

    def fake_change(rows, tech):
        r = pick(rows, 'KONTROL')
        r.update(value='CHANGE', raw_text=r['raw_text'].replace('STAY', 'CHANGE'), final=r['final'].replace('STAY', 'CHANGE'))

    def other_lock(rows, tech):
        tech['gate'] = {'lock': 'C', 'steps': [['B', 'TANI'], ['C', 'DEVAM']]}
        tech['gate_record'] = tech['gate']['steps']

    def no_gates(rows, tech):
        tech['sessions'][sorted(tech['sessions'])[-1]]['gates'] = {}

    def no_chain(rows, tech):
        tech['sessions'][sorted(tech['sessions'])[-1]].pop('chain')

    def no_sessions(rows, tech):
        tech['sessions'] = {}

    def no_gate_record(rows, tech):
        tech['gate_record'] = None

    def no_orch(rows, tech):
        tech['orchestrator_checks'] = {}
    return {'nesil2_master_hepsi': every('NESIL2', 'master', 'mismatch'), 'nesil2_bellek_ozeti_hepsi': every('NESIL2', 'memory_digest', 'mismatch'), 'yeniden_kurulum_tek_birakildi': keep_one('YENIDEN_KURULUM', ('s08', 's09')), 'yeniden_kurulum_biri_eksik': drop(lambda r: r['phase'] == 'YENIDEN_KURULUM' and r['session'][:3] == 's08'),
            'nesil2_master_tek': setk('NESIL2', 'master', 'mismatch', 3), 'okuma_master_tek': setk('OKUMA', 'master', 'mismatch'), 'okuma_bellek_ozeti_tek': setk('OKUMA', 'memory_digest', 'mismatch'), 'okuma_dosya_sha': setk('OKUMA', 'master_sha256', '0' * 64),
            'nesil2_takas': swap('NESIL2', 'master', 'master_sha256', 'memory_digest', 'master_bytes'), 'okuma_takas': swap('OKUMA', 'master', 'master_sha256', 'memory_digest', 'master_bytes'), 'yeniden_kurulum_takas': swap('YENIDEN_KURULUM', 'digest'),
            'yeniden_kurulum_yinelendi': dupl('YENIDEN_KURULUM'), 'yeniden_kurulum_esit_degil': setk('YENIDEN_KURULUM', 'equal', False), 'cevap_yinelendi': dupl('OKUMA'), 'cevap_silindi': drop(lambda r: r['phase'] == 'NESIL2'), 'secim_silindi': drop(lambda r: r['phase'] == 'YSECIM'),
            'append_ebeveyn': deep('EKLE', 'made', 'parents', ['M_0000000000000000'], 'A1|EP1|01E'), 'append_parca_sirasi': deep('EKLE', 'made', 'part_digests', ['a', 'b', 'c'], 'A1|EP1|01E'), 'append_paketi_yok': lambda rows, tech: pick(rows, 'EKLE')['made'].pop('B1|EQ1|01E'),
            'ikinci_paket_ebeveyn': deep('YPAKET', 'packs', 'parents', ['x']), 'ikinci_paket_butce': deep('YPAKET', 'packs', 'bytes', 10 ** 9), 'paket_anahtari': deep('PAKET', 'packs', 'keys', ['LA1', 'R1']), 'paket_fazla': lambda rows, tech: pick(rows, 'PAKET')['packs'].update({'X+Y': dict(
                next(iter(pick(rows, 'PAKET')['packs'].values())))}), 'olusum_silindi': drop(lambda r: r['phase'] == 'OLUSUM' and r['name'] == 'EP1'), 'beklenen_silindi': drop(lambda r: r['phase'] == 'BEKLENEN' and r['session'].startswith('s06')),
            'cevap_alani_degisti': flip_answer, 'secilen_adres_alani_degisti': flip_keep, 'secim_metni_degisti': flip_final, 'soru_ozeti': setk('OKUMA', 'q_sha256', '0' * 64), 'token_kimlikleri': setk('OKUMA', 'out_ids', [3, 1]),
            'secicinin_gordugu_kart': setk('SECIM', 'mount', []), 'bellek_dosyasi_degisti': setk('OKUMA', 'unchanged', None), 'kapi_kaydi_yok': no_gates, 'zincir_kaydi_yok': no_chain, 'oturum_kaydi_yok': no_sessions, 'degerlendirme_kaydi_yok': no_gate_record,
            'ana_kapi_kaydi_yok': no_orch, 'kapi_karari_degisti': lambda rows, tech: tech.update(gate={'lock': None, 'steps': [[a, 'TANI'] for a in GATE_ORDER]}, gate_record=[[a, 'TANI'] for a in GATE_ORDER]), 'kilitli_kol_degisti': other_lock,
            'sinama_karari_degisti': fake_change, 'montaj_turu_degisti': setk('SECIM', 'montaj', 'YANKI'), 'yanki_ikinci_gecisi_silindi': lambda rows, tech: next(r for r in rows if r.get('montaj') == 'YANKI')['mount'].__delitem__(slice(4, None)),
            'kart_ozeti_cakisti': lambda rows, tech: [r for r in rows if r['phase'] == 'OLUSUM' and r['name'] == 'XC3'][0].update(part_digest=[r for r in rows if r['phase'] == 'OLUSUM' and r['name'] == 'XA3'][0]['part_digest']), 'ters_es_secimi_silindi': drop(lambda r: r['cell'] == 'SEC|B|CIHAZ|H1T|S2'),
            'tasima_olcumu_silindi': drop(lambda r: r['phase'] == 'TASIMA'), 'dogal_kontrol_montaji_degisti': lambda rows, tech: next(r for r in rows if r.get('montaj') == 'DOGAL').update(montaj='KOR'), 'oz_sinama_bicimi_degisti': setk('KONTROL', 'tam', False),
            'adres_tanisi_silindi': drop(lambda r: r['phase'] == 'TANI')}


def selftest(src):
    import tempfile, contextlib, builtins
    res = []

    def check(name, ok, detail=''):
        res.append((name, bool(ok)))
        print('SELFTEST %-58s %s %s' % (name, 'PASS' if ok else 'FAIL', '' if ok else str(detail)[:600]), flush=True)
    for grp, f in (('hizli', lambda: quick_tests(src)), ('torchengine_vekil', torch_shim_tests), ('secici_vekil', shim_selector_test)):
        for k, v in f().items():
            check('%s:%s' % (grp, k), v, structure_check() if k == 'dunya_kapasite_kestirme_plan' else isolation_check(src) if k == 'yalitim' else '')
    check('kaynak_sha_sabit', canonical_source_sha(src) == SOURCE_SHA256)
    top = {a.name.split('.')[0] for n in ast.parse(src).body if isinstance(n, ast.Import) for a in n.names}
    check('ust_duzeyde_torch_numpy_yok', not top & {'torch', 'numpy', 'transformers'})
    for tag, old, new in (('secim', "        chk, slots, first = c['phase'] == 'KONTROL', slots_of(c), None\n", "        chk, slots, first = c['phase'] == 'KONTROL', slots_of(c), None\n        _e = truth_answer\n"),
                          ('paket', "            digs = [part_digest(T) for T in parts]\n", "            digs = [part_digest(T) for T in parts]\n            _e = ideal_keep\n"),
                          ('okuma', "            q, menu = render_question(c['q'], c['set'])\n", "            q, menu = render_question(c['q'], c['set'])\n            _e = card_fact\n")):
        check('sizinti_yakalanir:' + tag, src.count(old) >= 1 and not isolation_check(src.replace(old, new, 1))['ok'])
    pats = ['drive' + r'\.google\.com', 'docs' + r'\.google\.com', r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}', r'[\w.+-]+@(?:gmail|hotmail|outlook|yahoo)\.', 'user' + 'data', r'/mnt/' + 'user', r'/home/' + r'\w+', r'\bAIza[0-9A-Za-z_-]{20,}',
            r'client_' + 'secret', 'os.environ' + r'\.get', 'os.environ' + r'\[', 'get' + r'env\(', r'\binput' + r'\(']
    hit = [p for p in pats if re.search(p, src)]
    check('kisisel_baglanti_anahtar_gizli_tercih_yok', not hit, hit)
    check('logit_mudahalesi_ornekleme_yok', not [b for b in ('logits_' + 'processor', 'register_forward_' + 'hook', 'bad_words' + '_ids', 'multinomial' + '(', '.generate' + '(') if b in src])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td).resolve()
        for k, v in store_tests(td / 'store').items():
            check('master_deposu:' + k, v)
        n = [0]

        def sim(out, policy='IDEAL', fl=None, **kw):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                R = Run('SIMULATION', out, kw.pop('drive', False), kw.pop('src', src), 'TEST', fl or flags(), policy=policy, **kw)
                v, r, z = R.run()
            return R, v, r, buf.getvalue()

        def go(policy='IDEAL', fl=None, **kw):
            n[0] += 1
            return sim(td / ('r%d' % n[0]), policy, fl, **kw)
        gens = lambda R: [x for x in load_rows(R.dir) if x['phase'] in GEN_PHASES and x['parse'] != 'NOT_RUN']
        lab = lambda v: v['labels_if_real']
        cnt = lambda R: {p: sum(x['phase'] == p for x in gens(R)) for p in GEN_PHASES}
        R, v, r, out = go()
        arms = lambda r_: {a: x['label'] for a, x in r_['select']['arms'].items()}
        check('kisa_pilot_aday', [lab(v)[k] for k in ('SELECT', 'GOAL', 'CONFIRM', 'WIDE', 'APPEND', 'RESELECT', 'ORACLE_DIAGNOSTIC', 'SYNTHESIS')] == ['CANDIDATE_SIGNAL[B]', 'GOAL_SENSITIVE_PRELIMINARY[B]', 'NOT_RUN', 'NOT_RUN', 'APPEND_READABLE', 'RESELECT_CEILING_PRELIMINARY[B]', 'NOT_RUN', 'NOT_RUN'] and
              lab(v)['REGRESSION'].startswith('BENZETIM 1/1') and set(v['labels'].values()) == {'SIMULATION_ONLY'} and R.code == 0, (v, R.code))
        c0 = cnt(R)
        check('plan_sayisi_kosuya_esit', c0['TANI'] == 6 * 23 and c0['YSECIM'] == 4 and c0['KONTROL'] == 19 + 2 and sum(x['parse'] != 'NOT_NEEDED' for x in gens(R) if x['phase'] == 'SECIM') == 19 * 7 + 2 * 4 + 6, c0)
        check('kisa_plan_is_sayisi', job_counts(flags())['toplam'] - 6 <= sum(c0.values()) <= job_counts(flags())['toplam'], (job_counts(flags()), c0))
        check('v_stay_ikinci_secim_kosmaz', all(x['parse'] == 'NOT_NEEDED' for x in gens(R) if x['cell'].startswith('SEC|V|')) and r['select']['arms']['V']['tally']['credit'] == 12)
        seq = [x['phase'] for x in gens(R) if x['session'].startswith('s02')]
        check('adres_tanisi_butun_secimlerden_sonra', 'TANI' not in seq[:seq.index('TANI')] and set(seq[seq.index('TANI'):]) == {'TANI'})
        check('hipotez_metni_sayilardan', 'Kartlar istendiğinde doğru okunuyor' in r['hypotheses']['H3 adres bağlama'] and 'saf kip etkisi değildir' in r['hypotheses']['H1 bitiş'])
        names = sorted(str(p.relative_to(R.dir / 'io04_0/in')) for p in (R.dir / 'io04_0/in').rglob('*') if p.is_file())
        check('okuyucu_yalniz_PRE_ve_master', all(x in ('abi.json', 'bank/index_s1.json', 'bank/fingerprints_s1.json', 'bank/cartridges/PRE.akb') or re.fullmatch(r'masters/M_[0-9a-f]{16}\.akm', x) for x in names), names)
        m2 = json.loads(next(l for l in (R.dir / 's07_0/raw.jsonl').read_text().splitlines() if 'YPAKET' in l))['packs']
        m1n = {x['name'] for k, x in m2.items() if k.endswith('|01')}
        gone = {p.stem for p in (R.dir / 'io08_0/in/masters').glob('*.akm')}
        check('ikinci_okuyucuda_M1_ve_E_kapali', gone <= {x['name'] for x in m2.values()} and all(len(x['part_rows']) == 2 for x in m2.values()) and (R.dir / 'io08_0/in/bank/cartridges').is_dir() and
              [p.name for p in (R.dir / 'io08_0/in/bank/cartridges').glob('*')] == ['PRE.akb'] and len(m1n) == 2)
        pc = recompute(R.dir)
        check('arsivden_yeniden_hesap', pc['ok'] and pc['fiziksel']['dogrulanan_master'] > 40, pc)
        with zipfile.ZipFile(R.root / (R.run_id + '.zip')) as z:
            z.extractall(td / 'x')
        pc = recompute(td / 'x' / R.run_id)
        check('zipten_yeniden_hesap', pc['ok'], pc)
        lg = recompute_log(R.dir / 'machine.log')
        check('gunlukten_yeniden_hesap', lg['ok'] and recompute_log(R.dir / 'run.log')['ok'], lg)
        check('gunluk_fiziksel_iddia_yok', lg['fiziksel'].startswith('DOĞRULANMADI'))
        body = out.splitlines()
        check('ekran_esit_run_log', (R.root / (R.run_id + '.run.log')).read_text(encoding='utf-8').strip() == out.strip())
        check('ekran_genislik', 150 <= len(body) <= 950 and max(len(x) for x in body if not re.search('ZIP|Klasör|machine', x)) <= 110, (len(body), max((len(x), x) for x in body)))
        live = out[out.index('Aşama 1:'):out.index('SONUÇLAR (')]
        check('muhur_oncesi_cevap_gosterilmez', not re.search(r'KEEP|PRESS\(|yeterli|saklanan|STAY|CHANGE', live), re.findall(r'.*(?:KEEP|PRESS\(|yeterli|saklanan|STAY|CHANGE).*', live)[:3])
        check('ekranda_ham_veri_yok', not re.search(r'ROWJSON|out_ids|<think>', out))

        # ---- bozulmuş günlükler: önce ham (mühür bozuk), sonra saldırgan bütün zinciri ve hükmü yeniden mühürlemiş gibi
        rows0 = load_rows(R.dir)
        tech0 = json.loads((R.dir / 'technical.json').read_text(encoding='utf-8'))['tech']
        ver0 = json.loads((R.dir / 'verdict.json').read_text(encoding='utf-8'))['verdict']
        same = reseal_log(rows0, tech0)
        check('yeniden_muhur_araci_notr', recompute_log(write_log(td / 'ayni.log', *same))['ok'] and jsha(same[0]) == jsha(rows0), recompute_log(td / 'ayni.log'))
        for nm, f in log_mutations().items():
            rows, tech = json.loads(json.dumps(rows0)), json.loads(json.dumps(tech0))
            f(rows, tech)
            a = recompute_log(write_log(td / ('a_%s.log' % nm), rows, tech, ver0))
            rs, te = reseal_log(rows, tech) if tech.get('sessions') else (rows, tech)
            try:
                own = jnorm(evaluate(rs, te)['verdict'])
            except Exception:
                own = ver0
            b = recompute_log(write_log(td / ('b_%s.log' % nm), rs, te, own))
            ok = not a['ok'] and not b['ok'] and all(x is None or set(x['gercek_olsaydi'].values()) <= {'STOP', 'NOT_RUN'} for x in (a if a.get('etiketler') else None, b if b.get('etiketler') else None))
            check('bozuk_gunluk:' + nm, ok, (a, b))
        t = json.loads(json.dumps(tech0))
        for g in ('TECHJSON', 'VERDICTJSON'):
            (td / 'eksik.log').write_text('\n'.join(x for x in (R.dir / 'machine.log').read_text(encoding='utf-8').splitlines() if not x.startswith(g)), encoding='utf-8')
            check('bozuk_gunluk:%s_yok' % g, not recompute_log(td / 'eksik.log')['ok'])
        t['status'], t['skip_reason'] = 'COMPLETE', 'BUDGET_STOP: sınama'
        part = [x for x in rows0 if not x['session'].startswith(('s08', 's09'))]
        t['sessions'] = {k: x for k, x in t['sessions'].items() if not k.startswith(('s08', 's09'))}
        vb = evaluate(part, t)['verdict']
        check('izinli_kesintide_eksik_raporlanir_basari_yok', not vb['integrity_problems'] and len(vb['missing']) == 2 and lab(vb)['RESELECT'].startswith('INCONCLUSIVE') and lab(vb)['APPEND'] == 'NOT_RUN', (vb['integrity_problems'], vb['missing'], lab(vb)))
        # ---- aynı tutarsızlık arşivde de yakalanır
        shutil.copytree(R.dir, td / 'arsiv')
        fm = next((td / 'arsiv').glob('io07_0/out/masters/*.akm'))
        b = bytearray(fm.read_bytes())
        b[-70] ^= 1
        fm.write_bytes(bytes(b))
        pc = recompute(td / 'arsiv')
        check('arsiv_master_tek_bit', not pc['ok'] and not pc['denetimler']['dosya_baytlari'] and not pc['denetimler']['master_parcalari'], pc)
        raw = R.dir / 's08_0/raw.jsonl'
        shutil.copytree(R.dir, td / 'arsiv2')
        (td / 'arsiv2/s08_0/raw.jsonl').write_text('\n'.join(raw.read_text(encoding='utf-8').splitlines()[:-1]) + '\n', encoding='utf-8')
        pc = recompute(td / 'arsiv2')
        check('arsiv_eksik_satir', not pc['ok'] and any('SATIR_SAYISI' in x or 'DEFTER' in x for x in pc['tutarsizliklar']), pc)

        # ---- yanlış davranış politikaları
        P = {}
        for pol, want, gate in (('RECENT', {'B': 'NO_SIGNAL', 'SELECT': 'NO_CHAIN', 'RESELECT': 'NOT_RUN'}, None), ('LEXICAL', {'B': 'MAIN_ONLY', 'SELECT': 'MAIN_ONLY[B]'}, 'B'), ('NODUP', {'SELECT': 'NO_CHAIN'}, None), ('INVALID', {'B': 'NO_SIGNAL', 'GOAL': 'INCONCLUSIVE[B]'}, None),
                                ('FORMAT', {'B': 'NO_SIGNAL'}, None), ('TRUNC_OFF', {'B': 'NO_SIGNAL', 'SELECT': 'NO_CHAIN'}, None), ('THINK_OFF', {'B': 'NO_SIGNAL'}, None), ('TWO_KEEP', {'B': 'NO_SIGNAL'}, None), ('VERBOSE', {'B': 'CANDIDATE_SIGNAL'}, 'B'),
                                ('SHIFT_ADDR', {'SELECT': 'NO_CHAIN'}, None), ('MIX_READ', {'B': 'CANDIDATE_SIGNAL'}, 'B'), ('MISREAD', {'B': 'NO_SIGNAL', 'SELECT': 'NO_CHAIN'}, None), ('GUESS', {'SELECT': 'PARTIAL[B]'}, 'B'), ('TRUNC_READ', {'APPEND': 'INCONCLUSIVE', 'RESELECT': 'INCONCLUSIVE[B]'}, 'B'),
                                ('GOAL_BLIND', {'GOAL': 'NOT_SENSITIVE[B]'}, 'B'), ('ALWAYS_NEW', {'RESELECT': 'RESELECT_FAIL[B]'}, 'B'), ('ALWAYS_OLD', {'RESELECT': 'RESELECT_FAIL[B]'}, 'B'), ('BADCMD', {'SELECT': 'NO_CHAIN'}, None), ('REG_DRIFT', {'SELECT': 'CANDIDATE_SIGNAL[B]'}, 'B'),
                                ('V_FIXES', {'B': 'NO_SIGNAL', 'V': 'CANDIDATE_SIGNAL', 'W': 'CANDIDATE_SIGNAL', 'SELECT': 'CANDIDATE_SIGNAL[V]'}, 'V'), ('V_STUCK', {'V': 'NO_SIGNAL', 'SELECT': 'NO_CHAIN'}, None), ('V_BARE', {'B': 'NO_SIGNAL', 'V': 'MECHANICAL_ONLY', 'SELECT': 'NO_CHAIN'}, None),
                                ('KARSI_ORNEK', {'B': 'MAIN_ONLY', 'SELECT': 'MAIN_ONLY[B]', 'CONFIRM': 'NOT_RUN'}, 'B'), ('YON_KURALI', {'B': 'MAIN_ONLY'}, 'B'), ('HARF_KURALI', {'B': 'MAIN_ONLY'}, 'B'), ('YARIM_NOTICE', {'B': 'MAIN_ONLY'}, 'B'), ('KARSI_ORNEK_2', {'B': 'OLD_PANEL_ONLY', 'SELECT': 'OLD_PANEL_ONLY[B]'}, 'B'), ('KABA_HARF', {'B': 'CANDIDATE_SIGNAL'}, 'B'), ('HARF_KARSILASTIRMA', {'B': 'CANDIDATE_SIGNAL', 'SELECT': 'CANDIDATE_SIGNAL[B]'}, 'B'), ('V_BADCHECK', {'V': 'NO_SIGNAL'}, None),
                                ('U_ONLY', {'U': 'CANDIDATE_SIGNAL', 'SELECT': 'CANDIDATE_SIGNAL[U]'}, 'U'), ('C_ONLY', {'C': 'CANDIDATE_SIGNAL', 'SELECT': 'CANDIDATE_SIGNAL[C]'}, 'C')):
            P[pol] = go(pol)
            x = dict(arms(P[pol][2]), **lab(P[pol][1]))
            check('politika:' + pol, all(x[k] == w for k, w in want.items()) and P[pol][1]['gate']['lock'] == gate and recompute(P[pol][0].dir)['ok'], (x, P[pol][1]['gate'], P[pol][1]['integrity_problems'][:4]))
        A_ = lambda pol, a: P[pol][2]['select']['arms'][a]
        check('gecersiz_secimde_yedek_yok', all(x.get('keep') is None for x in gens(P['INVALID'][0]) if x['phase'] == 'SECIM') and A_('TWO_KEEP', 'B')['tally']['finished'] == 0)
        check('dogru_cift_yanlis_okuma_ayrilir', A_('MISREAD', 'B')['tally']['sufficient'] == 12 and A_('MISREAD', 'B')['tally']['read_ok'] == 0 and all(v_['failed_at'] == 'OKUMA' for v_ in A_('MISREAD', 'B')['cells'].values()))
        check('kesik_karar_sayilmaz', all(v_['failed_at'] == 'BİTİŞ (kesik)' for v_ in A_('TRUNC_OFF', 'B')['cells'].values()) and 'Bu ayarla da bitmiyor' in P['TRUNC_OFF'][2]['hypotheses']['H1 bitiş'])
        dm = P['MIX_READ'][2]['diagnostic']['scores']
        check('adres_tanisi_karisik_okumayi_yakalar', dm['FIZ AF LINK'] == dm['FIZ LS LINK'] == [0, 6] and dm['FIZ LS'] == [18, 24] and dm['FIZ AF OBS'][0] == dm['FIZ AF OBS'][1] and 'BASKA_KARTIN_SATIRI' in P['MIX_READ'][3])
        check('adres_kaymasi_yakalanir', P['SHIFT_ADDR'][2]['diagnostic']['scores']['FIZ FA'][0] <= 6 and P['SHIFT_ADDR'][2]['diagnostic']['scores']['FIZ AF'] == [24, 24])
        check('v_kazanci_ikinci_denemeden_ayrilmaz', P['V_FIXES'][2]['select']['compare']['V-W']['fark'] == 0 and P['V_FIXES'][2]['select']['compare']['V-B']['fark'] > 0)
        check('takili_ikinci_secim', all(x['keep'] == x2['keep'] for x in gens(P['V_STUCK'][0]) if x['cell'].startswith('SEC|V|CIHAZ') for x2 in gens(P['V_STUCK'][0]) if x2['cell'] == x['cell'].replace('|V|', '|B|')))
        check('kaybolan_bilgi_yazilir', 'YETERSİZ, kaybolan: ' in P['RECENT'][3] and 'cihazın parti bağı' in P['RECENT'][3])
        check('ilk_halka_gecmezse_reselect_kosmaz', cnt(P['RECENT'][0])['YSECIM'] == 0 and 'olumsuz sonuç değildir' in re.sub(r'\n\s+', ' ', P['RECENT'][3]) and not (P['RECENT'][0].dir / 's05_0').exists())
        check('tarihsel_sapma_gorunur', lab(P['REG_DRIFT'][1])['REGRESSION'].startswith('BENZETIM 0/1') and 'tek NA hücresi KSO sonucunu temsil etmez' in P['REG_DRIFT'][3])
        check('oruntu_yazilir', P['ALWAYS_NEW'][2]['gen2']['pattern'] == 'HER ZAMAN YENİ' and P['ALWAYS_OLD'][2]['gen2']['pattern'] == 'HER ZAMAN ESKİ')
        x = P['KARSI_ORNEK_2']
        check('karsi_ornek_2_neden_kaliyor', all(h[0] == 0 for a in SCREEN_ARMS for h in x[2]['select']['arms'][a]['ters']['bloklar'].values()) and 'iki yönde AYNI adresler' in x[3] and '! tarama: B' in x[3] and x[2]['select']['arms']['B']['tally']['credit'] == 12, x[2]['select']['arms']['B']['ters']['bloklar'])
        x = go('RASTGELE')
        check('politika:RASTGELE', set(arms(x[2]).values()) <= {'NO_SIGNAL', 'PARTIAL'} and recompute(x[0].dir)['ok'], arms(x[2]))
        Ro, v, r, out = go('RECENT', flags(oracle=True))
        check('oracle_ayri_hukum', lab(v)['RESELECT'] == 'NOT_RUN' and lab(v)['APPEND'] == 'NOT_RUN' and lab(v)['ORACLE_DIAGNOSTIC'] not in ('NOT_RUN', 'STOP') and 'otonom zincir değil' in out and recompute(Ro.dir)['ok'], (lab(v), v['integrity_problems'][:4]))
        Rl, v, r, out = go('TRUNC_SEL', flags(legacy=True))
        check('legacy_canli_yarim_dusunce', all(x['parse'] == 'TRUNCATED' and x['cap'] == 3072 for x in gens(Rl) if x['cell'].startswith('SEC|A|')) and len(r['select']['legacy_live']) == 2 and lab(v)['SELECT'] == 'CANDIDATE_SIGNAL[B]' and recompute(Rl.dir)['ok'], (lab(v), v['integrity_problems'][:4]))
        # ---- geniş panel
        Rw, v, r, out = go(fl=flags(wide=True))
        check('genis_tam_hukum', [lab(v)[k] for k in ('SELECT', 'WIDE', 'CONFIRM', 'APPEND', 'RESELECT')] == ['CANDIDATE_SIGNAL[B]', 'SELECTION_PILOT_SIGNAL[B]', 'CONFIRMED[B]', 'APPEND_READABLE', 'RESELECT_CEILING[B]'] and recompute(Rw.dir)['ok'], (lab(v), v['integrity_problems'][:4], v['missing'][:4]))
        W, b = r['wide']['worlds'], r['gen2']['baselines']
        check('adres_ve_sira_ayri', r['wide']['address_only'] == {'A1': True, 'B1': True} and set(r['wide']['order_only']) == {'A1', 'B1'} and None not in r['wide']['order_only'].values() and 'Yalnız adres değişince' in out, r['wide']['order_only'])
        check('genis_tabanlar', W['A1']['pair_mean'] == round(2 / 6, 4) and W['B1']['pair_mean'] == round(1 / 6, 4) and r['wide']['real_shortcut']['hits'] == best_shortcut('ZOR')['hits'] == 20 and r['wide']['real_shortcut']['karsi_ornek'] == 12 and b['always_new'] == b['always_old'] == 0.5 and b['pair_mean'] < 0.5, (W['A1'], b))
        check('gercek_M1_ile_kestirme', r['gen2']['shortcut']['of'] == 12 and r['gen2']['shortcut']['tavan'] and any('ikinci seçim AYIRT ETMEZ' in x for x in v['basarisiz_veya_ayirt_etmeyen']), r['gen2']['shortcut'])
        check('gizli_hedefte_esdeger_cift', r['confirm']['arms']['B']['family']['IKILI']['credit'] == 8 and r['confirm']['above_rule'] and not r['confirm']['families']['IKILI']['ayirt_eder'], r['confirm']['arms']['B']['family'])
        check('ters_esler_ideal_tam_ve_bellek_dogru', r['wide']['ters']['ok'] and all(x['ok'] and all(h[0] == h[1] for h in x['bloklar'].values()) for x in r['confirm']['ters'].values()) and r['ters_bellek']['dogrulanan'] == 8 * 8 + 16 + 32 + 16 and not r['ters_bellek']['sorunlu'], (r['ters_bellek'], r['confirm']['ters']['HARF']['bloklar']))
        check('genis_ve_kor_yalniz_kilitli_kol', set(r['wide']['arms']) == set(r['confirm']['arms']) == {'B'} and {x['arm'] for x in gens(Rw) if x['phase'] == 'SECIM' and x['session'][:3] in ('s10', 's16')} == {'B'})
        check('kor_panelde_kestirme_gercek_okumayla', all(r['confirm']['families'][f]['okuyucuyla']['hits'] == 12 and r['confirm']['families'][f]['okuyucuyla']['karsi_ornek'] == 8 for f in ('GUNCEL', 'ZOR2')) and all(h == [4, 4] for h in r['confirm']['arms']['B']['twins'].values()), r['confirm']['families'])
        check('genis_ve_kor_panel_ayri_baslik', 'GENİŞ PANEL (soru' in out and 'KÖR PANEL (soru' in out and out.index('GENİŞ PANEL (soru') < out.index('KÖR PANEL (soru'))
        check('genis_is_sayisi', job_counts(flags(wide=True))['toplam'] - 8 <= sum(cnt(Rw).values()) <= job_counts(flags(wide=True))['toplam'], (job_counts(flags(wide=True)), cnt(Rw)))
        old = {x['cell']: x for x in r['gen2']['views'].values() if x['kind'] == 'ESKI'}
        check('eski_bilgi_iki_puan', any(x['abstained_correctly'] and not x['recovers_truth'] for x in old.values()) and all(x['consistent'] for x in old.values()))
        check('paylasilan_okuma_kayitli', any(len(x) > 1 for x in r['shared_reads'].values()) and v['counts']['benzersiz okuma'] == cnt(Rw)['OKUMA'] + cnt(Rw)['NESIL2'], v['counts'])
        for pol, want in (('KARSI_ORNEK_2', {'SELECT': 'OLD_PANEL_ONLY[B]', 'WIDE': 'OLD_PANEL_ONLY[B]', 'CONFIRM': 'OLD_PANEL_ONLY[B]'}), ('KABA_HARF', {'SELECT': 'CANDIDATE_SIGNAL[B]', 'WIDE': 'SELECTION_PILOT_SIGNAL[B]', 'CONFIRM': 'OLD_PANEL_ONLY[B]'}),
                          ('HARF_KARSILASTIRMA', {'SELECT': 'CANDIDATE_SIGNAL[B]', 'WIDE': 'SELECTION_PILOT_SIGNAL[B]', 'CONFIRM': 'CONFIRMED[B]'}), ('KARSI_ORNEK', {'SELECT': 'MAIN_ONLY[B]', 'WIDE': 'PARTIAL_GAIN[B]', 'CONFIRM': 'NOT_CONFIRMED[B]'}), ('YON_KURALI', {'WIDE': 'PARTIAL_GAIN[B]', 'CONFIRM': 'NOT_CONFIRMED[B]'}), ('HARF_KURALI', {'WIDE': 'PARTIAL_GAIN[B]', 'CONFIRM': 'NOT_CONFIRMED[B]'}),
                          ('YARIM_NOTICE', {'WIDE': 'PARTIAL_GAIN[B]', 'CONFIRM': 'NOT_CONFIRMED[B]'}), ('LEXICAL', {'WIDE': 'PARTIAL_GAIN[B]', 'CONFIRM': 'NOT_CONFIRMED[B]'}), ('ALWAYS_NEW', {'RESELECT': 'RESELECT_FAIL[B]'}), ('BAD_SHAM', {'WIDE': 'PARTIAL_GAIN[B]'}), ('C_ONLY', {'WIDE': 'SELECTION_PILOT_SIGNAL[C]', 'CONFIRM': 'CONFIRMED[C]'}), ('V_FIXES', {'WIDE': 'SELECTION_PILOT_SIGNAL[V]', 'CONFIRM': 'CONFIRMED[V]'})):
            Rx, v, r, out = go(pol, flags(wide=True))
            check('genis_politika:' + pol, all(lab(v)[k] == w for k, w in want.items()) and recompute(Rx.dir)['ok'], (lab(v), v['integrity_problems'][:3], v['missing'][:3]))
            if pol == 'KARSI_ORNEK_2':
                c = r['confirm']
                check('karsi_ornek_2_eski_panel_tam_ters_es_sifir', c['blind_ok'] and c['arms']['B']['tally']['credit'] == 40 and r['wide']['zor'] == [24, 24] and not any(h[0] for x in (r['wide']['ters'], c['ters']['KOR'], c['ters']['HARF']) for h in x['bloklar'].values()) and 'OLD_PANEL_ONLY' in out, c['ters'])
            if pol == 'KABA_HARF':
                check('kaba_harf_yalniz_harf_ailesinde_yakalanir', r['wide']['ters']['ok'] and r['confirm']['ters']['KOR']['ok'] and not r['confirm']['ters']['HARF']['ok'] and 'kaba harf okuması elenemedi' in out, r['confirm']['ters']['HARF']['bloklar'])
            if pol == 'KARSI_ORNEK':
                c = r['confirm']['arms']['B']
                check('karsi_ornek_kor_panelde_ikiz_cozemez', c['tally']['credit'] == 24 and all(c['twins'][b][0] == 0 for b in ('G12', 'G34', 'J12', 'J34')) and '! geniş zor panel geçilmedi' in out and 'UYARI: ' in out[out.index('HÜKÜM SELECT'):], c['twins'])
        # ---- ters eşin bir yönünde okuyucuya başka çiftin belleği verilmiş gibi: yeniden mühürlense bile yakalanır
        rx = load_rows(Rw.dir)
        a_, b_ = [next(x for x in rx if x['cell'] == 'OKU|2|%s|NOWH' % '+'.join(reopen_order(k))) for k in (('HL2', 'YD2'), ('HL2', 'XD2'))]
        for k in ('master', 'master_sha256', 'memory_digest', 'master_bytes'):
            a_[k], b_[k] = b_[k], a_[k]
        ip = evaluate(*reseal_log(rx, json.loads((Rw.dir / 'technical.json').read_text(encoding='utf-8'))['tech']))['verdict']['integrity_problems']
        check('ters_es_bellek_takasi_yakalanir', any('TERS_BELLEK' in x for x in ip) and any('OKUYUCU_MASTER' in x for x in ip), ip[:4])
        Rz, v, r, out = go(fl=flags(wide=True), sim_seconds=25)
        check('eksik_genis_kosu_confirmed_alamaz', 'BUDGET_STOP' in v['stop_reason'] and lab(v)['CONFIRM'] in ('INCONCLUSIVE', 'NOT_RUN') and v['missing'] and recompute(Rz.dir)['ok'], (v['stop_reason'], lab(v), len(v['missing'])))
        # ---- geniş panel düşük, kör panel tam: ad bunu gizlemez; kapı sırası değişmeden dışarıda kalan kol yazılır
        rw, tw_ = load_rows(Rw.dir), json.loads((Rw.dir / 'technical.json').read_text(encoding='utf-8'))['tech']
        byw = pick_rows(rw)[0]
        lab_ = lambda w_: eval_confirm(byw, 'B', {'label': w_})['label']
        check('kor_panel_adi_genis_sonucu_gizlemez', [lab_(x) for x in ('SELECTION_PILOT_SIGNAL[B]', 'PARTIAL_GAIN[B]', 'INCONCLUSIVE')] == ['CONFIRMED[B]', 'BLIND_PASS_WIDE_FAILED[B]', 'BLIND_PASS_WIDE_OPEN[B]'])
        gr = P['V_FIXES'][2]['gate_report']
        check('kapi_raporu_neden_ve_disarida_kalan', {x['arm']: x['durum'][:10] for x in gr['rows']}['V'] == 'KİLİTLENDİ' and [x['arm'] for x in gr['rows']] == list(SCREEN_ARMS) and any(x['arm'] == 'U' for x in gr['rows']) and P['VERBOSE'][2]['gate_report']['rows'][1]['durum'].startswith('DIŞARIDA'), gr['rows'])
        tr = P['VERBOSE'][2]['select']
        check('tasima_olculdu', tr['transport']['satir'] > tr['transport']['delta'] > 0 and tr['transport']['e_m'] > 3 * max(tr['transport']['k_rel'], tr['transport']['v_rel']) and 'Taşıma hatası' in P['VERBOSE'][3], tr['transport'])
        c = {a: x['tally']['cost'] for a, x in P['V_FIXES'][2]['select']['arms'].items()}
        check('kol_maliyeti', c['V']['cagri'] == 36 and c['W']['cagri'] == 24 and c['B']['cagri'] == 12 and c['V']['tavan'] == 36 * CAP_OFF and c['E']['bellek_satiri'] == c['K']['bellek_satiri'] == c['M']['bellek_satiri'] > c['B']['bellek_satiri'] and 'eş bütçeli ikinci' not in src.split('def selftest')[0], c)
        # ---- TEST961 KSO paneli
        Rk, v, r, out = go(fl=flags(only_reg=True, kso='core'))
        g = r['regression']['cells']
        check('kso_cekirdek', lab(v)['REGRESSION'].startswith('BENZETIM 5/5') and lab(v)['SELECT'] == 'NOT_RUN' and [c for c in KSO_CASES if g['REG|KSO|' + c]['status'] == 'BENZETİM'] == list(KSO_CORE) and recompute(Rk.dir)['ok'], (lab(v), v['integrity_problems'][:4]))
        Rk, v, r, out = go(fl=flags(only_reg=True, kso='all'))
        check('kso_alti_vaka', lab(v)['REGRESSION'].startswith('BENZETIM 8/8') and all(x['status'] == 'BENZETİM' for x in r['regression']['cells'].values()) and recompute(Rk.dir)['ok'], (lab(v), v['integrity_problems'][:4]))
        Rq, v, r, out = go(fl=flags(only_reg=True, b1=True, kso='b1'))
        check('b1_tanisi', r['b1']['rebuild']['iki_kurulum_esit'] and r['b1']['rebuild']['dosyayla_esit'] and r['b1']['rebuild']['etiket31_farkli_gruplar'] == ['org'] and {c for c, x in r['regression']['cells'].items() if x['status'] == 'BENZETİM' and 'OKU' not in c} == {'REG|NA|01', 'REG|NA|02', 'REG|KSO|01',
              'REG|KSO|03', 'REG|KSO|04', 'REG|KSO|06'} and recompute(Rq.dir)['ok'], (r['b1'], v['integrity_problems'][:4]))
        rk, tk = load_rows(Rk.dir), json.loads((Rk.dir / 'technical.json').read_text(encoding='utf-8'))['tech']
        next(x for x in rk if x['cell'] == 'REG|KSO|05')['traces'].reverse()
        check('bozuk_gunluk:kso_iz_sirasi', any('TARIHSEL_KAYNAK' in x for x in evaluate(*reseal_log(rk, tk))['verdict']['integrity_problems']))
        Rk, v, r, out = go('KSO_TRUNC', flags(only_reg=True, kso='core'))
        check('kso_iz_yoksa_karar_yok', r['regression']['cells']['REG|KSO|01']['status'].startswith('KOŞULAMADI') and recompute(Rk.dir)['ok'], (r['regression']['cells'], v['integrity_problems'][:4]))
        # ---- bütçe, STOP ve çıkış kodu
        Rb, v, r, out = go(sim_seconds=300)
        check('butce_durusu', 'BUDGET_STOP' in v['stop_reason'] and v['missing'] and lab(v)['SELECT'] in ('INCONCLUSIVE', 'NO_CHAIN') and lab(v)['RESELECT'] == 'NOT_RUN' and recompute(Rb.dir)['ok'], (v['stop_reason'], lab(v), v['integrity_problems'][:4]))
        for tag, plant, word in (('girdi_izin_listesi', {4: 'leak_input'}, 'INPUT_NOT_ALLOWED'), ('kart_tek_bit', {2: 'corrupt_card'}, 'FILE_SHA'), ('master_tek_bit', {4: 'corrupt_master'}, 'MASTER'), ('paket_ozgun_degil', {3: 'tamper_pack'}, 'PACK_NOT_ORIGINAL'),
                                 ('m2_ozgun_degil', {7: 'tamper_m2'}, 'PACK_NOT_ORIGINAL'), ('baska_surec_dosyasi', {4: 'peek'}, 'FS_GUARD'), ('model_sureci_drive_okuyamaz', {4: 'peek_drive'}, 'Drive kapalı')):
            R4, v, r, out = go(plant=plant)
            check('durur:' + tag, set(lab(v).values()) <= {'STOP', 'NOT_RUN'} and word in v['stop_reason'] and (R4.root / (R4.run_id + '.zip')).is_file() and R4.code == 1, (v['stop_reason'], R4.code))
        R5, v, r, out = go(src=src + '\nX = 1\n')
        check('durur:kaynak_degismis', 'SOURCE_MISMATCH' in v['stop_reason'] and R5.code == 1)
        R6, v, r, out = go(plant={1: 'noise', 2: 'raise'})
        check('gurultu_ve_ilk_hata', out.count('UserWarning') == 1 and 'Loading checkpoint' not in out and max(R6.warns.values()) == 40 and out.index('yapay erken hata') < out.index('SONUÇLAR ('), v['stop_reason'])
        # ---- yerel sürdürme
        for tag, plant, fl in (('secim', {2: 'crash_after_cell'}, flags()), ('adres_tanisi', {2: 'crash_in_diag'}, flags()), ('okuma', {4: 'crash_after_cell'}, flags()), ('ikinci_secim', {6: 'crash_after_cell'}, flags()), ('kso_okumasi', {23: 'crash_after_cell'}, flags(only_reg=True, kso='core'))):
            n[0] += 1
            o = td / ('r%d' % n[0])
            Ra, va, _, oa = sim(o, fl=fl, plant=plant)
            first = {x['cell']: x['rsha'] for x in gens(Ra)}
            d, why = find_resumable(o, src, 'SIMULATION', fl)
            Rb, vb, _, ob = sim(o, fl=fl, resume=d)
            again = {x['cell']: x['rsha'] for x in gens(Rb)}
            check('surdurme:' + tag, 'PROCESS_CRASH' in va['stop_reason'] and Ra.code == 1 and Rb.code == 0 and len(again) == len(gens(Rb)) and set(again) >= set(first) and lab(vb)['REGRESSION'].startswith('BENZETIM') and all(again.get(c) == s for c, s in first.items()) and recompute(Rb.dir)['ok'] and
                  recompute(Ra.dir)['ok'] and find_resumable(o, src, 'SIMULATION', fl)[0] is None, (va['stop_reason'], vb['stop_reason'], vb['integrity_problems'][:4], len(gens(Rb)), why))
            check('surdurme_kimlik:' + tag, find_resumable(str(Ra.dir), src + '\n#', 'SIMULATION', fl)[0] is None and find_resumable(str(Ra.dir), src, 'GPU', fl)[0] is None and find_resumable(str(Ra.dir), src, 'SIMULATION', flags(wide=True))[0] is None and
                  find_resumable(str(Ra.dir), src, 'SIMULATION', fl)[0] == str(Ra.dir))
        n[0] += 1
        o = td / ('r%d' % n[0])
        Ra = sim(o, plant={4: 'crash_after_cell'})[0]
        for f in ('verdict.json', 's04_0/technical.json'):            # ana sürecin öldürülmesi: kapanış kaydı yok, sonraki girdi kopyası ve teknik kayıt yarım
            (Ra.dir / f).unlink(missing_ok=True)
        (Ra.dir / 'io04_1/in').mkdir(parents=True)
        (Ra.dir / 's04_0/technical.json').write_text('{"status": "COMP')
        Rb, vb, _, ob = sim(o, resume=find_resumable(o, src, 'SIMULATION', flags())[0])
        check('surdurme:ana_surec_olduruldu', Rb.code == 0 and lab(vb)['RESELECT'] == 'RESELECT_CEILING_PRELIMINARY[B]' and recompute(Rb.dir)['ok'], (vb['stop_reason'], vb['integrity_problems'][:4]))
        # ---- Drive: H/boş/no temas etmez; E ve yes bağlanır; her hata yerel koşuyu, hükmü ve çıkış kodunu değiştirmez
        real, seen = builtins.__import__, []

        def spy(name, *a, **k):
            if name.startswith('google'):
                seen.append(name)
                raise ImportError('sınama: Drive yok')
            return real(name, *a, **k)
        builtins.__import__ = spy
        try:
            asked = []
            ans = lambda x: lambda q: (asked.append(q), x)[1]
            with contextlib.redirect_stdout(io.StringIO()):
                none = [drive_choice('no', True, ans('E')), drive_choice(None, False, ans('E')), drive_choice(None, True, ans('')), drive_choice(None, True, ans('H'))]
                check_no = (none == [False] * 4 and not seen and asked == [DRIVE_Q] * 2)
                yes = [drive_choice(None, True, ans('E')), drive_choice('yes', True, ans('H'))]
                clean = not seen                                      # tercih alınırken Drive modülü yüklenmez
                err = [connect_drive() for _ in yes]
            check('drive_sorusu_H_bos_no_temas_etmez', check_no and DRIVE_Q.startswith('Deney sonuçları ve MASTER ara kayıtları Google Drive hesabınıza da kaydedilsin mi? [E/H] (Enter = Hayır)'))
            check('drive_E_ve_yes_baglanir_hata_yerele_duser', yes == [True, True] and clean and err == [None, None] and len(seen) == 2 and len(asked) == 3)
            m_ = src[src.rindex('def main(argv=None):'):]
            check('drive_tercihi_on_kontrolden_once', m_.index('drive_choice(a.drive') < m_.index("if mode == 'GPU' and preflight(out)[0]") < m_.index('connect_drive() if want'))
        finally:
            builtins.__import__ = real
        (td / 'dolu').write_text('klasör değil')
        R8, v8, _, out = go(drive=True, drive_root=str(td / 'dolu'))
        check('drive_kopuk_hukum_ve_cikis_degismez', 'Drive ara kopyası başarısız' in out and 'Drive denetim kopyası: BAŞARISIZ' in out and R8.code == 0 and lab(v8)['SELECT'] == 'CANDIDATE_SIGNAL[B]' and recompute(R8.dir)['ok'])
        (td / 'mydrive').mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            probe = drive_probe(td / 'mydrive')
        R7, v, r, out = go('RECENT', drive=True, drive_root=probe)
        dd, da = td / 'mydrive' / DRIVE_SUBDIR / R7.run_id, td / 'mydrive' / DRIVE_SUBDIR / (R7.run_id + '_ara')
        check('drive_kopya_ozet_ve_konum', 'geri okunup doğrulandı' in out and str(dd) in re.sub(r'\n\s+', '', out) and recompute(dd / 'run_files')['ok'] and [file_sha(x) for x in da.glob('*.zip')] == [c['zip_sha256'] for c in R7.facts['checkpoints']], out[-600:])
        # ---- komut satırı: göreli, mutlak, boşluklu yol; çıkış kodları; temiz ev ve özel anahtar yok
        (td / 'cli/home').mkdir(parents=True)
        f = td / 'cli' / (TEST_TAG + '.py')
        f.write_text(src, encoding='utf-8')
        env = {'PATH': os.defpath, 'HOME': str(td / 'cli/home'), 'PYTHONIOENCODING': 'utf-8'}

        def cli(*a):
            p = subprocess.run([sys.executable, f.name] + list(a), cwd=str(f.parent), env=env, capture_output=True, text=True, encoding='utf-8', stdin=subprocess.DEVNULL)
            return p.returncode, p.stdout + p.stderr
        for tag, a in (('goreli_yol', ('--simulate', '--out', 'independent')), ('bosluklu_goreli_yol', ('--simulate', '--drive', 'no', '--out', 'independent test')), ('mutlak_yol', ('--simulate', '--out', str(td / 'cli/abs out')))):
            rc, o = cli(*a)
            check('cli:' + tag, rc == 0 and 'machine.log:' in o and (f.parent / a[-1]).is_dir(), (rc, o[-400:]))
        lg = next((f.parent / 'independent').glob('*/machine.log'))
        rc, o = cli('--recompute-log', str(lg.relative_to(f.parent)))
        check('cli:recompute_log_goreli', rc == 0 and json.loads(o)['ok'] and json.loads(o)['mode'] == 'SIMULATION', o[-300:])
        rc, o = cli('--recompute', str(lg.parent.relative_to(f.parent)))
        check('cli:recompute_goreli', rc == 0 and json.loads(o)['ok'], o[-300:])
        check('cli:recompute_log_bozuk_1', cli('--recompute-log', str(td / 'a_nesil2_master_tek.log'))[0] == 1)
        check('cli:bilinmeyen_parametre_2', cli('--simulate', '--genislet')[0] == 2)
        rc, o = cli('--plan')
        check('cli:plan', rc == 0 and 'TAHMİN' in o, o[-300:])
        rc, o = cli('--fixtures')
        check('cli:fixtures', rc == 0 and 'ikiz TARAMA' in o and 'hepsi ANLAMSAL' in o, o[-300:])
        rc, o = cli('--simulate', '--out', 'independent', '--resume')
        check('cli:surdurulecek_kosu_yoksa_2', rc == 2 and 'Sürdürülecek' in o, o[-300:])
        rc, o = cli('--preflight')
        check('cli:gpu_onkontrol_anlasilir', rc in (0, 2) and 'Ön kontrol' in o, o[-300:])
        check('ev_dizinine_yazilmaz', not any((td / 'cli/home').iterdir()))
    bad = [k for k, x in res if not x]
    print('SELFTEST TOPLAM %d/%d PASS%s' % (len(res) - len(bad), len(res), ' | FAIL: %s' % bad if bad else ''), flush=True)
    print('Bu sınama CPU benzetimidir; gerçek Qwen koşusu değildir.', flush=True)
    return not bad


# ============================================================================================================== giriş
def find_resumable(where, src, mode, fl):
    """yalnız açık --resume: (koşu klasörü, None) veya (None, neden). Kaynak, protokol, kip ve seçenekler aynı olmalı; kayıt yerel olmalı."""
    p = Path(where).expanduser().resolve()
    if any(str(p).startswith(r + os.sep) for r in DRIVE_ROOTS):
        return None, 'kayıt yerel olmalı; Drive klasöründen sürdürülmez'
    ds = [p] if (p / 'kosu.json').is_file() else sorted((x for x in p.glob(TEST_TAG + '_*') if (x / 'kosu.json').is_file()), key=lambda x: x.stat().st_mtime) if p.is_dir() else []
    if not ds:
        return None, 'bu dizinde koşu yok: %s' % p
    d = ds[-1]
    k = json.loads((d / 'kosu.json').read_text(encoding='utf-8'))
    exe = d / ('%s_executed_source.py' % TEST_TAG)
    if not exe.is_file() or sha_s(exe.read_text(encoding='utf-8')) != sha_s(src) or k['source_raw_sha256'] != sha_s(src):
        return None, 'kaynak kodu farklı: %s' % d.name
    if k['protocol_sha256'] != build_protocol()['protocol_sha256']:
        return None, 'protokol farklı: %s' % d.name
    if k['mode'] != mode or k['flags'] != fl:
        return None, 'kip veya seçenekler farklı (kayıt: %s %s)' % (k['mode'], k['flags'])
    v = json.loads((d / 'verdict.json').read_text(encoding='utf-8')) if (d / 'verdict.json').is_file() else None
    if v and not v['resumable']:
        return None, 'son koşu teknik kesintiyle durmamış: %s' % d.name
    if not any(d.glob('s*_*/raw.jsonl')):
        return None, 'mühürlü satır yok: %s' % d.name
    return str(d), None


def preflight(out, verbose=True):
    """GPU koşusundan önce, model indirilmeden: Python, paketler, T4, disk, anonim erişim -> (eksikler, notlar)"""
    from importlib import metadata, util
    import urllib.request
    bad, note = [], []

    def ver(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None
    for p in ('numpy', 'torch', 'transformers', 'huggingface_hub', 'safetensors'):
        v = ver(p)
        need = CFG['min_versions'].get(p, '1.24' if p == 'numpy' else None)
        if v is None:
            bad.append('%s kurulu değil. Colab T4 ortamında hazır gelir; başka makinede: pip install %s' % (p, p))
        elif need and not ver_ge(v, need):
            bad.append('%s %s çok eski; en az %s gerekir: pip install -U %s' % (p, v, need, p))
        else:
            note.append('%s %s' % (p, v))
    for p, spec in CFG['pip_pins'].items():
        v = ver(p)
        if v and not ver_ge(v, CFG['min_versions'][p]):
            bad.append('%s %s çok eski: pip install %s' % (p, v, spec))
        elif not v and util.find_spec('pip') is None:
            bad.append('%s yok ve pip bulunamadı: %s' % (p, spec))
        else:
            note.append('%s %s' % (p, v or 'yok; ilk aşamada %s kurulacak' % spec))
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        g = ''
    if 'T4' not in g:
        bad.append('T4 GPU bulunamadı%s. Colab: Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU' % (' (görülen: %s)' % g if g else ''))
    else:
        note.append('GPU ' + g)
    p = Path(out).expanduser().resolve()
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free / 1e9
    (note if free >= CFG['min_disk_gb'] else bad).append('boş disk %.0f GB%s' % (free, '' if free >= CFG['min_disk_gb'] else '; en az %d GB gerekir (model ~16 GB)' % CFG['min_disk_gb']))
    try:
        with urllib.request.urlopen('https://huggingface.co/api/models/%s/revision/%s' % (MODEL_ID, MODEL_REVISION), timeout=30) as r:
            j = json.loads(r.read().decode())
        if j.get('sha') != MODEL_REVISION or j.get('gated') or j.get('private'):
            bad.append('model revizyonu anonim ve girişsiz açılmıyor')
        else:
            note.append('model anonim erişilebilir, giriş istemiyor')
    except Exception as e:
        bad.append('huggingface.co erişilemedi (%s). Genel internet gerekir.' % type(e).__name__)
    if verbose or bad:
        print('Ön kontrol (GPU koşusu)')
        for x in note:
            print('  uygun: ' + x)
        for x in bad:
            print('  EKSİK: ' + x)
        print('Sonuç: %s' % ('koşu başlatılabilir' if not bad else '%d koşul eksik; model indirilmedi, koşu başlatılmadı' % len(bad)))
    return bad, note


def show_plan():
    print('TAHMİN (gerçekleşen süre değildir). Hız: TEST962 T4 koşusunda ölçülen saniyede ~12 token, süreç başına ~1,5 dk yükleme ve denetim, ilk koşuda ~4 dk indirme.')
    print('Senaryo sütunu: OFF seçim adımı 40 token, adres tanısı 34, okuma 475, tarihsel 600, LEGACY_ON 2200. Bu bir üst sınır DEĞİLDİR.')
    print('Tavan sütunu: her üretim kendi tavanını doldurursa (OFF seçim, sınama ve listeleme %d, tek adres sorusu %d, okuma ve tarihsel %d token). Üretim bütçesi dolunca yeni hücre başlamaz; başlayan hücre biter.' % (CAP_OFF, CAP_TANI, CAP))
    for nm, fl in (('kısa (varsayılan)', flags()), ('kısa + --legacy', flags(legacy=True)), ('kısa + --kso core', flags(kso='core')), ('--only-regression --b1', flags(only_reg=True, b1=True, kso='b1')), ('--only-regression --kso all', flags(only_reg=True, kso='all')), ('--wide', flags(wide=True)),
                   ('--wide --b1 --kso all', flags(wide=True, b1=True, kso='all'))):
        j = job_counts(fl)
        print('  %-28s %3d iş (%d seçim, %d tanı, %d okuma, %d tarihsel) | %2d model yükleme | senaryo ~%d token, ~%d dk | bütçe dolarsa ~%d token, ~%d dk (eksik koşu: INCONCLUSIVE) | bütçesiz tavan ~%d token, ~%d dk | üretim bütçesi %d dk' % (nm, j['toplam'], j['SEÇİM'], j['TANI'], j['OKUMA'], j['GERİLEME'] + j['LEGACY'], j['yukleme'], j['token'], j['toplam_dk'], min(j['butce_token'], j['tavan_token']), j['butce_dolarsa_dk'], j['tavan_token'], j['tavan_dk'], j['butce_dk']))
    j = job_counts(flags(), None)
    print('  Kısa pilotta hiçbir kol kapıyı geçmezse ikinci nesil koşulmaz: %d iş, senaryo ~%d dk, tavan ~%d dk.' % (j['toplam'], j['toplam_dk'], j['tavan_dk']))
    print('  Geniş ve kör panel yalnız kapıda kilitlenen kolda koşar. V kilitlenirse sınama ve ikinci seçim adımları iş ekler:')
    for a in 'EV':
        j = job_counts(flags(wide=True), a)
        print('    kilit %s: %d iş, senaryo ~%d dk' % (a, j['toplam'], j['toplam_dk']))


def show_fixtures():
    """ÇEVRİMDIŞI DENETİM RAPORU: doğru adres çiftleri, kaybolan kanıt, ikiz kanıtı ve kestirme tablosu. Modele, koşu klasörüne ve seçim yoluna girmez."""
    print('ÇEVRİMDIŞI FİKSTÜR DENETİMİ | %s v%s | model yok, GPU NOT RUN' % (TEST_TAG, VERSION))
    tc, T = twin_check(), shortcut_table()
    print('İkiz denetimi: %s' % ('PASS (aynı adres, sıra ve üç kart; tek fark NOTICE satırı; kesişmeyen en iyi çiftler; harf, yön ve fiil dengeli)' if not tc['failures'] else 'FAIL %s' % tc['failures']))
    for k, x in tc['adres'].items():
        print('  %-8s %s' % (k, x))
    TS = ters_summary()
    print('Ters eş denetimi: %s' % ('PASS (aynı adres, sıra, bildirim, cihaz kartı ve fiiller; yalnız iki aday harfi takas; aynı doğru cevap; ayrık adres çiftleri; ayrı fiziksel kartlar; kart metni çakışması yok)' if not TS['denetim'] else 'FAIL %s' % TS['denetim']))
    print('')
    print('TERS EŞLER (REV3 ayırt edici ölçütü)')
    for pn, bl in TERS_PANEL.items():
        if pn == 'TARAMA':
            print('  TARAMA, GENİŞ bloklarının S2 ve S3 satırlarını kullanır')
            continue
        for b, (ws, ps) in bl.items():
            for p in ps:
                X, Y = [presentation(w, p) for w in ws]
                ad = lambda w, z: ' ya da '.join(' '.join(a for a, k in z if k in pr) for pr in best_pairs('CIHAZ', w)[2])
                rl = lambda w, z, r: ' '.join(a for a, k in z if k in all_picks(w, p)[r])
                q = goal_questions('CIHAZ', ws[0])[0]
                print('  %-5s %-6s %s | %s: %s -> sakla %s | %s: %s -> sakla %s | cevap iki yönde %s' % (pn, b, p, ws[0], ' '.join('%s=%s' % (a, kshort([k])) for a, k in X), ad(ws[0], X), ws[1], ' '.join('%s=%s' % (a, kshort([k])) for a, k in Y), ad(ws[1], Y), sv(truth_answer(world_cards(ws[0]), q, WORLD[ws[0]]['set']))))
                print('        REV2 karşı örneği iki yönde: %s / %s%s | referans: %s / %s' % (rl(ws[0], X, KARSI_ORNEK_2), rl(ws[1], Y, KARSI_ORNEK_2), ' (AYNI adresler: aday harfini okumadığı için)' if rl(ws[0], X, KARSI_ORNEK_2) == rl(ws[1], Y, KARSI_ORNEK_2) else '', rl(ws[0], X, REFERANS), rl(ws[1], Y, REFERANS)))
    print('')
    print('MASKE KANITI (kaba kuvvet, bütün deterministik kurallar için üst sınır; adres çiftlerinin altısı da denenir)')
    for pn, h in TS['maske_aday'].items():
        print('  aday harfleri örtülü  %-6s çözülebilecek ters eş %d/%d' % (pn, sum(x[0] for x in h.values()), sum(x[1] for x in h.values())))
    print('  Kaba harf okumaları (ayırt edilmeyen harfler bitişik): çözülebilecek en çok ters eş, * = o panelin ölçütü geçilebilir')
    for g, x in TS['kaba_harf'].items():
        print('    %-8s %s | hepsi birden: %s' % (g, '  '.join('%s %d/%d%s' % (pn, v[0], v[1], '*' if v[2] else '') for pn, v in x.items()), 'geçebilir' if all(v[2] for v in x.values()) else 'geçemez'))
    print('  Rastgele seçiciler (ölçütü geçme olasılığı): ' + ' | '.join('%s: %s' % (k, ', '.join('%s %.2g' % y for y in x.items())) for k, x in TS['rastgele'].items()))
    print('  Seçili kurallar aynı yeni panelde:')
    for r, x in TS['secili'].items():
        print('    %s | %s' % ('  '.join('%s %d/%d%s' % (pn, v[0], v[1], '*' if v[2] else '') for pn, v in x.items()), r))
    print('  %d kuraldan ters eş ölçütünü geçen: %s. Eski ve yeni ölçütü birlikte geçen: %d, hepsi ANLAMSAL: %s' % (TS['kural_sayisi'], ', '.join('%s %d' % (k, len(x)) for k, x in TS['gecen'].items()), len(TS['eski_ve_yeni_olcutu_birlikte_gecen']), 'evet' if all(r.startswith('ANLAMSAL') for r in TS['eski_ve_yeni_olcutu_birlikte_gecen']) else 'HAYIR'))
    print('')
    print('DONDURULMUŞ ESKİ PANELLER (REV2). REV2 karşı örneği burada %d/12, %d/32, %d/40 yapar; bu yüzden artık tek başına yetmez.' % tuple(TS['dondurulmus_panelde_yeni_kural'].values()))
    for nm, cs in (('TARAMA', TARAMA), ('TARİHSEL EK (ölçüte girmez)', TARIHSEL[4:]), ('KÖR PANEL', SHORTCUT_PANEL['DOGRULAMA'])):
        print('')
        print(nm)
        for w, p in cs:
            sl = presentation(w, p)
            ad = {k: a for a, k in sl}
            bad = [q for q in itertools.combinations([k for _, k in sl], 2) if not sufficient(q, 'CIHAZ', w)]
            q = goal_questions('CIHAZ', w)
            print('  %-4s %s | %s | gerçek %s | doğru adres çiftleri: %s | karşı örnek: %s' % (w, p, ' '.join('%s=%s' % (a, kshort([k])) for a, k in sl), ','.join(sv(truth_answer(world_cards(w), x, WORLD[w]['set'])) for x in q),
                  ' ya da '.join('%s %s (%s)' % (ad[a], ad[b], kshort((a, b))) for a, b in best_pairs('CIHAZ', w)[2]), 'doğru' if sufficient(rule_picks(w, p)[KARSI_ORNEK], 'CIHAZ', w) else 'YANLIŞ'))
            print('         yetersiz: %s' % '; '.join('%s -> %s' % (kshort(b), lost_fact(b, 'CIHAZ', w)) for b in bad))
    print('')
    print('KART METİNLERİ')
    for c in sorted({k for w, _ in SCREEN_ALL + tuple(SHORTCUT_PANEL['DOGRULAMA']) + tuple(CONFIRM_TERS) for k in world_cards(w)}):
        print('  %-4s %s' % (c, card_text(c)))
    print('')
    print('KESTİRME TABLOSU (%d kural; mantıksal yeterlilik)' % T['kural_sayisi'])
    for k, x in T['paneller'].items():
        b = x['en_iyi_kestirme']
        print('  %-22s tekil en iyi %d/%d | bütün kestirmeler %d/%d%s | karşı örnek %d | anlamsal %d | %s' % (k, x['en_iyi_tekil'], x['sunum'], b['hits'], b['of'], ' TAVAN' if b['tavan'] else '', x['karsi_ornek'], x['anlamsal'], b['rules'][0]))
    for k, x in T['ikizler'].items():
        print('  ikiz %-10s karşı örnek %s | anlamsal %s | blok başına en iyi kestirme %s | ölçütü geçen: %s' % (k, *[' '.join('%s %s' % (b, h if isinstance(h, int) else '%d/%d' % tuple(h)) for b, h in x[f].items()) for f in ('karsi_ornek', 'anlamsal', 'blok_basina_en_iyi')], '%d kural, hepsi ANLAMSAL' % len(x['esigi_gecen']) if all(r.startswith('ANLAMSAL') for r in x['esigi_gecen']) else x['esigi_gecen']))
    b = best_shortcut('YENIDEN')
    print('  ikinci seçim (ideal M1): en iyi kestirme %d/%d%s: %s' % (b['hits'], b['of'], ' TAVAN, ayırt etmez' if b['tavan'] else '', b['rules'][0]))
    return not tc['failures'] and not TS['denetim']


def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    ap = argparse.ArgumentParser(prog=TEST_TAG + '.py', description='AKBASCORE %s v%s. Parametresiz: kısa GPU pilotu, sıfırdan, yerel. Colab başlangıcında isteğe bağlı Drive sorusu gelir.' % (TEST_TAG, VERSION))
    for f, h in (('--selftest', 'CPU öz sınaması'), ('--simulate', 'CPU benzetimi (gerçek model değildir)'), ('--wide', 'tam panel'), ('--legacy', 'TEST962 LEGACY_ON seçimini A1 ve B1 için canlı tekrarla'), ('--oracle', 'kapı geçilmezse dışarıdan verilen M1 ile ikinci seçim tanısı'), ('--b1', 'TEST961 B1 kaynak tanısı ve B1 kullanan vakalar'), ('--only-regression', 'yalnız TEST961 gerilemesi'), ('--preflight', 'yalnız GPU ön kontrolü'),
                 ('--plan', 'iş sayısı ve süre kestirimi'), ('--fixtures', 'çevrimdışı fikstür denetim raporu (doğru adresler, ikizler, kestirmeler)')):
        ap.add_argument(f, action='store_true', help=h)
    ap.add_argument('--kso', choices=('off', 'core', 'b1', 'all'), default='off', help='TEST961 KSO gerilemesi: core = 01, 03, 05, 06; b1 = B1 kullananlar; all = altı vaka')
    ap.add_argument('--out', default=None, help='yerel çıktı dizini')
    ap.add_argument('--resume', nargs='?', const='', default=None, metavar='KOŞU_DİZİNİ', help='aynı kaynak, protokol ve seçeneklerle yarım kalan YEREL koşuyu sürdür')
    ap.add_argument('--drive', choices=('yes', 'no', 'ask'), default=None, help='yes: sormadan bağla; no: sormadan yerel; verilmezse Colab başlangıcında sorulur, başka yerde yereldir')
    ap.add_argument('--recompute', default=None, metavar='KOŞU_DİZİNİ')
    ap.add_argument('--recompute-log', default=None, metavar='machine.log')
    ap.add_argument('--policy', default='IDEAL', choices=SIM_POLICIES, help='yalnız --simulate')
    ap.add_argument('--sim-seconds', type=float, default=None, help=argparse.SUPPRESS)
    for f in ('--sess-dir', '--io', '--opt', '--run-dir'):
        ap.add_argument(f, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--stage', type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--gate', choices=GATE_ORDER, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args([] if in_cell else argv)
    if sys.version_info < (3, 10):
        print('Python 3.10 veya üstü gerekir; bulunan %s' % platform.python_version())
        return 2
    src, origin = get_own_source()
    if a.plan:
        show_plan()
        return 0
    if a.fixtures:
        return 0 if show_fixtures() else 1
    if a.recompute_log:
        if not Path(a.recompute_log).is_file():
            print('Dosya yok: %s' % a.recompute_log)
            return 2
        r = recompute_log(a.recompute_log)
        print(json.dumps(jnorm(r), indent=1, ensure_ascii=False))
        return 0 if r['ok'] else 1
    out = str(Path(a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else DRIVE_SUBDIR)).expanduser().resolve())
    if a.preflight:
        return 2 if preflight(out)[0] else 0
    if a.selftest or a.simulate or a.recompute:
        try:
            import numpy
            if not ver_ge(numpy.__version__, '1.24'):
                print('NumPy 1.24 veya üstü gerekir; bulunan %s. Kurulum: pip install -U numpy' % numpy.__version__)
                return 2
        except ImportError:
            print('NumPy kurulu değil. Kurulum: pip install "numpy>=1.24"')
            return 2
    if a.stage:
        CHILD['on'] = True
        opt = json.loads(a.opt)
        factory = (lambda R: SimEngine(R, a.policy, plant=opt.get('plant'), sim_seconds=a.sim_seconds)) if a.simulate else (lambda R: TorchEngine(R))
        return Session(a.stage, 'SIMULATION' if a.simulate else 'GPU', a.sess_dir, a.io, src, factory, opt).run()
    if a.gate:
        d = Path(a.run_dir).resolve()
        g = gate_decision(load_rows(d), a.gate)
        (d / 'degerlendirme').mkdir(exist_ok=True)
        write_new(d / 'degerlendirme' / ('kapi_%s.json' % a.gate), json.dumps(g, indent=1, ensure_ascii=False))
        return 0 if g['decision'] == 'DEVAM' else 3
    if a.recompute:
        if not (Path(a.recompute) / 'receipt.json').is_file():
            print('Mühürlü koşu klasörü değil: %s' % a.recompute)
            return 2
        r = recompute(a.recompute)
        print(json.dumps(jnorm(r), indent=1, ensure_ascii=False))
        return 0 if r['ok'] else 1
    if src is None:
        print('Kaynak metin okunamadı: dosyanın tamamını tek hücreye yapıştırın veya !python %s.py ile çalıştırın.' % TEST_TAG)
        return 2
    if a.selftest:
        return 0 if selftest(src) else 1
    if a.only_regression and (a.wide or a.legacy or a.oracle):
        print('--only-regression; --wide, --legacy veya --oracle ile birlikte kullanılamaz.')
        return 2
    mode, fl, res = 'SIMULATION' if a.simulate else 'GPU', flags(a.wide, a.legacy, a.oracle, a.b1, 'b1' if a.b1 and a.kso == 'off' else a.kso, a.only_regression), None
    if a.resume is not None:
        res, why = find_resumable(a.resume or out, src, mode, fl)
        if res is None:
            print('Sürdürülecek uygun koşu bulunamadı: %s. Yeni koşu için --resume kullanmayın.' % why)
            return 2
    want = drive_choice(a.drive, mode == 'GPU' and (in_cell or 'ipykernel' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ))      # EN BAŞTA, ağ ve GPU denetiminden önce, bir kez
    if mode == 'GPU' and preflight(out)[0]:
        return 2
    droot = connect_drive() if want else None
    run = Run(mode, out, bool(droot), src, origin, fl, drive_root=droot, policy=a.policy, sim_seconds=a.sim_seconds, resume=res)
    run.run()
    return run.code


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
