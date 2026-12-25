"""Every tool the recognition model knows: class id -> Turkish name and category.

The order is the class index order of the YOLO model, `configs/mta_yolo_*.yaml` and the
label files. Append new tools at the end; never reorder.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple


class Tool(NamedTuple):
    name: str
    category: str


CATEGORY_LABELS: Dict[str, str] = {
    "el_aleti": "El aletleri",
    "elektrikli": "Elektrikli aletler",
    "cihaz": "Ölçüm ve lehim cihazları",
    "koruyucu": "Koruyucu ekipman",
    "sarf": "Sarf ve yardımcı malzeme",
}

TOOLS: Dict[str, Tool] = {
    "izeltas_tornavida": Tool("İzeltaş Tornavida", "el_aleti"),
    "aixun_havya_istasyonu": Tool("AiXun Havya İstasyonu", "cihaz"),
    "pcb_tutucu_mengene": Tool("PCB Tutucu Mengene", "sarf"),
    "buyutecli_tutucu": Tool("Büyüteçli Tutucu", "sarf"),
    "multimetre": Tool("Multimetre", "cihaz"),
    "quick_861de_sicak_hava": Tool("Quick 861DE Sıcak Hava", "cihaz"),
    "dewalt_matkap": Tool("DeWalt Akülü Matkap", "elektrikli"),
    "kargaburun": Tool("Kargaburun", "el_aleti"),
    "sikma_pensesi": Tool("Sıkma Pensesi", "el_aleti"),
    "izeltas_sac_makasi": Tool("İzeltaş Sac Makası", "el_aleti"),
    "yan_keski": Tool("Yan Keski", "el_aleti"),
    "duz_burun_pense": Tool("Düz Burun Pense", "el_aleti"),
    "kablo_siyirma_pensesi": Tool("Knipex Kablo Pensesi", "el_aleti"),
    "otomatik_kablo_siyirici": Tool("Knipex Otomatik Sıyırıcı", "el_aleti"),
    "segman_pensesi": Tool("Segman Pensesi", "el_aleti"),
    "makas": Tool("Makas", "el_aleti"),
    "maket_bicagi": Tool("Maket Bıçağı", "el_aleti"),
    "cekic": Tool("Çekiç", "el_aleti"),
    "ege": Tool("Bosch Eğe", "el_aleti"),
    "cetvel": Tool("Cetvel", "el_aleti"),
    "kalem_havya": Tool("Kalem Havya", "cihaz"),
    "dc_guc_kaynagi": Tool("UNI-T DC Güç Kaynağı", "cihaz"),
    "elektronik_yuk": Tool("UNI-T Elektronik Yük", "cihaz"),
    "osiloskop": Tool("Hantek Osiloskop", "cihaz"),
    "quick_sicak_hava_kolu": Tool("Quick Sıcak Hava Kolu", "cihaz"),
    "sutunlu_matkap": Tool("Bosch Sütunlu Matkap", "elektrikli"),
    "bosch_sicak_hava_tabancasi": Tool("Bosch Sıcak Hava Tabancası", "elektrikli"),
    "bosch_el_supurgesi": Tool("Bosch El Süpürgesi", "elektrikli"),
    "dewalt_zimpara": Tool("DeWalt Zımpara", "elektrikli"),
    "dewalt_sarj_cihazi": Tool("DeWalt Şarj Cihazı", "elektrikli"),
    "dremel_seti": Tool("Dremel Seti", "elektrikli"),
    "bosch_takim_kutusu": Tool("Bosch Takım Kutusu", "sarf"),
    "yuz_siperi": Tool("Yüz Siperi", "koruyucu"),
    "koruyucu_gozluk": Tool("Koruyucu Gözlük", "koruyucu"),
    "baret": Tool("Baret", "koruyucu"),
    "kulaklik": Tool("Koruyucu Kulaklık", "koruyucu"),
    "lehim_teli": Tool("Lehim Teli", "sarf"),
    "lehim_pompasi": Tool("Lehim Pompası", "el_aleti"),
    "duman_emici": Tool("Lehim Dumanı Emici", "cihaz"),
    "akfix_yapistirici": Tool("Akfix Yapıştırıcı", "sarf"),
    "bant": Tool("Bant", "sarf"),
    "kablo_makarasi": Tool("Mavi Kablo", "sarf"),
    "kesim_mati": Tool("Kesim Matı", "sarf"),
    "silikon_mat": Tool("Silikon Tamir Matı", "sarf"),
    "parca_kutusu": Tool("Parça Kutusu", "sarf"),
    "hassas_tornavida_seti": Tool("Hassas Tornavida Seti", "el_aleti"),
}

CLASS_NAMES: List[str] = list(TOOLS)


def display_name(class_id: str) -> str:
    """Turkish name of a model class; unknown ids are returned unchanged."""
    tool = TOOLS.get(class_id.strip().lower())
    return tool.name if tool else class_id
