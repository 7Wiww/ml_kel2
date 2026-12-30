"""
Aplikasi prediksi kategori kualitas udara (ISPU Jakarta) dengan Streamlit.

Cara menjalankan di komputer:   streamlit run app.py
File yang harus ada di folder yang sama:
    model_terbaik.joblib   (dari notebook bagian 11)
    metrik_model.json      (dari notebook bagian 11.5, untuk halaman Analitik)
"""
import inspect
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

# ---------------------------------------------------------------------
# PENGATURAN TAMPILAN
# ---------------------------------------------------------------------
JUDUL = "Prediksi Kualitas Udara"
SUBJUDUL = "ISPU DKI Jakarta · Sistem Klasifikasi Machine Learning"
DESKRIPSI = (
    "Analisis kategori Indeks Standar Pencemar Udara (ISPU) secara instan "
    "berdasarkan konsentrasi polutan dan lokasi stasiun pemantau."
)

NAMA_TAMPIL = {
    "pm10": "PM10 (Partikulat ≤10 µm)",
    "pm25": "PM2.5 (Partikulat ≤2.5 µm)",
    "so2": "SO₂ (Sulfur Dioksida)",
    "co": "CO (Karbon Monoksida)",
    "o3": "O₃ (Ozon)",
    "no2": "NO₂ (Nitrogen Dioksida)",
    "stasiun": "Stasiun Pemantau",
}

NAMA_SINGKAT = {
    "pm10": "PM10",
    "pm25": "PM2.5",
    "so2": "SO₂",
    "co": "CO",
    "o3": "O₃",
    "no2": "NO₂",
    "stasiun": "Stasiun",
}

WARNA_KELAS = {
    "BAIK": "#10B981",
    "SEDANG": "#0EA5E9",
    "TIDAK SEHAT": "#F59E0B",
    "SANGAT TIDAK SEHAT": "#EF4444",
    "BERBAHAYA": "#334155",
}

RGB_KELAS = {
    "BAIK": [16, 185, 129, 220],
    "SEDANG": [14, 165, 233, 220],
    "TIDAK SEHAT": [245, 158, 11, 220],
    "SANGAT TIDAK SEHAT": [239, 68, 68, 220],
    "BERBAHAYA": [51, 65, 85, 220],
}

BG_KELAS = {
    "BAIK": "rgba(16, 185, 129, 0.10)",
    "SEDANG": "rgba(14, 165, 233, 0.10)",
    "TIDAK SEHAT": "rgba(245, 158, 11, 0.11)",
    "SANGAT TIDAK SEHAT": "rgba(239, 68, 68, 0.10)",
    "BERBAHAYA": "rgba(51, 65, 85, 0.10)",
}

SARAN_KELAS = {
    "BAIK": "Kualitas udara sangat bersih. Aman untuk seluruh aktivitas luar ruangan.",
    "SEDANG": "Kualitas udara masih dapat diterima. Kelompok sensitif sebaiknya tetap waspada.",
    "TIDAK SEHAT": "Udara mulai berdampak pada kelompok sensitif. Pertimbangkan mengurangi aktivitas berat di luar.",
    "SANGAT TIDAK SEHAT": "Berisiko bagi kesehatan masyarakat luas. Gunakan masker dan batasi aktivitas luar ruangan.",
    "BERBAHAYA": "Kondisi darurat kesehatan. Hindari seluruh aktivitas di luar ruangan.",
}

KOORDINAT_STASIUN = {
    "DKI1 Bunderan HI": {"lat": -6.1950, "lon": 106.8230, "wilayah": "Jakarta Pusat"},
    "DKI2 Kelapa Gading": {"lat": -6.1536, "lon": 106.9060, "wilayah": "Jakarta Utara"},
    "DKI3 Jagakarsa": {"lat": -6.3569, "lon": 106.8037, "wilayah": "Jakarta Selatan"},
    "DKI4 Lubang Buaya": {"lat": -6.2909, "lon": 106.9036, "wilayah": "Jakarta Timur"},
    "DKI5 Kebon Jeruk": {"lat": -6.2072, "lon": 106.7534, "wilayah": "Jakarta Barat"},
}

WARNA_CADANGAN = "#64748B"

BASE = Path(__file__).parent
FILE_MODEL = BASE / "model_terbaik.joblib"
FILE_METRIK = BASE / "metrik_model.json"

st.set_page_config(
    page_title=JUDUL,
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="auto",
)


# ---------------------------------------------------------------------
# Pembantu kecil
# ---------------------------------------------------------------------
def _lebar(fungsi):
    """Mengisi pengaturan lebar penuh, aman untuk versi Streamlit lama maupun baru."""
    param = inspect.signature(fungsi).parameters
    if "width" in param:
        return {"width": "stretch"}
    return {"use_container_width": True}


def warna(kelas):
    return WARNA_KELAS.get(str(kelas).upper(), WARNA_CADANGAN)


def rgb_warna(kelas):
    return RGB_KELAS.get(str(kelas).upper(), [100, 116, 139, 180])


def bg_warna(kelas):
    return BG_KELAS.get(str(kelas).upper(), "rgba(100, 116, 139, 0.10)")


def saran(kelas):
    return SARAN_KELAS.get(
        str(kelas).upper(),
        "Pantau kondisi udara secara berkala sebelum beraktivitas di luar ruangan.",
    )


def nama_tampil(kolom):
    return NAMA_TAMPIL.get(kolom, kolom.replace("_", " ").capitalize())


def nama_singkat(kolom):
    return NAMA_SINGKAT.get(kolom, kolom.replace("_", " ").capitalize())


# ---------------------------------------------------------------------
# Status Tema (Light default — tidak mengubah tampilan Light yang ada)
# ---------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False
is_dark = st.session_state["dark_mode"]

# ---------------------------------------------------------------------
# Gaya (CSS) — Editorial Atmospheric Minimalism
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Sembunyikan elemen bawaan yang mengganggu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}

    /* Latar halus dengan radial atmospheric glow */
    .stApp {
        background-color: #F6F8FA;
        background-image:
            radial-gradient(at 15% 0%, rgba(14, 165, 233, 0.08) 0px, transparent 50%),
            radial-gradient(at 85% 0%, rgba(16, 185, 129, 0.08) 0px, transparent 50%);
    }

    /* Cegah layout bergeser horizontal saat scrollbar muncul/hilang antar tab */
    html,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        scrollbar-gutter: stable;
    }
    [data-testid="stMain"] {
        overflow-y: scroll !important;
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 0% !important;
    }

    .block-container,
    [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: 1120px !important;
        box-sizing: border-box !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Sidebar elegan */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid rgba(15, 23, 42, 0.07);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.8rem;
    }

    /* Hero Header */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 55%, #0F766E 100%);
        border-radius: 22px;
        padding: 2rem 2.4rem;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 20px 40px -15px rgba(15, 23, 42, 0.20);
        position: relative;
        overflow: hidden;
    }
    .hero-card::after {
        content: "";
        position: absolute;
        top: -60px;
        right: -60px;
        width: 240px;
        height: 240px;
        background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.20);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        color: #E2E8F0;
        margin-bottom: 0.85rem;
    }
    .hero-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #34D399;
        box-shadow: 0 0 8px #34D399;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .hero-sub {
        margin: 0.35rem 0 0;
        font-size: 1rem;
        font-weight: 500;
        color: #CCFBF1;
    }
    .hero-desc {
        margin: 0.65rem 0 0;
        font-size: 0.92rem;
        color: rgba(255, 255, 255, 0.78);
        max-width: 680px;
        line-height: 1.5;
    }

    /* Tabs Modern (Pill Style — Sudut Setengah Lingkaran Elegan, mendukung React Aria & BaseWeb) */
    div[data-testid="stTabs"] [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem !important;
        background-color: #FFFFFF !important;
        padding: 0.4rem !important;
        border-radius: 999px !important;
        border: 1px solid rgba(15, 23, 42, 0.08) !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03) !important;
        margin-bottom: 1.2rem !important;
    }
    div[data-testid="stTabs"] [data-testid="stTab"],
    div[data-testid="stTabs"] [role="tab"],
    div[data-testid="stTabs"] [data-baseweb="tab-list"] button[role="tab"] {
        border-radius: 999px !important;
        padding: 0.55rem 1.35rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #475569 !important;
        border: none !important;
        background: transparent !important;
        transition: all 0.2s ease !important;
        margin: 0 !important;
    }
    div[data-testid="stTabs"] [data-testid="stTab"]:hover,
    div[data-testid="stTabs"] [role="tab"]:hover {
        color: #0F172A !important;
        background: #F1F5F9 !important;
    }
    div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(15, 118, 110, 0.28) !important;
    }
    div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] * {
        color: #FFFFFF !important;
    }
    .react-aria-SelectionIndicator,
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Kartu putih terangkat */
    div[data-testid="stForm"],
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 18px !important;
        border: 1px solid rgba(15, 23, 42, 0.08) !important;
        box-shadow: 0 4px 24px -4px rgba(15, 23, 42, 0.05);
    }

    /* Tombol utama */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.4rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        box-shadow: 0 6px 18px -4px rgba(13, 148, 136, 0.40);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 24px -4px rgba(13, 148, 136, 0.50);
    }

    /* Tombol sekunder (preset / download) */
    .stButton > button:not([kind="primary"]),
    .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(15, 23, 42, 0.12);
        background-color: #FFFFFF;
        color: #1E293B;
        font-weight: 600;
        font-size: 0.85rem;
        transition: all 0.15s ease;
    }
    .stButton > button:not([kind="primary"]):hover,
    .stDownloadButton > button:hover {
        border-color: #0F766E;
        color: #0F766E;
        background-color: #F0FDFA;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetric"] label {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    /* Kartu Hasil Prediksi */
    .result-card {
        background: #FFFFFF;
        border-radius: 20px;
        padding: 1.6rem 2rem;
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: 0 10px 30px -8px rgba(15, 23, 42, 0.08);
        margin: 0.8rem 0 1.2rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1.2rem;
    }
    .result-kicker {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .result-title {
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin: 0;
    }
    .result-advice {
        margin-top: 0.55rem;
        font-size: 0.94rem;
        color: #334155;
        line-height: 1.45;
        max-width: 620px;
    }
    .confidence-box {
        text-align: right;
        padding: 0.85rem 1.25rem;
        border-radius: 14px;
        min-width: 165px;
    }
    .confidence-label {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.85;
    }
    .confidence-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.15;
        margin-top: 0.15rem;
    }

    /* Pill Polutan Penyebab Utama */
    .driver-pill {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.55rem 0.85rem;
        border-radius: 12px;
        background: #F8FAFC;
        border: 1px solid rgba(15, 23, 42, 0.07);
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
    }
    .driver-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
    }

    /* Section Header */
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.4rem 0 0.75rem;
        letter-spacing: -0.01em;
    }

    /* Legend pill di sidebar */
    .legend-item {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.42rem 0.65rem;
        border-radius: 10px;
        margin-bottom: 0.35rem;
        font-size: 0.84rem;
        font-weight: 600;
        color: #1E293B;
        background: #F8FAFC;
        border: 1px solid rgba(15, 23, 42, 0.05);
    }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    .sidebar-note {
        font-size: 0.8rem;
        color: #64748B;
        line-height: 1.45;
        background: #F8FAFC;
        padding: 0.85rem 1rem;
        border-radius: 12px;
        border: 1px solid rgba(15, 23, 42, 0.06);
    }
    """
    + (
        """
        /* Mode Gelap — Midnight Indigo & Electric Cyan */
        .stApp {
            background-color: #090D16 !important;
            background-image:
                radial-gradient(at 15% 0%, rgba(56, 189, 248, 0.12) 0px, transparent 50%),
                radial-gradient(at 85% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%) !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stHeader"] {
            background-color: rgba(9, 13, 22, 0.82) !important;
        }
        [data-testid="stHeader"] button,
        [data-testid="stBaseButton-headerNoPadding"],
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"],
        [data-testid="stExpandSidebarButton"] button,
        [data-testid="collapsedControl"] button {
            color: #F1F5F9 !important;
            background-color: rgba(30, 41, 59, 0.72) !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            border-radius: 10px !important;
        }
        [data-testid="stHeader"] button *,
        [data-testid="stBaseButton-headerNoPadding"] *,
        [data-testid="stSidebarCollapseButton"] *,
        [data-testid="stExpandSidebarButton"] *,
        [data-testid="collapsedControl"] *,
        [data-testid="stIconMaterial"] {
            color: #F1F5F9 !important;
            fill: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #0F1624 !important;
            border-right: 1px solid rgba(148, 163, 184, 0.14) !important;
        }
        hr,
        [data-testid="stSidebar"] hr {
            border: none !important;
            border-top: 1px solid rgba(148, 163, 184, 0.26) !important;
            background-color: transparent !important;
            opacity: 1 !important;
        }
        section[data-testid="stSidebar"] *,
        .stMarkdown, p, li, label, span {
            color: #E2E8F0;
        }
        .section-title {
            color: #F8FAFC !important;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 52%, #0369A1 100%) !important;
            box-shadow: 0 20px 45px -15px rgba(2, 132, 199, 0.30) !important;
            border: 1px solid rgba(56, 189, 248, 0.18) !important;
        }
        .hero-sub {
            color: #BAE6FD !important;
        }
        .hero-dot {
            background-color: #38BDF8 !important;
            box-shadow: 0 0 8px #38BDF8 !important;
        }
        div[data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {
            background-color: #111827 !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"],
        div[data-testid="stTabs"] [role="tab"] {
            color: #94A3B8 !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"]:hover,
        div[data-testid="stTabs"] [role="tab"]:hover {
            color: #F8FAFC !important;
            background: #1E293B !important;
        }
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.38) !important;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primaryFormSubmit"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 18px -4px rgba(14, 165, 233, 0.45) !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            box-shadow: 0 10px 24px -4px rgba(79, 70, 229, 0.58) !important;
        }
        div[data-testid="stForm"],
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stMetric"],
        .result-card {
            background-color: #111827 !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            box-shadow: 0 10px 30px -8px rgba(0, 0, 0, 0.45) !important;
        }
        div[data-testid="stMetric"] label,
        .result-kicker {
            color: #94A3B8 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #F8FAFC !important;
        }
        [data-testid="stMetricDelta"],
        [data-testid="stMetricDelta"] > div {
            background-color: #1E293B !important;
            color: #94A3B8 !important;
        }
        [data-testid="stFileChip"],
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploaderFileData"] {
            background-color: #1E293B !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            color: #F1F5F9 !important;
            border-radius: 10px !important;
        }
        [data-testid="stFileChip"] *,
        [data-testid="stFileChipName"],
        [data-testid="stFileChipDeleteBtn"],
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderFile"] small,
        [data-testid="stFileUploaderFile"] span {
            color: #F1F5F9 !important;
        }
        [data-testid="stFileChip"] svg,
        [data-testid="stFileChipDeleteBtn"] svg {
            fill: #CBD5E1 !important;
            color: #CBD5E1 !important;
        }
        .result-advice {
            color: #CBD5E1 !important;
        }
        .driver-pill,
        .legend-item,
        .sidebar-note {
            background: #1E293B !important;
            border-color: rgba(148, 163, 184, 0.16) !important;
            color: #E2E8F0 !important;
        }
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button {
            background-color: #1E293B !important;
            color: #E2E8F0 !important;
            border-color: rgba(148, 163, 184, 0.25) !important;
        }
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:hover {
            border-color: #38BDF8 !important;
            color: #38BDF8 !important;
            background-color: #0F172A !important;
        }
        code {
            background-color: #1E293B !important;
            color: #38BDF8 !important;
            border: 1px solid #334155 !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        [data-testid="stNumberInput"] input,
        [data-testid="stNumberInput"] button,
        [data-testid="stFileUploaderDropzone"] {
            background-color: #0F172A !important;
            color: #F1F5F9 !important;
            border-color: #334155 !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #CBD5E1 !important;
        }
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stFileUploaderDropzone"] small {
            background-color: #1E293B !important;
            color: #F1F5F9 !important;
            border-color: #475569 !important;
        }
        [data-testid="stExpander"] {
            background-color: #111827 !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 14px !important;
        }
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border-radius: 12px !important;
        }
        [data-testid="stExpander"] summary svg {
            fill: #CBD5E1 !important;
            color: #CBD5E1 !important;
        }
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-testid="stAlertContentInfo"],
        div[role="alert"],
        [data-testid="stAlert"] div[role="status"] {
            background-color: #1E293B !important;
            color: #E2E8F0 !important;
            border-color: rgba(56, 189, 248, 0.28) !important;
            border-radius: 14px !important;
        }
        """
        if is_dark
        else ""
    )
    + """
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Memuat model dan metrik
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    return joblib.load(FILE_MODEL)


@st.cache_data
def muat_metrik():
    if FILE_METRIK.exists():
        with open(FILE_METRIK, encoding="utf-8") as f:
            return json.load(f)
    return None


if not FILE_MODEL.exists():
    st.error(f"File model tidak ditemukan: {FILE_MODEL.name}. Letakkan di folder yang sama dengan app.py.")
    st.stop()

paket = muat_model()
metrik = muat_metrik()
nama_kelas = paket["nama_kelas"]
model = paket["model"]


# ---------------------------------------------------------------------
# Preprocessing: harus SAMA dengan yang dilakukan di notebook (bagian 4)
# ---------------------------------------------------------------------
def siapkan(df_masuk):
    """Mengolah data mentah menjadi data siap masuk model, memakai 'resep' dari notebook."""
    d = df_masuk[paket["kolom_masuk"]].copy()
    peringatan = []

    # 1. Rapikan spasi pada kolom teks
    for k in paket["kolom_kategori"]:
        d[k] = d[k].where(d[k].isna(), d[k].astype(str).str.strip())
        asing = sorted(set(d[k].dropna()) - set(paket["kategori_dikenal"][k]))
        if asing:
            peringatan.append(f"Nilai '{k}' yang tidak dikenal model: {asing}. Diperlakukan sebagai tidak diketahui.")

    # 2. Pastikan kolom angka benar-benar angka
    for k in paket["kolom_angka"]:
        asal = d[k].isna().sum()
        d[k] = pd.to_numeric(d[k], errors="coerce")
        gagal = int(d[k].isna().sum() - asal)
        if gagal:
            peringatan.append(f"Kolom '{k}': {gagal} nilai bukan angka, diganti nilai tengah data latih.")

    # 3. Nilai di luar batas wajar dianggap kosong
    for kolom, (bmin, bmax) in paket["aturan_wajar"].items():
        if kolom in d.columns:
            if bmin is not None:
                d.loc[d[kolom] < bmin, kolom] = np.nan
            if bmax is not None:
                d.loc[d[kolom] > bmax, kolom] = np.nan

    # 4. Isi data kosong memakai nilai dari data latih
    for k, v in paket["isi_angka"].items():
        d[k] = d[k].fillna(v)
    for k, v in paket["isi_kategori"].items():
        d[k] = d[k].fillna(v)

    # 5. Fitur baru (kalau ada)
    for nama_baru, rumus in paket["fitur_baru"].items():
        baru = d.eval(rumus).replace([np.inf, -np.inf], np.nan)
        d[nama_baru] = baru.fillna(paket["isi_fitur_baru"][nama_baru])

    # 6. Batasi outlier (kalau di notebook memakai cara "batasi")
    for k, (bawah, atas) in paket["batas_klip"].items():
        d[k] = d[k].clip(bawah, atas)

    # 7. Encoding: kolom teks menjadi kolom 0/1, urutan kolom disamakan dengan notebook
    X = pd.get_dummies(d, columns=paket["kolom_kategori"], dtype=int)
    X = X.reindex(columns=paket["kolom_encoding"], fill_value=0)

    # 8. Scaling dengan penskala dari data latih
    if paket["penskala"] is not None and paket["kolom_skala"]:
        X[paket["kolom_skala"]] = paket["penskala"].transform(X[paket["kolom_skala"]])

    # 9. PCA (kalau dipakai di notebook)
    if paket["pca"] is not None:
        hasil = paket["pca"].transform(X)
        X = pd.DataFrame(hasil, index=X.index, columns=[f"PC{i + 1}" for i in range(hasil.shape[1])])

    return X[paket["kolom_akhir"]], peringatan


def prediksi(X):
    """Mengembalikan (label prediksi, tabel peluang atau None)."""
    kode = model.predict(X)
    label = [nama_kelas[int(i)] for i in kode]
    peluang = None
    if hasattr(model, "predict_proba"):
        try:
            p = model.predict_proba(X)
            peluang = pd.DataFrame(p, columns=[nama_kelas[int(i)] for i in model.classes_], index=X.index)
        except Exception:
            peluang = None
    return label, peluang


# ---------------------------------------------------------------------
# Pembantu Fitur Baru (XAI, Peta Jakarta, Laporan HTML, Template CSV)
# ---------------------------------------------------------------------
def analisis_penyebab_polutan(masukan, profil):
    """Membandingkan input polutan dengan median kategori BAIK dan bobot fitur model."""
    if profil is None or "kelas" not in profil:
        return []
    sub_baik = profil[profil["kelas"] == "BAIK"]
    if sub_baik.empty:
        return []

    bobot_fitur = {}
    if hasattr(model, "feature_importances_"):
        bobot_fitur = dict(zip(paket["kolom_akhir"], model.feature_importances_))

    hasil = []
    for k in paket["kolom_angka"]:
        if k in sub_baik.columns and k in masukan:
            nilai = float(masukan[k])
            acuan_baik = float(sub_baik[k].median())
            rasio = nilai / max(acuan_baik, 1.0)
            bobot = float(bobot_fitur.get(k, 0.1))
            skor_dorong = max(rasio - 1.0, 0.0) * (1.0 + bobot * 5.0)
            hasil.append(
                {
                    "kode": k,
                    "nama": nama_singkat(k),
                    "nilai": nilai,
                    "acuan_baik": acuan_baik,
                    "rasio": rasio,
                    "bobot": bobot,
                    "skor": skor_dorong,
                }
            )
    hasil.sort(key=lambda r: (r["skor"], r["rasio"]), reverse=True)
    return hasil


def buat_peta_jakarta(df_titik, zoom=10.6):
    """Membangun peta interaktif PyDeck stasiun SPKU DKI Jakarta."""
    gaya_peta = (
        "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
        if is_dark
        else "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
    )
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df_titik,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
        stroked=True,
        get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=2,
    )
    view = pdk.ViewState(latitude=-6.235, longitude=106.845, zoom=zoom, pitch=0)
    return pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style=gaya_peta,
        tooltip={"html": "<b>{stasiun}</b><br/>{wilayah}<br/>{info}", "style": {"fontSize": "12px"}},
    )


def buat_laporan_html(masukan, hasil, skor_yakin, waktu_str, penyebab):
    """Membuat laporan ringkasan analisis tunggal dalam format HTML siap cetak/PDF."""
    aksen = warna(hasil)
    baris_input = "".join(
        f"<tr><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{nama_tampil(k)}</td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;'>"
        f"{masukan[k] if k in paket['kolom_kategori'] else f'{masukan[k]:.1f}'}</td></tr>"
        for k in paket["kolom_masuk"]
    )
    baris_xai = ""
    if penyebab:
        top3 = penyebab[:3]
        item_xai = "".join(
            f"<li><b>{p['nama']}</b>: {p['nilai']:.1f} (acuan BAIK: {p['acuan_baik']:.1f}, "
            f"{p['rasio']:.1f}× acuan)</li>"
            for p in top3
        )
        baris_xai = f"<h3>Polutan Paling Berpengaruh</h3><ul>{item_xai}</ul>"

    yakin_txt = f"{skor_yakin:.1f}%" if skor_yakin is not None else "N/A"
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8"/>
<title>Laporan Prediksi ISPU - {hasil}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 720px; margin: 40px auto; color: #0f172a; line-height: 1.5; }}
  .header {{ border-bottom: 2px solid #0f766e; padding-bottom: 12px; margin-bottom: 24px; }}
  .badge {{ display:inline-block; background:{aksen}; color:#fff; padding:6px 14px; border-radius:999px; font-weight:700; font-size:18px; }}
  .card {{ background:#f8fafc; border:1px solid #e2e8f0; border-left:6px solid {aksen}; border-radius:12px; padding:18px 22px; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; }}
  th {{ text-align:left; background:#f1f5f9; padding:8px 12px; font-size:13px; color:#475569; }}
</style>
</head>
<body>
  <div class="header">
    <h2 style="margin:0;">Laporan Analisis Kualitas Udara (ISPU DKI Jakarta)</h2>
    <div style="color:#64748b;font-size:13px;">Model: {paket['nama_model']} · Waktu: {waktu_str}</div>
  </div>
  <div class="card">
    <div style="font-size:12px;color:#64748b;font-weight:700;letter-spacing:0.08em;">HASIL KLASIFIKASI</div>
    <div style="margin:6px 0;"><span class="badge">{hasil}</span> &nbsp; <b>Keyakinan Model: {yakin_txt}</b></div>
    <p style="margin:8px 0 0;">{saran(hasil)}</p>
  </div>
  <h3>Parameter Masukan</h3>
  <table>
    <thead><tr><th>Parameter</th><th>Nilai</th></tr></thead>
    <tbody>{baris_input}</tbody>
  </table>
  {baris_xai}
  <p style="margin-top:28px;font-size:12px;color:#64748b;">
    Catatan: Hasil ini merupakan perkiraan berbasis model Machine Learning historis, bukan pengganti rilis resmi pemerintah.
  </p>
</body>
</html>"""


def buat_template_csv():
    """Membuat contoh template CSV siap unduh untuk Tab Prediksi Batch."""
    profil = paket.get("profil")
    daftar_stasiun = paket["kategori_dikenal"].get("stasiun", ["DKI1 Bunderan HI"])
    baris = []
    if profil is not None and "kelas" in profil:
        for i, kls in enumerate(nama_kelas[:4]):
            sub = profil[profil["kelas"] == kls]
            if not sub.empty:
                row = {"stasiun": daftar_stasiun[i % len(daftar_stasiun)]}
                for k in paket["kolom_angka"]:
                    row[k] = round(float(sub[k].median()), 1) if k in sub else 20.0
                baris.append(row)
    if not baris:
        baris = [
            {"stasiun": daftar_stasiun[0], "pm10": 35.0, "so2": 18.0, "co": 10.0, "o3": 45.0, "no2": 12.0},
            {"stasiun": daftar_stasiun[min(1, len(daftar_stasiun) - 1)], "pm10": 68.0, "so2": 24.0, "co": 21.0, "o3": 111.0, "no2": 16.0},
        ]
    return pd.DataFrame(baris)[paket["kolom_masuk"]].to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------------------
# Grafik Altair yang Bersih & Modern
# ---------------------------------------------------------------------
def gaya_altair(chart):
    """Menyesuaikan warna sumbu & latar Altair agar serasi dengan Light/Dark mode."""
    if is_dark:
        return (
            chart.configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(
                gridColor="#1E293B",
                domainColor="#334155",
                labelColor="#CBD5E1",
                titleColor="#CBD5E1",
            )
            .configure_legend(labelColor="#CBD5E1", titleColor="#CBD5E1")
        )
    return chart.configure_view(strokeWidth=0).configure_axis(gridColor="#F1F5F9", domainColor="#E2E8F0")


def grafik_peluang(seri):
    tabel = pd.DataFrame({"Kategori": seri.index, "Peluang": seri.values * 100})
    tabel["Label"] = tabel["Peluang"].map(lambda v: f"{v:.1f}%")
    dasar = alt.Chart(tabel).encode(
        y=alt.Y(
            "Kategori:N",
            sort=nama_kelas,
            title=None,
            axis=alt.Axis(labelFontSize=12, labelFontWeight="bold", labelLimit=200),
        ),
        x=alt.X("Peluang:Q", title="Keyakinan (%)", scale=alt.Scale(domain=[0, 122])),
    )
    bar = dasar.mark_bar(cornerRadiusEnd=8, height=24).encode(
        color=alt.Color(
            "Kategori:N",
            legend=None,
            scale=alt.Scale(domain=list(nama_kelas), range=[warna(k) for k in nama_kelas]),
        ),
        tooltip=["Kategori", alt.Tooltip("Peluang:Q", format=".1f", title="Peluang (%)")],
    )
    warna_teks = "#E2E8F0" if is_dark else "#334155"
    teks = dasar.mark_text(align="left", dx=6, fontSize=12, fontWeight="bold", color=warna_teks).encode(
        text="Label:N"
    )
    return gaya_altair((bar + teks).properties(height=46 * len(nama_kelas) + 24))


def grafik_matriks(matriks, kelas):
    baris = [
        {"Aktual": a, "Prediksi": p, "Jumlah": int(matriks[i][j])}
        for i, a in enumerate(kelas)
        for j, p in enumerate(kelas)
    ]
    tabel = pd.DataFrame(baris)
    dasar = alt.Chart(tabel).encode(
        x=alt.X(
            "Prediksi:N",
            sort=kelas,
            axis=alt.Axis(labelAngle=-25, labelFontSize=11, labelLimit=180, labelOverlap=False),
        ),
        y=alt.Y("Aktual:N", sort=kelas, axis=alt.Axis(labelFontSize=11, labelLimit=180)),
    )
    kotak = dasar.mark_rect(
        cornerRadius=6,
        stroke="#0F172A" if is_dark else "#FFFFFF",
        strokeWidth=2,
    ).encode(
        color=alt.Color(
            "Jumlah:Q",
            scale=alt.Scale(scheme="blues" if is_dark else "tealblues"),
            legend=None,
        ),
        tooltip=["Aktual", "Prediksi", "Jumlah"],
    )
    angka = dasar.mark_text(fontSize=13, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(
            alt.datum.Jumlah > tabel["Jumlah"].max() / 2,
            alt.value("#FFFFFF"),
            alt.value("#0F172A"),
        ),
    )
    return gaya_altair((kotak + angka).properties(height=310))


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌤️ AirSense Jakarta")
    label_tema = "☀️ Mode Terang" if is_dark else "🌙 Mode Gelap"
    if st.button(label_tema, key="toggle_tema", **_lebar(st.button)):
        st.session_state["dark_mode"] = not is_dark
        st.rerun()
    st.caption(f"Model aktif: **{paket['nama_model']}**")
    if metrik:
        st.caption(f"Akurasi uji: **{metrik['akurasi'] * 100:.1f}%** · F1: **{metrik['f1_macro']:.3f}**")

    st.divider()
    st.markdown("**Kategori Kualitas Udara**")
    for k in nama_kelas:
        st.markdown(
            f"<div class='legend-item'>"
            f"<span class='legend-dot' style='background:{warna(k)}'></span>"
            f"<span>{k}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown("**Parameter Masukan**")
    for k in paket["kolom_masuk"]:
        st.markdown(f"- {nama_singkat(k)} (`{k}`)")

    st.divider()
    st.markdown(
        "<div class='sidebar-note'>"
        "Model mempelajari pola historis kualitas udara DKI Jakarta. "
        "Hasil prediksi bersifat estimasi analitik, bukan pengganti rilis resmi pemerintah."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
badge_info = f"{paket['nama_model']}"
if metrik:
    badge_info += f" · Akurasi {metrik['akurasi'] * 100:.1f}%"

st.markdown(
    f"""
    <div class='hero-card'>
        <div class='hero-pill'><span class='hero-dot'></span> {badge_info}</div>
        <h1>{JUDUL}</h1>
        <div class='hero-sub'>{SUBJUDUL}</div>
        <div class='hero-desc'>{DESKRIPSI}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_satu, tab_file, tab_analitik = st.tabs(
    ["🔍 Prediksi Tunggal", "📁 Prediksi Batch (File)", "📊 Analitik Model"]
)

# =====================================================================
# TAB 1: PREDIKSI SATU DATA
# =====================================================================
with tab_satu:
    profil = paket.get("profil")
    if "riwayat_prediksi" not in st.session_state:
        st.session_state["riwayat_prediksi"] = []

    # Inisialisasi state input agar preset bisa mengisi form secara instan
    for k in paket["kolom_masuk"]:
        key_state = f"input_{k}"
        if key_state not in st.session_state:
            if k in paket["kolom_kategori"]:
                st.session_state[key_state] = paket["kategori_dikenal"][k][0]
            else:
                st.session_state[key_state] = (
                    float(round(profil[k].median(), 1)) if profil is not None and k in profil else 0.0
                )

    # Baris Preset Cepat (jika profil tersedia)
    if profil is not None and "kelas" in profil:
        st.markdown("<div class='section-title'>Simulasi Cepat (Preset Data)</div>", unsafe_allow_html=True)
        kelas_preset = [k for k in nama_kelas if k in profil["kelas"].values]
        if kelas_preset:
            cols_preset = st.columns(len(kelas_preset))
            for idx, kls in enumerate(kelas_preset):
                if cols_preset[idx].button(
                    f"Contoh: {kls.title()}",
                    key=f"preset_{kls}",
                    **_lebar(st.button),
                ):
                    sub = profil[profil["kelas"] == kls]
                    for k in paket["kolom_masuk"]:
                        if k in paket["kolom_angka"] and k in sub:
                            st.session_state[f"input_{k}"] = float(round(sub[k].median(), 1))
                    st.rerun()

    st.markdown("<div class='section-title'>Parameter Stasiun & Polutan</div>", unsafe_allow_html=True)
    with st.form("form_satu_data"):
        kolom_form = st.columns(2)
        masukan = {}
        for i, k in enumerate(paket["kolom_masuk"]):
            with kolom_form[i % 2]:
                if k in paket["kolom_kategori"]:
                    pilihan = paket["kategori_dikenal"][k]
                    masukan[k] = st.selectbox(
                        nama_tampil(k),
                        pilihan,
                        key=f"input_{k}",
                    )
                else:
                    bmin, bmax = paket["aturan_wajar"].get(k, (None, None))
                    masukan[k] = st.number_input(
                        nama_tampil(k),
                        min_value=None if bmin is None else float(bmin),
                        max_value=None if bmax is None else float(bmax),
                        step=1.0,
                        key=f"input_{k}",
                    )
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        kirim = st.form_submit_button("✨ Analisis Kualitas Udara", type="primary", **_lebar(st.form_submit_button))

    if kirim:
        X, peringatan = siapkan(pd.DataFrame([masukan]))
        label, peluang = prediksi(X)
        hasil_pred = label[0]
        skor_yakin = float(peluang.iloc[0][hasil_pred] * 100) if peluang is not None else None
        waktu_now = datetime.now().strftime("%H:%M:%S")
        run_id = st.session_state.get("run_counter", 0) + 1
        st.session_state["run_counter"] = run_id

        st.session_state["hasil_tunggal"] = {
            "id": run_id,
            "masukan": dict(masukan),
            "hasil": hasil_pred,
            "peluang": peluang.iloc[0] if peluang is not None else None,
            "skor_yakin": skor_yakin,
            "peringatan": peringatan,
            "waktu": waktu_now,
        }

        entri_riwayat = {
            "Waktu": waktu_now,
            **{nama_singkat(k): masukan[k] for k in paket["kolom_masuk"]},
            "Prediksi": hasil_pred,
            "Keyakinan (%)": round(skor_yakin, 1) if skor_yakin is not None else None,
        }
        st.session_state["riwayat_prediksi"].insert(0, entri_riwayat)
        st.session_state["riwayat_prediksi"] = st.session_state["riwayat_prediksi"][:15]

    if "hasil_tunggal" in st.session_state:
        res = st.session_state["hasil_tunggal"]
        hasil = res["hasil"]
        masukan_res = res["masukan"]
        peluang_seri = res["peluang"]
        skor_yakin = res["skor_yakin"]
        aksen = warna(hasil)
        latar_yakin = bg_warna(hasil)

        yakin_html = ""
        if skor_yakin is not None:
            yakin_html = (
                f"<div class='confidence-box' style='background:{latar_yakin}; border: 1px solid {aksen}33;'>"
                f"<div class='confidence-label' style='color:{aksen}'>Keyakinan Model</div>"
                f"<div class='confidence-val' style='color:{aksen}'>{skor_yakin:.1f}%</div>"
                f"</div>"
            )

        st.markdown(
            f"""
            <div class='result-card' style='border-left: 6px solid {aksen};'>
                <div>
                    <div class='result-kicker'>Hasil Klasifikasi ISPU</div>
                    <div class='result-title' style='color:{aksen};'>{hasil}</div>
                    <div class='result-advice'>{saran(hasil)}</div>
                </div>
                {yakin_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        for p in res["peringatan"]:
            st.warning(p)

        # Hitung Explainable AI (Polutan Penyebab Utama)
        penyebab = analisis_penyebab_polutan(masukan_res, profil)

        # Tombol Unduh Laporan Tunggal
        laporan_html = buat_laporan_html(masukan_res, hasil, skor_yakin, res["waktu"], penyebab)
        st.download_button(
            "📄 Unduh Laporan Analisis (HTML / Siap Cetak PDF)",
            laporan_html.encode("utf-8"),
            f"laporan_ispu_{hasil.lower().replace(' ', '_')}.html",
            "text/html",
        )

        # Baris Visualisasi: Probabilitas + Polutan Penyebab Utama
        c_chart, c_xai = st.columns([1.2, 1])
        with c_chart:
            with st.container(border=True):
                st.markdown("**Distribusi Peluang Kategori**")
                if peluang_seri is not None:
                    st.altair_chart(grafik_peluang(peluang_seri), **_lebar(st.altair_chart))
                else:
                    st.caption("Model ini tidak menyediakan peluang per kategori.")

        with c_xai:
            with st.container(border=True):
                st.markdown("**Polutan Penyebab Utama (vs Acuan BAIK)**")
                if penyebab:
                    for item in penyebab[:4]:
                        rasio = item["rasio"]
                        if rasio >= 1.5:
                            bg_b, fg_b = "rgba(239, 68, 68, 0.12)", "#DC2626"
                        elif rasio >= 1.05:
                            bg_b, fg_b = "rgba(245, 158, 11, 0.14)", "#D97706"
                        else:
                            bg_b, fg_b = "rgba(16, 185, 129, 0.12)", "#059669"
                        st.markdown(
                            f"<div class='driver-pill'>"
                            f"<span><b>{item['nama']}</b> = {item['nilai']:.1f} "
                            f"<span style='color:#64748B;font-size:0.8rem'>(acuan {item['acuan_baik']:.0f})</span></span>"
                            f"<span class='driver-badge' style='background:{bg_b};color:{fg_b}'>{rasio:.1f}×</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("Profil acuan tidak tersedia.")

        # Peta Lokasi Stasiun Pemantau DKI Jakarta
        with st.container(border=True):
            st.markdown("**Peta Stasiun Pemantau Kualitas Udara DKI Jakarta**")
            stasiun_pilih = masukan_res.get("stasiun", "")
            titik_peta = []
            for nama_st, koor in KOORDINAT_STASIUN.items():
                aktif = nama_st == stasiun_pilih
                titik_peta.append(
                    {
                        "stasiun": nama_st,
                        "wilayah": koor["wilayah"],
                        "lat": koor["lat"],
                        "lon": koor["lon"],
                        "color": rgb_warna(hasil) if aktif else [148, 163, 184, 150],
                        "radius": 1400 if aktif else 700,
                        "info": f"Dipilih · Status: {hasil}" if aktif else "Stasiun pemantau lainnya",
                    }
                )
            st.pydeck_chart(buat_peta_jakarta(pd.DataFrame(titik_peta)), **_lebar(st.pydeck_chart))

        # Simulasi What-If (Slider Interaktif Real-Time)
        with st.expander("🎛️ Simulasi What-If (Uji Perubahan Nilai Polutan Secara Real-Time)", expanded=False):
            st.caption("Geser slider di bawah untuk melihat bagaimana perubahan kadar polutan memengaruhi kategori ISPU.")
            whatif_masukan = dict(masukan_res)
            cols_wi = st.columns(len(paket["kolom_angka"]))
            for idx, k in enumerate(paket["kolom_angka"]):
                with cols_wi[idx]:
                    val_awal = float(masukan_res[k])
                    batas_atas = max(300.0, val_awal * 1.5)
                    whatif_masukan[k] = st.slider(
                        nama_singkat(k),
                        min_value=0.0,
                        max_value=float(round(batas_atas)),
                        value=val_awal,
                        step=1.0,
                        key=f"wi_{res['id']}_{k}",
                    )
            X_wi, _ = siapkan(pd.DataFrame([whatif_masukan]))
            lbl_wi, pel_wi = prediksi(X_wi)
            hasil_wi = lbl_wi[0]
            yakin_wi = f" · {pel_wi.iloc[0][hasil_wi] * 100:.1f}%" if pel_wi is not None else ""
            st.markdown(
                f"<div style='padding:0.8rem 1.1rem;border-radius:12px;background:{bg_warna(hasil_wi)};"
                f"border:1px solid {warna(hasil_wi)}44;margin-top:0.5rem;'>"
                f"<b>Prediksi Awal:</b> <span style='color:{warna(hasil)};font-weight:700'>{hasil}</span> "
                f"&nbsp;➔&nbsp; "
                f"<b>Simulasi What-If:</b> <span style='color:{warna(hasil_wi)};font-weight:800'>{hasil_wi}{yakin_wi}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if profil is not None and "kelas" in profil:
            with st.expander("Bandingkan input Anda dengan rata-rata historis tiap kategori"):
                angka = [k for k in paket["kolom_angka"] if k in profil]
                rata = profil.groupby("kelas")[angka].mean().reindex(nama_kelas).round(1)
                rata.loc["▶ Input Anda"] = [masukan_res[k] for k in angka]
                st.dataframe(rata.rename(columns=nama_singkat), **_lebar(st.dataframe))
                st.caption("Rata-rata dihitung dari sampel data latih (maksimal 300 baris per kategori).")

    # Riwayat Prediksi Sesi
    if st.session_state["riwayat_prediksi"]:
        st.divider()
        with st.container(border=True):
            st.markdown("**🕒 Riwayat Prediksi Sesi Ini**")
            df_riwayat = pd.DataFrame(st.session_state["riwayat_prediksi"])
            st.dataframe(df_riwayat, hide_index=True, **_lebar(st.dataframe))
            c_dl, c_clr, _ = st.columns([1.2, 1, 2])
            c_dl.download_button(
                "⬇️ Unduh Riwayat",
                df_riwayat.to_csv(index=False).encode("utf-8-sig"),
                "riwayat_prediksi.csv",
                "text/csv",
                **_lebar(st.download_button),
            )
            if c_clr.button("🗑️ Hapus Riwayat", key="hapus_riwayat", **_lebar(st.button)):
                st.session_state["riwayat_prediksi"] = []
                st.rerun()


# =====================================================================
# TAB 2: PREDIKSI DARI FILE
# =====================================================================
with tab_file:
    with st.container(border=True):
        c_head, c_tpl = st.columns([2.0, 1.2])
        with c_head:
            st.markdown("<div class='section-title'>Unggah Dataset CSV atau Excel</div>", unsafe_allow_html=True)
            st.write(
                "Pastikan file memiliki kolom berikut: "
                + " ".join(f"`{k}`" for k in paket["kolom_masuk"])
                + ". Kolom label asli atau tanggal boleh disertakan."
            )
        with c_tpl:
            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            st.download_button(
                "⬇️ Unduh Template CSV",
                buat_template_csv(),
                "template_prediksi_ispu.csv",
                "text/csv",
                **_lebar(st.download_button),
            )
        berkas = st.file_uploader("Pilih file", type=["csv", "xlsx"], label_visibility="collapsed")

    if berkas is not None:
        try:
            if berkas.name.lower().endswith(".xlsx"):
                df_file = pd.read_excel(berkas)
            else:
                df_file = pd.read_csv(berkas, sep=None, engine="python", encoding="utf-8-sig")
        except Exception as e:
            st.error(f"File tidak bisa dibaca: {e}")
            st.stop()

        df_file.columns = [str(c).strip() for c in df_file.columns]
        hilang = [k for k in paket["kolom_masuk"] if k not in df_file.columns]
        if hilang:
            st.error(f"Kolom berikut tidak ada di file: {hilang}. Kolom yang ada: {list(df_file.columns)}")
        elif df_file.empty:
            st.error("File tidak berisi baris data.")
        else:
            with st.spinner("Memproses prediksi batch..."):
                X_file, peringatan = siapkan(df_file)
                label, peluang = prediksi(X_file)

            hasil = df_file.copy()
            hasil["Prediksi"] = label
            if peluang is not None:
                hasil["Keyakinan (%)"] = (peluang.max(axis=1) * 100).round(1).values

            for p in peringatan:
                st.warning(p)
            st.success(f"Selesai memprediksi **{len(hasil):,}** baris data.")

            hitung = hasil["Prediksi"].value_counts().reindex(nama_kelas, fill_value=0)
            kolom_ringkas = st.columns(len(nama_kelas) + 1)
            kolom_ringkas[0].metric("Total Data", f"{len(hasil):,}")
            for i, k in enumerate(nama_kelas):
                kolom_ringkas[i + 1].metric(
                    k.title(),
                    f"{hitung[k]:,}",
                    f"{hitung[k] / len(hasil) * 100:.1f}%",
                    delta_color="off",
                )

            kiri, kanan = st.columns([1, 1.45])
            with kiri:
                with st.container(border=True):
                    st.markdown("**Distribusi Hasil Prediksi**")
                    tabel = pd.DataFrame({"Kategori": hitung.index, "Jumlah": hitung.values})
                    chart_batch = (
                        alt.Chart(tabel)
                        .mark_bar(cornerRadiusEnd=8, height=24)
                        .encode(
                            x=alt.X("Jumlah:Q", title="Jumlah Data"),
                            y=alt.Y(
                                "Kategori:N",
                                sort=nama_kelas,
                                title=None,
                                axis=alt.Axis(labelLimit=180),
                            ),
                            color=alt.Color(
                                "Kategori:N",
                                legend=None,
                                scale=alt.Scale(domain=list(nama_kelas), range=[warna(k) for k in nama_kelas]),
                            ),
                            tooltip=["Kategori", "Jumlah"],
                        )
                        .properties(height=46 * len(nama_kelas) + 24)
                    )
                    st.altair_chart(gaya_altair(chart_batch), **_lebar(st.altair_chart))
            with kanan:
                with st.container(border=True):
                    st.markdown("**Filter & Pratinjau Hasil per Baris**")
                    f1, f2 = st.columns(2)
                    pilih_kat = f1.multiselect("Filter Kategori", options=list(nama_kelas), default=[])
                    opsi_stasiun = sorted(hasil["stasiun"].dropna().astype(str).unique()) if "stasiun" in hasil else []
                    pilih_st = f2.multiselect("Filter Stasiun", options=opsi_stasiun, default=[])

                    hasil_tampil = hasil
                    if pilih_kat:
                        hasil_tampil = hasil_tampil[hasil_tampil["Prediksi"].isin(pilih_kat)]
                    if pilih_st and "stasiun" in hasil_tampil:
                        hasil_tampil = hasil_tampil[hasil_tampil["stasiun"].astype(str).isin(pilih_st)]

                    st.caption(f"Menampilkan {len(hasil_tampil):,} dari {len(hasil):,} baris")
                    st.dataframe(hasil_tampil, height=260, **_lebar(st.dataframe))

            # Peta Sebaran Prediksi per Stasiun
            if "stasiun" in hasil.columns:
                titik_batch = []
                for nama_st, koor in KOORDINAT_STASIUN.items():
                    sub_st = hasil[hasil["stasiun"].astype(str).str.strip() == nama_st]
                    if not sub_st.empty:
                        dominan = sub_st["Prediksi"].mode().iloc[0]
                        titik_batch.append(
                            {
                                "stasiun": nama_st,
                                "wilayah": koor["wilayah"],
                                "lat": koor["lat"],
                                "lon": koor["lon"],
                                "color": rgb_warna(dominan),
                                "radius": 1100,
                                "info": f"Jumlah data: {len(sub_st):,} · Dominan: {dominan}",
                            }
                        )
                if titik_batch:
                    with st.container(border=True):
                        st.markdown("**Peta Dominasi Kategori Kualitas Udara per Stasiun**")
                        st.pydeck_chart(buat_peta_jakarta(pd.DataFrame(titik_batch)), **_lebar(st.pydeck_chart))

            # Grafik Tren Waktu (opsional jika ada kolom tanggal)
            kolom_tgl = [
                c
                for c in hasil.columns
                if any(kata in c.lower() for kata in ["tanggal", "tgl", "date", "waktu"])
                and c not in paket["kolom_masuk"]
            ]
            if kolom_tgl:
                seri_tgl = pd.to_datetime(hasil[kolom_tgl[0]], errors="coerce")
                if seri_tgl.notna().mean() >= 0.7:
                    with st.container(border=True):
                        st.markdown(f"**Tren Kualitas Udara Berdasarkan `{kolom_tgl[0]}`**")
                        df_tren = pd.DataFrame({"Tanggal": seri_tgl, "Kategori": hasil["Prediksi"]}).dropna()
                        df_tren = df_tren.groupby([df_tren["Tanggal"].dt.to_period("D").dt.to_timestamp(), "Kategori"]).size().reset_index(name="Jumlah")
                        chart_tren = (
                            alt.Chart(df_tren)
                            .mark_area(opacity=0.75)
                            .encode(
                                x=alt.X("Tanggal:T", title="Tanggal"),
                                y=alt.Y("Jumlah:Q", title="Jumlah Data"),
                                color=alt.Color(
                                    "Kategori:N",
                                    scale=alt.Scale(domain=list(nama_kelas), range=[warna(k) for k in nama_kelas]),
                                ),
                                tooltip=["Tanggal:T", "Kategori", "Jumlah"],
                            )
                            .properties(height=250)
                        )
                        st.altair_chart(gaya_altair(chart_tren), **_lebar(st.altair_chart))

            unduh_csv, unduh_xlsx = st.columns(2)
            unduh_csv.download_button(
                "⬇️ Unduh Hasil (CSV)",
                hasil.to_csv(index=False).encode("utf-8-sig"),
                "hasil_prediksi.csv",
                "text/csv",
                **_lebar(st.download_button),
            )
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as penulis:
                hasil.to_excel(penulis, index=False, sheet_name="Hasil prediksi")
            unduh_xlsx.download_button(
                "⬇️ Unduh Hasil (Excel)",
                buffer.getvalue(),
                "hasil_prediksi.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                **_lebar(st.download_button),
            )

            set_kelas = {str(k).upper() for k in nama_kelas}
            kandidat = [
                c
                for c in df_file.columns
                if c not in paket["kolom_masuk"]
                and df_file[c].notna().any()
                and {str(v).strip().upper() for v in df_file[c].dropna().unique()} <= set_kelas
            ]
            if kandidat:
                st.divider()
                st.markdown("<div class='section-title'>Evaluasi Terhadap Label Aktual</div>", unsafe_allow_html=True)
                kolom_label = st.selectbox("Pilih kolom label yang benar", kandidat)
                aktual = df_file[kolom_label].astype(str).str.strip().str.upper()
                lihat = aktual.isin(set_kelas)
                kunci = {str(k).upper(): k for k in nama_kelas}
                aktual = aktual[lihat].map(kunci)
                dugaan = pd.Series(label, index=df_file.index)[lihat]
                from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

                m1, m2, m3 = st.columns(3)
                m1.metric("Baris Dinilai", f"{len(aktual):,}")
                m2.metric("Akurasi", f"{accuracy_score(aktual, dugaan) * 100:.1f}%")
                m3.metric(
                    "F1 Macro",
                    f"{f1_score(aktual, dugaan, average='macro', labels=list(nama_kelas), zero_division=0):.3f}",
                )
                with st.container(border=True):
                    st.altair_chart(
                        grafik_matriks(
                            confusion_matrix(aktual, dugaan, labels=list(nama_kelas)),
                            list(nama_kelas),
                        ),
                        **_lebar(st.altair_chart),
                    )
                st.caption(
                    "Catatan: jika file ini berisi data yang ikut melatih model, skor akurasi akan tampak lebih tinggi."
                )
    else:
        st.info("Unggah file CSV atau Excel di atas (atau unduh template CSV) untuk memulai prediksi massal.")


# =====================================================================
# TAB 3: ANALITIK MODEL
# =====================================================================
with tab_analitik:
    if metrik is None:
        st.info(
            "File `metrik_model.json` belum ditemukan. Jalankan sel 11.5 di notebook lalu letakkan di folder aplikasi."
        )
    else:
        st.markdown(f"<div class='section-title'>Performa Model: {metrik['nama_model']}</div>", unsafe_allow_html=True)
        st.caption(
            f"Dievaluasi pada **{metrik['jumlah_uji']:,}** data uji independen "
            f"(dilatih menggunakan **{metrik['jumlah_latih']:,}** data latih)."
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Akurasi Uji", f"{metrik['akurasi'] * 100:.1f}%")
        k2.metric("F1 Macro", f"{metrik['f1_macro']:.3f}")
        k3.metric("Presisi Macro", f"{metrik['presisi_macro']:.3f}")
        k4.metric("Recall Macro", f"{metrik['recall_macro']:.3f}")

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        kiri, kanan = st.columns([1.05, 1])
        with kiri:
            with st.container(border=True):
                st.markdown("**Metrik per Kategori**")
                baris = [
                    {
                        "Kategori": k,
                        "Presisi": metrik["laporan"][k]["precision"],
                        "Recall": metrik["laporan"][k]["recall"],
                        "F1-Score": metrik["laporan"][k]["f1-score"],
                        "Data Uji": int(metrik["laporan"][k]["support"]),
                    }
                    for k in metrik["nama_kelas"]
                ]
                df_laporan = pd.DataFrame(baris).set_index("Kategori")
                st.dataframe(
                    df_laporan.style.format(
                        {"Presisi": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}", "Data Uji": "{:,}"}
                    ),
                    **_lebar(st.dataframe),
                )
                st.caption("Recall menunjukkan proporsi kejadian nyata pada tiap kategori yang berhasil dikenali model.")
        with kanan:
            with st.container(border=True):
                st.markdown("**Confusion Matrix**")
                st.altair_chart(grafik_matriks(metrik["matriks"], metrik["nama_kelas"]), **_lebar(st.altair_chart))

        with st.container(border=True):
            st.markdown("**Perbandingan Seluruh Kandidat Model**")
            banding = pd.DataFrame(metrik["perbandingan"])
            panjang = banding.melt(
                id_vars="Model",
                value_vars=["Skor CV", "Skor uji"],
                var_name="Jenis",
                value_name="Skor",
            )
            chart_model = (
                alt.Chart(panjang)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    y=alt.Y(
                        "Model:N",
                        sort=alt.EncodingSortField("Skor", op="max", order="descending"),
                        title=None,
                        axis=alt.Axis(labelLimit=240, labelFontSize=12),
                    ),
                    x=alt.X("Skor:Q", scale=alt.Scale(domain=[0, 1]), title="Skor F1 Macro"),
                    yOffset="Jenis:N",
                    color=alt.Color(
                        "Jenis:N",
                        title=None,
                        scale=alt.Scale(
                            domain=["Skor CV", "Skor uji"],
                            range=["#64748B", "#38BDF8"] if is_dark else ["#94A3B8", "#0F766E"],
                        ),
                    ),
                    tooltip=["Model", "Jenis", alt.Tooltip("Skor:Q", format=".4f")],
                )
                .properties(height=36 * len(banding) + 40)
            )
            st.altair_chart(gaya_altair(chart_model), **_lebar(st.altair_chart))
            with st.expander("Lihat tabel diagnostik lengkap"):
                st.dataframe(banding.set_index("Model"), **_lebar(st.dataframe))

        if hasattr(model, "feature_importances_"):
            with st.container(border=True):
                st.markdown("**10 Fitur Paling Berpengaruh**")
                penting = pd.DataFrame({"Fitur": paket["kolom_akhir"], "Pengaruh": model.feature_importances_})
                penting = penting.sort_values("Pengaruh", ascending=False).head(10)
                penting["Fitur"] = penting["Fitur"].map(
                    lambda f: (
                        f"Stasiun: {f.split(' ', 1)[1]}" if f.startswith("stasiun_DKI") and " " in f
                        else (nama_singkat(f) if f in NAMA_SINGKAT else f)
                    )
                )
                chart_feat = (
                    alt.Chart(penting)
                    .mark_bar(cornerRadiusEnd=6, color="#38BDF8" if is_dark else "#0F766E")
                    .encode(
                        x=alt.X("Pengaruh:Q", title="Tingkat Kepentingan"),
                        y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
                        tooltip=["Fitur", alt.Tooltip("Pengaruh:Q", format=".4f")],
                    )
                    .properties(height=32 * len(penting) + 30)
                )
                st.altair_chart(gaya_altair(chart_feat), **_lebar(st.altair_chart))

        st.caption(
            "Catatan: data latih dan uji dibagi secara acak, sehingga performa pada data tahun mendatang "
            "dapat berbeda dari angka di atas."
        )
