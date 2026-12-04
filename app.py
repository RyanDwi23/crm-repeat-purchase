"""Aplikasi CRM: prediksi pembelian ulang 90 hari dengan model Hybrid Stacked Ensemble.

Jalankan dengan:  streamlit run app.py
"""
import io
import os
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from src.features import (MANUAL_COLUMNS, build_snapshot, manual_snapshot, prepare_tables,
                          standardize_columns)
from src.predictor import FEATURE_LABELS, SEGMEN_SARAN, Predictor

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, 'models')
SAMPLE_FILE = os.path.join(APP_DIR, 'data', 'contoh_transaksi.csv')
SEG_COLORS = {'Loyal': '#2e8b57', 'Potensial kembali': '#e0a339', 'Berisiko tidak kembali': '#c0392b'}

st.set_page_config(page_title='CRM Prediksi Pembelian Ulang', page_icon='🛒', layout='wide')


# ------------------------------------------------------------------ memuat model (sekali saja)
@st.cache_resource(show_spinner='Memuat model...')
def load_predictor():
    return Predictor(MODEL_DIR)


@st.cache_data(show_spinner='Membaca dan membersihkan data...')
def load_upload(file_bytes, file_name):
    if file_name.lower().endswith(('.xlsx', '.xls')):
        raw = pd.read_excel(io.BytesIO(file_bytes))
    else:
        try:
            raw = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            raw = pd.read_csv(io.BytesIO(file_bytes), encoding='latin-1')
    raw, missing = standardize_columns(raw)
    if missing:
        return None, missing
    return prepare_tables(raw), []


def stretch(fn, *args, **kwargs):
    """Tampilkan elemen selebar halaman; kompatibel dengan Streamlit versi lama dan baru."""
    try:
        return fn(*args, width='stretch', **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def fmt_pct(p):
    return f'{p * 100:.1f}%'.replace('.', ',')


def shap_chart(expl):
    expl = expl.copy()
    expl['label'] = [f'{k} = {v:,.2f}' for k, v in zip(expl.keterangan, expl.nilai)]
    expl['arah'] = ['menaikkan' if v > 0 else 'menurunkan' for v in expl.kontribusi]
    return (alt.Chart(expl).mark_bar()
            .encode(x=alt.X('kontribusi:Q', title='Kontribusi (log-odds)'),
                    y=alt.Y('label:N', sort='-x', title=None),
                    color=alt.Color('arah:N', scale=alt.Scale(domain=['menaikkan', 'menurunkan'],
                                                             range=['#2e8b57', '#c0392b']), title='Pengaruh'),
                    tooltip=['keterangan', alt.Tooltip('nilai:Q', format=',.2f'), alt.Tooltip('kontribusi:Q', format='.3f')])
            .properties(height=260))


def show_single_result(pred, snap, cid):
    res = pred.score(snap).iloc[0]
    p = res.probabilitas_kembali
    c1, c2, c3 = st.columns(3)
    c1.metric('Peluang kembali (90 hari)', fmt_pct(p))
    c2.metric('Prediksi', res.prediksi)
    c3.metric('Segmen', res.segmen)
    st.info(f"**Saran CRM:** {res.saran_crm}")
    st.caption(f'Threshold keputusan: {fmt_pct(pred.threshold)}. Pelanggan {cid}.')

    left, right = st.columns([3, 2])
    with left:
        st.markdown('**Faktor terbesar** (penjelasan SHAP dari base learner LightGBM)')
        stretch(st.altair_chart, shap_chart(pred.explain(snap)))
    with right:
        st.markdown('**Skor tiap base learner**')
        base = pd.DataFrame({'model': ['GBC', 'XGB', 'LGBM', 'CAT'],
                             'probabilitas': [res[f'prob_{m}'] for m in ['GBC', 'XGB', 'LGBM', 'CAT']]})
        stretch(st.dataframe, base.style.format({'probabilitas': '{:.1%}'}), hide_index=True)
    with st.expander('Lihat semua fitur yang dihitung'):
        feats = snap[pred.features].T.reset_index()
        feats.columns = ['fitur', 'nilai']
        feats.insert(1, 'keterangan', feats.fitur.map(FEATURE_LABELS))
        stretch(st.dataframe, feats, hide_index=True)


# ------------------------------------------------------------------ navigasi
st.sidebar.title('🛒 CRM Pembelian Ulang')
page = st.sidebar.radio('Menu', ['Beranda', 'Prediksi tunggal', 'Prediksi batch', 'Simulasi', 'Tentang model'])
st.sidebar.caption('Model: Hybrid Stacked Ensemble MLP pada Gradient Boosting')

try:
    pred = load_predictor()
except Exception as e:  # folder models belum diisi atau versi library berbeda
    st.error('Model gagal dimuat. Pastikan folder `models` berisi file dari notebook dan versi library '
             'sesuai `requirements.txt`.')
    st.exception(e)
    st.stop()

# ------------------------------------------------------------------ Beranda
if page == 'Beranda':
    st.title('Prediksi Pembelian Ulang untuk CRM UMKM')
    st.write('Aplikasi ini memperkirakan peluang setiap pelanggan berbelanja lagi dalam **90 hari** setelah tanggal '
             'cutoff, lalu mengelompokkan pelanggan dan menyarankan tindakan CRM.')
    c1, c2, c3 = st.columns(3)
    c1.markdown('#### 👤 Prediksi tunggal\nIsi riwayat transaksi satu pelanggan secara manual.')
    c2.markdown('#### 📄 Prediksi batch\nUnggah file transaksi, semua pelanggan aktif diprediksi sekaligus.')
    c3.markdown('#### 🎛️ Simulasi\nUbah perilaku pelanggan dan lihat perubahan peluangnya.')
    st.divider()
    st.subheader('Segmen dan saran tindakan')
    stretch(st.dataframe, pd.DataFrame({'Segmen': list(SEGMEN_SARAN), 'Saran CRM': list(SEGMEN_SARAN.values())}),
                 hide_index=True)
    st.caption(f"Loyal: peluang ≥ {fmt_pct(max(0.7, pred.threshold))}. Potensial kembali: peluang ≥ "
               f"{fmt_pct(pred.threshold)}. Berisiko: di bawah {fmt_pct(pred.threshold)}.")

# ------------------------------------------------------------------ Prediksi tunggal
elif page == 'Prediksi tunggal':
    st.title('👤 Prediksi tunggal')
    st.write('Isi identitas dan riwayat transaksi satu pelanggan. Satu baris tabel = satu transaksi. '
             'Tambah baris dengan tombol ➕ di bawah tabel.')
    c1, c2, c3 = st.columns(3)
    cid = c1.text_input('ID pelanggan', 'PLG-001')
    cutoff = c2.date_input('Tanggal cutoff ("hari ini")', value=date(2011, 6, 30))
    n_prod = c3.number_input('Jumlah produk berbeda yang pernah dibeli (0 = tidak tahu)', min_value=0, value=0, step=1)
    c4, c5 = st.columns(2)
    pembagi = c4.number_input('Pembagi mata uang (1 = GBP, isi kurs bila Rupiah)', min_value=0.0001, value=1.0)
    pasar_utama = c5.checkbox('Pelanggan dari pasar utama', value=True)

    default_trx = pd.DataFrame([
        ('2010-09-14', 310.50, 140, 14, False), ('2010-11-02', 455.20, 210, 22, False),
        ('2011-01-20', 198.00, 96, 9, False), ('2011-03-08', 362.75, 168, 17, False),
        ('2011-03-15', 45.00, 12, 2, True), ('2011-04-27', 280.40, 130, 13, False),
        ('2011-06-10', 305.10, 150, 15, False)], columns=MANUAL_COLUMNS)
    default_trx['tanggal'] = pd.to_datetime(default_trx['tanggal']).dt.date
    trx = stretch(
        st.data_editor, default_trx, num_rows='dynamic', key='trx_editor',
        column_config={
            'tanggal': st.column_config.DateColumn('Tanggal', required=True),
            'total_belanja': st.column_config.NumberColumn('Total belanja', min_value=0.0, format='%.2f'),
            'jumlah_barang': st.column_config.NumberColumn('Jumlah barang', min_value=0, step=1),
            'jenis_produk': st.column_config.NumberColumn('Jenis produk', min_value=0, step=1),
            'dibatalkan': st.column_config.CheckboxColumn('Dibatalkan?'),
        })

    if st.button('Prediksi', type='primary'):
        after = (pd.to_datetime(trx['tanggal']) > pd.Timestamp(cutoff)).sum()
        if after:
            st.warning(f'{after} transaksi setelah tanggal cutoff diabaikan.')
        snap, msg = manual_snapshot(trx, cutoff, cid=cid, n_produk_berbeda=int(n_prod) or None,
                                    pembagi=pembagi, pasar_utama=pasar_utama)
        if snap is None:
            st.error(msg)
        else:
            st.session_state['last_snapshot'] = snap
            show_single_result(pred, snap, cid)

# ------------------------------------------------------------------ Prediksi batch
elif page == 'Prediksi batch':
    st.title('📄 Prediksi batch')
    st.write('Unggah file CSV atau Excel dengan kolom: `Invoice`, `StockCode`, `Quantity`, `InvoiceDate`, `Price`, '
             '`Customer ID`, dan `Country` (opsional). Invoice berawalan **C** dianggap pembatalan.')
    if os.path.exists(SAMPLE_FILE):
        with open(SAMPLE_FILE, 'rb') as fh:
            st.download_button('Unduh contoh file', fh.read(), file_name='contoh_transaksi.csv', mime='text/csv')

    up = st.file_uploader('Pilih file transaksi', type=['csv', 'xlsx', 'xls'])
    if up is not None:
        tables, missing = load_upload(up.getvalue(), up.name)
        if missing:
            st.error(f'Kolom berikut tidak ditemukan: {", ".join(missing)}')
            st.stop()
        lines, inv, cancel_inv, country, data_start = tables
        n_rows, n_cust = f'{len(lines):,}'.replace(',', '.'), f'{inv.CustomerID.nunique():,}'.replace(',', '.')
        st.success(f'{n_rows} baris bersih, {n_cust} pelanggan, periode '
                   f'{inv.date.min():%d-%m-%Y} s.d. {inv.date.max():%d-%m-%Y}.')
        cutoff = st.date_input('Tanggal cutoff', value=inv.date.max().date(),
                               min_value=inv.date.min().date(), max_value=inv.date.max().date())
        if st.button('Prediksi semua pelanggan aktif', type='primary'):
            snap = build_snapshot(cutoff, inv, lines, cancel_inv, country, data_start)
            if snap.empty:
                st.error('Tidak ada pelanggan aktif dalam 365 hari sebelum tanggal cutoff.')
                st.stop()
            st.session_state['batch_snapshot'] = snap
            st.session_state['batch_scores'] = pred.score(snap)

    if 'batch_scores' in st.session_state:
        scores = st.session_state['batch_scores'].sort_values('probabilitas_kembali', ascending=False)
        snap = st.session_state['batch_snapshot']
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Pelanggan aktif', f'{len(scores):,}'.replace(',', '.'))
        for col, seg in zip([c2, c3, c4], SEG_COLORS):
            col.metric(seg, f'{(scores.segmen == seg).sum():,}'.replace(',', '.'))
        seg_count = scores.segmen.value_counts().rename_axis('segmen').reset_index(name='pelanggan')
        stretch(st.altair_chart, alt.Chart(seg_count).mark_bar().encode(
            x=alt.X('pelanggan:Q'), y=alt.Y('segmen:N', sort=list(SEG_COLORS), title=None),
            color=alt.Color('segmen:N', scale=alt.Scale(domain=list(SEG_COLORS), range=list(SEG_COLORS.values())), legend=None)
        ).properties(height=150))

        seg_filter = st.multiselect('Tampilkan segmen', list(SEG_COLORS), default=list(SEG_COLORS))
        view = scores[scores.segmen.isin(seg_filter)]
        stretch(st.dataframe, view[['CustomerID', 'probabilitas_kembali', 'prediksi', 'segmen', 'saran_crm']]
                     .style.format({'probabilitas_kembali': '{:.1%}'}), hide_index=True)
        st.download_button('Unduh hasil (CSV)', scores.to_csv(index=False).encode('utf-8'),
                           file_name='hasil_prediksi_pelanggan.csv', mime='text/csv')

        st.subheader('Penjelasan per pelanggan')
        pick = st.selectbox('Pilih ID pelanggan', view.CustomerID.tolist())
        if pick is not None:
            row = snap[snap.CustomerID == pick]
            stretch(st.altair_chart, shap_chart(pred.explain(row)))
            if st.button('Pakai pelanggan ini di menu Simulasi'):
                st.session_state['last_snapshot'] = row.reset_index(drop=True)
                st.success('Tersimpan. Buka menu Simulasi.')

# ------------------------------------------------------------------ Simulasi
elif page == 'Simulasi':
    st.title('🎛️ Simulasi what-if')
    st.write('Ubah perilaku pelanggan di bawah ini untuk melihat bagaimana peluang kembalinya berubah. '
             'Titik awal diambil dari pelanggan terakhir yang diprediksi.')
    base = st.session_state.get('last_snapshot')
    if base is None:
        st.info('Belum ada pelanggan. Jalankan dulu menu Prediksi tunggal atau Prediksi batch.')
        st.stop()
    base = base.reset_index(drop=True)
    sim = base.copy()
    v = base.iloc[0]
    c1, c2 = st.columns(2)
    sim['recency_days'] = c1.slider('Hari sejak belanja terakhir', 0, 365, int(v.recency_days))
    sim['freq_90d'] = c1.slider('Transaksi 90 hari terakhir', 0, 40, int(min(v.freq_90d, 40)))
    sim['freq_180d'] = c1.slider('Transaksi 180 hari terakhir', 0, 60, int(min(v.freq_180d, 60)))
    sim['active_months_12m'] = c1.slider('Bulan aktif dalam 12 bulan', 1, 12, int(min(max(v.active_months_12m, 1), 12)))
    sim['monetary_180d'] = c2.slider('Belanja 180 hari terakhir', 0.0, 20000.0, float(min(v.monetary_180d, 20000.0)), step=10.0)
    sim['mean_gap'] = c2.slider('Rata-rata jeda belanja (hari)', 0.0, 365.0, float(min(v.mean_gap, 365.0)), step=1.0)
    sim['cancel_ratio'] = c2.slider('Rasio pembatalan', 0.0, 1.0, float(v.cancel_ratio), step=0.01)
    sim['recency_over_gap'] = sim.recency_days / sim.mean_gap if float(sim.mean_gap.iloc[0]) > 0 else 0.0
    st.caption('Fitur lain dibiarkan sama dengan pelanggan awal. Rasio keterlambatan dihitung ulang otomatis.')

    p0 = pred.score(base).probabilitas_kembali.iloc[0]
    p1 = pred.score(sim).probabilitas_kembali.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric('Peluang awal', fmt_pct(p0))
    c2.metric('Peluang setelah simulasi', fmt_pct(p1), delta=f'{(p1 - p0) * 100:+.1f} poin'.replace('.', ','))
    c3.metric('Segmen setelah simulasi', pred.segment(p1))

# ------------------------------------------------------------------ Tentang model
else:
    st.title('ℹ️ Tentang model')
    cfg = pred.cfg
    st.markdown(f"""
- **Eksperimen:** {cfg.get('experiment', '-')}
- **Model usulan:** {cfg['proposed_model']} (rata-rata {len(pred.metas)} seed MLP)
- **Base learner:** {', '.join(cfg['base_models'])}
- **Passthrough fitur asli:** {'ya' if cfg['passthrough'] else 'tidak'}
- **Threshold keputusan:** {fmt_pct(pred.threshold)}
- **Horizon prediksi:** {cfg.get('window_days', 90)} hari, untuk pelanggan aktif {cfg.get('active_days', 365)} hari terakhir
- **Data latih:** cutoff {', '.join(cfg['cutoffs']['train'])}; validasi {cfg['cutoffs']['val']}; uji {cfg['cutoffs']['test']}
""")
    st.subheader(f"{len(pred.features)} fitur")
    stretch(st.dataframe, pd.DataFrame({'fitur': pred.features, 'keterangan': [FEATURE_LABELS.get(f, f) for f in pred.features]}),
                 hide_index=True)
    st.caption('Catatan: model dilatih dengan data toko online di Inggris (nilai dalam GBP). Untuk UMKM Indonesia, '
               'hasil paling tepat didapat setelah model dilatih ulang dengan data lokal.')
