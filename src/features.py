"""Perhitungan fitur pelanggan. Logikanya sama persis dengan notebook eksperimen (build_snapshot)."""
import numpy as np
import pandas as pd

SPECIAL_CODES = r'^(POST|DOT|M|D|C2|CRUK|BANK CHARGES|AMAZONFEE|ADJUST|ADJUST2|TEST\d*|PADS|B|S|m|gift_.*|SP1002)$'
REQUIRED_COLUMNS = ['Invoice', 'StockCode', 'Quantity', 'InvoiceDate', 'Price', 'CustomerID']


def standardize_columns(df):
    """Menyamakan nama kolom file unggahan dengan format Online Retail II."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    alias = {'Customer ID': 'CustomerID', 'customer_id': 'CustomerID', 'InvoiceNo': 'Invoice',
             'UnitPrice': 'Price', 'invoice': 'Invoice', 'stockcode': 'StockCode', 'quantity': 'Quantity',
             'invoicedate': 'InvoiceDate', 'price': 'Price', 'country': 'Country'}
    df = df.rename(columns={c: alias[c] for c in df.columns if c in alias})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if 'Country' not in df.columns:
        df['Country'] = 'United Kingdom'
    return df, missing


def prepare_tables(raw):
    """Pembersihan + tabel level invoice. raw sudah melalui standardize_columns."""
    raw = raw.copy()
    raw['Invoice'] = raw['Invoice'].astype(str)
    raw['StockCode'] = raw['StockCode'].astype(str)
    raw['InvoiceDate'] = pd.to_datetime(raw['InvoiceDate'])
    raw['Quantity'] = pd.to_numeric(raw['Quantity'], errors='coerce')
    raw['Price'] = pd.to_numeric(raw['Price'], errors='coerce')

    d = raw[raw.CustomerID.notna()]
    d = d[~d.Invoice.str.startswith(('C', 'A'))]
    d = d[(d.Quantity > 0) & (d.Price > 0)]
    d = d[~d.StockCode.str.match(SPECIAL_CODES)]
    lines = d.drop_duplicates().copy()
    lines['CustomerID'] = lines.CustomerID.astype(float).astype(int).astype(str) \
        if pd.api.types.is_numeric_dtype(lines.CustomerID) else lines.CustomerID.astype(str)
    lines['Revenue'] = lines.Quantity * lines.Price

    cancels = raw[raw.Invoice.str.startswith('C') & raw.CustomerID.notna()].copy()
    cancels['CustomerID'] = cancels.CustomerID.astype(float).astype(int).astype(str) \
        if pd.api.types.is_numeric_dtype(cancels.CustomerID) else cancels.CustomerID.astype(str)
    cancel_inv = cancels.groupby('Invoice').agg(CustomerID=('CustomerID', 'first'),
                                                date=('InvoiceDate', 'min')).reset_index()
    inv = (lines.groupby('Invoice')
           .agg(CustomerID=('CustomerID', 'first'), date=('InvoiceDate', 'min'), revenue=('Revenue', 'sum'),
                qty=('Quantity', 'sum'), n_lines=('StockCode', 'size'))
           .reset_index())
    cust_country = lines.groupby('CustomerID').Country.agg(lambda s: s.mode().iat[0])
    data_start = raw.InvoiceDate.min().normalize()
    return lines, inv, cancel_inv, cust_country, data_start


def build_snapshot(cutoff, inv, lines, cancel_inv, cust_country, data_start,
                   window_days=90, active_days=365, with_label=False):
    cutoff = pd.Timestamp(cutoff)
    t0 = cutoff + pd.Timedelta(days=1)
    h = inv[inv.date < t0]
    hl = lines[lines.InvoiceDate < t0]
    if h.empty:
        return pd.DataFrame()
    g = h.groupby('CustomerID')

    last, first = g.date.max(), g.date.min()
    ids = last[last >= t0 - pd.Timedelta(days=active_days)].index
    if len(ids) == 0:
        return pd.DataFrame()
    f = pd.DataFrame(index=ids)
    f.index.name = 'CustomerID'

    f['recency_days'] = (t0 - last.loc[ids]).dt.days
    f['tenure_days'] = (t0 - first.loc[ids]).dt.days
    f['tenure_censored'] = (first.loc[ids] < data_start + pd.Timedelta(days=31)).astype(int)
    f['frequency'] = g.size().loc[ids]
    f['monetary'] = g.revenue.sum().loc[ids]
    f['avg_basket'] = f.monetary / f.frequency
    f['std_basket'] = g.revenue.std().loc[ids].fillna(0)
    f['max_basket'] = g.revenue.max().loc[ids]
    f['avg_qty'] = g.qty.mean().loc[ids]
    f['avg_lines'] = g.n_lines.mean().loc[ids]

    for w in [30, 90, 180, 365]:
        hw = h[h.date >= t0 - pd.Timedelta(days=w)].groupby('CustomerID')
        f[f'freq_{w}d'] = hw.size().reindex(ids, fill_value=0)
        f[f'monetary_{w}d'] = hw.revenue.sum().reindex(ids, fill_value=0)
    f['trend_90_365'] = f.monetary_90d / (f.monetary_365d / 4)

    days = (h.assign(day=h.date.dt.normalize())[['CustomerID', 'day']]
            .drop_duplicates().sort_values(['CustomerID', 'day']))
    days['gap'] = days.groupby('CustomerID').day.diff().dt.days
    gg = days.groupby('CustomerID')
    f['n_purchase_days'] = gg.size().loc[ids]
    f['mean_gap'] = gg.gap.mean().reindex(ids)
    f['std_gap'] = gg.gap.std().reindex(ids)
    f['last_gap'] = gg.gap.last().reindex(ids)
    f['single_day_buyer'] = f.mean_gap.isna().astype(int)
    f[['mean_gap', 'std_gap', 'last_gap']] = f[['mean_gap', 'std_gap', 'last_gap']].fillna(0)
    f['recency_over_gap'] = np.where(f.mean_gap > 0, f.recency_days / f.mean_gap.replace(0, np.nan), 0)
    f['recency_over_gap'] = f.recency_over_gap.fillna(0)

    gl = hl.groupby('CustomerID')
    f['n_products'] = gl.StockCode.nunique().reindex(ids, fill_value=0)
    f['avg_unit_price'] = (gl.Revenue.sum() / gl.Quantity.sum()).reindex(ids).fillna(0)

    h12 = h[h.date >= t0 - pd.Timedelta(days=365)]
    f['active_months_12m'] = (h12.assign(m=h12.date.dt.to_period('M'))
                              .groupby('CustomerID').m.nunique().reindex(ids, fill_value=0))

    c = cancel_inv[cancel_inv.date < t0].groupby('CustomerID').size().reindex(ids, fill_value=0)
    f['n_cancel'] = c
    f['cancel_ratio'] = c / (f.frequency + c)

    f['is_uk'] = (cust_country.reindex(ids) == 'United Kingdom').astype(int)
    f['cutoff_month_sin'] = np.sin(2 * np.pi * cutoff.month / 12)
    f['cutoff_month_cos'] = np.cos(2 * np.pi * cutoff.month / 12)

    if with_label:
        fut = inv[(inv.date >= t0) & (inv.date < t0 + pd.Timedelta(days=window_days))]
        f['label'] = f.index.isin(fut.CustomerID.unique()).astype(int)

    f = f.reset_index()
    f.insert(1, 'cutoff', cutoff.strftime('%Y-%m-%d'))
    return f


# ----------------------------------------------------------------- input manual (satu pelanggan)
MANUAL_COLUMNS = ['tanggal', 'total_belanja', 'jumlah_barang', 'jenis_produk', 'dibatalkan']


def manual_to_tables(trx, cid, pembagi=1.0, pasar_utama=True):
    t = trx.copy().dropna(subset=['tanggal']).reset_index(drop=True)
    t['tanggal'] = pd.to_datetime(t['tanggal'])
    t['dibatalkan'] = t['dibatalkan'].fillna(False).astype(bool)
    for c in ['total_belanja', 'jumlah_barang', 'jenis_produk']:
        t[c] = pd.to_numeric(t[c], errors='coerce').fillna(0)
    t['Invoice'] = [f'M{i:05d}' for i in range(len(t))]
    ok, batal = t[~t.dibatalkan], t[t.dibatalkan]
    inv = pd.DataFrame({'Invoice': ok.Invoice, 'CustomerID': cid, 'date': ok.tanggal,
                        'revenue': ok.total_belanja.astype(float) / pembagi,
                        'qty': ok.jumlah_barang.astype(float), 'n_lines': ok.jenis_produk.astype(float)})
    lines = pd.DataFrame({'CustomerID': cid, 'InvoiceDate': ok.tanggal, 'StockCode': ok.Invoice,
                          'Revenue': inv.revenue, 'Quantity': inv.qty})
    cancel_inv = pd.DataFrame({'Invoice': 'C' + batal.Invoice, 'CustomerID': cid, 'date': batal.tanggal})
    country = pd.Series({cid: 'United Kingdom' if pasar_utama else 'Lainnya'})
    return inv, lines, cancel_inv, country


def manual_snapshot(trx, cutoff, cid='PELANGGAN', n_produk_berbeda=None, pembagi=1.0,
                    pasar_utama=True, tenure_censored=0):
    """Mengembalikan (snapshot satu baris atau None, pesan)."""
    inv, lines, cancel_inv, country = manual_to_tables(trx, cid, pembagi, pasar_utama)
    if inv.empty:
        return None, 'Belum ada transaksi yang tidak dibatalkan.'
    snap = build_snapshot(cutoff, inv, lines, cancel_inv, country, data_start=pd.Timestamp('1900-01-01'))
    if snap.empty:
        return None, ('Pelanggan tidak berbelanja dalam 365 hari sebelum tanggal cutoff, sehingga berada di luar '
                      'cakupan model (model hanya untuk pelanggan aktif).')
    snap['tenure_censored'] = tenure_censored
    t0 = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    if n_produk_berbeda:
        snap['n_products'] = n_produk_berbeda
    else:
        snap['n_products'] = inv[inv.date < t0].n_lines.max()
    return snap, ''
