"""Memuat model hasil notebook dan menjalankan prediksi bertingkat (base learner -> MLP)."""
import json
import os

import joblib
import numpy as np
import pandas as pd

SEGMEN_SARAN = {
    'Loyal': 'Pertahankan: program poin atau member, kabari produk baru, minta ulasan.',
    'Potensial kembali': 'Dorong: pengingat ringan dan rekomendasi produk sesuai riwayat belanja.',
    'Berisiko tidak kembali': 'Aktifkan ulang: voucher berbatas waktu atau pesan personal lewat WhatsApp.',
}

FEATURE_LABELS = {
    'recency_days': 'Hari sejak belanja terakhir', 'tenure_days': 'Hari sejak belanja pertama',
    'tenure_censored': 'Riwayat awal terpotong', 'frequency': 'Jumlah transaksi',
    'monetary': 'Total belanja', 'avg_basket': 'Rata-rata nilai transaksi', 'std_basket': 'Variasi nilai transaksi',
    'max_basket': 'Transaksi terbesar', 'avg_qty': 'Rata-rata jumlah barang', 'avg_lines': 'Rata-rata jenis produk per transaksi',
    'freq_30d': 'Transaksi 30 hari terakhir', 'monetary_30d': 'Belanja 30 hari terakhir',
    'freq_90d': 'Transaksi 90 hari terakhir', 'monetary_90d': 'Belanja 90 hari terakhir',
    'freq_180d': 'Transaksi 180 hari terakhir', 'monetary_180d': 'Belanja 180 hari terakhir',
    'freq_365d': 'Transaksi 365 hari terakhir', 'monetary_365d': 'Belanja 365 hari terakhir',
    'trend_90_365': 'Tren belanja (90 hari vs setahun)', 'n_purchase_days': 'Jumlah hari belanja',
    'mean_gap': 'Rata-rata jeda belanja (hari)', 'std_gap': 'Variasi jeda belanja', 'last_gap': 'Jeda belanja terakhir',
    'single_day_buyer': 'Baru belanja di satu hari', 'recency_over_gap': 'Keterlambatan dari kebiasaan',
    'n_products': 'Produk berbeda yang dibeli', 'avg_unit_price': 'Rata-rata harga per unit',
    'active_months_12m': 'Bulan aktif (12 bulan)', 'n_cancel': 'Jumlah pembatalan', 'cancel_ratio': 'Rasio pembatalan',
    'is_uk': 'Pasar utama', 'cutoff_month_sin': 'Musim (sin)', 'cutoff_month_cos': 'Musim (cos)',
}


def _logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Predictor:
    def __init__(self, model_dir):
        from tensorflow import keras  # diimpor di sini supaya aplikasi cepat tampil
        import shap

        with open(os.path.join(model_dir, 'config.json')) as fh:
            self.cfg = json.load(fh)
        self.features = self.cfg['features']
        self.threshold = float(self.cfg['threshold'])
        self.base = {n: joblib.load(os.path.join(model_dir, f'base_{n}.joblib')) for n in self.cfg['base_models']}
        self.prep = joblib.load(os.path.join(model_dir, 'preprocessor.joblib'))
        files = self.cfg.get('mlp_files') or ['meta_proposed_mlp.keras']  # v2 (multi-seed) atau v1
        self.metas = [keras.models.load_model(os.path.join(model_dir, f)) for f in files]
        self.explainer = shap.TreeExplainer(self.base['LGBM'])

    def predict(self, X):
        X = X[self.features]
        P = pd.DataFrame({n: m.predict_proba(X)[:, 1] for n, m in self.base.items()}, index=X.index)
        Z = _logit(P[self.cfg['base_models']].values)
        if self.cfg['passthrough']:
            Z = np.hstack([Z, self.prep.transform(X)])
        prob = np.mean([m.predict(Z, verbose=0).ravel() for m in self.metas], axis=0)
        return P, prob

    def segment(self, p):
        if p >= max(0.7, self.threshold):
            return 'Loyal'
        if p >= self.threshold:
            return 'Potensial kembali'
        return 'Berisiko tidak kembali'

    def score(self, snap):
        """snap: DataFrame hasil build_snapshot. Mengembalikan tabel skor per pelanggan."""
        P, prob = self.predict(snap)
        out = pd.DataFrame({'CustomerID': snap['CustomerID'].values, 'probabilitas_kembali': prob})
        out['prediksi'] = np.where(prob >= self.threshold, 'Kembali', 'Tidak kembali')
        out['segmen'] = [self.segment(p) for p in prob]
        out['saran_crm'] = out.segmen.map(SEGMEN_SARAN)
        for n in P.columns:
            out[f'prob_{n}'] = P[n].values
        return out

    def explain(self, X_row, top=8):
        """Kontribusi SHAP (base learner LightGBM) untuk satu pelanggan."""
        X_row = X_row[self.features]
        sv = self.explainer.shap_values(X_row)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        s = pd.Series(sv[0], index=self.features)
        s = s.reindex(s.abs().sort_values(ascending=False).index[:top])
        return pd.DataFrame({'fitur': s.index, 'keterangan': [FEATURE_LABELS.get(f, f) for f in s.index],
                             'nilai': [X_row[f].iloc[0] for f in s.index], 'kontribusi': s.values})
