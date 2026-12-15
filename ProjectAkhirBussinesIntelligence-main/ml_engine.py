"""
ML Engine untuk Dashboard Business Intelligence:
Implementasi Multiple Linear Regression (MLR) untuk Estimasi Harga Rumah di Jabodetabek.
Logika pembersihan data, pemodelan (Model A vs Model B), evaluasi, diagnostik residual,
dan ekspor CSV diselaraskan dengan BI_MLR_Harga_Rumah_Jabodetabek.ipynb.
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "jabodetabek_house_price.csv")
OUT_DIR = os.path.join(BASE_DIR, "output")

NUM_KOLOM = [
    "price_in_rp", "land_size_m2", "building_size_m2", "bedrooms", "bathrooms",
    "floors", "carports", "garages", "maid_bedrooms", "maid_bathrooms", "electricity",
]

FITUR_NUM_ALL = [
    "land_size_m2", "building_size_m2", "bedrooms", "bathrooms", "floors",
    "carports", "garages", "maid_bedrooms", "maid_bathrooms", "electricity",
]
FITUR_KAT_ALL = ["city", "certificate", "furnishing"]
TARGET = "price_in_rp"


def format_rp(x: float) -> str:
    """Format angka Rupiah agar mudah dibaca (Juta / Miliar)."""
    x = float(x)
    if abs(x) >= 1e9:
        return f"Rp {x / 1e9:,.2f} miliar"
    return f"Rp {x / 1e6:,.0f} juta"


def _ke_angka(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "if":
        return s
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")


def _buat_pipeline(fitur_num: list[str], fitur_kat: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), fitur_num),
        ("kat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Tidak Diketahui")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), fitur_kat),
    ])
    return Pipeline([("pre", pre), ("reg", LinearRegression())])


def _metrik(nama: str, dataset: str, y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "Model": nama,
        "Data": dataset,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


class HousePriceEngine:
    """Menjalankan pipeline MLR lengkap sekali saat startup dan menyediakan API query."""

    def __init__(self, csv_path: str = CSV_PATH, out_dir: str = OUT_DIR):
        self.csv_path = csv_path
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self._build()

    def _build(self) -> None:
        df_raw = pd.read_csv(self.csv_path)
        df_raw.columns = [c.strip().lower() for c in df_raw.columns]
        self.raw_shape = list(df_raw.shape)
        df_raw.to_csv(os.path.join(self.out_dir, "01_house_raw.csv"), index=False)

        # Kualitas data awal
        cek = pd.DataFrame({
            "Tipe": df_raw.dtypes.astype(str),
            "Missing": df_raw.isna().sum(),
            "Missing_%": (df_raw.isna().mean() * 100).round(2),
            "Nilai_Unik": df_raw.nunique(),
        })
        cek.to_csv(os.path.join(self.out_dir, "09_data_quality_check.csv"))

        # Preprocessing sesuai notebook
        log: list[dict] = []

        def catat(tahap: str, d: pd.DataFrame) -> None:
            log.append({"Tahap": tahap, "Jumlah_Baris": int(len(d))})

        df = df_raw.copy()
        catat("Data mentah", df)

        df = df.drop_duplicates()
        if "ads_id" in df:
            df = df.drop_duplicates(subset="ads_id")
        catat("Setelah hapus duplikat", df)

        for c in NUM_KOLOM:
            if c in df:
                df[c] = _ke_angka(df[c])

        inti = ["price_in_rp", "land_size_m2", "building_size_m2"]
        df = df.dropna(subset=inti)
        df = df[(df[inti] > 0).all(axis=1)]
        catat("Setelah hapus harga/luas kosong atau <= 0", df)

        batas = {c: (float(df[c].quantile(0.01)), float(df[c].quantile(0.99))) for c in inti}
        for c, (lo, hi) in batas.items():
            df = df[(df[c] >= lo) & (df[c] <= hi)]
        catat("Setelah hapus outlier (persentil 1-99)", df)
        self.outlier_bounds = batas

        for c in ["city", "certificate", "furnishing", "property_type", "property_condition"]:
            if c in df:
                df[c] = df[c].astype("string").str.strip().str.title().fillna("Tidak Diketahui")

        for c in ["certificate", "furnishing", "property_type"]:
            if c in df:
                frek = df[c].value_counts(normalize=True)
                df[c] = df[c].where(df[c].isin(frek[frek >= 0.03].index), "Lainnya")

        df = df.reset_index(drop=True)
        cleaning_log = pd.DataFrame(log)
        cleaning_log["Baris_Dihapus"] = cleaning_log["Jumlah_Baris"].diff().abs().fillna(0).astype(int)
        cleaning_log.to_csv(os.path.join(self.out_dir, "10_cleaning_log.csv"), index=False)
        df.to_csv(os.path.join(self.out_dir, "02_house_clean.csv"), index=False)

        self.df = df
        self.cleaning_log = cleaning_log
        self.clean_shape = list(df.shape)

        # Fitur & Split 80/20
        self.fitur_num = [c for c in FITUR_NUM_ALL if c in df]
        self.fitur_kat = [c for c in FITUR_KAT_ALL if c in df]

        X = df[self.fitur_num + self.fitur_kat].copy()
        y = df[TARGET].astype(float)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        self.X = X
        self.y = y
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test

        # Defaults untuk input estimator
        self.num_medians = {c: float(X_train[c].median()) for c in self.fitur_num}
        self.kat_modes = {c: str(X_train[c].mode().iloc[0]) for c in self.fitur_kat}
        self.kat_options = {c: sorted(X_train[c].dropna().astype(str).unique().tolist()) for c in self.fitur_kat}
        self.num_ranges = {
            c: {
                "min": float(X_train[c].quantile(0.01)),
                "max": float(X_train[c].quantile(0.99)),
                "median": float(X_train[c].median()),
            }
            for c in self.fitur_num
        }

        # Model A & B
        model_A = _buat_pipeline(self.fitur_num, self.fitur_kat).fit(X_train, y_train)
        pred_A_train = model_A.predict(X_train)
        pred_A_test = model_A.predict(X_test)

        model_B = _buat_pipeline(self.fitur_num, self.fitur_kat).fit(X_train, np.log(y_train))
        pred_B_train = np.exp(model_B.predict(X_train))
        pred_B_test = np.exp(model_B.predict(X_test))

        base_1 = LinearRegression().fit(X_train[["building_size_m2"]], y_train)

        hasil = [
            _metrik("MLR A (harga langsung)", "Training", y_train, pred_A_train),
            _metrik("MLR A (harga langsung)", "Testing", y_test, pred_A_test),
            _metrik("MLR B (log harga)", "Training", y_train, pred_B_train),
            _metrik("MLR B (log harga)", "Testing", y_test, pred_B_test),
            _metrik("Baseline: median harga training", "Testing", y_test, np.full(len(y_test), y_train.median())),
            _metrik("Baseline: rata-rata harga training", "Testing", y_test, np.full(len(y_test), y_train.mean())),
            _metrik("Baseline: regresi 1 variabel (luas bangunan)", "Testing", y_test, base_1.predict(X_test[["building_size_m2"]])),
        ]
        evaluasi = pd.DataFrame(hasil)
        evaluasi.round(3).to_csv(os.path.join(self.out_dir, "05_model_evaluation.csv"), index=False)
        self.evaluasi = evaluasi

        kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
        self.cv_A = cross_val_score(_buat_pipeline(self.fitur_num, self.fitur_kat), X_train, y_train, cv=kf, scoring="r2")
        self.cv_B = cross_val_score(_buat_pipeline(self.fitur_num, self.fitur_kat), X_train, np.log(y_train), cv=kf, scoring="r2")

        test_rows = evaluasi[evaluasi["Data"] == "Testing"].set_index("Model")
        if test_rows.loc["MLR B (log harga)", "RMSE"] < test_rows.loc["MLR A (harga langsung)", "RMSE"]:
            self.best_name = "MLR B (log harga)"
            self.best_model = model_B
            self.uses_log = True
            pred_train, pred_test = pred_B_train, pred_B_test
        else:
            self.best_name = "MLR A (harga langsung)"
            self.best_model = model_A
            self.uses_log = False
            pred_train, pred_test = pred_A_train, pred_A_test

        self.pred_train = pred_train
        self.pred_test = pred_test

        # Rentang kepercayaan 80% (persentil 10 & 90 dari testing)
        if self.uses_log:
            rasio = y_test.values / pred_test
            self.q_lo, self.q_hi = [float(v) for v in np.percentile(rasio, [10, 90])]
        else:
            err = y_test.values - pred_test
            self.q_lo, self.q_hi = [float(v) for v in np.percentile(err, [10, 90])]

        # Tabel prediksi lengkap
        pred_df = pd.concat([
            pd.DataFrame({"Split": "Training", "Actual_Price": y_train.values, "Predicted_Price": pred_train}, index=X_train.index),
            pd.DataFrame({"Split": "Testing", "Actual_Price": y_test.values, "Predicted_Price": pred_test}, index=X_test.index),
        ]).sort_index()
        pred_df["Error"] = pred_df["Actual_Price"] - pred_df["Predicted_Price"]
        pred_df["Abs_Error"] = pred_df["Error"].abs()
        pred_df["APE_%"] = pred_df["Abs_Error"] / pred_df["Actual_Price"] * 100

        meta_cols = [c for c in ["title", "city", "district", "certificate", "furnishing"] if c in df]
        pred_df = pd.concat([df[meta_cols], X[self.fitur_num], pred_df], axis=1)
        pred_df["Price_Billion"] = pred_df["Actual_Price"] / 1e9
        pred_df["Predicted_Billion"] = pred_df["Predicted_Price"] / 1e9
        pred_df.round(2).to_csv(os.path.join(self.out_dir, "04_predictions.csv"), index=False)
        pred_df.round(2).to_csv(os.path.join(self.out_dir, "12_dashboard_house.csv"), index=False)
        self.pred_df = pred_df

        # Agregasi per kota
        per_kota = (
            df.groupby("city")
            .agg(
                Jumlah=("price_in_rp", "size"),
                Median_Harga=("price_in_rp", "median"),
                Rata2_Harga=("price_in_rp", "mean"),
                Q1_Harga=("price_in_rp", lambda s: s.quantile(0.25)),
                Q3_Harga=("price_in_rp", lambda s: s.quantile(0.75)),
                Min_Harga=("price_in_rp", "min"),
                Max_Harga=("price_in_rp", "max"),
                Median_Luas_Bangunan=("building_size_m2", "median"),
                Median_Luas_Tanah=("land_size_m2", "median"),
            )
            .reset_index()
            .sort_values("Median_Harga", ascending=False)
        )
        # Tambahkan MAPE testing per kota
        t_only = pred_df[pred_df["Split"] == "Testing"]
        mape_kota = t_only.groupby("city")["APE_%"].mean().to_dict()
        per_kota["MAPE_Testing_%"] = per_kota["city"].map(lambda c: round(float(mape_kota.get(c, 0)), 2))
        per_kota.to_csv(os.path.join(self.out_dir, "08_price_by_city.csv"), index=False)
        self.per_kota = per_kota

        # Diagnostik residual (training)
        y_fit = np.log(y_train) if self.uses_log else y_train
        fitted = self.best_model.predict(X_train)
        resid = y_fit - fitted
        self.y_fit = y_fit
        self.fitted = fitted
        self.resid = resid

        osm, osr = stats.probplot(resid, dist="norm", fit=False)
        self.qq_theoretical = osm
        self.qq_ordered = osr
        slope, intercept, _ = stats.probplot(resid, dist="norm", fit=True)[1]
        self.qq_line = {"slope": float(slope), "intercept": float(intercept)}

        self.diag_stats = {
            "skewness_resid": round(float(stats.skew(resid)), 3),
            "kurtosis_resid": round(float(stats.kurtosis(resid)), 3),
            "corr_abs_resid_fitted": round(float(np.corrcoef(np.abs(resid), fitted)[0, 1]), 3),
            "skewness_price": round(float(df["price_in_rp"].skew()), 3),
            "skewness_log_price": round(float(np.log(df["price_in_rp"]).skew()), 3),
        }

        # Koefisien, Beta terstandar, VIF, p-value
        pre = self.best_model.named_steps["pre"]
        reg = self.best_model.named_steps["reg"]
        nama_fitur = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        Xt_train = pd.DataFrame(pre.transform(X_train), columns=nama_fitur)

        koef = pd.DataFrame({"Fitur": nama_fitur, "Koefisien": reg.coef_})
        sd_y = np.std(y_fit, ddof=1)
        koef["Beta_Terstandar"] = reg.coef_ * Xt_train.std(ddof=1).values / sd_y
        if self.uses_log:
            koef["Pengaruh_Harga_%"] = (np.exp(reg.coef_) - 1) * 100
        koef["Arah"] = np.where(koef["Koefisien"] >= 0, "Positif", "Negatif")
        koef["Pengaruh_Absolut"] = koef["Beta_Terstandar"].abs()

        self.ols_summary = {}
        try:
            import statsmodels.api as sm
            from statsmodels.stats.outliers_influence import variance_inflation_factor

            Xc = sm.add_constant(Xt_train.astype(float), has_constant="add")
            ols = sm.OLS(np.asarray(y_fit, dtype=float), Xc).fit()
            koef["p_value"] = koef["Fitur"].map(ols.pvalues)
            koef["VIF"] = koef["Fitur"].map({
                c: float(variance_inflation_factor(Xc.values, i))
                for i, c in enumerate(Xc.columns) if c != "const"
            })
            self.ols_summary = {
                "r2_train": round(float(ols.rsquared), 4),
                "adj_r2_train": round(float(ols.rsquared_adj), 4),
                "f_pvalue": float(ols.f_pvalue),
            }
        except Exception:
            koef["p_value"] = np.nan
            koef["VIF"] = np.nan

        koef = koef.sort_values("Pengaruh_Absolut", ascending=False).reset_index(drop=True)
        koef.round(4).to_csv(os.path.join(self.out_dir, "06_coefficients.csv"), index=False)
        self.koef = koef
        self.nama_fitur = nama_fitur
        self.intercept = float(reg.intercept_)
        self.coefs = reg.coef_

    def get_overview(self) -> dict:
        t = self.pred_df[self.pred_df["Split"] == "Testing"]
        r2_te = float(r2_score(self.y_test, self.pred_test))
        mae_te = float(mean_absolute_error(self.y_test, self.pred_test))
        rmse_te = float(np.sqrt(mean_squared_error(self.y_test, self.pred_test)))
        mape_te = float(np.mean(np.abs((self.y_test - self.pred_test) / self.y_test)) * 100)

        return {
            "kpis": {
                "raw_rows": self.raw_shape[0],
                "clean_rows": self.clean_shape[0],
                "train_rows": int(len(self.X_train)),
                "test_rows": int(len(self.X_test)),
                "best_model": self.best_name,
                "uses_log": self.uses_log,
                "r2_testing": round(r2_te, 4),
                "mae_testing": round(mae_te, 0),
                "mae_testing_fmt": format_rp(mae_te),
                "rmse_testing": round(rmse_te, 0),
                "rmse_testing_fmt": format_rp(rmse_te),
                "mape_testing": round(mape_te, 2),
                "median_price": round(float(self.df["price_in_rp"].median()), 0),
                "median_price_fmt": format_rp(self.df["price_in_rp"].median()),
                "mean_price": round(float(self.df["price_in_rp"].mean()), 0),
                "mean_price_fmt": format_rp(self.df["price_in_rp"].mean()),
            },
            "cleaning_log": self.cleaning_log.to_dict(orient="records"),
            "per_kota": self.per_kota.round(2).to_dict(orient="records"),
            "options": {
                "categorical": self.kat_options,
                "numerical": self.num_ranges,
                "defaults": {**self.num_medians, **self.kat_modes},
            },
        }

    def get_powerbi_view(
        self,
        city: str = "",
        split: str = "",
        certificate: str = "",
        furnishing: str = "",
        min_building: float | None = None,
        max_building: float | None = None,
    ) -> dict:
        d = self.pred_df.copy()
        if city and city != "Semua":
            d = d[d["city"] == city]
        if split and split != "Semua":
            d = d[d["Split"] == split]
        if certificate and certificate != "Semua" and "certificate" in d:
            d = d[d["certificate"] == certificate]
        if furnishing and furnishing != "Semua" and "furnishing" in d:
            d = d[d["furnishing"] == furnishing]
        if min_building is not None:
            d = d[d["building_size_m2"] >= min_building]
        if max_building is not None:
            d = d[d["building_size_m2"] <= max_building]

        global_median = float(self.pred_df["Actual_Price"].median())
        n = int(len(d))

        if n == 0:
            return {
                "empty": True,
                "kpis": {
                    "total_units": 0,
                    "share_pct": 0.0,
                    "median_price_fmt": "-",
                    "mean_price_fmt": "-",
                    "delta_vs_global_pct": 0.0,
                    "price_per_m2_fmt": "-",
                    "r2": 0.0,
                    "mae_fmt": "-",
                    "mape": 0.0,
                },
                "by_city": [],
                "by_certificate": [],
                "by_bedrooms": [],
                "scatter": [],
                "top_factors": [],
            }

        med_p = float(d["Actual_Price"].median())
        mean_p = float(d["Actual_Price"].mean())
        delta_pct = ((med_p - global_median) / global_median) * 100 if global_median > 0 else 0.0
        avg_pm2 = float((d["Actual_Price"] / d["building_size_m2"].clip(lower=1)).median())
        mae_val = float(mean_absolute_error(d["Actual_Price"], d["Predicted_Price"]))
        mape_val = float(d["APE_%"].mean())
        r2_val = float(r2_score(d["Actual_Price"], d["Predicted_Price"])) if n >= 2 and d["Actual_Price"].nunique() > 1 else 0.0

        by_city_df = (
            d.groupby("city")
            .agg(
                Jumlah=("Actual_Price", "size"),
                Median_Harga=("Actual_Price", "median"),
                Rata2_Harga=("Actual_Price", "mean"),
                Median_LB=("building_size_m2", "median"),
                MAPE=("APE_%", "mean"),
            )
            .reset_index()
            .sort_values("Median_Harga", ascending=False)
        )
        max_city_med = float(by_city_df["Median_Harga"].max()) if not by_city_df.empty else 1.0
        by_city_df["Share_%"] = (by_city_df["Jumlah"] / n * 100).round(1)
        by_city_df["Bar_%"] = (by_city_df["Median_Harga"] / max_city_med * 100).round(1)
        by_city_df["Median_Fmt"] = by_city_df["Median_Harga"].map(format_rp)

        by_cert = []
        if "certificate" in d:
            cert_df = (
                d.groupby("certificate")
                .agg(Jumlah=("Actual_Price", "size"), Median_Harga=("Actual_Price", "median"))
                .reset_index()
                .sort_values("Jumlah", ascending=False)
            )
            by_cert = cert_df.round(2).to_dict(orient="records")

        by_bed = []
        if "bedrooms" in d:
            bed_s = d.dropna(subset=["bedrooms"]).copy()
            bed_s["bed_grp"] = bed_s["bedrooms"].clip(upper=6).astype(int)
            bed_df = (
                bed_s.groupby("bed_grp")
                .agg(Jumlah=("Actual_Price", "size"), Median_Harga=("Actual_Price", "median"))
                .reset_index()
                .sort_values("bed_grp")
            )
            bed_df["label"] = bed_df["bed_grp"].map(lambda v: f"{v}+ KT" if v == 6 else f"{v} KT")
            by_bed = bed_df.round(2).to_dict(orient="records")

        samp = d.sample(n=min(350, n), random_state=RANDOM_STATE)
        scatter = [
            {
                "x": round(float(r["Actual_Price"]) / 1e9, 3),
                "y": round(float(r["Predicted_Price"]) / 1e9, 3),
                "city": str(r["city"]),
                "split": str(r["Split"]),
            }
            for _, r in samp.iterrows()
        ]

        top_factors = (
            self.koef.head(8)[["Fitur", "Beta_Terstandar", "Arah"]]
            .round(4)
            .to_dict(orient="records")
        )

        return {
            "empty": False,
            "kpis": {
                "total_units": n,
                "share_pct": round(n / len(self.pred_df) * 100, 1),
                "median_price_fmt": format_rp(med_p),
                "mean_price_fmt": format_rp(mean_p),
                "delta_vs_global_pct": round(delta_pct, 1),
                "price_per_m2_fmt": format_rp(avg_pm2),
                "r2": round(r2_val, 4),
                "mae_fmt": format_rp(mae_val),
                "mape": round(mape_val, 2),
            },
            "by_city": by_city_df.round(2).to_dict(orient="records"),
            "by_certificate": by_cert,
            "by_bedrooms": by_bed,
            "scatter": scatter,
            "top_factors": top_factors,
        }

    def get_eda(self) -> dict:
        prices_b = (self.df["price_in_rp"] / 1e9).values
        log_prices = np.log(self.df["price_in_rp"]).values

        h1_counts, h1_edges = np.histogram(prices_b, bins=30)
        h2_counts, h2_edges = np.histogram(log_prices, bins=30)

        # Sample scatter max 500 titik agar ringan & responsif di browser
        sample_df = self.df.sample(n=min(500, len(self.df)), random_state=RANDOM_STATE)
        scatter_land = [
            {"x": float(r["land_size_m2"]), "y": round(float(r["price_in_rp"]) / 1e9, 3), "city": str(r["city"])}
            for _, r in sample_df.iterrows()
        ]
        scatter_building = [
            {"x": float(r["building_size_m2"]), "y": round(float(r["price_in_rp"]) / 1e9, 3), "city": str(r["city"])}
            for _, r in sample_df.iterrows()
        ]

        corr_cols = [c for c in ["price_in_rp"] + self.fitur_num if c in self.df]
        corr_mat = self.df[corr_cols].corr().round(3)

        return {
            "hist_price": {
                "labels": [f"{h1_edges[i]:.1f}-{h1_edges[i+1]:.1f}" for i in range(len(h1_counts))],
                "counts": h1_counts.tolist(),
                "skewness": self.diag_stats["skewness_price"],
            },
            "hist_log_price": {
                "labels": [f"{h2_edges[i]:.2f}" for i in range(len(h2_counts))],
                "counts": h2_counts.tolist(),
                "skewness": self.diag_stats["skewness_log_price"],
            },
            "per_kota": self.per_kota.round(2).to_dict(orient="records"),
            "scatter_land": scatter_land,
            "scatter_building": scatter_building,
            "corr_land": round(float(self.df["land_size_m2"].corr(self.df["price_in_rp"])), 3),
            "corr_building": round(float(self.df["building_size_m2"].corr(self.df["price_in_rp"])), 3),
            "correlation": {
                "labels": corr_cols,
                "matrix": corr_mat.values.tolist(),
            },
        }

    def get_model_details(self) -> dict:
        t = self.pred_df[self.pred_df["Split"] == "Testing"]
        t_sample = t.sample(n=min(450, len(t)), random_state=RANDOM_STATE)

        actual_vs_pred = [
            {
                "x": round(float(r["Actual_Price"]) / 1e9, 3),
                "y": round(float(r["Predicted_Price"]) / 1e9, 3),
                "city": str(r["city"]),
                "ape": round(float(r["APE_%"]), 1),
            }
            for _, r in t_sample.iterrows()
        ]

        res_b = (t["Error"] / 1e9).values
        res_counts, res_edges = np.histogram(res_b, bins=30)

        # Diagnostik training sample
        idx_sample = np.random.RandomState(RANDOM_STATE).choice(len(self.fitted), size=min(450, len(self.fitted)), replace=False)
        resid_vs_fitted = [
            {"x": round(float(self.fitted[i]), 3), "y": round(float(self.resid.iloc[i]), 3)}
            for i in idx_sample
        ]
        qq_step = max(1, len(self.qq_theoretical) // 250)
        qq_points = [
            {"x": round(float(self.qq_theoretical[i]), 3), "y": round(float(self.qq_ordered[i]), 3)}
            for i in range(0, len(self.qq_theoretical), qq_step)
        ]

        koef_records = self.koef.replace({np.nan: None}).round(4).to_dict(orient="records")

        return {
            "evaluasi": self.evaluasi.round(4).to_dict(orient="records"),
            "cv": {
                "model_A_mean": round(float(self.cv_A.mean()), 4),
                "model_A_std": round(float(self.cv_A.std()), 4),
                "model_B_mean": round(float(self.cv_B.mean()), 4),
                "model_B_std": round(float(self.cv_B.std()), 4),
            },
            "ols_summary": self.ols_summary,
            "intercept": round(self.intercept, 4),
            "best_name": self.best_name,
            "uses_log": self.uses_log,
            "actual_vs_pred": actual_vs_pred,
            "residual_hist": {
                "labels": [f"{res_edges[i]:.2f}" for i in range(len(res_counts))],
                "counts": res_counts.tolist(),
                "bias_fmt": format_rp(t["Error"].mean()),
            },
            "diagnostics": {
                **self.diag_stats,
                "resid_vs_fitted": resid_vs_fitted,
                "qq_points": qq_points,
                "qq_line": self.qq_line,
            },
            "coefficients": koef_records,
        }

    def predict(self, payload: dict) -> dict:
        baris = {**self.num_medians, **self.kat_modes}
        for c in self.fitur_num:
            if c in payload and payload[c] is not None and payload[c] != "":
                baris[c] = float(payload[c])
        for c in self.fitur_kat:
            if c in payload and payload[c]:
                baris[c] = str(payload[c])

        row = pd.DataFrame([baris])[self.fitur_num + self.fitur_kat]
        raw_pred = float(self.best_model.predict(row)[0])
        price = float(np.exp(raw_pred)) if self.uses_log else raw_pred

        if self.uses_log:
            lo, hi = price * self.q_lo, price * self.q_hi
        else:
            lo, hi = max(price + self.q_lo, 0.0), price + self.q_hi

        # Kontribusi fitur (breakdown linear)
        pre = self.best_model.named_steps["pre"]
        xt = pre.transform(row)[0]
        contribs = []
        for fname, xval, coef in zip(self.nama_fitur, xt, self.coefs):
            if abs(xval) > 1e-9:
                contribs.append({
                    "fitur": fname,
                    "nilai_input": round(float(xval), 2),
                    "koefisien": round(float(coef), 5),
                    "kontribusi_log_atau_rp": round(float(xval * coef), 4),
                    "pengaruh_persen": round(float((np.exp(xval * coef) - 1) * 100), 2) if self.uses_log else None,
                })
        contribs.sort(key=lambda d: abs(d["kontribusi_log_atau_rp"]), reverse=True)

        # Bandingkan dengan median kota
        city_val = baris.get("city", "")
        city_row = self.per_kota[self.per_kota["city"] == city_val]
        city_median = float(city_row["Median_Harga"].iloc[0]) if not city_row.empty else float(self.df["price_in_rp"].median())
        diff_pct = ((price - city_median) / city_median) * 100 if city_median > 0 else 0.0

        # Harga per m2 bangunan & tanah
        b_size = max(float(baris.get("building_size_m2", 1)), 1.0)
        l_size = max(float(baris.get("land_size_m2", 1)), 1.0)

        # Simulasi What-If: variasi luas bangunan
        b_min = max(30.0, self.num_ranges["building_size_m2"]["min"])
        b_max = self.num_ranges["building_size_m2"]["max"]
        b_grid = np.linspace(b_min, b_max, 12)
        whatif_building = []
        for b_val in b_grid:
            sim_row = row.copy()
            sim_row["building_size_m2"] = float(b_val)
            sp = float(self.best_model.predict(sim_row)[0])
            sp = float(np.exp(sp)) if self.uses_log else sp
            whatif_building.append({"size": round(float(b_val), 0), "price_billion": round(sp / 1e9, 3)})

        return {
            "predicted_price": round(price, 0),
            "predicted_fmt": format_rp(price),
            "low_price": round(lo, 0),
            "low_fmt": format_rp(lo),
            "high_price": round(hi, 0),
            "high_fmt": format_rp(hi),
            "price_per_m2_building_fmt": format_rp(price / b_size),
            "price_per_m2_land_fmt": format_rp(price / l_size),
            "city": city_val,
            "city_median": round(city_median, 0),
            "city_median_fmt": format_rp(city_median),
            "diff_vs_city_median_%": round(diff_pct, 1),
            "intercept": round(self.intercept, 4),
            "contributions": contribs,
            "whatif_building": whatif_building,
            "used_inputs": baris,
        }

    def get_houses(
        self,
        city: str = "",
        split: str = "",
        search: str = "",
        sort_by: str = "Actual_Price",
        sort_dir: str = "desc",
        page: int = 1,
        per_page: int = 15,
    ) -> dict:
        d = self.pred_df.copy()
        if city and city != "Semua":
            d = d[d["city"] == city]
        if split and split != "Semua":
            d = d[d["Split"] == split]
        if search:
            q = search.lower()
            mask = d["city"].astype(str).str.lower().str.contains(q)
            if "district" in d:
                mask = mask | d["district"].astype(str).str.lower().str.contains(q)
            if "title" in d:
                mask = mask | d["title"].astype(str).str.lower().str.contains(q)
            d = d[mask]

        allowed_sorts = {"Actual_Price", "Predicted_Price", "APE_%", "land_size_m2", "building_size_m2", "bedrooms"}
        if sort_by in allowed_sorts:
            d = d.sort_values(sort_by, ascending=(sort_dir == "asc"))

        total = int(len(d))
        total_pages = max(1, (total + per_page - 1) // per_page)
        page = max(1, min(page, total_pages))
        start = (page - 1) * per_page
        chunk = d.iloc[start:start + per_page].replace({np.nan: None})

        rows = []
        for _, r in chunk.iterrows():
            rows.append({
                "title": r.get("title") or "-",
                "city": r.get("city") or "-",
                "district": r.get("district") or "-",
                "land_size_m2": r.get("land_size_m2"),
                "building_size_m2": r.get("building_size_m2"),
                "bedrooms": r.get("bedrooms"),
                "bathrooms": r.get("bathrooms"),
                "floors": r.get("floors"),
                "certificate": r.get("certificate") or "-",
                "furnishing": r.get("furnishing") or "-",
                "split": r.get("Split"),
                "actual_price": round(float(r["Actual_Price"]), 0),
                "actual_fmt": format_rp(r["Actual_Price"]),
                "predicted_price": round(float(r["Predicted_Price"]), 0),
                "predicted_fmt": format_rp(r["Predicted_Price"]),
                "ape_%": round(float(r["APE_%"]), 1),
            })

        return {
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "rows": rows,
        }
