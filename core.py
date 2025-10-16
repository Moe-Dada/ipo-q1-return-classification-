
from __future__ import annotations

from typing import Any, Dict, List, Optional

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from pandas.api import types as ptypes
import numpy as np
import random
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    balanced_accuracy_score,
    average_precision_score,
    log_loss,
)
import seaborn as sns

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.optim as optim  # type: ignore
    from torch.utils.data import TensorDataset, DataLoader  # type: ignore
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch optional
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    optim = None  # type: ignore
    TensorDataset = None  # type: ignore
    DataLoader = None  # type: ignore


def _display(obj: Any) -> None:
    """Safely display objects in notebooks; fall back to print in scripts."""
    try:
        from IPython.display import display as _ip_display  # type: ignore

        _ip_display(obj)
    except Exception:
        # Fallback: basic print for non-notebook environments
        try:
            print(obj)
        except Exception:
            pass


class EDA:
    def __init__(self, df):
        self.df = df

    def missing_values_rate(self):
        df_isna_rate = self.df.isna().mean().sort_values(ascending=False)
        _display(df_isna_rate.to_frame("missing_rate"))
        return df_isna_rate
    def missing_values_sum(self):
        df_isna_sum = self.df.isna().sum().sort_values(ascending=False)
        _display(df_isna_sum.to_frame("missing_sum"))
        return df_isna_sum
    def describe(self):
        _display(self.df.describe(include="all").T)
        return self.df.describe(include="all").T
    def info(self):
        return self.df.info()
    
    # ---------- Preprocessing (ColumnTransformer) ----------
    def _default_feature_lists(
        self,
        *,
        categorical_features: Optional[List[str]] = None,
        numeric_features: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Infer default categorical and numeric feature lists from the DataFrame.

        - Categorical default: object and boolean dtypes.
        - Numeric default: all numeric dtypes not in categorical list.
        Users can override by passing explicit lists.
        """
        import numpy as np  # local import to avoid hard dependency if unused

        if categorical_features is None:
            cat_cols = self.df.select_dtypes(include=["object", "bool"]).columns.tolist()
        else:
            cat_cols = list(categorical_features)

        if numeric_features is None:
            num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            # ensure no overlap
            num_cols = [c for c in num_cols if c not in cat_cols]
        else:
            num_cols = list(numeric_features)

        return {"categorical": cat_cols, "numeric": num_cols}

    def build_preprocess(
        self,
        *,
        categorical_features: Optional[List[str]] = None,
        numeric_features: Optional[List[str]] = None,
    ) -> ColumnTransformer:
        """Create a ColumnTransformer with the notebook's pipelines.

        Numeric features : SimpleImputer(strategy="median") then StandardScaler().
        Categorical features : SimpleImputer(strategy="most_frequent") then OneHotEncoder(handle_unknown="ignore").

        Returns the configured ColumnTransformer. Feature lists can be inferred
        from dtypes by default or overridden by arguments.
        """
        cols = self._default_feature_lists(
            categorical_features=categorical_features,
            numeric_features=numeric_features,
        )

        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        preprocess = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, cols["numeric"]),
                ("cat", categorical_transformer, cols["categorical"]),
            ]
        )

        # Store for convenience and display a compact summary
        self.preprocess_ = preprocess
        _display(pd.DataFrame({
            "numeric_features": [", ".join(cols["numeric"])],
            "categorical_features": [", ".join(cols["categorical"])],
        }))
        return preprocess

    # ---------- 3) Univariate Analysis ----------
    def univariate_analysis(
        self,
        *,
        numeric_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        percentiles: Optional[List[float]] = None,
        bins: int = 30,
        save_dir: Optional[str] = None,
        top_k_categories: int = 15,
    ) -> Dict[str, Any]:
        """Univariate distributions and summaries for numeric and categorical columns.

        - Numeric: describe (with percentiles), skewness, kurtosis, hist+density and boxplots.
        - Categorical: frequency and proportion tables; bar plots for top categories.
        Figures saved to save_dir if provided (defaults to outputs/figures).
        """
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        cols = self._default_feature_lists(
            categorical_features=categorical_features,
            numeric_features=numeric_features,
        )
        num_cols = cols["numeric"]
        cat_cols = cols["categorical"]

        # Numeric descriptive statistics
        pct = percentiles or [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
        desc = self.df[num_cols].describe(percentiles=pct, include="all").T if num_cols else pd.DataFrame()
        if not desc.empty:
            desc["skew"] = self.df[num_cols].skew(numeric_only=True)
            desc["kurtosis"] = self.df[num_cols].kurt(numeric_only=True)
            _display(desc)

        # Numeric plots
        for col in num_cols:
            s = self.df[col].dropna()
            if s.empty:
                continue
            # Histogram + density
            try:
                plt.figure()
                s.plot(kind="hist", bins=bins, density=True, alpha=0.6, label="hist")
                try:
                    import seaborn as sns  # optional

                    sns.kdeplot(s, label="density")
                except Exception:
                    pass
                plt.title(f"Distribution: {col}")
                plt.xlabel(col)
                plt.ylabel("Density")
                plt.legend()
                plt.tight_layout()
                plt.savefig(save_path / f"univariate_hist_{col}.png")
                plt.close()
            except Exception:
                pass

            # Boxplot
            try:
                plt.figure()
                plt.boxplot(s, vert=True, labels=[col])
                plt.title(f"Boxplot: {col}")
                plt.tight_layout()
                plt.savefig(save_path / f"univariate_box_{col}.png")
                plt.close()
            except Exception:
                pass

        # Categorical frequencies
        cat_tables: Dict[str, pd.DataFrame] = {}
        for col in cat_cols:
            vc = self.df[col].value_counts(dropna=False)
            total = int(vc.sum())
            tbl = pd.DataFrame({
                "count": vc,
                "proportion": (vc / max(total, 1)).round(4),
            })
            cat_tables[col] = tbl
        if cat_tables:
            # Display a combined preview (top_k per column)
            for col, tbl in cat_tables.items():
                _display(tbl.head(top_k_categories))

        # Categorical bar plots for top categories
        for col in cat_cols:
            try:
                vc = self.df[col].value_counts(dropna=False).head(top_k_categories)
                plt.figure(figsize=(6, 3.5))
                vc.plot(kind="bar")
                plt.title(f"Top {top_k_categories} Categories: {col}")
                plt.ylabel("Count")
                plt.tight_layout()
                plt.savefig(save_path / f"univariate_bar_{col}.png")
                plt.close()
            except Exception:
                pass

        return {"numeric_describe": desc, "categorical_tables": cat_tables}

    # ---------- Helper: Distribution diagnostics (skew, tails, modes, outliers) ----------
    def distribution_diagnostics(
        self,
        *,
        numeric_features: Optional[List[str]] = None,
        target: Optional[str] = None,
        skew_threshold: float = 1.0,
        tail_kurtosis_threshold: float = 1.0,
        bimodality_threshold: float = 0.555,
        outlier_iqr_k: float = 1.5,
        min_non_na: int = 10,
        save_dir: Optional[str] = None,
        export_csv: bool = False,
        importance_model: str = "random_forest",
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Diagnose numeric feature distributions and flag issues.

        Flags produced per column:
        - skewed: abs(skew) >= skew_threshold
        - heavy_tailed: excess kurtosis (Fisher) >= tail_kurtosis_threshold
        - bimodal: Pearson bimodality coefficient > bimodality_threshold
          where BC = (skew^2 + 1) / (kurtosis_fisher + 3)
        - has_outliers: IQR rule (|value outside [Q1 - k*IQR, Q3 + k*IQR]|)

        Returns a dict with:
        - summary: DataFrame with metrics and flags per numeric column
        - skewed, heavy_tailed, bimodal: lists of columns flagged
        - outliers: DataFrame with outlier counts/rates
        """
        # Determine numeric columns
        if numeric_features is None:
            num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        else:
            num_cols = list(numeric_features)
        if not num_cols:
            return {"summary": pd.DataFrame(), "skewed": [], "heavy_tailed": [], "bimodal": [], "outliers": pd.DataFrame()}

        rows: List[Dict[str, Any]] = []
        for col in num_cols:
            s = self.df[col].dropna()
            n = int(s.shape[0])
            if n < min_non_na:
                # Still record minimal info
                rows.append({
                    "column": col,
                    "n": n,
                    "skew": np.nan,
                    "kurtosis_excess": np.nan,
                    "pearson_kurtosis": np.nan,
                    "bimodality_coef": np.nan,
                    "q1": np.nan,
                    "q3": np.nan,
                    "iqr": np.nan,
                    "lower_whisker": np.nan,
                    "upper_whisker": np.nan,
                    "outlier_count": 0,
                    "outlier_rate": 0.0,
                    "skewed": False,
                    "heavy_tailed": False,
                    "bimodal": False,
                    "has_outliers": False,
                })
                continue

            skew = float(s.skew())
            kurt_excess = float(s.kurt())  # Fisher (normal==0)
            pearson_kurt = kurt_excess + 3.0  # Pearson (normal==3)
            # Bimodality coefficient (higher suggests bimodality/multimodality)
            bc = (skew ** 2 + 1.0) / pearson_kurt if pearson_kurt > 0 else np.nan

            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            if np.isfinite(iqr) and iqr > 0:
                lower = q1 - outlier_iqr_k * iqr
                upper = q3 + outlier_iqr_k * iqr
                out_mask = (s < lower) | (s > upper)
                out_count = int(out_mask.sum())
            else:
                lower, upper, out_count = np.nan, np.nan, 0
            out_rate = float(out_count / n) if n > 0 else 0.0

            rows.append({
                "column": col,
                "n": n,
                "skew": skew,
                "kurtosis_excess": kurt_excess,
                "pearson_kurtosis": pearson_kurt,
                "bimodality_coef": float(bc) if np.isfinite(bc) else np.nan,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_whisker": lower,
                "upper_whisker": upper,
                "outlier_count": out_count,
                "outlier_rate": out_rate,
                "skewed": bool(abs(skew) >= skew_threshold if np.isfinite(skew) else False),
                "heavy_tailed": bool(kurt_excess >= tail_kurtosis_threshold if np.isfinite(kurt_excess) else False),
                "bimodal": bool(bc > bimodality_threshold if np.isfinite(bc) else False),
                "has_outliers": bool(out_count > 0),
            })

        summary = pd.DataFrame(rows).set_index("column").sort_index()

        # Collect flagged variable lists
        skewed_cols = summary.index[summary["skewed"]].tolist()
        heavy_cols = summary.index[summary["heavy_tailed"]].tolist()
        bimodal_cols = summary.index[summary["bimodal"]].tolist()
        outlier_df = summary.loc[summary["has_outliers"], ["n", "outlier_count", "outlier_rate", "lower_whisker", "upper_whisker"]].copy()

        # Display compact previews
        try:
            if not summary.empty:
                _display(summary[["skew", "kurtosis_excess", "bimodality_coef", "outlier_rate", "skewed", "heavy_tailed", "bimodal"]])
            if skewed_cols:
                _display(pd.DataFrame({"skewed_cols": skewed_cols}))
            if heavy_cols:
                _display(pd.DataFrame({"heavy_tailed_cols": heavy_cols}))
            if bimodal_cols:
                _display(pd.DataFrame({"bimodal_cols": bimodal_cols}))
            if not outlier_df.empty:
                _display(outlier_df.sort_values("outlier_rate", ascending=False))
        except Exception:
            pass

        # Optional export
        if export_csv:
            save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
            save_path.mkdir(parents=True, exist_ok=True)
            try:
                summary.to_csv(save_path / "distribution_diagnostics.csv")
            except Exception:
                pass

        # ---------- Quick feature importance checks ----------
        importance: Dict[str, Any] = {}
        task_type: Optional[str] = None
        if target and target in self.df.columns and len(self.df[target].dropna().unique()) > 1:
            try:
                X = self.df[num_cols]
                y = self.df[target]
                data = pd.concat([X, y], axis=1).dropna()
                if not data.empty:
                    Xn = data[num_cols]
                    yn = data[target]

                    # Determine task type
                    if pd.api.types.is_bool_dtype(yn) or pd.api.types.is_object_dtype(yn) or yn.nunique() <= 10:
                        task_type = "classification"
                    elif pd.api.types.is_numeric_dtype(yn):
                        task_type = "regression"
                    else:
                        task_type = "classification"

                    # Correlation (only if target numeric)
                    if pd.api.types.is_numeric_dtype(yn):
                        try:
                            corr_series = Xn.corrwith(yn)
                            importance["correlation"] = corr_series.sort_values(key=lambda s: s.abs(), ascending=False)
                            _display(importance["correlation"].head(15).to_frame("corr_with_target"))
                        except Exception:
                            pass

                    # Mutual Information
                    try:
                        imputer = SimpleImputer(strategy="median")
                        X_imp = imputer.fit_transform(Xn)
                        if task_type == "classification":
                            mi = mutual_info_classif(X_imp, yn, random_state=random_state)
                        else:
                            mi = mutual_info_regression(X_imp, yn, random_state=random_state)
                        mi_series = pd.Series(mi, index=num_cols).sort_values(ascending=False)
                        importance["mutual_information"] = mi_series
                        _display(mi_series.head(15).to_frame("mutual_information"))
                    except Exception:
                        pass

                    # Simple model-based importance (Random Forest)
                    if importance_model == "random_forest":
                        try:
                            imputer = SimpleImputer(strategy="median")
                            X_imp = imputer.fit_transform(Xn)
                            if task_type == "classification":
                                model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
                            else:
                                model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
                            model.fit(X_imp, yn)
                            imp = pd.Series(getattr(model, "feature_importances_", np.zeros(len(num_cols))), index=num_cols).sort_values(ascending=False)
                            importance["model_importance"] = imp
                            _display(imp.head(15).to_frame("rf_importance"))
                        except Exception:
                            pass
            except Exception:
                pass

        return {
            "summary": summary,
            "skewed": skewed_cols,
            "heavy_tailed": heavy_cols,
            "bimodal": bimodal_cols,
            "outliers": outlier_df,
            "importance": importance,
            "task_type": task_type,
        }

    # ---------- Helper plots for diagnostics ----------
    def plot_top_skewed_histograms(
        self,
        *,
        diag: Optional[Dict[str, Any]] = None,
        top_k: int = 6,
        bins: int = 30,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> List[str]:
        """Plot histograms for the top-k most skewed numeric columns.

        Returns the list of columns plotted.
        """
        if diag is None:
            diag = self.distribution_diagnostics()
        summary = diag.get("summary") if isinstance(diag, dict) else None
        if summary is None or summary.empty or "skew" not in summary.columns:
            return []

        # Select top-k by absolute skew
        ordered = summary["skew"].abs().sort_values(ascending=False).dropna()
        cols = [c for c in ordered.index.tolist() if c in self.df.columns][:top_k]
        if not cols:
            return []

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        # Determine subplot grid
        import math

        k = len(cols)
        ncols = 2 if k > 1 else 1
        nrows = math.ceil(k / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.5 * nrows))
        axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for i, col in enumerate(cols):
            ax = axes_list[i]
            try:
                s = self.df[col].dropna()
                if s.empty:
                    ax.set_visible(False)
                    continue
                ax.hist(s, bins=bins, color="#4472c4", alpha=0.8)
                ax.set_title(f"Histogram: {col}")
            except Exception:
                ax.set_visible(False)
        # Hide any extra axes
        for j in range(len(cols), len(axes_list)):
            axes_list[j].set_visible(False)
        plt.tight_layout()
        out_file = save_path / "top_skewed_histograms.png"
        try:
            fig.savefig(out_file)
            if show:
                plt.show()
        except Exception:
            pass
        plt.close(fig)
        return cols

    def plot_feature_importances(
        self,
        *,
        diag: Optional[Dict[str, Any]] = None,
        source: str = "model_importance",
        top_k: int = 12,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Optional[pd.Series]:
        """Plot a horizontal bar chart for top-k feature importances.

        Attempts to use the requested source; falls back to available ones.
        Returns the Series of top-k importances that were plotted.
        """
        if diag is None:
            diag = self.distribution_diagnostics(target="q1_return")
        if not isinstance(diag, dict):
            return None
        imp_dict = diag.get("importance", {}) or {}
        series = None
        # Try requested source first
        if isinstance(imp_dict, dict) and source in imp_dict and imp_dict[source] is not None:
            series = imp_dict[source]
        else:
            # Fallback ordering
            for key in ["model_importance", "mutual_information", "correlation"]:
                if key in imp_dict and imp_dict[key] is not None:
                    source = key
                    series = imp_dict[key]
                    break
        if series is None or not hasattr(series, "sort_values"):
            return None

        top = series.sort_values(ascending=False, key=(lambda s: s.abs() if source == "correlation" else None)).head(top_k)
        if top.empty:
            return None

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        try:
            plt.figure(figsize=(7, 0.4 * len(top) + 2))
            top_sorted = top.sort_values(ascending=True)
            plt.barh(top_sorted.index.astype(str), top_sorted.values, color="#70ad47")
            plt.title(f"Top-{len(top)} Feature Importances ({source})")
            plt.tight_layout()
            plt.savefig(save_path / f"feature_importance_{source}.png")
            if show:
                plt.show()
            plt.close()
        except Exception:
            pass
        return top

    # ---------- 4) Bivariate & Multivariate Analysis ----------
    def bivariate_multivariate_analysis(
        self,
        *,
        numeric_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        corr_method: str = "pearson",
        max_pairplots: int = 6,
        top_k_categories: int = 3,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explore relationships between variables (num-num, cat-num, cat-cat).

        - Numeric vs Numeric: correlation matrix and pairwise scatter matrix (limited).
        - Categorical vs Numeric: boxplots by category (limited to top K categories & a few numeric columns).
        - Categorical vs Categorical: crosstab heatmaps for top categories.
        """
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        cols = self._default_feature_lists(
            categorical_features=categorical_features,
            numeric_features=numeric_features,
        )
        num_cols = cols["numeric"]
        cat_cols = cols["categorical"]

        # Numeric vs Numeric - correlations
        corr = pd.DataFrame()
        if num_cols:
            corr = self.df[num_cols].corr(method=corr_method, numeric_only=True)
            _display(corr)
            # Heatmap
            try:
                plt.figure(figsize=(min(10, 0.6 * len(num_cols) + 3), min(8, 0.6 * len(num_cols) + 3)))
                try:
                    import seaborn as sns

                    sns.heatmap(corr, annot=False, cmap="coolwarm", square=False)
                except Exception:
                    plt.imshow(corr, aspect='auto', interpolation='nearest', cmap='coolwarm')
                    plt.colorbar()
                    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
                    plt.yticks(range(len(corr.index)), corr.index)
                plt.title(f"Correlation Heatmap ({corr_method})")
                plt.tight_layout()
                plt.savefig(save_path / "bivariate_corr_heatmap.png")
                plt.close()
            except Exception:
                pass

            # Pairwise scatter matrix (limited)
            try:
                from pandas.plotting import scatter_matrix

                subset = num_cols[:max_pairplots]
                if subset:
                    axarr = scatter_matrix(self.df[subset].dropna(), figsize=(8, 8), diagonal="hist")
                    plt.tight_layout()
                    plt.savefig(save_path / "bivariate_scatter_matrix.png")
                    plt.close()
            except Exception:
                pass

        # Categorical vs Numeric - boxplots by category
        for cat in cat_cols[:top_k_categories]:
            vc = self.df[cat].value_counts(dropna=True).head(top_k_categories)
            valid_cats = vc.index.tolist()
            for num in num_cols[:max_pairplots]:
                try:
                    plt.figure(figsize=(6, 3.5))
                    data = self.df[self.df[cat].isin(valid_cats)][[cat, num]].dropna()
                    if data.empty:
                        plt.close();
                        continue
                    try:
                        import seaborn as sns
                        import warnings

                        with warnings.catch_warnings():
                            warnings.filterwarnings('ignore', category=FutureWarning)
                            sns.boxplot(data=data, x=cat, y=num)
                    except Exception:
                        # fallback to pandas boxplot
                        data.boxplot(column=num, by=cat)
                        plt.title("")
                    plt.title(f"Boxplot: {num} by {cat}")
                    plt.tight_layout()
                    plt.savefig(save_path / f"bivariate_box_{num}_by_{cat}.png")
                    plt.close()
                except Exception:
                    pass

        # Categorical vs Categorical - crosstab heatmaps
        crosstabs: Dict[str, pd.DataFrame] = {}
        for i, cat_a in enumerate(cat_cols[:top_k_categories]):
            for cat_b in cat_cols[i + 1 : top_k_categories]:
                ct = pd.crosstab(self.df[cat_a], self.df[cat_b])
                crosstabs[f"{cat_a}__vs__{cat_b}"] = ct
                # Heatmap
                try:
                    plt.figure(figsize=(6, 4))
                    try:
                        import seaborn as sns

                        sns.heatmap(ct, annot=False, cmap="Blues")
                    except Exception:
                        plt.imshow(ct, aspect='auto', interpolation='nearest', cmap='Blues')
                        plt.colorbar()
                        plt.xticks(range(len(ct.columns)), ct.columns, rotation=90)
                        plt.yticks(range(len(ct.index)), ct.index)
                    plt.title(f"Crosstab: {cat_a} vs {cat_b}")
                    plt.tight_layout()
                    plt.savefig(save_path / f"bivariate_crosstab_{cat_a}_vs_{cat_b}.png")
                    plt.close()
                except Exception:
                    pass

        return {"correlation": corr, "crosstabs": crosstabs}

    # ---------- 5) Temporal & Sequential Patterns ----------
    def temporal_analysis(
        self,
        time_col: str,
        *,
        numeric_features: Optional[List[str]] = None,
        freq: Optional[str] = None,
        save_dir: Optional[str] = None,
        max_series_plots: int = 3,
    ) -> Dict[str, Any]:
        """Analyze time-based structure if a time column exists.

        - Parses and sorts by time_col.
        - Optionally resamples to `freq` (e.g., 'D', 'W', 'M') and plots aggregated series.
        - Checks for missing time gaps.
        Returns basic summaries and saves plots if `save_dir` is provided.
        """
        if time_col not in self.df.columns:
            raise KeyError(f"time_col '{time_col}' not found in DataFrame")

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        ts = self.df.copy()
        ts[time_col] = pd.to_datetime(ts[time_col], errors="coerce")
        ts = ts.dropna(subset=[time_col]).sort_values(time_col)

        # Gaps between consecutive timestamps
        diffs = ts[time_col].diff().dropna()
        gap_summary = {
            "n_gaps": int((diffs > pd.Timedelta(0)).sum()),
            "min_gap": diffs.min(),
            "median_gap": diffs.median(),
            "max_gap": diffs.max(),
        } if not diffs.empty else {"n_gaps": 0, "min_gap": None, "median_gap": None, "max_gap": None}

        # Numeric series to plot
        if numeric_features is None:
            num_cols = ts.select_dtypes(include=[np.number]).columns.tolist()
        else:
            num_cols = list(numeric_features)

        plotted_cols = num_cols[:max_series_plots]
        # Raw time series plots
        for col in plotted_cols:
            try:
                plt.figure(figsize=(7, 3))
                plt.plot(ts[time_col], ts[col])
                plt.title(f"Time Series: {col}")
                plt.xlabel(time_col)
                plt.ylabel(col)
                plt.tight_layout()
                plt.savefig(save_path / f"temporal_series_{col}.png")
                plt.close()
            except Exception:
                pass

        # Resampled trends
        resampled = pd.DataFrame()
        if freq:
            try:
                resampled = ts.set_index(time_col)[plotted_cols].resample(freq).mean()
                _display(resampled.head())
                for col in plotted_cols:
                    plt.figure(figsize=(7, 3))
                    resampled[col].plot()
                    plt.title(f"Resampled ({freq}) Mean: {col}")
                    plt.tight_layout()
                    plt.savefig(save_path / f"temporal_resampled_{freq}_{col}.png")
                    plt.close()
            except Exception:
                pass

        # Report missing time periods (based on resample index if provided)
        missing_periods = None
        if freq and not resampled.empty:
            full_idx = pd.date_range(resampled.index.min(), resampled.index.max(), freq=freq)
            missing_periods = full_idx.difference(resampled.index)

        summary = {
            "n_observations": int(len(ts)),
            "gap_summary": gap_summary,
            "resampled_shape": tuple(resampled.shape) if isinstance(resampled, pd.DataFrame) else None,
            "missing_periods_count": int(len(missing_periods)) if missing_periods is not None else None,
        }
        _display(pd.DataFrame([summary]))
        return summary
    
    # ---------- Convenience plots matching notebook guidance ----------
    def plot_univariate_numeric(
        self,
        features: Optional[List[str]] = None,
        *,
        bins: int = 30,
        figsize: tuple = (10, 8),
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> None:
        """Plot histograms for specified numeric features with common layout.

        Defaults to commonly skewed financial features.
        """
        default_feats = [
            "revenue_millions",
            "employees",
            "market_volatility_index",
            "underwriter_rank",
        ]
        cols = features or [c for c in default_feats if c in self.df.columns]
        if not cols:
            return

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        try:
            axarr = self.df[cols].hist(figsize=figsize, bins=bins)
            plt.tight_layout()
            plt.savefig(save_path / "univariate_numeric_histograms.png")
            if show:
                plt.show()
            plt.close("all")
        except Exception:
            # Fallback: individual plots
            for c in cols:
                try:
                    plt.figure()
                    self.df[c].dropna().plot(kind="hist", bins=bins)
                    plt.title(f"Histogram: {c}")
                    plt.tight_layout()
                    plt.savefig(save_path / f"hist_{c}.png")
                    if show:
                        plt.show()
                    plt.close()
                except Exception:
                    pass

    def plot_target_vs_features(
        self,
        *,
        target: str = "q1_return",
        num_for_box: str = "revenue_growth_rate",
        cat_for_group: str = "venture_backed",
        rank_col: str = "underwriter_rank",
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Dict[str, Any]:
        """Visualize target vs key features: boxplot (num vs target),
        group means (cat vs target), and success vs underwriter rank.
        Returns calculated tables for reference.
        """
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        out: Dict[str, Any] = {}

        # Boxplot num_for_box by target
        if target in self.df.columns and num_for_box in self.df.columns:
            try:
                try:
                    import seaborn as sns
                    import warnings

                    plt.figure(figsize=(6, 4))
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', category=FutureWarning)
                        sns.boxplot(x=target, y=num_for_box, data=self.df)
                except Exception:
                    plt.figure(figsize=(6, 4))
                    self.df[[target, num_for_box]].dropna().boxplot(by=target)
                    plt.title("")
                plt.title(f"{num_for_box} vs {target}")
                plt.tight_layout()
                plt.savefig(save_path / f"box_{num_for_box}_by_{target}.png")
                if show:
                    plt.show()
                plt.close()
            except Exception:
                pass

        # Group mean of target by categorical variable
        if target in self.df.columns and cat_for_group in self.df.columns:
            try:
                cat_series = self.df[cat_for_group]
                # If float due to missing, cast to Int64 or keep as category/string for grouping
                if pd.api.types.is_float_dtype(cat_series):
                    cat_series = cat_series.round().astype("Int64")
                grp = self.df.assign(_cat=cat_series).groupby("_cat")[target].mean()
                out["group_target_mean_by_cat"] = grp
                _display(grp.to_frame("mean_target"))
            except Exception:
                pass

        # Underwriter rank trend vs success rate
        if target in self.df.columns and rank_col in self.df.columns:
            try:
                trend = self.df.groupby(rank_col)[target].mean().sort_index()
                out["success_by_rank"] = trend
                plt.figure(figsize=(6, 3.5))
                trend.plot(marker="o")
                plt.title(f"Success Rate by {rank_col}")
                plt.ylabel("Positive Rate")
                plt.tight_layout()
                plt.savefig(save_path / f"success_by_{rank_col}.png")
                if show:
                    plt.show()
                plt.close()
            except Exception:
                pass

        return out

    def plot_sector_success(
        self,
        *,
        target: str = "q1_return",
        sector_col: str = "industry_sector",
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Optional[pd.Series]:
        """Bar plot of mean target by sector (sorted)."""
        if target not in self.df.columns or sector_col not in self.df.columns:
            return None
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        try:
            series = self.df.groupby(sector_col)[target].mean().sort_values(ascending=False)
            plt.figure(figsize=(7, 3.5))
            series.plot(kind="bar")
            plt.title("Positive Q1 Return Rate by Sector")
            plt.ylabel("Success Rate")
            plt.tight_layout()
            plt.savefig(save_path / "sector_success_rate.png")
            if show:
                plt.show()
            plt.close()
            return series
        except Exception:
            return None

    def plot_market_timing(
        self,
        *,
        target: str = "q1_return",
        month_col: str = "ipo_month",
        vix_col: str = "market_volatility_index",
        vix_bins: Optional[List[float]] = None,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Dict[str, Any]:
        """Seasonality and volatility success rate patterns.

        - Line of success rate by month
        - Bar of success rate by VIX bins
        """
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Any] = {}

        # Month seasonality
        if target in self.df.columns and month_col in self.df.columns:
            try:
                series = self.df.groupby(month_col)[target].mean().sort_index()
                out["success_by_month"] = series
                plt.figure(figsize=(6, 3.5))
                series.plot(kind="line", marker="o")
                plt.title("IPO Success Rate by Month")
                plt.ylabel("Positive Return Rate")
                plt.tight_layout()
                plt.savefig(save_path / "success_rate_by_month.png")
                if show:
                    plt.show()
                plt.close()
            except Exception:
                pass

        # VIX bins
        if target in self.df.columns and vix_col in self.df.columns:
            try:
                bins = vix_bins or [0, 15, 20, 25, 100]
                vix_bin = pd.cut(self.df[vix_col], bins=bins)
                series = self.df.assign(vix_bin=vix_bin).groupby("vix_bin")[target].mean()
                out["success_by_vix_bin"] = series
                plt.figure(figsize=(6, 3.5))
                series.plot(kind="bar")
                plt.title("Success Rate vs Market Volatility")
                plt.tight_layout()
                plt.savefig(save_path / "success_rate_by_vix_bin.png")
                if show:
                    plt.show()
                plt.close()
            except Exception:
                pass

        return out

    def pairplot_subset(
        self,
        cols: List[str],
        *,
        hue: Optional[str] = "q1_return",
        diag_kind: str = "hist",
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> bool:
        """Run a seaborn pairplot on a small set of columns.
        Returns True if plotted successfully; False otherwise.
        """
        for c in cols + ([hue] if hue else []):
            if c and c not in self.df.columns:
                return False
        try:
            import seaborn as sns

            data = self.df[cols + ([hue] if hue else [])].dropna()
            if data.empty:
                return False
            g = sns.pairplot(data, hue=hue, diag_kind=diag_kind)
            save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
            save_path.mkdir(parents=True, exist_ok=True)
            out_path = save_path / "pairplot_subset.png"
            g.fig.savefig(out_path)
            if show:
                plt.show()
            plt.close("all")
            return True
        except Exception:
            return False

    # ---------- 6) Feature Interactions & Hypotheses ----------
    def interactions_overview(
        self,
        *,
        target: Optional[str] = "q1_return",
        top_k_corr: int = 10,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Summarize numeric-target correlations, group means for categoricals, and transformation hints.

        - Numeric-target correlation (if target numeric/binary)
        - Grouped target mean by categorical features (top categories)
        - Transformation suggestions: log-scale for highly skewed positive numeric variables
        """
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)

        out: Dict[str, Any] = {}
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = self.df.select_dtypes(include=["object", "bool"]).columns.tolist()

        # Correlation with target if possible
        if target and target in self.df.columns and pd.api.types.is_numeric_dtype(self.df[target]):
            try:
                corr = self.df[num_cols].corr(numeric_only=True)[target].drop(labels=[target], errors="ignore").dropna()
                corr_sorted = corr.abs().sort_values(ascending=False)
                out["target_correlations"] = corr
                _display(corr_sorted.head(top_k_corr).to_frame("|corr| vs target"))
            except Exception:
                pass

        # Group means for categorical features (first 2-3)
        group_tables: Dict[str, pd.Series] = {}
        if target and target in self.df.columns:
            for c in cat_cols[:5]:
                try:
                    grp = self.df.groupby(c)[target].mean()
                    group_tables[c] = grp
                except Exception:
                    continue
        if group_tables:
            # Display a small preview sequentially
            for k, v in group_tables.items():
                _display(v.sort_values(ascending=False).to_frame(f"mean_{target}"))
        out["group_means_by_cat"] = group_tables

        # Transformation hints: recommend log-scale for positive, high-skew features
        hints: List[str] = []
        for c in num_cols:
            s = self.df[c]
            if s.dropna().min() > 0 and abs(s.skew()) > 1.0:
                hints.append(f"Consider log1p transform for '{c}' (skew={s.skew():.2f})")
        out["transform_hints"] = hints
        if hints:
            _display(pd.DataFrame({"hint": hints}))

        return out

    # ---------- 6) Dimensionality Reduction (PCA, t-SNE) ----------
    def pca_projection(
        self,
        *,
        features: Optional[List[str]] = None,
        target: Optional[str] = "q1_return",
        n_components: int = 2,
        scale: bool = True,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Compute a PCA projection for numeric features and scatter color by target if provided."""
        num_cols = features or self.df.select_dtypes(include=[np.number]).columns.tolist()
        if target in num_cols:
            num_cols = [c for c in num_cols if c != target]
        if not num_cols:
            return None

        X = self.df[num_cols]
        y = self.df[target] if target and target in self.df.columns else None

        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X)
        if scale:
            scaler = StandardScaler()
            X_proc = scaler.fit_transform(X_imp)
        else:
            X_proc = X_imp

        pca = PCA(n_components=n_components, random_state=42)
        comps = pca.fit_transform(X_proc)
        proj = pd.DataFrame(comps, columns=[f"PC{i+1}" for i in range(n_components)])
        if y is not None:
            proj[target] = y.values

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        try:
            plt.figure(figsize=(6, 4))
            if target and target in proj.columns:
                try:
                    import seaborn as sns

                    sns.scatterplot(data=proj, x="PC1", y="PC2", hue=target, palette="viridis", alpha=0.7)
                except Exception:
                    colors = proj[target]
                    plt.scatter(proj["PC1"], proj["PC2"], c=colors, cmap="viridis", alpha=0.7)
            else:
                plt.scatter(proj["PC1"], proj["PC2"], alpha=0.7)
            plt.title("PCA Projection (2D)")
            plt.tight_layout()
            plt.savefig(save_path / "pca_projection_2d.png")
            if show:
                plt.show()
            plt.close()
        except Exception:
            pass

        explained = getattr(pca, "explained_variance_ratio_", None)
        if explained is not None:
            _display(pd.DataFrame({"PC": ["PC1", "PC2"], "explained_var": explained[:2]}))
        return proj

    def tsne_projection(
        self,
        *,
        features: Optional[List[str]] = None,
        target: Optional[str] = "q1_return",
        perplexity: float = 30.0,
        n_iter: int = 750,
        learning_rate: float = 200.0,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Optional[pd.DataFrame]:
        """Compute a t-SNE projection for numeric features (use on small samples)."""
        num_cols = features or self.df.select_dtypes(include=[np.number]).columns.tolist()
        if target in num_cols:
            num_cols = [c for c in num_cols if c != target]
        if not num_cols:
            return None

        X = self.df[num_cols]
        y = self.df[target] if target and target in self.df.columns else None

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_proc = scaler.fit_transform(imputer.fit_transform(X))

        # t-SNE is stochastic; for reproducibility set random_state
        # sklearn >=1.7 uses max_iter instead of n_iter
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            max_iter=n_iter,
            learning_rate=learning_rate,
            random_state=42,
        )
        emb = tsne.fit_transform(X_proc)
        proj = pd.DataFrame(emb, columns=["tSNE1", "tSNE2"])
        if y is not None:
            proj[target] = y.values

        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        try:
            plt.figure(figsize=(6, 4))
            if target and target in proj.columns:
                try:
                    import seaborn as sns

                    sns.scatterplot(data=proj, x="tSNE1", y="tSNE2", hue=target, palette="plasma", alpha=0.7)
                except Exception:
                    colors = proj[target]
                    plt.scatter(proj["tSNE1"], proj["tSNE2"], c=colors, cmap="plasma", alpha=0.7)
            else:
                plt.scatter(proj["tSNE1"], proj["tSNE2"], alpha=0.7)
            plt.title("t-SNE Projection (2D)")
            plt.tight_layout()
            plt.savefig(save_path / "tsne_projection_2d.png")
            if show:
                plt.show()
            plt.close()
        except Exception:
            pass

        return proj

class DataTypeChecks:
    """Utilities to validate and summarize DataFrame data types and keys.

    Contract:
    - Input: pandas DataFrame
    - Output: dict summaries and optional DataFrames for display
    - Guarantees: does not mutate the input DataFrame
    """

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        column_descriptions: Optional[Dict[str, str]] = None,
        categorical_threshold: float = 0.05,
        top_n_categories: int = 10,
        infer_datetime: bool = True,
    ) -> None:
        self.df = df
        self.column_descriptions = column_descriptions or {}
        # If a column has unique values less than this fraction of rows, treat as categorical
        self.categorical_threshold = categorical_threshold
        self.top_n_categories = top_n_categories
        self.infer_datetime = infer_datetime

    # ---------- Core checks ----------
    def dimensions(self) -> Dict[str, int]:
        """Return number of rows and columns."""
        rows, cols = self.df.shape
        return {"rows": int(rows), "columns": int(cols)}

    def infer_column_type(self, s: pd.Series) -> str:
        """Map pandas dtype to a semantic bucket: numeric|boolean|datetime|categorical|text.

        Heuristics for object dtype:
        - If infer_datetime and parsable -> datetime
        - If low-cardinality relative to rows -> categorical
        - Else -> text
        """
        if ptypes.is_bool_dtype(s):
            return "boolean"
        if ptypes.is_numeric_dtype(s):
            return "numeric"
        if ptypes.is_datetime64_any_dtype(s):
            return "datetime"

        # Attempt to infer datetime for object strings if enabled
        if self.infer_datetime and s.dtype == object:
            try:
                import warnings
                sample = s.dropna().astype(str).head(200)
                if not sample.empty:
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', message='Could not infer format')
                        parsed = pd.to_datetime(sample, errors="coerce", utc=True)
                    if parsed.notna().mean() > 0.8:  # 80% parse success
                        return "datetime"
            except Exception:
                pass

        # Categorical vs text for object-like
        nunique = s.nunique(dropna=True)
        n = len(s)
        if n > 0 and nunique / max(n, 1) <= self.categorical_threshold:
            return "categorical"
        return "text"

    def data_types(self) -> pd.DataFrame:
        """Return a DataFrame with raw dtypes and inferred semantic types per column."""
        rows: List[Dict[str, Any]] = []
        for col in self.df.columns:
            s = self.df[col]
            rows.append(
                {
                    "column": col,
                    "pandas_dtype": str(s.dtype),
                    "inferred_type": self.infer_column_type(s),
                }
            )
        result = pd.DataFrame(rows).set_index("column")
        _display(result)
        return result

    def feature_descriptions(self) -> pd.DataFrame:
        """Return a per-column summary with type, missingness, uniqueness, and description.

        If `column_descriptions` was provided, it will be included; otherwise description is blank.
        """
        type_df = self.data_types().copy()
        records: List[Dict[str, Any]] = []
        for col in self.df.columns:
            s = self.df[col]
            rec: Dict[str, Any] = {
                "column": col,
                "inferred_type": type_df.loc[col, "inferred_type"],
                "pandas_dtype": type_df.loc[col, "pandas_dtype"],
                "missing_count": int(s.isna().sum()),
                "missing_rate": float(s.isna().mean()),
                "unique_count": int(s.nunique(dropna=True)),
                "description": self.column_descriptions.get(col, ""),
            }
            # For text/categorical, add a small sample of values
            if rec["inferred_type"] in {"categorical", "text", "boolean"}:
                try:
                    sample_vals = s.dropna().unique()[:5]
                    rec["sample_values"] = [
                        v.item() if hasattr(v, "item") else v for v in sample_vals
                    ]
                except Exception:
                    rec["sample_values"] = []
            records.append(rec)
        result = pd.DataFrame(records).set_index("column")
        _display(result)
        return result

    def categorical_unique_values(self) -> Dict[str, Dict[str, Any]]:
        """Return summary for categorical columns: n_categories and top categories with counts/percent."""
        type_df = self.data_types()
        cat_cols = type_df.index[type_df["inferred_type"] == "categorical"].tolist()
        out: Dict[str, Dict[str, Any]] = {}
        for col in cat_cols:
            s = self.df[col]
            vc = s.value_counts(dropna=True)
            top = vc.head(self.top_n_categories)
            total = int(vc.sum())
            out[col] = {
                "n_categories": int(s.nunique(dropna=True)),
                "top_categories": (
                    pd.DataFrame({"count": top, "percent": (top / max(total, 1)).round(4)})
                    .reset_index(names="category")
                    .to_dict(orient="records")
                ),
            }
        # Display a compact table view for convenience
        if out:
            compact_rows = []
            for col, info in out.items():
                top_repr = ", ".join(
                    f"{r['category']} ({r['count']}, {r['percent']*100:.1f}%)"
                    for r in info["top_categories"]
                )
                compact_rows.append(
                    {
                        "column": col,
                        "n_categories": info["n_categories"],
                        "top": top_repr,
                    }
                )
            _display(pd.DataFrame(compact_rows))
        return out

    def primary_key_checks(self) -> Dict[str, Any]:
        """Identify candidate primary key columns and report duplicate rows.

        - Candidate PKs are columns with nunique == number of rows and no missing values.
        - Also report duplicate row count across the entire DataFrame.
        """
        n = len(self.df)
        candidates: List[str] = []
        for col in self.df.columns:
            s = self.df[col]
            if s.isna().any():
                continue
            if s.nunique(dropna=False) == n:
                candidates.append(col)

        dup_mask = self.df.duplicated(keep=False)
        duplicate_rows_count = int(dup_mask.sum())
        duplicate_examples = (
            self.df[dup_mask].head(5).copy() if duplicate_rows_count > 0 else pd.DataFrame()
        )

        result = {
            "candidate_primary_keys": candidates,
            "duplicate_rows_count": duplicate_rows_count,
        }
        if duplicate_rows_count > 0:
            _display(duplicate_examples)
        _display(pd.DataFrame({"candidate_primary_keys": candidates}))
        return result

    def validate(self, *, verbose: bool = True) -> Dict[str, Any]:
        """Run all checks and return a structured summary.

        When verbose=True, show compact tables as a convenience in notebooks.
        """
        summary: Dict[str, Any] = {}
        summary["dimensions"] = self.dimensions()
        dtypes_df = self.data_types()
        summary["data_types"] = dtypes_df
        summary["features"] = self.feature_descriptions()
        summary["categorical"] = self.categorical_unique_values()
        summary["keys"] = self.primary_key_checks()

        if verbose:
            _display(pd.DataFrame([summary["dimensions"]]))
        return summary


class PyTorchLSTMClassifier(BaseEstimator, ClassifierMixin):
    """PyTorch LSTM-based binary classifier with scikit-learn interface."""

    is_pytorch_model = True
    _estimator_type = "classifier"

    def __init__(
        self,
        *,
        input_dim: Optional[int] = None,
        hidden_units: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 32,
        validation_split: float = 0.1,
        random_state: int = 42,
        verbose: int = 0,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for PyTorchLSTMClassifier. Install torch to use this model.")

        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.random_state = random_state
        self.verbose = verbose

        # Fitted state attributes
        self.model_ = None
        self.device_ = None
        self.input_dim_ = None
        self.classes_ = None
        self.n_features_in_ = None
        
        # Explicitly set _estimator_type as instance attribute to ensure sklearn recognizes it
        # This is needed because sklearn's clone() may not always preserve class attributes
        self._estimator_type = "classifier"
    
    def __sklearn_tags__(self):
        """Modern sklearn API for declaring estimator type and properties."""
        tags = super().__sklearn_tags__() if hasattr(super(), '__sklearn_tags__') else {}
        tags.update({
            'estimator_type': 'classifier',
            'binary_only': True,
            'requires_y': True,
            'requires_fit': True,
        })
        return tags

    def _build_model(self, input_dim: int) -> Any:
        """Build PyTorch LSTM model."""
        class LSTMNet(nn.Module):
            def __init__(self, input_size, hidden_size, dropout):
                super(LSTMNet, self).__init__()
                # Only use dropout if num_layers > 1, otherwise it has no effect
                # For single layer LSTM, we'll apply dropout manually after LSTM output
                self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=1)
                self.dropout = nn.Dropout(dropout) if dropout > 0 else None
                self.fc = nn.Linear(hidden_size, 1)
                self.sigmoid = nn.Sigmoid()

            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                last_output = lstm_out[:, -1, :]
                # Apply dropout after LSTM if specified
                if self.dropout is not None:
                    last_output = self.dropout(last_output)
                logits = self.fc(last_output)
                return self.sigmoid(logits)

        return LSTMNet(input_dim, self.hidden_units, self.dropout)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PyTorchLSTMClassifier":
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to fit the LSTM model. Install torch and retry.")

        # Set seeds for reproducibility
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        random.seed(self.random_state)

        # Device selection
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        if X_arr.ndim != 2:
            raise ValueError("Expected 2D input after preprocessing for PyTorchLSTMClassifier")

        # Track metadata
        self.n_features_in_ = X_arr.shape[1]
        classes = np.unique(y_arr)
        if classes.shape[0] != 2:
            raise ValueError("PyTorchLSTMClassifier currently supports binary classification only")
        self.classes_ = classes

        self.input_dim_ = self.input_dim or X_arr.shape[1]

        # Reshape for LSTM: (batch, seq_len=1, features)
        # Each sample is treated as a single timestep with all features
        X_seq = X_arr.reshape(X_arr.shape[0], 1, self.input_dim_)

        # Train/val split
        n_samples = X_seq.shape[0]
        n_val = int(n_samples * self.validation_split) if self.validation_split > 0 else 0
        
        if n_val > 0:
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            
            X_train, y_train = X_seq[train_indices], y_arr[train_indices]
            X_val, y_val = X_seq[val_indices], y_arr[val_indices]
        else:
            X_train, y_train = X_seq, y_arr
            X_val, y_val = None, None

        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device_)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(self.device_)

        # Build model
        self.model_ = self._build_model(self.input_dim_).to(self.device_)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.learning_rate)

        # Training loop
        self.model_.train()
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 3

        for epoch in range(self.epochs):
            # Forward pass
            outputs = self.model_(X_train_t)
            loss = criterion(outputs, y_train_t)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Validation
            if X_val is not None:
                self.model_.eval()
                with torch.no_grad():
                    X_val_t = torch.FloatTensor(X_val).to(self.device_)
                    y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(self.device_)
                    val_outputs = self.model_(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()
                
                if self.verbose > 0:
                    print(f"Epoch {epoch+1}/{self.epochs} - loss: {loss.item():.4f} - val_loss: {val_loss:.4f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if self.verbose > 0:
                            print(f"Early stopping at epoch {epoch+1}")
                        break
                
                self.model_.train()
            elif self.verbose > 0:
                print(f"Epoch {epoch+1}/{self.epochs} - loss: {loss.item():.4f}")

        self.model_.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None or self.input_dim_ is None or self.classes_ is None:
            raise RuntimeError("Model is not fitted yet")

        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.input_dim_:
            raise ValueError("Input shape does not match the fitted model dimensionality")

        # Reshape: (batch, seq_len=1, features)
        X_seq = X_arr.reshape(X_arr.shape[0], 1, self.input_dim_)
        X_t = torch.FloatTensor(X_seq).to(self.device_)

        self.model_.eval()
        with torch.no_grad():
            proba = self.model_(X_t).cpu().numpy().reshape(-1)
        
        proba = np.clip(proba, 1e-6, 1 - 1e-6)
        
        if self.classes_[0] == 0:
            proba_matrix = np.vstack([1 - proba, proba]).T
        else:
            proba_matrix = np.vstack([proba, 1 - proba]).T
        return proba_matrix

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        labels = (proba >= 0.5).astype(int)
        if self.classes_ is not None and not np.array_equal(self.classes_, np.array([0, 1])):
            return np.where(labels == 1, self.classes_[1], self.classes_[0])
        return labels

    def _more_tags(self) -> Dict[str, Any]:
        return {
            "binary_only": True,
            "requires_y": True,
            "requires_fit": True,
            "_xfail_checks": {
                "check_sample_weights_invariance": "Neural network training is stochastic"
            }
        }

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_units": self.hidden_units,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "validation_split": self.validation_split,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

    def set_params(self, **params: Any) -> "PyTorchLSTMClassifier":
        for key, value in params.items():
            setattr(self, key, value)
        return self

class ModelDevelopment:
    """Classification model development with multiple algorithms and proper validation.
    
    Provides:
    - Multiple classification models (interpretable + ensemble)
    - Train/test split with stratification
    - Cross-validation
    - Comprehensive metrics and comparisons
    - Feature importance analysis
    - Model persistence
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        test_size: float = 0.2,
        random_state: int = 42,
        categorical_features: Optional[List[str]] = None,
        numeric_features: Optional[List[str]] = None,
        feature_subset: Optional[List[str]] = None,
        feature_selector: Optional[Any] = None,
    ) -> None:
        """Initialize with DataFrame and target column.
        
        Args:
            df: Input DataFrame
            target: Target column name (binary classification)
            test_size: Fraction for test set (default 0.2)
            random_state: Random seed for reproducibility
            categorical_features: List of categorical columns (auto-inferred if None)
            numeric_features: List of numeric columns (auto-inferred if None)
            feature_subset: List of specific feature names to use (filters X columns)
            feature_selector: sklearn feature selector (e.g., SelectKBest, SelectFromModel)
        """
        self.df = df.copy()
        self.target = target
        self.test_size = test_size
        self.random_state = random_state
        self.feature_subset = feature_subset
        self.feature_selector = feature_selector
        
        # Separate features and target
        if target not in df.columns:
            raise KeyError(f"Target column '{target}' not found in DataFrame")
        
        # Drop rows with missing target values
        initial_rows = len(df)
        df_clean = df.dropna(subset=[target]).copy()
        dropped_rows = initial_rows - len(df_clean)
        if dropped_rows > 0:
            print(f"Warning: Dropped {dropped_rows} rows with missing target values")
        
        self.y = df_clean[target].copy()
        self.X = df_clean.drop(columns=[target])
        
        # Apply feature subset if specified
        if feature_subset is not None:
            missing_features = set(feature_subset) - set(self.X.columns)
            if missing_features:
                raise ValueError(f"Feature subset contains non-existent columns: {missing_features}")
            self.X = self.X[feature_subset]
            print(f"Using feature subset: {len(feature_subset)} features selected")
        
        # Infer feature types
        if categorical_features is None:
            self.categorical_features = self.X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()
        else:
            self.categorical_features = list(categorical_features)
        
        if numeric_features is None:
            self.numeric_features = self.X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            self.numeric_features = list(numeric_features)
        
        # Build preprocessing pipeline (with optional feature selector)
        self.preprocessor = self._build_preprocessor()
        
        # Storage for models and results
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, Any]] = {}
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.X_train_transformed: Optional[np.ndarray] = None
        self.X_test_transformed: Optional[np.ndarray] = None
        
        print(f"ModelDevelopment initialized:")
        print(f"  - Total samples: {len(self.df)}")
        print(f"  - Features: {self.X.shape[1]} ({len(self.numeric_features)} numeric, {len(self.categorical_features)} categorical)")
        print(f"  - Target: {target} (class distribution: {dict(self.y.value_counts().sort_index())})")

    def _build_preprocessor(self) -> Pipeline:
        """Create preprocessing pipeline for numeric and categorical features.
        
        Returns a Pipeline that includes preprocessing and optional feature selection.
        """
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        
        column_transformer = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ]
        )
        
        # If feature selector is provided, wrap in Pipeline
        if self.feature_selector is not None:
            preprocessor = Pipeline(steps=[
                ("preprocessing", column_transformer),
                ("feature_selection", self.feature_selector)
            ])
            print(f"Feature selector added to pipeline: {type(self.feature_selector).__name__}")
        else:
            # Wrap in Pipeline for consistency
            preprocessor = Pipeline(steps=[
                ("preprocessing", column_transformer)
            ])
        
        return preprocessor

    def train_test_split_data(self, stratify: bool = True) -> None:
        """Split data into train and test sets with optional stratification.
        
        Args:
            stratify: Whether to stratify by target (recommended for imbalanced data)
        """
        stratify_arg = self.y if stratify else None
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_arg,
        )
        
        # Fit preprocessor on training data only
        # If we have a feature selector, it needs y for fitting (e.g., mutual_info_classif)
        if self.feature_selector is not None:
            self.X_train_transformed = self.preprocessor.fit_transform(self.X_train, self.y_train)
        else:
            self.X_train_transformed = self.preprocessor.fit_transform(self.X_train)
        
        self.X_test_transformed = self.preprocessor.transform(self.X_test)
        
        # Store with sklearn convention (trailing underscore for fitted attributes)
        self.X_train_transformed_ = self.X_train_transformed
        self.X_test_transformed_ = self.X_test_transformed
        
        print(f"\nTrain/Test split completed:")
        print(f"  - Train: {len(self.X_train)} samples (target dist: {dict(self.y_train.value_counts().sort_index())})")
        print(f"  - Test: {len(self.X_test)} samples (target dist: {dict(self.y_test.value_counts().sort_index())})")
        print(f"  - Transformed features: {self.X_train_transformed.shape[1]}")

    def define_models(self) -> Dict[str, Any]:
        """Define classification models: interpretable + ensemble + others.
        
        Models included:
        1. Logistic Regression (interpretable baseline)
        2. Decision Tree (interpretable)
        3. Random Forest (ensemble)
        4. Gradient Boosting (ensemble)
        5. Gaussian Naive Bayes (probabilistic baseline)
        6. LSTM Neural Network (deep learning)
        """
        self.models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                class_weight="balanced",  # Handle class imbalance
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=self.random_state,
                class_weight="balanced",
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=self.random_state,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                random_state=self.random_state,
            ),
            "Gaussian NB": GaussianNB(),
        }

        if self.X_train_transformed is None:
            print("Train/test split not completed; call train_test_split_data() before adding the LSTM model.")
        else:
            try:
                self.models["LSTM Neural Network"] = PyTorchLSTMClassifier(
                    input_dim=self.X_train_transformed.shape[1],
                    hidden_units=64,
                    dropout=0.2,
                    learning_rate=1e-3,
                    epochs=20,
                    batch_size=32,
                    validation_split=0.1,
                    random_state=self.random_state,
                    verbose=0,
                )
            except ImportError as exc:
                print(f"Skipping LSTM model: {exc}")
            except Exception as exc:
                print(f"Skipping LSTM model due to initialization error: {exc}")
        
        print(f"\nDefined {len(self.models)} classification models:")
        for name in self.models.keys():
            print(f"  - {name}")
        
        return self.models

    def _train_single_model(
        self,
        name: str,
        estimator: Any,
        cv_strategy: StratifiedKFold,
    ) -> Dict[str, Any]:
        """Train a single model and return its evaluation artifacts."""
        log_lines: List[str] = [
            f"\n{'='*60}",
            f"Training: {name}",
            f"{'='*60}",
        ]

        model = clone(estimator)

        # Check if this is a PyTorch model - if so, do manual CV to avoid sklearn clone issues
        is_pytorch = hasattr(estimator, 'is_pytorch_model') and estimator.is_pytorch_model
        
        # Cross-validation
        if is_pytorch:
            # Manual cross-validation for PyTorch models
            try:
                cv_scores = []
                for fold_idx, (train_idx, val_idx) in enumerate(cv_strategy.split(self.X_train_transformed, self.y_train)):
                    # Create fresh model for each fold
                    fold_model = estimator.__class__(**estimator.get_params())
                    
                    # Train on fold
                    X_fold_train = self.X_train_transformed[train_idx]
                    y_fold_train = self.y_train.iloc[train_idx] if hasattr(self.y_train, 'iloc') else self.y_train[train_idx]
                    X_fold_val = self.X_train_transformed[val_idx]
                    y_fold_val = self.y_train.iloc[val_idx] if hasattr(self.y_train, 'iloc') else self.y_train[val_idx]
                    
                    fold_model.fit(X_fold_train, y_fold_train)
                    y_fold_proba = fold_model.predict_proba(X_fold_val)[:, 1]
                    
                    from sklearn.metrics import roc_auc_score
                    fold_score = roc_auc_score(y_fold_val, y_fold_proba)
                    cv_scores.append(fold_score)
                
                cv_scores = np.array(cv_scores)
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())
                log_lines.append(f"  CV ROC-AUC (manual): {cv_mean:.4f} (+/- {cv_std:.4f})")
            except Exception as exc:
                cv_mean, cv_std = np.nan, np.nan
                log_lines.append(f"  CV failed: {exc}")
        else:
            # Standard sklearn cross-validation for other models
            try:
                cv_scores = cross_val_score(
                    model,
                    self.X_train_transformed,
                    self.y_train,
                    cv=cv_strategy,
                    scoring="roc_auc",
                    n_jobs=1,
                )
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())
                log_lines.append(f"  CV ROC-AUC: {cv_mean:.4f} (+/- {cv_std:.4f})")
            except Exception as exc:
                cv_mean, cv_std = np.nan, np.nan
                log_lines.append(f"  CV failed: {exc}")

        # Fit and evaluate
        model.fit(self.X_train_transformed, self.y_train)
        y_train_pred = model.predict(self.X_train_transformed)
        y_test_pred = model.predict(self.X_test_transformed)

        try:
            y_train_proba = model.predict_proba(self.X_train_transformed)[:, 1]
            y_test_proba = model.predict_proba(self.X_test_transformed)[:, 1]
        except AttributeError:
            y_train_proba = y_train_pred.astype(float)
            y_test_proba = y_test_pred.astype(float)

        train_metrics = self._calculate_metrics(self.y_train, y_train_pred, y_train_proba, "Train")
        test_metrics = self._calculate_metrics(self.y_test, y_test_pred, y_test_proba, "Test")

        log_lines.append("\n  Train Metrics:")
        for metric, value in train_metrics.items():
            log_lines.append(f"    {metric}: {value:.4f}")

        log_lines.append("\n  Test Metrics:")
        for metric, value in test_metrics.items():
            log_lines.append(f"    {metric}: {value:.4f}")

        return {
            "name": name,
            "model": model,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "y_train_pred": y_train_pred,
            "y_test_pred": y_test_pred,
            "y_train_proba": y_train_proba,
            "y_test_proba": y_test_proba,
            "log": log_lines,
        }

    def train_all_models(self, cv_folds: int = 5) -> pd.DataFrame:
        """Train all models and evaluate with cross-validation.
        
        Args:
            cv_folds: Number of folds for cross-validation
            
        Returns:
            DataFrame with model comparison metrics
        """
        if self.X_train_transformed is None:
            raise RuntimeError("Must call train_test_split_data() first")
        
        if not self.models:
            self.define_models()

        contains_neural = any(getattr(est, "is_pytorch_model", False) for est in self.models.values())
        parallel_note = "serial" if contains_neural else "parallel"

        print(f"\nTraining {len(self.models)} models with {cv_folds}-fold cross-validation ({parallel_note} execution)...")

        # Reset previous results
        self.results = {}

        # Stratified K-Fold for cross-validation
        cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)

        # Run models in parallel
        max_workers = 1 if contains_neural else min(len(self.models), 4)
        futures = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for name, estimator in self.models.items():
                future = executor.submit(self._train_single_model, name, estimator, cv_strategy)
                futures[future] = name

            for future in as_completed(futures):
                result = future.result()
                for line in result.pop("log", []):
                    print(line)
                name = result.pop("name")
                self.results[name] = result
        
        # Summary comparison table
        comparison_df = self._build_comparison_table()
        print(f"\n{'='*60}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*60}")
        _display(comparison_df)
        
        return comparison_df

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        split: str,
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        # Specificity (true negative rate)
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
        except Exception:
            metrics["specificity"] = np.nan

        # ROC-AUC requires probabilities
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except Exception:
            metrics["roc_auc"] = np.nan

        # Average precision (PR AUC)
        try:
            metrics["average_precision"] = float(average_precision_score(y_true, y_proba))
        except Exception:
            metrics["average_precision"] = np.nan

        # Log loss (clip probabilities to avoid log(0))
        try:
            proba_clipped = np.clip(y_proba, 1e-6, 1 - 1e-6)
            metrics["log_loss"] = float(log_loss(y_true, proba_clipped))
        except Exception:
            metrics["log_loss"] = np.nan

        return metrics

    def _build_comparison_table(self) -> pd.DataFrame:
        """Build a comparison table of all models."""
        rows = []
        for name, result in self.results.items():
            row = {
                "Model": name,
                "CV_ROC_AUC": result["cv_mean"],
                "CV_Std": result["cv_std"],
                "Train_Accuracy": result["train_metrics"]["accuracy"],
                "Train_BalancedAcc": result["train_metrics"]["balanced_accuracy"],
                "Train_ROC_AUC": result["train_metrics"].get("roc_auc"),
                "Test_Accuracy": result["test_metrics"]["accuracy"],
                "Test_BalancedAcc": result["test_metrics"]["balanced_accuracy"],
                "Test_Precision": result["test_metrics"]["precision"],
                "Test_Recall": result["test_metrics"]["recall"],
                "Test_Specificity": result["test_metrics"]["specificity"],
                "Test_F1": result["test_metrics"]["f1"],
                "Test_ROC_AUC": result["test_metrics"]["roc_auc"],
                "Test_AvgPrecision": result["test_metrics"]["average_precision"],
                "Test_LogLoss": result["test_metrics"]["log_loss"],
            }
            rows.append(row)
        
        df = pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False)
        return df

    def plot_confusion_matrices(
        self,
        models: Optional[List[str]] = None,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> None:
        """Plot confusion matrices for selected models.
        
        Args:
            models: List of model names (None = all models)
            save_dir: Directory to save plots
            show: Whether to display plots
        """
        if not self.results:
            raise RuntimeError("Must train models first")
        
        model_names = models or list(self.results.keys())
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        
        for name in model_names:
            if name not in self.results:
                continue
            
            result = self.results[name]
            cm = confusion_matrix(self.y_test, result["y_test_pred"])
            
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
            plt.title(f"Confusion Matrix: {name}")
            plt.ylabel("True Label")
            plt.xlabel("Predicted Label")
            plt.tight_layout()
            
            safe_name = name.replace(" ", "_").lower()
            plt.savefig(save_path / f"confusion_matrix_{safe_name}.png")
            if show:
                plt.show()
            plt.close()

    def plot_roc_curves(
        self,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> None:
        """Plot ROC curves for all models on the same plot.
        
        Args:
            save_dir: Directory to save plots
            show: Whether to display plots
        """
        if not self.results:
            raise RuntimeError("Must train models first")
        
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        
        plt.figure(figsize=(8, 6))
        
        for name, result in self.results.items():
            try:
                fpr, tpr, _ = roc_curve(self.y_test, result["y_test_proba"])
                auc_score = result["test_metrics"]["roc_auc"]
                plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.3f})", linewidth=2)
            except Exception:
                continue
        
        # Diagonal reference line
        plt.plot([0, 1], [0, 1], "k--", label="Random Classifier", linewidth=1)
        
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves - Model Comparison")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path / "roc_curves_comparison.png")
        if show:
            plt.show()
        plt.close()

    def get_feature_importance(
        self,
        model_name: str,
        top_k: int = 15,
        save_dir: Optional[str] = None,
        show: bool = True,
    ) -> Optional[pd.Series]:
        """Extract and plot feature importances for tree-based or linear models.
        
        Args:
            model_name: Name of the model
            top_k: Number of top features to display
            save_dir: Directory to save plots
            show: Whether to display plots
            
        Returns:
            Series of feature importances (sorted)
        """
        if model_name not in self.results:
            raise KeyError(f"Model '{model_name}' not found in results")
        
        model = self.results[model_name]["model"]
        
        # Get feature names after preprocessing
        feature_names = self._get_feature_names()
        
        # Extract importances
        importance = None
        if hasattr(model, "feature_importances_"):
            # Tree-based models
            importance = pd.Series(model.feature_importances_, index=feature_names)
        elif hasattr(model, "coef_"):
            # Linear models (use absolute coefficients)
            importance = pd.Series(np.abs(model.coef_[0]), index=feature_names)
        
        if importance is None:
            print(f"Model '{model_name}' does not support feature importance")
            return None
        
        # Strip preprocessing prefixes (num__, cat__) to get original column names
        # This makes the feature names compatible with feature_subset parameter
        importance.index = importance.index.map(
            lambda x: x.split('__', 1)[1] if '__' in x else x
        )
        
        # Filter to only features that exist in the original DataFrame (X)
        # This handles one-hot encoded features by mapping them back to their original categorical column
        valid_features = set(self.X.columns)
        
        # Group by base feature name (for one-hot encoded features)
        # E.g., industry_sector_Technology -> industry_sector
        aggregated_importance = {}
        for feature_name, imp_value in importance.items():
            # Check if feature exists directly
            if feature_name in valid_features:
                base_feature = feature_name
            else:
                # It might be a one-hot encoded feature, find the base categorical column
                base_feature = None
                for cat_col in self.categorical_features:
                    if feature_name.startswith(cat_col + '_'):
                        base_feature = cat_col
                        break
                
                # If still not found, skip this feature
                if base_feature is None or base_feature not in valid_features:
                    continue
            
            # Aggregate importance by summing (for one-hot encoded features)
            if base_feature in aggregated_importance:
                aggregated_importance[base_feature] += imp_value
            else:
                aggregated_importance[base_feature] = imp_value
        
        # Convert back to Series and sort
        importance = pd.Series(aggregated_importance).sort_values(ascending=False).head(top_k)
        
        # Plot
        save_path = Path(save_dir) if save_dir else Path("outputs") / "figures"
        save_path.mkdir(parents=True, exist_ok=True)
        
        plt.figure(figsize=(8, 0.4 * len(importance) + 2))
        importance.sort_values(ascending=True).plot(kind="barh", color="#70ad47")
        plt.title(f"Top-{len(importance)} Feature Importances: {model_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        
        safe_name = model_name.replace(" ", "_").lower()
        plt.savefig(save_path / f"feature_importance_{safe_name}.png")
        if show:
            plt.show()
        plt.close()
        
        print(f"\nTop-{len(importance)} Features for {model_name}:")
        _display(importance.to_frame("importance"))
        
        return importance

    def _get_feature_names(self) -> List[str]:
        """Extract feature names after preprocessing (including one-hot encoded)."""
        feature_names = []
        
        try:
            # Try to get feature names from the preprocessor
            # Handle both direct ColumnTransformer and Pipeline with ColumnTransformer
            if hasattr(self.preprocessor, 'get_feature_names_out'):
                # Direct call works for sklearn 1.0+
                feature_names = self.preprocessor.get_feature_names_out().tolist()
            elif hasattr(self.preprocessor, 'named_steps'):
                # It's a Pipeline, get the preprocessing step
                preprocessing_step = self.preprocessor.named_steps.get('preprocessing')
                if preprocessing_step and hasattr(preprocessing_step, 'get_feature_names_out'):
                    feature_names = preprocessing_step.get_feature_names_out().tolist()
            elif hasattr(self.preprocessor, 'named_transformers_'):
                # Direct ColumnTransformer access
                # Numeric features
                feature_names.extend(self.numeric_features)
                
                # Categorical features (one-hot encoded)
                if self.categorical_features:
                    cat_encoder = self.preprocessor.named_transformers_["cat"].named_steps["onehot"]
                    cat_feature_names = cat_encoder.get_feature_names_out(self.categorical_features)
                    feature_names.extend(cat_feature_names.tolist())
        except Exception as e:
            # Fallback: use generic names based on transformed shape
            if self.X_train_transformed is not None:
                n_features = self.X_train_transformed.shape[1]
                feature_names = [f"feature_{i}" for i in range(n_features)]
            else:
                # Last resort: combine numeric and categorical names
                feature_names.extend(self.numeric_features)
                feature_names.extend([f"cat_{i}" for i in range(len(self.categorical_features))])
        
        return feature_names

    def classification_report_detailed(self, model_name: str) -> None:
        """Print detailed classification report for a specific model.
        
        Args:
            model_name: Name of the model
        """
        if model_name not in self.results:
            raise KeyError(f"Model '{model_name}' not found in results")
        
        result = self.results[model_name]
        
        print(f"\n{'='*60}")
        print(f"DETAILED CLASSIFICATION REPORT: {model_name}")
        print(f"{'='*60}")
        
        print("\nTest Set Performance:")
        print(classification_report(self.y_test, result["y_test_pred"], digits=4))
        
        print("\nConfusion Matrix (Test Set):")
        cm = confusion_matrix(self.y_test, result["y_test_pred"])
        cm_df = pd.DataFrame(
            cm,
            index=[f"True_{i}" for i in range(len(cm))],
            columns=[f"Pred_{i}" for i in range(len(cm))],
        )
        _display(cm_df)

    def get_best_model(self, metric: str = "Test_ROC_AUC") -> tuple:
        """Get the best performing model based on specified metric.
        
        Args:
            metric: Metric to use for selection (from comparison table)
            
        Returns:
            Tuple of (model_name, model_object, metrics_dict)
        """
        comparison = self._build_comparison_table()
        best_row = comparison.sort_values(metric, ascending=False).iloc[0]
        best_name = best_row["Model"]
        best_result = self.results[best_name]
        
        print(f"\nBest model by {metric}: {best_name}")
        print(f"  {metric}: {best_row[metric]:.4f}")
        
        return best_name, best_result["model"], best_result

    def save_models(self, save_dir: Optional[str] = None) -> None:
        """Save all trained models to disk using joblib.
        
        Args:
            save_dir: Directory to save models (default: outputs/models)
        """
        try:
            import joblib
        except ImportError:
            print("joblib not available; cannot save models")
            return
        
        save_path = Path(save_dir) if save_dir else Path("outputs") / "models"
        save_path.mkdir(parents=True, exist_ok=True)
        
        for name, result in self.results.items():
            safe_name = name.replace(" ", "_").lower()
            model_obj = result["model"]
            try:
                if getattr(model_obj, "is_pytorch_model", False):
                    model_file = save_path / f"{safe_name}.pth"
                    torch.save({
                        'model_state_dict': model_obj.model_.state_dict() if model_obj.model_ else None,
                        'params': model_obj.get_params(),
                        'classes': model_obj.classes_,
                        'input_dim': model_obj.input_dim_,
                    }, model_file)
                    print(f"Saved: {model_file}")
                else:
                    model_file = save_path / f"{safe_name}.pkl"
                    joblib.dump(model_obj, model_file)
                    print(f"Saved: {model_file}")
            except Exception as exc:
                print(f"Failed to save model '{name}': {exc}")
        
        # Also save preprocessor
        preprocessor_file = save_path / "preprocessor.pkl"
        joblib.dump(self.preprocessor, preprocessor_file)
        print(f"Saved: {preprocessor_file}")
