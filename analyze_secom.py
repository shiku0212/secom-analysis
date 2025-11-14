import os
import pandas as pd
import numpy as np
from pathlib import Path

def find_files(folder):
    files = list(Path(folder).glob("*"))
    return {f.name: f for f in files}

def try_read_csv(fp):
    try:
        # Try with space separator first
        df = pd.read_csv(fp, header=None, sep=r'\s+', engine="python")
        return df
    except Exception:
        pass
    try:
        return pd.read_csv(fp, header=None, engine="python")
    except Exception:
        return pd.read_table(fp, header=None, engine="python")

def load_names(fp):
    try:
        txt = Path(fp).read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        # Extract attribute names from the format: "X1 | attribute_info"
        names = []
        for line in txt:
            if line.strip() and " | " in line:
                attr_name = line.strip().split(" | ")[0].strip()
                names.append(attr_name)
        return names if names else None
    except Exception:
        return None

def load_labels(fp):
    try:
        import re
        df = pd.read_csv(fp, header=None, engine="python", sep=" ", quotechar='"')
        # Extract label from first column
        labels = df.iloc[:,0].values
        # Convert -1 to 0 (defective) and 1 to 1 (good)
        labels_binary = np.where(labels == 1, 1, 0)
        return pd.Series(labels_binary, name="label")
    except Exception as e:
        print("Error loading labels:", e)
        pass
    return None

def main():
    base = Path(r"c:\Users\knuser\Documents\secom")
    out = base / "analysis_results"
    out.mkdir(parents=True, exist_ok=True)
    files = find_files(base)
    print("Found files:", list(files.keys()))

    data_fp = None; labels_fp = None; names_fp = None
    for name, fp in files.items():
        lname = name.lower()
        if name == "secom.data":
            data_fp = fp
        if name == "secom_labels.data":
            labels_fp = fp
        if name == "secom.names":
            names_fp = fp

    if data_fp is None:
        print("No secom.data file found in folder:", base)
        return

    print("Using data file:", data_fp)
    print("Using labels file:", labels_fp)
    print("Using names file:", names_fp)

    df = try_read_csv(data_fp)
    df_orig = df.copy()
    print("data shape:", df.shape)

    colnames = None
    if names_fp is not None:
        colnames = load_names(names_fp)
        if colnames and len(colnames) >= df.shape[1]:
            df.columns = colnames[:df.shape[1]]
            print("Applied column names from", names_fp.name)
        else:
            print("Names file parsed but length mismatch or empty; keeping numeric columns.")

    labels = None
    if labels_fp is not None:
        labels = load_labels(labels_fp)
        if labels is not None and len(labels) == df.shape[0]:
            df["label"] = labels.values
            print("Attached labels (length matches rows).")
        else:
            if labels is not None:
                labels.to_csv(out / "labels_preview.csv", index=False)
            print("Labels file read but length mismatch or unreadable; preview saved if parsed.")

    stats = {
        "n_rows": int(df_orig.shape[0]),
        "n_cols": int(df_orig.shape[1]),
        "n_missing_total": int(df_orig.isna().sum().sum())
    }
    pd.Series(stats).to_json(out / "basic_stats.json")
    print("Basic stats saved.")

    miss = df_orig.isna().mean().sort_values(ascending=False)
    miss.to_csv(out / "missing_ratio_by_col.csv", header=["missing_ratio"])

    nunique = df_orig.nunique(dropna=True)
    const_cols = nunique[nunique <= 1].index.tolist()
    pd.Series(const_cols).to_csv(out / "constant_columns.csv", index=False)
    print("Constant columns:", len(const_cols))

    thresh = 0.5
    drop_cols = miss[miss > thresh].index.tolist()
    df_clean = df_orig.drop(columns=drop_cols).copy()
    pd.Series(drop_cols).to_csv(out / "dropped_high_missing_cols.csv", index=False)
    print(f"Dropped {len(drop_cols)} columns with >{thresh*100:.0f}% missing.")

    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(df_clean)
    X = pd.DataFrame(X, columns=df_clean.columns)

    X.head(10).to_csv(out / "imputed_head.csv", index=False)

    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)
    Xs = pd.DataFrame(Xs, columns=X.columns)

    from sklearn.decomposition import PCA
    n_comp = min(50, Xs.shape[1])
    pca = PCA(n_components=n_comp, random_state=0)
    pcs = pca.fit_transform(Xs)
    evr = pd.Series(pca.explained_variance_ratio_)
    evr.head(20).to_csv(out / "pca_explained_ratio_top20.csv", index=True)
    evr.cumsum().to_csv(out / "pca_explained_ratio_cumsum.csv", index=True)
    print("PCA explained variance saved.")

    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(contamination=0.02, random_state=42)
    iso_flag = iso.fit_predict(Xs)
    outlier_count = int((iso_flag == -1).sum())
    pd.Series(iso_flag).map(lambda v: 1 if v==-1 else 0).to_csv(out / "isolation_outlier_flag.csv", index=False)
    print("IsolationForest outliers:", outlier_count)

    try:
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=4, random_state=0)
        sample_size = min(2000, Xs.shape[0])
        kmeans.fit(Xs.sample(n=sample_size, random_state=0))
        clusters = kmeans.predict(Xs)
        pd.Series(clusters).to_csv(out / "kmeans_clusters.csv", index=False)
        print("KMeans clusters saved.")
    except Exception:
        pass

    if "label" in df.columns:
        y = df["label"].values
        y_binary = np.where((y == 1) | (y == '1') | (y == True), 1, 0)
        from sklearn.model_selection import StratifiedKFold, cross_validate
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scoring = ["precision", "recall", "f1", "roc_auc"]
        res = cross_validate(clf, Xs, y_binary, cv=skf, scoring=scoring, return_train_score=False, n_jobs=-1)
        pd.DataFrame(res).to_csv(out / "supervised_cv_results.csv", index=False)
        print("Supervised CV results saved.")

        clf.fit(Xs, y_binary)
        importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        importances.head(50).to_csv(out / "feature_importances_top50.csv", index=True)

        try:
            import shap
            explainer = shap.TreeExplainer(clf)
            sample_n = min(1000, Xs.shape[0])
            Xs_sample = Xs.sample(n=sample_n, random_state=0)
            shap_values = explainer.shap_values(Xs_sample)
            if isinstance(shap_values, list):
                shap_summary = np.abs(shap_values).mean(axis=1).mean(axis=0)
            else:
                shap_summary = np.abs(shap_values).mean(axis=0)
            shap_df = pd.Series(shap_summary, index=X.columns).sort_values(ascending=False)
            shap_df.head(50).to_csv(out / "shap_importance_top50.csv", index=True)

            import matplotlib.pyplot as plt
            plt.figure(figsize=(6,8))
            shap.summary_plot(shap_values, Xs_sample, show=False, plot_type="bar")
            plt.tight_layout()
            plt.savefig(out / "shap_summary_bar.png", dpi=150)
            plt.close()
            print("SHAP summary saved.")
        except Exception as e:
            print("SHAP skipped or failed:", e)

    with open(out / "report.txt", "w", encoding="utf-8") as f:
        f.write(f"Data file: {data_fp.name}\n")
        f.write(f"Rows: {df_orig.shape[0]}, Cols: {df_orig.shape[1]}\n")
        f.write(f"Dropped cols (> {thresh*100}% missing): {len(drop_cols)}\n")
        f.write(f"Constant cols: {len(const_cols)}\n")
        if "label" in df.columns:
            f.write("Labels attached. See supervised_cv_results.csv\n")
        f.write(f"IsolationForest outliers: {outlier_count}\n")
        f.write("Files saved in folder: analysis_results\n")
    print("Report saved to", out / "report.txt")

if __name__ == "__main__":
    main()
