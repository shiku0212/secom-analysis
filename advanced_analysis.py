"""
SECOM 심화 분석: 준지도 학습 + 액티브 러닝
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.semi_supervised import LabelPropagation, SelfTrainingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess():
    """데이터 로드 및 전처리"""
    base = Path(r"c:\Users\knuser\Documents\secom")
    
    # 데이터 로드
    X = pd.read_csv(base / "secom.data", header=None, sep=r'\s+', engine="python")
    labels_raw = pd.read_csv(base / "secom_labels.data", header=None, sep=" ", quotechar='"')
    y = np.where(labels_raw.iloc[:,0].values == 1, 1, 0)
    
    print(f"원본 데이터: {X.shape}")
    print(f"라벨 분포: {np.bincount(y)}")
    
    # 결측 처리
    miss = X.isna().mean()
    drop_cols = miss[miss > 0.5].index.tolist()
    const_cols = X.nunique(dropna=True)[X.nunique(dropna=True) <= 1].index.tolist()
    drop_all = list(set(drop_cols + const_cols))
    
    X_clean = X.drop(columns=drop_all).copy()
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X_clean), columns=X_clean.columns)
    
    # 스케일링
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)
    
    print(f"전처리 후: {X_scaled.shape}")
    return X_scaled.values, y, X_imputed.values

def analysis_outliers(X, y):
    """1. 이상치 분석 및 신뢰도 점수"""
    print("\n" + "="*60)
    print("1. 이상치 탐지 (Isolation Forest)")
    print("="*60)
    
    iso = IsolationForest(contamination=0.02, random_state=42)
    outlier_flags = iso.fit_predict(X)
    outlier_scores = iso.score_samples(X)
    
    # 이상치 샘플의 실제 라벨 확인
    outlier_mask = outlier_flags == -1
    outlier_indices = np.where(outlier_mask)[0]
    
    print(f"탐지된 이상치: {outlier_mask.sum()}/1567 (2%)")
    print(f"\n이상치 중 실제 불량 비율:")
    if outlier_mask.sum() > 0:
        defective_ratio = y[outlier_mask].sum() / outlier_mask.sum()
        print(f"  불량: {y[outlier_mask].sum()}/{outlier_mask.sum()} ({100*defective_ratio:.1f}%)")
        print(f"  정상: {(1-y[outlier_mask]).sum()}/{outlier_mask.sum()} ({100*(1-defective_ratio):.1f}%)")
    
    # 상위 이상치 샘플 추출
    outlier_score_sorted = np.argsort(outlier_scores)[:50]  # 상위 50개 (가장 이상함)
    
    df_outliers = pd.DataFrame({
        'idx': outlier_score_sorted,
        'outlier_score': outlier_scores[outlier_score_sorted],
        'actual_label': y[outlier_score_sorted],
        'is_anomaly': outlier_flags[outlier_score_sorted] == -1
    })
    
    out_dir = Path(r"c:\Users\knuser\Documents\secom\analysis_results")
    df_outliers.to_csv(out_dir / "outlier_analysis_top50.csv", index=False)
    print(f"\n이상치 상위 50개 저장: outlier_analysis_top50.csv")
    print("\n샘플 (상위 10개):")
    print(df_outliers.head(10))
    
    return outlier_indices, outlier_scores

def semi_supervised_learning(X, y):
    """2. 준지도 학습 (Label Propagation + Self-Training)"""
    print("\n" + "="*60)
    print("2. 준지도 학습 (Label Propagation)")
    print("="*60)
    
    # y_partial: 일부는 라벨 있음, 나머지는 -1 (미라벨)
    # 시뮬레이션: 실제로는 엔지니어가 100-200개 라벨링
    y_partial = y.copy().astype(float)
    
    # 라벨링 전략: 불량 샘플은 100% 라벨, 정상 샘플 30% 만 라벨
    defective_mask = y == 1
    normal_mask = y == 0
    
    defective_indices = np.where(defective_mask)[0]
    normal_indices = np.where(normal_mask)[0]
    
    # 정상 샘플 30%만 라벨 남김
    normal_to_label = int(len(normal_indices) * 0.30)
    labeled_normal = np.random.choice(normal_indices, size=normal_to_label, replace=False)
    all_labeled = np.concatenate([defective_indices, labeled_normal])
    
    unlabeled_mask = np.ones(len(y), dtype=bool)
    unlabeled_mask[all_labeled] = False
    
    y_partial[unlabeled_mask] = -1
    
    print(f"라벨링 시뮬레이션:")
    print(f"  라벨 있음: {(y_partial != -1).sum()} ({100*(y_partial != -1).sum()/len(y):.1f}%)")
    print(f"    - 불량(1): {(y_partial == 1).sum()}")
    print(f"    - 정상(0): {(y_partial == 0).sum()}")
    print(f"  미라벨: {(y_partial == -1).sum()}")
    
    # Label Propagation
    print("\n라벨 전파 실행 중...")
    lp = LabelPropagation(n_neighbors=7, kernel='rbf', gamma=0.1)
    lp.fit(X, y_partial)
    y_pred_lp = lp.predict(X)
    
    # 전파 성능 평가 (실제 라벨과 비교)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    acc = accuracy_score(y, y_pred_lp)
    prec = precision_score(y, y_pred_lp, zero_division=0)
    rec = recall_score(y, y_pred_lp, zero_division=0)
    f1 = f1_score(y, y_pred_lp, zero_division=0)
    
    print(f"\nLabel Propagation 성능:")
    print(f"  정확도(Accuracy): {acc:.3f}")
    print(f"  정밀도(Precision): {prec:.3f}")
    print(f"  재현율(Recall): {rec:.3f}")
    print(f"  F1 Score: {f1:.3f}")
    
    # Self-Training (Bootstrap)
    print("\nSelf-Training 실행 중...")
    base_clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    self_train = SelfTrainingClassifier(base_estimator=base_clf, threshold=0.8)
    self_train.fit(X, y_partial)
    y_pred_st = self_train.predict(X)
    
    acc_st = accuracy_score(y, y_pred_st)
    prec_st = precision_score(y, y_pred_st, zero_division=0)
    rec_st = recall_score(y, y_pred_st, zero_division=0)
    f1_st = f1_score(y, y_pred_st, zero_division=0)
    
    print(f"\nSelf-Training 성능:")
    print(f"  정확도(Accuracy): {acc_st:.3f}")
    print(f"  정밀도(Precision): {prec_st:.3f}")
    print(f"  재현율(Recall): {rec_st:.3f}")
    print(f"  F1 Score: {f1_st:.3f}")
    
    results_semi = pd.DataFrame({
        'method': ['Label Propagation', 'Self-Training'],
        'accuracy': [acc, acc_st],
        'precision': [prec, prec_st],
        'recall': [rec, rec_st],
        'f1_score': [f1, f1_st]
    })
    
    out_dir = Path(r"c:\Users\knuser\Documents\secom\analysis_results")
    results_semi.to_csv(out_dir / "semi_supervised_results.csv", index=False)
    print(f"\n결과 저장: semi_supervised_results.csv")
    
    return y_pred_lp, y_pred_st

def active_learning_simulation(X, y, X_raw):
    """3. 액티브 러닝 시뮬레이션"""
    print("\n" + "="*60)
    print("3. 액티브 러닝 (Uncertainty Sampling)")
    print("="*60)
    
    # 초기: 각 클래스에서 무작위 샘플 선택
    np.random.seed(42)
    defective_indices = np.where(y == 1)[0]
    normal_indices = np.where(y == 0)[0]
    
    initial_labeled = np.concatenate([
        np.random.choice(defective_indices, size=min(10, len(defective_indices)), replace=False),
        np.random.choice(normal_indices, size=20, replace=False)
    ])
    
    y_partial = np.full(len(y), -1, dtype=float)
    y_partial[initial_labeled] = y[initial_labeled]
    
    print(f"초기 라벨: {(y_partial != -1).sum()}개")
    
    # 5 라운드 반복: 각 라운드에서 불확실한 샘플 30개 추가
    active_results = []
    
    for round_num in range(1, 6):
        print(f"\n--- Round {round_num} ---")
        
        # 현재 모델 학습
        labeled_mask = y_partial != -1
        clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        clf.fit(X[labeled_mask], y_partial[labeled_mask].astype(int))
        
        # 미라벨 샘플에 대해 예측 확률 계산
        unlabeled_mask = y_partial == -1
        if unlabeled_mask.sum() == 0:
            print("모든 샘플이 라벨링됨!")
            break
        
        proba = clf.predict_proba(X[unlabeled_mask])
        # 불확실도 = max(p0, p1)와 0.5의 차이 (0에 가까울수록 불확실)
        uncertainty = 0.5 - np.abs(np.max(proba, axis=1) - 0.5)
        
        # 상위 불확실한 30개 선택
        top_uncertain_indices = np.argsort(-uncertainty)[:30]
        unlabeled_indices = np.where(unlabeled_mask)[0]
        selected_indices = unlabeled_indices[top_uncertain_indices]
        
        # 시뮬레이션: 엔지니어가 라벨링 (실제로는 y 사용)
        y_partial[selected_indices] = y[selected_indices]
        
        # 현재 성능 평가
        y_pred = clf.predict(X)
        acc = (y_pred == y).mean()
        if (y_pred == 1).sum() > 0:
            prec = ((y_pred == 1) & (y == 1)).sum() / (y_pred == 1).sum()
            rec = ((y_pred == 1) & (y == 1)).sum() / (y == 1).sum()
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        else:
            prec = rec = f1 = 0
        
        print(f"라벨 개수: {(y_partial != -1).sum()}")
        print(f"정확도: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")
        
        active_results.append({
            'round': round_num,
            'labeled_count': (y_partial != -1).sum(),
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        })
    
    df_active = pd.DataFrame(active_results)
    out_dir = Path(r"c:\Users\knuser\Documents\secom\analysis_results")
    df_active.to_csv(out_dir / "active_learning_progress.csv", index=False)
    print(f"\n액티브 러닝 진행 저장: active_learning_progress.csv")
    print("\n최종 결과:")
    print(df_active)

def feature_analysis_importance(X):
    """4. 피처 중요도 재분석"""
    print("\n" + "="*60)
    print("4. 차원축소 기반 피처 분석")
    print("="*60)
    
    # PCA로 상위 피처 식별
    pca = PCA(n_components=50)
    pca.fit(X)
    
    print(f"\nPCA 성분별 분산:")
    for i in range(min(10, len(pca.explained_variance_ratio_))):
        print(f"  PC{i+1}: {pca.explained_variance_ratio_[i]:.4f} ({100*pca.explained_variance_ratio_[i]:.2f}%)")
    
    print(f"\n누적 분산:")
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    for threshold in [0.80, 0.90, 0.95, 0.99]:
        n_comp = (cumsum >= threshold).argmax() + 1
        print(f"  {threshold*100:.0f}% 설명: {n_comp}개 성분")

def main():
    print("SECOM 심화 분석 시작...")
    print("="*60)
    
    # 데이터 로드 및 전처리
    X, y, X_raw = load_and_preprocess()
    
    # 1. 이상치 분석
    outlier_indices, outlier_scores = analysis_outliers(X, y)
    
    # 2. 준지도 학습
    y_pred_lp, y_pred_st = semi_supervised_learning(X, y)
    
    # 3. 액티브 러닝
    active_learning_simulation(X, y, X_raw)
    
    # 4. 피처 분석
    feature_analysis_importance(X)
    
    print("\n" + "="*60)
    print("심화 분석 완료!")
    print("생성된 파일:")
    print("  - outlier_analysis_top50.csv")
    print("  - semi_supervised_results.csv")
    print("  - active_learning_progress.csv")
    print("="*60)

if __name__ == "__main__":
    main()
