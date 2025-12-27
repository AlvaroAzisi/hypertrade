# train_model.py
import pandas as pd
import argparse
import os
from pathlib import Path
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import json


def train_model(features: str, output: str, algo: str, test_size: float, seed: int):
    print(f"📂 Loading features from: {features}")
    df = pd.read_csv(features)
    df.dropna(inplace=True)

    target_col = 'target'
    exclude_cols = ['datetime', target_col]
    X = df.drop(columns=exclude_cols, errors='ignore')
    y = df[target_col]

    # Encode categorical features
    for col in X.select_dtypes(include=['object', 'category']).columns:
        print(f"🔠 Encoding categorical feature: {col}")
        X[col] = X[col].astype('category').cat.codes

    # Drop constant features
    constant_cols = [c for c in X.columns if X[c].nunique() <= 1]
    if constant_cols:
        print(f"🗑️ Dropping constant features: {constant_cols}")
        X.drop(columns=constant_cols, inplace=True)

    # Handle class imbalance
    pos_count = (y == 1).sum()
    neg_count = (y == 0).sum()
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(f"⚖️ Class distribution: positives={pos_count}, negatives={neg_count}, scale_pos_weight={scale_pos_weight:.2f}")

    # Time-based split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False)

    # Initialize model
    if algo == 'rf':
        print("🌲 Using RandomForestClassifier with class_weight='balanced'")
        model = RandomForestClassifier(n_estimators=200, random_state=seed, class_weight='balanced')
    else:
        print("💡 Using LightGBMClassifier with scale_pos_weight")
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=-1,
            scale_pos_weight=scale_pos_weight,
            random_state=seed
        )

    # Hyperparameter tuning for LGBM
    if algo == 'lgbm':
        print("🔍 Running hyperparameter tuning (LGBM)...")
        tscv = TimeSeriesSplit(n_splits=5)
        params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [-1, 7, 9, 12],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'min_child_samples': [1, 10, 20],
            'reg_alpha': [0, 0.01, 0.1],
            'reg_lambda': [0, 0.01, 0.1]
        }
        search = RandomizedSearchCV(
            model, params, n_iter=10, cv=tscv,
            scoring='roc_auc', n_jobs=1,
            random_state=seed, error_score='raise'
        )
        try:
            search.fit(X_train, y_train)
            model = search.best_estimator_
            print('🎯 Best hyperparameters:', search.best_params_)
        except Exception as e:
            print(f"⚠️ Hyperparameter tuning skipped due to error: {e}")

    # Final training
    print(f"🂵 Training {algo.upper()} model on {len(X_train)} samples...")
    model.fit(X_train, y_train)

    # Feature importance analysis
    if hasattr(model, 'feature_importances_'):
        importance = dict(zip(X.columns, model.feature_importances_))
        unused = [k for k, v in importance.items() if v == 0.0]
        if unused:
            print(f"📉 Dropping unused features: {unused}")

    # Save feature list
    feature_list = list(X.columns)
    feature_path = output.replace('.pkl', '_features.json')
    with open(feature_path, 'w') as f:
        json.dump(feature_list, f)
    print(f"📁 Feature list saved to: {feature_path}")

    # Evaluation
    y_pred = model.predict(X_test)
    print('\n📊 Classification Report:')
    print(classification_report(y_test, y_pred, digits=4))
    print('📉 Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    try:
        roc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"🔥 ROC AUC Score: {roc:.4f}")
    except Exception:
        print("⚠️ ROC AUC undefined, skipped.")

    # Save model
    os.makedirs(os.path.dirname(output), exist_ok=True)
    joblib.dump(model, output)
    print(f"💾 Model saved to: {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ML trading model')
    parser.add_argument('--features', required=True)
    parser.add_argument('--output')
    parser.add_argument('--algo', choices=['lgbm', 'rf'], default='lgbm')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not args.output:
        stem = Path(args.features).stem
        args.output = f"models/model_{stem}_{args.algo}.pkl"

    train_model(args.features, args.output, args.algo, args.test_size, args.seed)
