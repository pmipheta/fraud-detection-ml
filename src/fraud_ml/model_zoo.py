"""Reusable model factory for the 11-model fraud bake-off."""
from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

LABELS = {"logistic_balanced": "Logistic", "lightgbm_balanced": "LightGBM", "xgboost_weighted": "XGBoost",
          "hist_gradient_boosting": "HistGB", "random_forest_balanced": "RandomForest", "catboost_balanced": "CatBoost",
          "extra_trees_balanced": "ExtraTrees", "decision_tree_balanced": "DecisionTree", "gaussian_nb": "GaussianNB",
          "sgd_logistic_balanced": "SGD Logistic", "lda": "LDA"}


def build_models(y_train) -> dict:
    """Return fresh unfitted models with fixed seeds and class-imbalance handling."""
    return {
        "logistic_balanced": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000)),
        "lightgbm_balanced": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, class_weight="balanced",
                                             random_state=42, n_jobs=-1, verbosity=-1),
        "xgboost_weighted": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                           scale_pos_weight=float((y_train == 0).sum() / max(1, (y_train == 1).sum())),
                                           min_child_weight=1, reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
                                           random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                                                 l2_regularization=1.0, class_weight="balanced", random_state=42),
        "random_forest_balanced": RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample",
                                                          n_jobs=-1, random_state=42),
        "catboost_balanced": CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
                                                 verbose=False, random_seed=42, thread_count=-1),
        "extra_trees_balanced": ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=42),
        "decision_tree_balanced": DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42),
        "gaussian_nb": GaussianNB(),
        "sgd_logistic_balanced": make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-4,
                                                                               class_weight="balanced", random_state=42)),
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }
