from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor


def get_model_candidates(random_state: int):
    """Return regression models suitable for tabular prediction."""
    et_regularized = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=10,
        max_features=0.7,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
    catboost_model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.025,
        depth=4,
        l2_leaf_reg=10.0,
        random_seed=random_state,
        verbose=0,
    )
    ridge_model = Ridge(alpha=50.0)

    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=random_state,
        ),
        "catboost": catboost_model,
        "xgboost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            n_jobs=-1,
        ),
        "ensemble_voting": VotingRegressor(
            estimators=[
                ("extra_trees", et_regularized),
                ("catboost", catboost_model),
                ("ridge", ridge_model),
            ]
        ),
    }
