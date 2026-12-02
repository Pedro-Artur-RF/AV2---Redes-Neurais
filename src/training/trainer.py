"""Estágio 04: split temporal, CV expanding-window, escalonamento sem vazamento e treino."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.common import vkey, p, load_config, load_meta, set_seed
from src.features.feature_extractor import FEATURE_COLUMNS
from src.models.probabilistic_perceptron import ProbabilisticPerceptron, VARIANTS
from src.models.mlp_classifier import build_mlp
from src.evaluation.metrics import basic_metrics


def assign_split(fm, meta, cfg):
    labels = meta["labels"]
    s = cfg["split"]
    idx = {l: i for i, l in enumerate(labels)}
    tr_max, val, test = idx[s["train_max"]], [idx[v] for v in s["val_versions"]], [idx[v] for v in s["test_versions"]]
    split = np.where(fm.v_idx <= tr_max, "train", np.where(fm.v_idx.isin(val), "val", np.where(fm.v_idx.isin(test), "test", "unused")))
    assert fm.loc[split == "train", "v_idx"].max() < fm.loc[split == "val", "v_idx"].min() \
        < fm.loc[split == "test", "v_idx"].min(), "VAZAMENTO TEMPORAL entre splits"
    return split, tr_max


def sample_weights(df, cfg):
    pol = cfg["chronicled"]["train_policy"]
    w = np.ones(len(df))
    if pol == "exclude":
        w[df.is_chronicled_banner.to_numpy() == 1] = 0.0
    elif pol == "downweight":
        w[df.is_chronicled_banner.to_numpy() == 1] = cfg["chronicled"]["downweight_factor"]
    return w


def make_model(cfg, variant):
    m = cfg["model"]
    return ProbabilisticPerceptron(variant=variant, learning_rate=m["learning_rate"], max_epochs=m["max_epochs"],
                                   l2_alpha=m["l2_alpha"], class_weight=m["class_weight"],
                                   early_stopping_patience=m["early_stopping_patience"], batch_size=m["batch_size"],
                                   lr_decay=m["lr_decay"], calibrate=m["calibrate"], random_state=m["random_seed"])


def fit_scaler_model(cfg, variant, tr, ho):
    """Scaler ajustado SÓ nas linhas de treino com peso > 0; modelo usa `ho` p/ early stopping e Platt."""
    w = sample_weights(tr, cfg)
    scaler = StandardScaler().fit(tr.loc[w > 0, FEATURE_COLUMNS])
    model = make_model(cfg, variant).fit(
        scaler.transform(tr[FEATURE_COLUMNS]), tr.y, sample_weight=w,
        X_val=scaler.transform(ho[FEATURE_COLUMNS]), y_val=ho.y)
    return scaler, model


def fit_mlp(cfg, scaler, tr):
    """Treina o MLP (rede neural) sobre o MESMO scaler/split do perceptron.

    sample_weight não é suportado pelo MLPClassifier do sklearn, então a
    política 'exclude'/'downweight' de versões chronicled é aplicada por
    filtragem de linhas em vez de peso — efeito equivalente ao `exclude`
    do perceptron (linhas com peso 0 não entram no treino do MLP).
    """
    w = sample_weights(tr, cfg)
    tr_mlp = tr.loc[w > 0]
    return build_mlp(cfg).fit(scaler.transform(tr_mlp[FEATURE_COLUMNS]), tr_mlp.y)


def train(cfg=None):
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    meta = load_meta(cfg)
    fm = pd.read_parquet(p(cfg, "processed_dir") / "feature_matrix.parquet")
    fm["split"], tr_max = assign_split(fm, meta, cfg)
    fm[["split"]].to_parquet(p(cfg, "processed_dir") / "split_assignment.parquet", index=False)
    tr, va = fm[fm.split == "train"], fm[fm.split == "val"]
    print(f"[train] treino={len(tr)} val={len(va)} teste={(fm.split=='test').sum()} | max(train)={tr.v_idx.max()} < min(val)={va.v_idx.min()} < min(test)={fm[fm.split=='test'].v_idx.min()}")

    # Expanding window: a cada fold o treino cresce 1 versão; early stopping/Platt usam a cauda temporal do treino
    n_ho = cfg["split"]["cv_internal_holdout_versions"]
    folds = []
    for k, vi in enumerate(sorted(va.v_idx.unique())):
        fold_all = fm[fm.v_idx < vi]
        cut = vi - n_ho
        sc, mdl = fit_scaler_model(cfg, cfg["model"]["variant"], fold_all[fold_all.v_idx < cut], fold_all[fold_all.v_idx >= cut])
        d = fm[fm.v_idx == vi]
        m = basic_metrics(d.y, mdl.predict_proba(sc.transform(d[FEATURE_COLUMNS]))[:, 1])
        folds.append({"versao": meta["labels"][vi], **m})
    cv = pd.DataFrame(folds)
    print("[train] expanding-window (1 versão por fold):\n" + cv.round(3).to_string(index=False))

    # Treino final por variante: treino <= 6.2, early stopping + Platt em 6.3–6.5, teste intocado
    models, scaler = {}, None
    for variant in VARIANTS:
        scaler, models[variant] = fit_scaler_model(cfg, variant, tr, va)
        mm = models[variant]
        print(f"[train] {variant}: épocas={mm.n_iter_} melhor_época={mm.best_epoch_}")
    primary = models[cfg["model"]["variant"]]

    # Rede neural (MLP): mesmo scaler e mesmo split do perceptron; é o modelo principal da avaliação.
    mlp = fit_mlp(cfg, scaler, tr)
    print(f"[train] mlp: iterações={mlp.n_iter_} loss_final={mlp.loss_:.4f}")

    p(cfg, "scaler").parent.mkdir(parents=True, exist_ok=True)
    p(cfg, "model").parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, p(cfg, "scaler"))
    joblib.dump(primary, p(cfg, "model"))
    joblib.dump(models, p(cfg, "model").with_name("all_variants.joblib"))
    joblib.dump(mlp, p(cfg, "model").with_name("mlp_model.joblib"))
    (p(cfg, "reports_dir")).mkdir(exist_ok=True)
    cv.to_csv(p(cfg, "reports_dir") / "expanding_window_cv.csv", index=False)
    pd.Series(mlp.loss_curve_, name="loss").to_csv(p(cfg, "reports_dir") / "mlp_loss_curve.csv", index_label="iteracao")
    return models, mlp


if __name__ == "__main__":
    train()
