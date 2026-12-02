"""Estágio 05: métricas (PR-AUC, Brier, Log-Loss, Hit Rate@K) e relatórios."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from src.common import p, load_config, load_meta
from src.features.feature_extractor import FEATURE_COLUMNS
import joblib


def basic_metrics(y, prob):
    y, prob = np.asarray(y), np.clip(np.asarray(prob, float), 1e-12, 1 - 1e-12)
    return {"n": int(len(y)), "prevalence": float(y.mean()),
            "pr_auc": float(average_precision_score(y, prob)),
            "brier_score": float(brier_score_loss(y, prob)),
            "log_loss": float(log_loss(y, prob, labels=[0, 1]))}


def hit_rate_at_k(df, prob_col, k5, k4):
    """Por versão e raridade: top-K pela probabilidade. hit_rate = acertos / reruns reais; precision = acertos / K."""
    rows = []
    for (v, rar), g in df.groupby(["Versao_Banner", "Raridade"], sort=False):
        k = k5 if rar == "5 Estrelas" else k4
        top = g.nlargest(k, prob_col)
        hits, real = int(top["y"].sum()), int(g["y"].sum())
        rows.append({"versao": v, "raridade": rar, "k": k, "reruns_reais": real, "acertos_top_k": hits,
                     "hit_rate": hits / real if real else np.nan, "precision_at_k": hits / k})
    return pd.DataFrame(rows)


def importance_table(model, scaler):
    w = model.coef_
    return (pd.DataFrame({"feature": FEATURE_COLUMNS, "peso_padronizado": w, "abs_peso": np.abs(w)})
            .sort_values("abs_peso", ascending=False).reset_index(drop=True))


def evaluate(cfg=None):
    cfg = cfg or load_config()
    fm = pd.read_parquet(p(cfg, "processed_dir") / "feature_matrix.parquet")
    split = pd.read_parquet(p(cfg, "processed_dir") / "split_assignment.parquet")["split"]
    fm["split"] = split.to_numpy()
    scaler = joblib.load(p(cfg, "scaler"))
    models = joblib.load(p(cfg, "model").with_name("all_variants.joblib"))
    primary = joblib.load(p(cfg, "model"))
    mlp_path = p(cfg, "model").with_name("mlp_model.joblib")
    mlp = joblib.load(mlp_path) if mlp_path.exists() else None
    k5, k4 = cfg["evaluation"]["k_5star"], cfg["evaluation"]["k_4star"]

    summary = {"primary_variant": primary.variant, "models": {}, "baselines": {}, "hit_rate_at_k": {}}
    probs = {}
    for name, m in models.items():
        fm[f"p_{name}"] = m.predict_proba(scaler.transform(fm[FEATURE_COLUMNS]))[:, 1]
        probs[name] = f"p_{name}"
    if mlp is not None:
        # Modelo de rede neural: mesmo scaler/split dos perceptrons, entra no mesmo fluxo de métricas.
        fm["p_mlp"] = mlp.predict_proba(scaler.transform(fm[FEATURE_COLUMNS]))[:, 1]
        probs["mlp"] = "p_mlp"
    base_rate = fm.loc[fm.split == "train", "y"].mean()
    fm["p_baseline_prevalencia"] = base_rate
    fm["p_baseline_recencia"] = fm["versoes_desde_ultimo_banner"] / fm["versoes_desde_ultimo_banner"].max()
    fm["p_baseline_razao_espera"] = fm["razao_espera_historica"] / fm["razao_espera_historica"].max()

    for sp in ("val", "test"):
        d = fm[fm.split == sp]
        summary["models"].update({f"{n}__{sp}": basic_metrics(d.y, d[c]) for n, c in probs.items()})
        summary["baselines"].update({b: basic_metrics(d.y, d[f"p_{b}"]) for b in
                                     ("baseline_prevalencia", "baseline_recencia", "baseline_razao_espera")
                                     for sp2 in [sp]} if sp == "test" else {})
    dt = fm[(fm.split == "test")]
    dn = dt[dt.is_chronicled_banner == 0]
    for n, c in probs.items():
        summary["models"][f"{n}__test_sem_chronicled"] = basic_metrics(dn.y, dn[c])
        hr = hit_rate_at_k(dt, c, k5, k4)
        summary["hit_rate_at_k"][n] = {
            "por_versao": hr.round(3).to_dict(orient="records"),
            "media_hit_rate": {r: float(hr[hr.raridade == r].hit_rate.mean()) for r in hr.raridade.unique()},
            "media_precision_at_k": {r: float(hr[hr.raridade == r].precision_at_k.mean()) for r in hr.raridade.unique()},
        }
    for b in ("baseline_recencia", "baseline_razao_espera"):
        hr = hit_rate_at_k(dt, f"p_{b}", k5, k4)
        summary["hit_rate_at_k"][b] = {"media_hit_rate": {r: float(hr[hr.raridade == r].hit_rate.mean()) for r in hr.raridade.unique()}}

    rep = p(cfg, "reports_dir")
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    importance_table(primary, scaler).to_csv(rep / "feature_weights_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfeita")
    for n, c in probs.items():
        fr, mp = calibration_curve(dt.y, dt[c], n_bins=cfg["evaluation"]["calibration_bins"], strategy="quantile")
        ax.plot(mp, fr, "o-", label=n.replace("_", " "))
    ax.set_xlabel("probabilidade prevista"); ax.set_ylabel("frequência observada (teste)")
    ax.set_title("Curva de calibração — conjunto de teste temporal"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(rep / "calibration_curve.png", dpi=130); plt.close(fig)

    t = summary["models"]
    print("[evaluate] TESTE (6.6–7.1):")
    for n in probs:
        m = t[f"{n}__test"]
        print(f"  {n:32s} PR-AUC={m['pr_auc']:.3f} Brier={m['brier_score']:.3f} LogLoss={m['log_loss']:.3f}")
    for b, m in summary["baselines"].items():
        print(f"  {b:32s} PR-AUC={m['pr_auc']:.3f} Brier={m['brier_score']:.3f} LogLoss={m['log_loss']:.3f}")
    return summary
