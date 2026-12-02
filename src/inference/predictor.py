"""Estágio 06: simula o próximo patch (+1 versão, +42 dias) e ranqueia por probabilidade."""
import joblib
import pandas as pd
from src.common import p, load_config, load_meta, set_seed
from src.features.feature_extractor import FEATURE_COLUMNS, compute_features, version_label


def predict_next_patch(cfg=None):
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    meta = load_meta(cfg)
    app = pd.read_parquet(p(cfg, "interim_dir") / "appearances.parquet")
    target = meta["v_max"] + 1                       # estado em '7.1' avançado 1 versão (+1 versão, +42 dias)
    next_label = version_label(target, meta["labels"])

    chars = (app.groupby("Personagem").agg(Raridade=("Raridade", "first"), v_start=("v_start", "min")).reset_index())
    chars["v_idx"] = target
    fm = compute_features(chars, app, meta, cfg)     # mesmo código do treino => zero divergência treino/inferência

    scaler, model = joblib.load(p(cfg, "scaler")), joblib.load(p(cfg, "model"))
    fm["probabilidade_rerun"] = model.predict_proba(scaler.transform(fm[FEATURE_COLUMNS]))[:, 1]

    last = app.groupby("Personagem")["v_idx"].max().map(lambda i: meta["labels"][i])
    fm["ultimo_banner_versao"] = fm["Personagem"].map(last)
    fm["lancado_na_ultima_versao"] = (fm["v_start"] == meta["v_max"]).astype(int)
    fut = pd.read_csv(p(cfg, "interim_dir") / "future_records.csv", encoding="utf-8-sig", dtype=str)
    announced = set(fut.loc[fut["Versao_Banner"] == next_label, "Personagem"])
    fm[f"ja_listado_no_csv_{next_label}"] = fm["Personagem"].isin(announced).astype(int)

    fm = fm.sort_values(["Raridade", "probabilidade_rerun"], ascending=[False, False])
    fm["rank_na_raridade"] = fm.groupby("Raridade").cumcount() + 1
    cols = ["Raridade", "rank_na_raridade", "Personagem", "probabilidade_rerun", "versoes_desde_ultimo_banner",
            "dias_desde_ultimo_banner", "total_reruns_anteriores", "ultimo_banner_versao",
            "lancado_na_ultima_versao", f"ja_listado_no_csv_{next_label}"]
    out = p(cfg, "reports_dir") / "next_patch_rerun_predictions.csv"
    fm[cols].round({"probabilidade_rerun": 4}).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[predict] patch alvo {next_label}: {len(fm)} personagens ranqueados -> {out.name}")
    for rar, k in (("5 Estrelas", cfg["evaluation"]["k_5star"]), ("4 Estrelas", cfg["evaluation"]["k_4star"])):
        print(f"  Top-{k} {rar}: " + ", ".join(fm[fm.Raridade == rar].head(k).Personagem))
    return fm[cols]


if __name__ == "__main__":
    predict_next_patch()
