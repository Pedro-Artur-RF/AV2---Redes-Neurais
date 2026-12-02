"""Estágio 01: limpeza do CSV bruto e expansão para painel (Personagem x Versão)."""
import json
import numpy as np
import pandas as pd
from src.common import vkey, p, load_config, set_seed


def load_raw(cfg):
    # versões DEVEM ser lidas como string (senão '4.10' vira 4.1 e a ordem quebra)
    return pd.read_csv(
        p(cfg, "raw_csv"), encoding="utf-8-sig",
        dtype={"Versao_Lancamento": str, "Versao_Banner": str, "Ultimo_Banner_Versao": str},
    )


def build_panel(cfg=None):
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    out = p(cfg, "interim_dir")
    out.mkdir(parents=True, exist_ok=True)
    dpv = cfg["time"]["days_per_version"]
    raw = load_raw(cfg)

    # FILTER_FUTURE_RECORDS
    fut_min = vkey(cfg["filter"]["future_version_min"])
    is_future = (raw["Dias_Desde_Ultimo_Banner"] < 0) | raw["Versao_Banner"].map(lambda v: vkey(v) >= fut_min)
    future = raw[is_future].copy()
    df = raw[~is_future].copy()
    future.to_csv(out / "future_records.csv", index=False, encoding="utf-8-sig")

    # ORDERED_VERSION_INDEX
    labels = sorted(set(df["Versao_Banner"]) | set(df["Versao_Lancamento"]), key=vkey)
    labels = [v for v in labels if vkey(v) < fut_min]
    vmap = {v: i for i, v in enumerate(labels)}
    assert labels[-1] == cfg["filter"]["last_concluded_version"], labels[-3:]
    v_max = len(labels) - 1
    df["v_idx"] = df["Versao_Banner"].map(vmap)
    df["v_start"] = df["Versao_Lancamento"].map(vmap)

    # TAG_CHRONICLED_WISH (nível de versão: nº de linhas de banner da versão)
    n_rows = df.groupby("Versao_Banner").size()
    chron = set(cfg["chronicled"]["versions_hint"]) | set(
        n_rows[n_rows >= cfg["chronicled"]["auto_detect_min_rows"]].index)
    chron_idx = sorted(vmap[v] for v in chron if v in vmap)
    df["is_chronicled_banner"] = df["v_idx"].isin(chron_idx).astype(int)

    # Tabela de aparições (1 linha por Personagem x versão)
    app = (df.sort_values(["Personagem", "v_idx"])
             .drop_duplicates(["Personagem", "v_idx"])
             [["Personagem", "Raridade", "v_start", "v_idx", "is_chronicled_banner",
               "Dias_Desde_Banner_Anterior"]].reset_index(drop=True))

    # RECONSTRUCT_NULL_INTERVALS
    app["intervalo_versoes"] = app.groupby("Personagem")["v_idx"].diff()
    app["intervalo_dias"] = app["Dias_Desde_Banner_Anterior"].where(
        app["Dias_Desde_Banner_Anterior"].notna(), app["intervalo_versoes"] * dpv)
    app = app.drop(columns="Dias_Desde_Banner_Anterior")
    app.to_parquet(out / "appearances.parquet", index=False)

    # CROSS_JOIN_PANEL + TARGET_ASSIGNMENT
    chars = app.groupby("Personagem").agg(Raridade=("Raridade", "first"), v_start=("v_start", "min")).reset_index()
    appeared = set(zip(app["Personagem"], app["v_idx"]))
    rows = []
    for r in chars.itertuples(index=False):
        for v in range(r.v_start + 1, v_max + 1):
            rows.append((r.Personagem, r.Raridade, r.v_start, v, int((r.Personagem, v) in appeared)))
    panel = pd.DataFrame(rows, columns=["Personagem", "Raridade", "v_start", "v_idx", "y"])
    panel["Versao_Banner"] = panel["v_idx"].map(lambda i: labels[i])
    panel["is_chronicled_banner"] = panel["v_idx"].isin(chron_idx).astype(int)
    panel.to_parquet(out / "panel_dataset.parquet", index=False)

    meta = {"labels": labels, "v_max": v_max, "chronicled_idx": chron_idx,
            "chronicled_labels": [labels[i] for i in chron_idx]}
    (out / "version_map.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[build] linhas brutas={len(raw)} | futuras removidas={len(future)} | versões={len(labels)} (v_max={labels[-1]})")
    print(f"[build] personagens={len(chars)} | painel={len(panel)} linhas | positivos={panel.y.sum()} ({panel.y.mean():.1%})")
    print(f"[build] versões 'chronicled' marcadas: {meta['chronicled_labels']}")
    return panel, app, meta


if __name__ == "__main__":
    build_panel()
