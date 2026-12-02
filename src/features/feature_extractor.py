"""Estágio 02: features determinísticas. Para o alvo v_idx só usa informação de idx <= v_idx-1."""
import json
import numpy as np
import pandas as pd
from src.common import p, load_config, load_meta

FEATURE_COLUMNS = [
    "versoes_desde_ultimo_banner", "dias_desde_ultimo_banner", "media_historica_espera_versoes",
    "razao_espera_historica", "raridade_5_estrelas", "total_reruns_anteriores",
    "idade_no_jogo_versoes", "eh_primeiro_rerun", "subversao_ciclo", "densidade_slots_versao",
]


def version_label(idx, labels):
    """Rótulo da versão idx; para a próxima versão (idx == len(labels)) assume minor+1 do último patch."""
    if idx < len(labels):
        return labels[idx]
    major, minor = labels[-1].split(".")
    return f"{major}.{int(minor) + (idx - len(labels) + 1)}"


def compute_features(rows, appearances, meta, cfg):
    """rows: Personagem, Raridade, v_idx (alvo), v_start. appearances: histórico completo (usa só < v_idx)."""
    dpv = cfg["time"]["days_per_version"]
    labels, chron = meta["labels"], set(meta["chronicled_idx"])
    n_ver = max(len(labels), int(rows["v_idx"].max()) + 1) + 1
    default_wait = cfg["features"]["default_wait_versions"]
    win = cfg["features"]["density_window"]

    hist = {k: np.sort(g["v_idx"].to_numpy()) for k, g in appearances.groupby("Personagem")}
    rarity_of = appearances.groupby("Personagem")["Raridade"].first().to_dict()

    # média global causal de intervalos por raridade, indexada pelo fim do intervalo
    s = {r: np.zeros(n_ver + 1) for r in ("5 Estrelas", "4 Estrelas")}
    c = {r: np.zeros(n_ver + 1) for r in s}
    for name, a in hist.items():
        for end, gap in zip(a[1:], np.diff(a)):
            s[rarity_of[name]][end] += gap
            c[rarity_of[name]][end] += 1
    cs = {r: np.concatenate([[0], np.cumsum(s[r])]) for r in s}   # cs[k] = soma dos intervalos com fim < k
    cc = {r: np.concatenate([[0], np.cumsum(c[r])]) for r in c}

    # densidade: nº de personagens em banner por versão (só versões ANTERIORES ao alvo, sem chronicled)
    slots = appearances.groupby("v_idx").size().reindex(range(n_ver), fill_value=0).astype(float)
    ok = np.array([i not in chron for i in range(n_ver)])
    global_slots = slots[ok & (slots > 0)].mean()

    out = []
    for r in rows.itertuples(index=False):
        a = hist[r.Personagem]
        v = int(r.v_idx)
        prior = a[a < v]
        last = prior[-1]
        gaps = np.diff(prior)
        if len(gaps):
            mean_wait = gaps.mean()
        elif cc[r.Raridade][v] > 0:
            mean_wait = cs[r.Raridade][v] / cc[r.Raridade][v]
        else:
            mean_wait = default_wait
        since = v - last
        prev = [i for i in range(max(0, v - win), v) if ok[i] and slots[i] > 0]
        dens = float(np.mean([slots[i] for i in prev])) if prev else float(global_slots)
        n_reruns = len(prior) - 1
        out.append((
            since, since * dpv, mean_wait, since / (mean_wait + 1e-5),
            int(r.Raridade == "5 Estrelas"), n_reruns, v - int(r.v_start), int(n_reruns == 0),
            int(version_label(v, labels).split(".")[1]), dens,
        ))
    feats = pd.DataFrame(out, columns=FEATURE_COLUMNS, index=rows.index)
    return pd.concat([rows.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def verify_no_leakage(panel, appearances, meta, cfg, n=60, seed=42):
    """Recalcula features de uma amostra apagando TODO o futuro (idx >= v_idx); deve dar o mesmo resultado."""
    samp = panel.sample(n=min(n, len(panel)), random_state=seed)
    full = compute_features(samp, appearances, meta, cfg)
    for _, r in samp.iterrows():
        trunc = appearances[appearances["v_idx"] < r.v_idx]
        one = compute_features(samp.loc[[_]], trunc, meta, cfg)
        a = full[(full.Personagem == r.Personagem) & (full.v_idx == r.v_idx)][FEATURE_COLUMNS].to_numpy(float)
        b = one[FEATURE_COLUMNS].to_numpy(float)
        # a densidade global de fallback pode divergir só se não houver versões anteriores válidas
        assert np.allclose(a, b, atol=1e-6), f"VAZAMENTO em {r.Personagem} v_idx={r.v_idx}"
    print(f"[features] teste de vazamento OK em {len(samp)} linhas amostradas")


def build_features(cfg=None):
    cfg = cfg or load_config()
    d = p(cfg, "interim_dir")
    panel = pd.read_parquet(d / "panel_dataset.parquet")
    app = pd.read_parquet(d / "appearances.parquet")
    meta = load_meta(cfg)
    base = panel[["Personagem", "Raridade", "Versao_Banner", "v_idx", "v_start", "is_chronicled_banner", "y"]]
    verify_no_leakage(base, app, meta, cfg)
    fm = compute_features(base, app, meta, cfg)
    out = p(cfg, "processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    fm.to_parquet(out / "feature_matrix.parquet", index=False)
    print(f"[features] matriz {fm.shape} salva; NaN={int(fm[FEATURE_COLUMNS].isna().sum().sum())}")
    return fm


if __name__ == "__main__":
    build_features()
