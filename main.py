"""Orquestrador CLI: build -> train -> evaluate -> predict.   Uso: python main.py [build|train|evaluate|predict|all]"""
import argparse
from src.common import load_config, set_seed


def main():
    ap = argparse.ArgumentParser(description="genshin-rerun-predictor")
    ap.add_argument("stage", nargs="?", default="all", choices=["build", "train", "evaluate", "predict", "all"])
    ap.add_argument("--config", default="configs/hyperparams.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    if a.stage in ("build", "all"):
        from src.data_engineering.panel_builder import build_panel
        from src.features.feature_extractor import build_features
        build_panel(cfg); build_features(cfg)
    if a.stage in ("train", "all"):
        from src.training.trainer import train
        train(cfg)
    if a.stage in ("evaluate", "all"):
        from src.evaluation.metrics import evaluate
        evaluate(cfg)
    if a.stage in ("predict", "all"):
        from src.inference.predictor import predict_next_patch
        predict_next_patch(cfg)


if __name__ == "__main__":
    main()
