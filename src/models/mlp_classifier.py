"""Rede neural (MLP raso) para o mesmo problema do ProbabilisticPerceptron.

Reaproveita a mesma matriz de features, o mesmo StandardScaler e o mesmo split
temporal — só troca a arquitetura: 1 camada oculta com ativação ReLU em vez de
uma fronteira linear. O ProbabilisticPerceptron vira a baseline avançada
(interpretável, sem camada oculta); este MLP é o modelo de rede neural.
"""
from sklearn.neural_network import MLPClassifier


def build_mlp(cfg):
    m = cfg["mlp"]
    return MLPClassifier(
        hidden_layer_sizes=tuple(m["hidden_layer_sizes"]),
        activation=m["activation"],
        solver=m["solver"],
        alpha=m["alpha"],
        max_iter=m["max_iter"],
        early_stopping=m["early_stopping"],
        n_iter_no_change=m["early_stopping_patience"],
        random_state=m["random_seed"],
    )
