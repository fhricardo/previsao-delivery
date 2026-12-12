"""
Curso: Programação em Inteligência Artificial Generativa - SENAI-SP
Aula 03: Redes Neurais Artificiais com TensorFlow e Keras
Objetivo: Prever a complexidade de atendimento (Baixa vs Alta) através
          de uma rede MLP com camadas densas e regularização por Dropout.
Ambiente: macOS / Linux / Windows (Python 3.x)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def gerar_dados_complexidade():
    """Gera dados sintéticos de métricas de infraestrutura de suporte."""
    np.random.seed(42)
    amostras = 1200

    # Atributos: [linhas_de_log, tempo_latencia_ms, saltos_de_rede, tentativas_ssh]
    logs = np.random.exponential(scale=150, size=(amostras, 1))
    latencia = np.random.normal(loc=80, scale=35, size=(amostras, 1))
    saltos = np.random.randint(1, 15, size=(amostras, 1))
    tentativas = np.random.poisson(lam=3, size=(amostras, 1))

    X = np.hstack([logs, latencia, saltos, tentativas])

    # Regra lógica: Complexidade Alta (1) se latência e tentativas elevadas
    y = ((latencia[:, 0] > 95) & (tentativas[:, 0] >= 4) | (logs[:, 0] > 280)).astype(int)

    return X, y


def main():
    print("[-] 1. Preparação e escalonamento dos dados...")
    X, y = gerar_dados_complexidade()

    # Divisão: 70% Treino, 15% Validação, 15% Teste Final
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.1765, random_state=42, stratify=y_train_full
    )

    # O escalonamento é fundamental para a convergência suave dos gradientes
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"    - Treino: {X_train.shape[0]} amostras")
    print(f"    - Validação: {X_val.shape[0]} amostras")
    print(f"    - Teste: {X_test.shape[0]} amostras")

    print("\n[-] 2. Construção da arquitetura neural com Keras...")
    # Definição do modelo Sequencial
    model = Sequential([
        # Camada de entrada implícita com 4 atributos e primeira camada oculta de 32 neurônios
        Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
        Dropout(0.2),  # Desativa aleatoriamente 20% dos nós durante o treino

        # Segunda camada oculta
        Dense(16, activation="relu"),
        Dropout(0.2),

        # Camada de saída com 1 neurônio e ativação Sigmoid (probabilidade binária)
        Dense(1, activation="sigmoid")
    ])

    model.summary()

    print("\n[-] 3. Compilação do modelo com otimizador Adam...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Critério de parada antecipada caso a validação pare de melhorar
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    )

    print("\n[-] 4. Executando o treino com monitoramento de validação...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    print("\n[-] 5. Avaliação no conjunto de teste independente...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"    - Perda (*Loss*) de Teste: {test_loss:.4f}")
    print(f"    - Acurácia (*Accuracy*) de Teste: {test_acc * 100:.2f}%")

    print("\n[-] 6. Exemplo de inferência pontual:")
    amostra_nova = np.array([[310.0, 110.0, 8.0, 5.0]])  # Situação de incidente severo
    amostra_normalizada = scaler.transform(amostra_nova)
    probabilidade = model.predict(amostra_normalizada, verbose=0)[0][0]

    diagnostico = "Alta Complexidade" if probabilidade >= 0.5 else "Baixa Complexidade"
    print(f"    Valores brutos de entrada: {amostra_nova[0].tolist()}")
    print(f"    Probabilidade calculada: {probabilidade * 100:.2f}% -> Classificação: {diagnostico}")


if __name__ == "__main__":
    main()
