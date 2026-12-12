"""
Projeto: Delivery
Objetivo: Prever se um pedido de delivery possui risco de atraso, considerando distância, quantidade de itens, fila de pedidos, trânsito e condições climáticas.
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

def gerar_dados_delivery():
    np.random.seed(42)
    amostras = 3000
    # Características dos Pedidos
    distancia = np.random.uniform(0.5, 15, amostras)
    itens = np.random.randint(1, 16, amostras)
    fila = np.random.randint(0, 31, amostras)
    transito = np.random.choice(
        [0, 1, 2], # nivel transito (leve/moderado/intenso)
        size = amostras,
        p = [0.4, 0.4, 0.2] # 40% -> 0 | 40% -> 1 | 20% -> 2
    )
    chuva = np.random.choice(
        [0, 1],
        size = amostras,
        p = [0.75, 0.25] # 75% -> 0 | 25% -> 1
    )
    tempo_preparo = (10 + itens * 2 + fila * 1.2)
    tempo_entrega = (
        distancia * 
        (3 * transito * 1.5) + 
        chuva * 10
    )
    imprevistos = np.random.normal(
        loc = 0,
        scale = 5,
        size = amostras
    )
    tempo_total = (
        tempo_preparo + tempo_entrega + imprevistos
    )
    # Construção da Matriz de Atributos
    X = np.column_stack([
        distancia, itens, fila, transito, chuva
    ])
    # Por convenção em Machine Learn, X (maiúsculo) representa a matriz de variáveis que o modelo vai analisar
    # Pedido atrasado: tempo superior a 60 minutos
    y = (tempo_total > 60).astype(int)

    return X, y

def main():
    tf.keras.utils.set_random_seed(42)
    print("=" * 60)
    print("Delivery AI - Previsão de Atrasos")
    print("=" * 60)
    # 1 gerando dados
    print("\n[1] Gerando histórico de pedidos...")

    X, y = gerar_dados_delivery()

    print(f"Total de pedidos: {len(X)}")
    print(f"Pedidos no prazo: {np.sum(y == 0)}")
    print(f"Pedidos atrasados: {np.sum(y == 1)}")

    # 2. Divisão do Dataset
    print("\n[2] Dividindo os dados...")

    X_train_full, X_test, y_train_full, y_test = (
        train_test_split(
            X, y,
            test_size = 0.15, # 0.15 * 3000 = 450
            random_state = 42,
            stratify=y
        )
    )
    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_train_full, y_train_full,
            test_size = 450,
            random_state = 42,
            stratify = y_train_full
        )
    )
    print(f"Treinamento: {len(X_train)}")
    print(f"Validação: {len(X_val)}")
    print(f"Teste: {len(X_test)}")

    # 3. Padronização de dados
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.fit_transform(X_val)
    X_test = scaler.fit_transform(X_test)

    # 4. Construção da rede neural
    print("\n[4] Construindo a Rede Neural...")
    model = Sequential([
        Input(shape=(5,)),
        Dense(32, activation="relu"), # relu - REctified Linear Unit
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    model.summary()
    # 5. Compilação
    print("\n[5] Compilando o modelo...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam( #ADAptative Moment Estimation
            learning_rate = 0.001
        ),
        loss = "binary_crossentropy",
        metrics = ["accuracy"]
    )
    # Parada antecipada
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    )

    # 6. Treinamento
    print("\n[6] Treinando a Inteligência Artificial...")
    history = model.fit(
        X_train, y_train,
        validation_data = (X_val,y_val),
        epochs = 60,
        batch_size = 32,
        callbacks = [early_stop],
        verbose = 1
    )
    # 7. Avaliação
    print("\n[7] Avaliação")
    test_loss, test_acc = model.evaluate(
        X_test, y_test, verbose = 0
    )
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_acc * 100:.2f}%")

    # 8. Relatório de Classificação
    probabilidades = model.predict(
        X_test,
        verbose = 0
    ).ravel()
    previsoes = (
        probabilidades >= 0.5
    ).astype(int)

    print("\n[8] Relatório de Classificação:")
    print(classification_report(
        y_test,
        previsoes,
        labels=[0,1],
        target_names=["No prazo","Atrasado"],
        zero_division=0
    ))

    # 9. Simulação de novos pedidos
    print("\n[9] Simulando Pedidos...")
    pedidos = [
        [2.0, 2, 3, 0, 0],
        [8.0, 5, 18, 2, 1],
        [1.0, 12, 25, 1, 0],
        # [dist km (4.5),qtde itens, fila, transito(0,1,2), chuva(0,1)]
        [4.5, 6, 4, 0, 0],
        [],
        [],
        [],
        [],
    ]
    for numero, pedido in enumerate(pedidos, start=1):
        entrada = np.array([pedido])
        entrada = scaler.transform(entrada)
        probabilidade = model.predict(
            entrada,
            verbose=0
        )[0][0]

        status = (
            "RISCO DE ATRASO"
            if probabilidade >= 0.5
            else "PROVAVELMENTE NO PRAZO"
        )

        print("\n" + "-" * 40)
        print(f"Pedido #{numero}")
        print(f"Distância: {pedido[0]} km")
        print(f"Itens: {pedido[1]}")
        print(f"Pedidos na fila: {pedido[2]}")
        print(f"Condição do Trânsito: {pedido[3]}")
        print(f"Chuva? {pedido[4]}")
        print(f"Risco de Atraso: {probabilidade * 100:.2f}%")
        print(f"Diagnóstico: {status}")

    # 10. Gráficos de Aprendizado
    plt.figure(figsize=(8,5))
    plt.plot(
        history.history["accuracy"],
        label="Treinamento"
    )
    plt.plot(
        history.history["val_accuracy"],
        label="Validação"
    )
    plt.title("Evolução de Acurácia")
    plt.xlabel("Época")
    plt.ylabel("Acurácia")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure(figsize=(8,5))
    plt.plot(
        history.history["loss"],
        label="Treinamento"
    )
    plt.plot(
        history.history["val_loss"],
        label="Validação"
    )
    plt.title("Evolução de Loss")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Matriz de Confusão
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        previsoes,
        labels=[0,1],
        display_labels=[
            "No prazo",
            "Atrasado"
        ],
        cmap="Blues"
    )
    plt.title("Matriz de Confusão")
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main()