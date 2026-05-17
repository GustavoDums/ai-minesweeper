import os
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
PASTA_CACHE_MATPLOTLIB = RAIZ_PROJETO / ".matplotlib_cache"
os.environ.setdefault("MPLCONFIGDIR", str(PASTA_CACHE_MATPLOTLIB))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


CAMINHO_DATASET = RAIZ_PROJETO / "dataset" / "minesweeper_dataset.csv"
CAMINHO_MODELO = RAIZ_PROJETO / "modelo_minesweeper.keras"
PASTA_GRAFICOS = RAIZ_PROJETO / "graficos"


def carregar_dataset():
    print(f"Carregando dataset: {CAMINHO_DATASET}")

    df = pd.read_csv(CAMINHO_DATASET)

    #X são os dados de entrada para o modelo. Remove a coluna "safe" para a rede não receber a resposta pronta
    X = df.drop(columns=["safe"]).astype("float32").to_numpy() #Converte para float32, o TensorFlow trabalha melhor com esse tipo de dado.
                                                               #to_numpy() para transformar o DataFrame do pandas em um array numpy, é o formato esperado pelo TensorFlow.
    #y é as repostas que o modelo precisa aprender a prever.
    #y pega apenas a coluna "safe", que é o que a gente precisa para não explodir em uma mina.
    y = df["safe"].astype("float32").to_numpy() #Converte para float32 também e para numpy.
    return X, y


def construir_rede_neural(input_shape):
    modelo = tf.keras.Sequential(
        [   #MLP pois o dataset para treino é tabular, e não uma imagem/matriz
            #A rede neural recebe # A rede recebe 25 valores: 24 células vizinhas + densidade global. Então o MLP é mais simples e eficiente nesse caso.
            tf.keras.layers.Input(shape=input_shape), 
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.25), #"Desligar" 25% dos neuronios para a rede nao decorar padrão
            tf.keras.layers.Dense(128, activation="relu"), #Segunda camada para refinar o que a primeira aprendeu
                                 #Usa menos neuronios pois é a segunda camada, e ela refina o que a primeira aprendeu. Assim não fica tão pesado.
            tf.keras.layers.Dropout(0.15), #"Desligar" 15% dos neuronios para a rede nao decorar padrão
                                           #"Desliga" menos pois ela é a ultima camada antes da saida, para não afetar demais a acuracia final.
            tf.keras.layers.Dense(1, activation="sigmoid"), 
            #Saida sigmoid pois o probabilidade é entre 0 (não seguro) e 1 (seguro), e esse tipo funciona melhor para isso.
        ],
        name="ai_minesweeper_mlp",
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy", #Loss binarina pois a classificação é entre segura (1) e mina (0)
        metrics=["accuracy"],
    )
    return modelo

#12 épocas pois temos o early stopping caso o modelo pare de melhorar, e usando 256 blocos de amostra por vez.
def treinar_e_avaliar(X, y, epocas=12, batch_size=64):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2, #80% para treino e 20% para teste
        random_state=42, #Para manter sempre as mesmas amostra no teste e no treino
        stratify=y, #para manter a proporção de seguras e minas tanto no treino quanto no teste, evitando viés de classe
    )

    modelo = construir_rede_neural(input_shape=(X_train.shape[1],))
    modelo.summary()

    callbacks = [
        #Interrompe o treino se o modelo não melhorar depois de 3 épocas.
        tf.keras.callbacks.EarlyStopping( 
            monitor="val_loss",
            patience=3,
            restore_best_weights=True, #Volta para a melhor versão do modelo.
        )
    ]

    print("Iniciando treinamento...")
    history = modelo.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=epocas,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    print("Avaliando no conjunto de teste...")
    #Testar o modelo com dados que ele não viu.
    loss, acuracia = modelo.evaluate(X_test, y_test, verbose=0)
    print(f"Loss: {loss:.4f} | Acuracia: {acuracia * 100:.2f}")

    #Transforma a previsão do modelo para 0 ou 1 
    #0 se for menor que 0.7 (mina) e 1 se for maior ou igual a 0.7 (segura).
    probabilidades = modelo.predict(X_test, verbose=0).ravel()
    pred = (probabilidades >= 0.7).astype(int)

    #Print para ver se o modelo está acertando ou errando.
    print(classification_report(y_test.astype(int), pred, digits=4))
    salvar_graficos(history, y_test, pred)

    return modelo

#Função para gerar os gráficos.
def salvar_graficos(history, y_test, pred):
    PASTA_GRAFICOS.mkdir(exist_ok=True)

    epocas = range(1, len(history.history["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epocas, history.history["loss"], marker="o", label="Erro no treino")
    plt.plot(epocas, history.history["val_loss"], marker="o", label="Erro na validacao")
    plt.title("Curva de erro")
    plt.xlabel("Epoca")
    plt.ylabel("Erro (binary crossentropy)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "curva_erro.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epocas, history.history["accuracy"], marker="o", label="Acuracia no treino")
    plt.plot(epocas, history.history["val_accuracy"], marker="o", label="Acuracia na validacao")
    plt.title("Curva de acuracia")
    plt.xlabel("Epoca")
    plt.ylabel("Acuracia")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "curva_acuracia.png", dpi=150)
    plt.close()

    print(f"Graficos salvos em: {PASTA_GRAFICOS}")


def main():

    X, y = carregar_dataset() #Separa o dataset para X e y.
    modelo = treinar_e_avaliar(X, y)
    modelo.save(CAMINHO_MODELO) #Salva o modelo treinado no caminho escolhido.
    print(f"Modelo salvo em: {CAMINHO_MODELO}")


if __name__ == "__main__":
    main()
