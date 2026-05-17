#Motor de inferencia do bot de Campo Minado.

#Ideia base aqui:
#1. Converter o tabuleiro para números.
#2. Testar cada casa fechada como possivel jogada.
#3. Para cada casa, montar as 25 entradas usadas no treino:
#   - 24 casas vizinhas em uma janela 5x5
#   - 1 valor de densidade global de minas
#4. Pedir para a rede neural descobrir qual a casa mais segura pra não explodir.
import numpy as np

FECHADA = -1
FORA_DO_TABULEIRO = -2
DENSIDADE_PADRAO = 0.15 #Quantidade de minas que existem no tabuleiro.
                        #Esse valor é definido pois pode alterar o resultado da previsão.

def normalizar_celula(valor):
    #Converter o valor da arena do campo no mesmo padrao numerico do dataset passado
    if valor is None:
        return FECHADA

    if isinstance(valor, str):
        texto = valor.strip().lower()

        if texto in {"", "?", "x", "fechada", "closed", "hidden", "h"}:
            return FECHADA #Se receber algum desses valor coloca como casa fechada.

        if texto in {"f", "flag", "bandeira", "m", "mine", "mina", "*"}:
            return FECHADA #Aqui a mesma coisa, se for um desses coloca como fechada.

        try:
            return int(texto)
        except ValueError:
            return FECHADA

    try:
        return int(valor)
    except (TypeError, ValueError):
        return FECHADA


def normalizar_tabuleiro(tabuleiro_atual):
    #Converter o tabuleiro para uma matriz de números.
    tabuleiro = []

    for linha in tabuleiro_atual:    #Percorre todo o tabuleiro.
        linha_convertida = []
        for celula in linha:
            linha_convertida.append(normalizar_celula(celula))
            #Adiciona na linha convertida usando a função de normalizar célula
        tabuleiro.append(linha_convertida)

    return tabuleiro


def casas_fechadas(tabuleiro):
    #Função para listar as casa que ainda da para clicar.
    casas = []

    for y, linha in enumerate(tabuleiro):
        for x, valor in enumerate(linha):
            if valor == FECHADA: #Se a casa estiver fechada significa que da pra clciar nela ainda
                casas.append((x, y))

    return casas


def valor_no_tabuleiro(tabuleiro, x, y):
    #Função para ler uma posição do tabuleiro. Se sair da borda, retorna -2.
    altura = len(tabuleiro)
    largura = len(tabuleiro[0])

    if 0 <= y < altura and 0 <= x < largura:
        return tabuleiro[y][x]

    return FORA_DO_TABULEIRO


def criar_features(tabuleiro, x, y):
    #Monta a entrada da rede neural para uma casa candidata.
    #O dataset do treino é uma janela 5x5 ao redor da casa. Por isso -2, 3
    #O centro fica de fora, porque ele é a casa que a gente quer prever se é clicavel ou não.
    
    features = []

    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx == 0 and dy == 0:
                continue

            features.append(valor_no_tabuleiro(tabuleiro, x + dx, y + dy))

    features.append(DENSIDADE_PADRAO)
    return features


def prever_jogada_segura(tabuleiro_atual, modelo):
    #Recebe o tabuleiro atual e retorna a coordenada mais segura no formato (x, y).
    
    tabuleiro = normalizar_tabuleiro(tabuleiro_atual)
    #Converterter o tabuleiro atual para a matriz de números.
    candidatas = casas_fechadas(tabuleiro)
    #Aqui ela recebe as casas que estão fechadas no tabueleiro.

    if not candidatas: #Se estiver sem casa para clicar, retorna (0, 0) para eviar um erro
        return (0, 0)

    X = []
    for x, y in candidatas:
        X.append(criar_features(tabuleiro, x, y))

    try:
        #Modelo.predict para prever a probabilidade da casa ser segura.
        probabilidades = modelo.predict(np.array(X, dtype="float32"), verbose=0).ravel()
        indice_melhor = int(np.argmax(probabilidades))
    except Exception:
        # Se a arena ou modelo falhar por algum motivo que não faço ideia, faz a primeira jogada possivel.
        indice_melhor = 0

    return candidatas[indice_melhor]
