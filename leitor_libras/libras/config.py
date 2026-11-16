"""Configurações do projeto, todas em um lugar só.

Por quê: caminhos e limiares espalhados pelos scripts são difíceis de ajustar.
Mudando aqui, captura, treino e reconhecimento continuam combinando entre si.
"""

from pathlib import Path

# --- Pastas e arquivos -------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "dados"
PASTA_MODELOS = RAIZ / "modelos"
PASTA_RELATORIOS = RAIZ / "relatorios"

ARQUIVO_AMOSTRAS = PASTA_DADOS / "amostras.csv"      # letras paradas (fase 1)
PASTA_SEQUENCIAS = PASTA_DADOS / "sequencias"        # sinais com movimento (fase 2)
ARQUIVO_MODELO_MAO = PASTA_MODELOS / "hand_landmarker.task"
ARQUIVO_CLASSIFICADOR = PASTA_MODELOS / "alfabeto.joblib"
ARQUIVO_MODELO_MOVIMENTO = PASTA_MODELOS / "movimento.pt"
ARQUIVO_LINGUAGEM = PASTA_MODELOS / "lm_ptbr.json"   # gerado por gerar_modelo_linguagem.py

# Modelo de mãos do MediaPipe (7,8 MB). Só é baixado se o arquivo não existir;
# depois disso o programa roda 100% offline.
URL_MODELO_MAO = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# --- Letras ------------------------------------------------------------------
ALFABETO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# J e Z são desenhados no ar: um frame parado não basta. Ficam para a fase 2.
LETRAS_MOVIMENTO = ("J", "Z")

# Fase 1: as outras 24 letras, reconhecidas por um único frame.
LETRAS_ESTATICAS = tuple(letra for letra in ALFABETO if letra not in LETRAS_MOVIMENTO)

# Atenção: em Libras, H, K e X (e Y, em algumas referências) também têm um
# movimento curto na forma "de livro". Na fase 1 gravamos a POSE FINAL delas.
# H e K usam a mesma configuração de mão: o que separa as duas num frame parado
# é a orientação. Por isso a orientação NÃO é removida das features.
LETRAS_POSE_FINAL = ("H", "K", "X", "Y")

# --- Captura -----------------------------------------------------------------
META_AMOSTRAS = 100             # meta inicial por letra, somando todas as pessoas
AMOSTRAS_POR_RAJADA = 25        # quantas amostras cada ESPAÇO grava
INTERVALO_ENTRE_AMOSTRAS = 0.12  # segundos; frames colados são quase cópias
CONTAGEM_REGRESSIVA = 2.0       # segundos para a pessoa posicionar a mão
LARGURA_CAMERA = 640
ALTURA_CAMERA = 480

# --- Reconhecimento em tempo real -------------------------------------------
TEMPO_ESTAVEL = 1.0      # segundos que a letra precisa ficar firme para valer
FRACAO_ESTAVEL = 0.9     # parte dos frames desse intervalo que deve concordar
TEMPO_SOLTAR = 0.4       # segundos sem a letra antes de aceitar a MESMA de novo
CONFIANCA_MINIMA = 0.6   # abaixo disso a predição vira "não sei"
PAUSA_PARA_ESPACO = 2.0  # segundos sem mão para fechar a palavra (0 = desliga)

# --- Motor de linguagem (libras/linguagem.py) --------------------------------
# A câmera multiplica a probabilidade de cada letra por um peso de contexto
# (prefixo da palavra + palavra anterior). Nada aqui foi calibrado com mãos
# reais: são pontos de partida, para medir com avaliar_linguagem.py.
PENALIDADE_INVALIDA = 0.2  # peso de uma letra que não continua nenhuma palavra (nunca 0)
BONUS_MAX = 1.0            # letras válidas ganham de 1 até 1 + BONUS_MAX
PISO_CAMERA = 0.20         # a câmera precisa dar pelo menos isso à letra escolhida
LAMBDA_BIGRAMA = 0.5       # peso da palavra anterior contra a frequência geral
NUM_SUGESTOES = 3
