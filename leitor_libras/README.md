# Leitor de Libras — alfabeto datilológico pela webcam

Reconhece as letras do alfabeto manual de Libras pela webcam e monta palavras
em português. Roda 100% no seu computador (sem nuvem) e nenhuma imagem é
salva: o programa guarda apenas os 21 pontos da mão.

> **Estado atual:** o código está pronto e testado com dados sintéticos
> (42 testes automáticos). **Ainda não existe modelo treinado**: ele depende
> de gravações reais, que só você pode fazer (veja
> [O que precisa de dados reais](#o-que-precisa-de-dados-reais)).
> Nenhuma acurácia real foi medida até agora.

## Limites (leia antes)

- **Isto lê soletração, não Libras.** Libras é uma língua completa, com
  gramática própria; o alfabeto manual é só uma pequena parte dela (usado para
  nomes e palavras sem sinal). Reconhecer frases em Libras é um problema de
  pesquisa em aberto: exige movimento, local do corpo, expressão facial,
  gramática espacial e muitos dados anotados. O caminho realista é:
  alfabeto → ~20 sinais simples → só então pensar em frases.
- **Fase 1 = 24 letras paradas.** J e Z são desenhados no ar e ficam para a
  fase 2. Ç não está incluído.
- **H, K e X também têm movimento em Libras** (e Y, em algumas referências).
  Na fase 1 grava-se a pose final delas. H e K usam a mesma configuração de
  mão e são separadas apenas pela orientação, então espere confusão entre
  elas.
- **Letras parecidas vão se confundir** no começo: M/N, A/S/E/T, U/V/R, G/Q,
  C/O. A matriz de confusão do `avaliar.py` mostra onde gravar mais dados.
- **A webcam é 2D.** A profundidade é estimada pelo MediaPipe e é imprecisa;
  mão apontando para a câmera é o caso mais difícil.
- **O modelo só é bom para quem se parece com os dados de treino.** Poucas
  pessoas no treino = funciona para elas e mal para as outras. Por isso a
  avaliação é sempre feita com pessoas que ficaram fora do treino.
- **Confirme os sinais com uma pessoa surda ou intérprete** antes de gravar.
  O programa aprende exatamente o que for gravado, certo ou errado.
- **A fase 2 (J, Z) foi testada só com trajetórias sintéticas.**

## Instalação

Requisitos: Windows 10/11 (Linux e macOS devem funcionar), uma webcam e
Python 3.11 ou mais novo.

> Testado em Python 3.14 + MediaPipe 1.0.0. O código usa a API "Tasks" do
> MediaPipe, que também existe no MediaPipe 0.10.x (Python 3.11), mas essa
> combinação não foi testada aqui.

Use um ambiente virtual só para este projeto (PowerShell):

```powershell
cd leitor_libras
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Se o PowerShell bloquear o `activate`, pule essa linha e chame o Python do
ambiente direto: `.venv\Scripts\python.exe capturar.py --pessoa ana`.

**Por que o ambiente virtual:** no Python global desta máquina o OpenCV está
sem suporte a janelas (`opencv-python-headless` instalado junto com
`opencv-python`), e `cv2.imshow` não funciona. No ambiente virtual o
MediaPipe instala um único OpenCV, com janelas.

O modelo de mãos do MediaPipe (`modelos/hand_landmarker.task`, 7,8 MB) já
está na pasta. Se for apagado, é baixado de novo no primeiro uso — é o único
momento em que o programa usa a internet.

## Uso, passo a passo

### 1. Gravar amostras

```powershell
python capturar.py --pessoa ana --condicao luz_natural
```

- Aperte a **letra** no teclado (ou TAB) para escolher o sinal.
- Faça o sinal e aperte **ESPAÇO**: após 2 s o programa grava 25 amostras,
  pedindo variações (perto, longe, inclinado, para o lado).
- **BACKSPACE** desfaz a última rajada. **ESC** sai.
- A faixa no topo mostra o progresso: cinza = sem amostras, amarelo =
  começou, verde = meta de 100 batida.

Rode de novo para cada pessoa e cada cenário, mudando `--pessoa` e
`--condicao`. Use sempre o mesmo nome para a mesma pessoa.

### 2. Treinar

```powershell
python treinar.py                # Random Forest (padrão)
python treinar.py --modelo mlp   # rede neural pequena
```

Leva segundos. O script mostra uma estimativa honesta da acurácia e salva
`modelos/alfabeto.joblib`.

### 3. Avaliar com pessoas fora do treino

```powershell
python avaliar.py
```

Cada pessoa fica fora do treino uma vez: o modelo treina com as outras e é
testado só nela. Saem a acurácia por pessoa, as letras mais difíceis, as
trocas mais comuns e `relatorios/confusao.csv`.

Teste final de um modelo já treinado, com pessoas reservadas:

```powershell
python treinar.py --excluir-pessoas joao,bia
python avaliar.py --modelo modelos/alfabeto.joblib --pessoas-teste joao,bia
```

O `avaliar.py` se recusa a rodar se alguém do teste estava no treino.

### 4. Reconhecer em tempo real (tela web, recomendado)

```powershell
python app.py
```

Abre uma janela com a tela inicial: **Play** liga a câmera e abre o leitor.
No leitor: letra atual e precisão, o alfabeto do modelo (a letra em uso acende),
o texto com sugestões de palavra, ajustes (ajuda do português, tempo, confiança,
mão, pausa para fechar a palavra) e o botão **Câmera** para trocar de câmera
(tecla **T**). A última câmera usada fica salva em `dados/camera_padrao.txt`.
Os nomes das câmeras aparecem se o pacote `pygrabber` estiver instalado; sem ele
a lista mostra "Câmera 0", "Câmera 1"...

Teclas: ESPAÇO, BACKSPACE, **C** limpa, **P** liga/desliga o português,
**1–3** aceita sugestão, **O** ouve o texto, **T** troca de câmera, **ESC** para.

Opções: `--demo` (fotos do dataset no lugar da câmera), `--camera 1`,
`--navegador` (abre no navegador em vez de numa janela), `--sem-idioma`.

### Banco de amostras na nuvem (GitHub)

O `app.py` lê o banco de amostras **do GitHub** (`leitor_libras/dados/amostras.csv`
no repositório `HighzXs/signsalot`), não do arquivo local. A cada abertura ele:

1. baixa o banco (só se mudou: o GitHub responde "304" quando a cópia está em dia)
   para `dados/amostras_nuvem.csv`;
2. compara a versão com a do modelo salvo e, se mudou ou se não há modelo, treina
   de novo (alguns segundos);
3. sem internet, usa a última cópia baixada.

Segurança: só `https://raw.githubusercontent.com`, tamanho máximo de 100 MB,
cabeçalho conferido, e o arquivo só é lido como tabela (nada é executado).

- Para usar o banco deste computador: `python app.py --dados local`.
- Para treinar pela linha de comando com o banco da nuvem: `python treinar.py --nuvem`.
- **Gravar sinais novos** (`capturar.py`) acrescenta no arquivo local. O app só
  enxerga essas gravações depois que o `dados/amostras.csv` for enviado ao GitHub
  (ou com `--dados local`).

### 4b. Reconhecer em tempo real (janela do OpenCV)


```powershell
python reconhecer.py
```

- Faça a letra e **segure ~1 segundo**: a barra enche e a letra entra no texto.
- Letra dobrada ("CARRO"): desfaça a mão por um instante e faça de novo.
- Tirar a mão da câmera por 2 s fecha a palavra (espaço).
- ESPAÇO = espaço, BACKSPACE = apaga, C = limpa, ESC = sai.

Ajustes úteis: `--tempo 0.8` (aceita mais rápido), `--confianca 0.7` (mais
exigente), `--mao esquerda` (força o lado), `--camera 1` (outra câmera).

## O que precisa de dados reais

Nada disso pode ser gerado pelo computador:

| O quê | Quanto | Para quê |
|---|---|---|
| Amostras das 24 letras paradas | meta inicial: 100 por letra | treinar a fase 1 |
| Várias pessoas | mínimo 2; ideal 5 ou mais | sem isso não há avaliação honesta |
| Variação de cena | 2 ou mais iluminações e distâncias por pessoa | o modelo não decorar um cenário |
| Conferência dos sinais | uma pessoa surda ou intérprete | não ensinar sinais errados |
| Sequências de J, Z e NADA | meta: 100 por classe | fase 2 |

Sugestão de coleta: 4 pessoas × 1 rajada (25 amostras) por letra já bate a
meta de 100. Uma rodada completa das 24 letras leva cerca de 15 minutos por
pessoa. Melhor ainda: cada pessoa grava duas rodadas, em iluminações
diferentes.

Privacidade: o arquivo guarda o nome informado em `--pessoa`. Se for publicar
os dados, use códigos (`p01`, `p02`) em vez de nomes.

### Importar fotos de um dataset público

```powershell
python importar_imagens.py PASTA --pessoa ds_nome
```

`PASTA` precisa ter uma subpasta por letra (`A/`, `B/`, ...). Cada foto passa
pelo mesmo MediaPipe da webcam e só os 21 pontos vão para o CSV.

Isso ajuda a começar, mas **não substitui gravar pessoas**:

- cada importação conta como **uma pessoa só** (datasets públicos raramente
  dizem quem é quem, e muitos têm um único sinalizador);
- muitos datasets são de ASL (língua de sinais americana), que coincide com
  Libras só em parte das letras. Confira antes;
- o teste honesto é treinar com os dados importados e avaliar com gravações
  suas (`python avaliar.py`).

Dataset encontrado: [Brazilian Sign Language Alphabet](https://data.mendeley.com/datasets/k4gs3bmx5k/5)
(Mendeley, CC BY 4.0, 114 MB). São 4411 fotos de 15 letras (A, B, C, D, E, I,
L, M, N, O, R, S, U, V, W), selecionadas de um dataset de ASL do Kaggle por
terem a mesma forma em Libras. Faltam F, G, H, K, P, Q, T, X, Y.

O arquivo antigo `banco_libras.csv` (da versão anterior) **não é
aproveitado**: ele guarda features já calculadas de outro jeito e não diz
quem gravou cada amostra, o que impede a avaliação por pessoa.

## Como funciona

```
webcam → MediaPipe (21 pontos da mão) → normalização → classificador → estabilizador → texto
```

1. **Pontos, não pixels.** O MediaPipe localiza 21 pontos da mão. O
   classificador recebe números, não imagem: precisa de muito menos dados e
   não se importa com fundo, roupa ou cor de pele.
2. **Normalização** (`libras/features.py`):
   - volta para a escala de pixels (senão a mão fica achatada em imagens
     que não são quadradas);
   - o pulso vira a origem → não depende da posição na tela;
   - divide pelo tamanho da mão (osso pulso → base do dedo médio, em 3D) →
     não depende da distância da câmera;
   - mão esquerda é espelhada → um só modelo para destros e canhotos;
   - a orientação **não** é removida: em Libras ela diferencia letras
     (U aponta para cima, N para baixo).
3. **88 números por amostra:** 63 coordenadas + 10 distâncias entre pontas
   dos dedos + 15 dobras de articulações.
4. **Classificador:** Random Forest (100 árvores) ou MLP pequena (64 e 32
   neurônios). Tempo por predição nesta máquina: ~17 ms (Random Forest) e
   ~1 ms (MLP).
5. **Estabilizador** (`libras/estabilizador.py`): a letra só é aceita quando
   aparece em pelo menos 90% dos frames do último 1,0 s com confiança acima
   de 60%. Depois de aceita, fica bloqueada até a mão sair dela por 0,4 s.
6. **Avaliação** (`libras/avaliacao.py`): nunca embaralha frames. Frames
   vizinhos são quase idênticos; separados ao acaso, dariam 98% de acurácia
   sem o modelo funcionar com gente nova.

O arquivo de dados guarda os pontos **crus**, mais pessoa, sessão e condição.
Se a receita de features mudar, basta treinar de novo, sem regravar.

## Os 5 parâmetros de Libras neste projeto

| Parâmetro | Fase 1 (alfabeto) | Depois |
|---|---|---|
| Configuração de mão | sim: coordenadas, distâncias e dobras | — |
| Orientação da palma | sim: as coordenadas mantêm a orientação | — |
| Movimento | não (pose parada) | fase 2: janelas de 30 passos + GRU |
| Ponto de articulação | não se aplica (soletração é feita no espaço neutro) | sinais: MediaPipe Pose (mão em relação a ombros e rosto) |
| Expressões não manuais | não se aplica à soletração | sinais e frases: MediaPipe Face/Holistic |

## Fase 2 — J e Z (movimento)

Testada só com trajetórias sintéticas; precisa de gravações reais.

```powershell
pip install -r requirements-movimento.txt
python capturar_movimento.py --pessoa ana
python treinar_movimento.py
python reconhecer.py
```

O `reconhecer.py` usa `modelos/movimento.pt` automaticamente quando o arquivo
existe.

- Cada exemplo é uma janela de 1,5 s reamostrada para 30 passos. Por passo:
  formato da mão (63) + velocidade do pulso (2).
- Modelo: GRU pequena (64 unidades), em PyTorch.
- A classe **NADA** é obrigatória: letras paradas, trocas de letra, mão
  mexendo à toa. Sem ela, qualquer movimento vira J ou Z.
- No tempo real, a rede só é consultada quando a mão **para** depois de se
  mexer, para não julgar um gesto pela metade. Faça o gesto em cerca de 1 s.
- Limitação conhecida: segurar "I" por 1 s antes de desenhar o J escreve
  "IJ". Comece o movimento logo.

## Motor de linguagem (ajuda a escolher entre letras parecidas)

O `reconhecer.py` multiplica a probabilidade de cada letra da câmera por um
peso que depende do que já foi escrito (`libras/linguagem.py`):

- letra que continua alguma palavra do português: bônus (peso de 1 a 2);
- letra que não continua nenhuma: peso 0,2 (**nunca zero**: nomes e siglas
  ainda passam se a câmera estiver confiante);
- prefixo que já saiu do dicionário (nome próprio): sem peso nenhum;
- a câmera precisa dar pelo menos 20% à letra escolhida: o idioma só desempata;
- a palavra anterior (bigrama) pesa no início da palavra e nas sugestões.

Teclas no `reconhecer.py`: **P** liga/desliga o motor, **1–3** aceita a palavra
sugerida (aparece em verde no rodapé). `--sem-idioma` desliga de saída.

O modelo (`modelos/lm_ptbr.json`, 3 MB) foi gerado com
`gerar_modelo_linguagem.py` a partir do Tatoeba (pt) e das primeiras ~40 MB do
OpenSubtitles pt-BR. Os parâmetros (`PENALIDADE_INVALIDA`, `BONUS_MAX`,
`PISO_CAMERA`, `LAMBDA_BIGRAMA`) estão em `libras/config.py` e **não foram
calibrados com mãos reais**.

Para medir se ele ajuda ou atrapalha, sem câmera:

```powershell
python avaliar_linguagem.py
```

Compara "só câmera" com várias configurações em palavras comuns, textos fora
do dicionário e frases de 2 palavras, com a câmera cada vez mais em dúvida
(`--temperaturas`). Com uma pessoa só nos dados o resultado é otimista; vale
mais a comparação entre configurações do que o valor absoluto.

## Próximos passos

1. Gravar dados reais e medir a acurácia por pessoa.
2. Regravar as letras que a matriz de confusão apontar.
3. Fase 2: J e Z; depois tratar H, K e X também como movimento.
4. ~20 sinais simples: acrescentar MediaPipe Pose (posição da mão em relação
   ao corpo) e a segunda mão às features das sequências.

## Testes

```powershell
python -W ignore -m unittest
```

Verificam as contas de normalização, a regra de 1 segundo, a leitura e
escrita dos dados, o treino e a avaliação — tudo com mãos sintéticas, sem
webcam. Eles confirmam que o código funciona; **não** medem a acurácia com
mãos reais. Os scripts que abrem a câmera (`capturar.py`, `reconhecer.py`,
`capturar_movimento.py`) não são cobertos pelos testes automáticos.

## Problemas comuns

| Sintoma | Solução |
|---|---|
| `Este OpenCV foi instalado SEM suporte a janelas` | use o ambiente virtual da seção Instalação |
| `Não consegui abrir a câmera 0` | feche Zoom/Teams/navegador ou tente `--camera 1` |
| "mão não detectada" | mais luz, mão inteira no quadro, fundo menos confuso |
| MediaPipe erra direita/esquerda (o lado aparece na tela da captura) | use `--mao direita` (ou `esquerda`) em **todas** as capturas e no reconhecimento; não misture `auto` com lado forçado |
| Letra não é aceita (barra não enche) | segure mais firme; veja as trocas no `avaliar.py`; grave mais dados dela |
| Vídeo lento | `python treinar.py --modelo mlp` (predição mais rápida) |
| Mensagens do MediaPipe no console (`W0000 ...`) | são avisos inofensivos |

## Arquivos

```
leitor_libras/
├── capturar.py              etapa 2: grava amostras
├── importar_imagens.py      etapa 2 (opcional): importa fotos de um dataset
├── treinar.py               etapa 4: treina o classificador (--nuvem: banco do GitHub)
├── avaliar.py               etapa 6: mede com pessoas fora do treino
├── app.py                   etapa 5: tempo real, tela web (janela WebView2)
├── reconhecer.py            etapa 5: tempo real, janela do OpenCV
├── ui/                      HTML, CSS e JS da tela web
├── capturar_movimento.py    fase 2: grava sequências (J, Z, NADA)
├── treinar_movimento.py     fase 2: treina a GRU
├── avaliar_linguagem.py     mede o motor de linguagem, sem câmera
├── gerar_modelo_linguagem.py  gera modelos/lm_ptbr.json a partir de um corpus
├── libras/
│   ├── config.py            caminhos e limiares
│   ├── detector.py          MediaPipe HandLandmarker
│   ├── features.py          etapa 3: normalização e features
│   ├── dados.py             leitura e escrita do CSV
│   ├── modelo.py            Random Forest / MLP
│   ├── avaliacao.py         validação por pessoa, relatórios
│   ├── estabilizador.py     regra de 1 segundo, montagem do texto
│   ├── linguagem.py         motor de linguagem (prefixos, bigramas, Bayes)
│   ├── nuvem.py             baixa o banco de amostras do GitHub
│   ├── treino.py            o passo a passo do treino (treinar.py e app.py)
│   ├── leitor.py            câmera -> letra -> texto, sem janela (usado pelas duas telas)
│   ├── web.py               servidor local da tela web (127.0.0.1)
│   ├── camera.py, desenho.py
│   ├── sequencias.py        fase 2: janelas de movimento
│   └── rede_movimento.py    fase 2: GRU (PyTorch)
├── tests/                   testes com dados sintéticos
├── dados/                   amostras.csv e sequencias/ (criados na captura)
├── modelos/                 hand_landmarker.task, alfabeto.joblib, movimento.pt
└── relatorios/              confusao.csv (criado pelo avaliar.py)
```
