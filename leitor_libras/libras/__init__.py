"""Leitor de Libras: peças compartilhadas entre captura, treino e reconhecimento.

Por quê um pacote: a captura, o treino e o tempo real PRECISAM calcular as
features exatamente do mesmo jeito. Com o código em um lugar só, não há como
um script normalizar a mão de um jeito e outro script de outro.
"""
