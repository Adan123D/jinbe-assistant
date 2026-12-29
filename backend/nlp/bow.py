"""
Bolsa de palabras (Bag of Words) implementada por el equipo.

La práctica prohíbe resolver BoW con bibliotecas especializadas (tema del primer parcial).
Aquí el vocabulario y la matriz documento-término se construyen a mano: diccionarios,
ciclos y arreglos de numpy (np.zeros). No se usan métodos auxiliares como append, join,
split, get, update ni Counter.
La matriz resultante se entrega a LDA (modo B), que sí puede usar biblioteca.
"""
import numpy as np


class BolsaDePalabras:
    def __init__(self, min_df: int = 1, max_df_ratio: float = 0.9):
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.vocabulario = {}                     # término -> índice de columna
        self.terminos = np.empty(0, dtype=object)  # índice de columna -> término

    def ajustar(self, documentos):
        """documentos: lista de listas de tokens ya normalizados."""
        n_docs = len(documentos)

        # 1. Frecuencia de documento (df): en cuántos documentos aparece cada término
        df = {}
        orden = {}          # término -> orden de primera aparición (vocabulario estable)
        siguiente = 0
        for tokens in documentos:
            visto_en_doc = {}
            for t in tokens:
                if t in visto_en_doc:
                    continue
                visto_en_doc[t] = True
                if t in df:
                    df[t] = df[t] + 1
                else:
                    df[t] = 1
                    orden[t] = siguiente
                    siguiente = siguiente + 1

        # 2. Filtrado por min_df y max_df
        max_df = int(self.max_df_ratio * n_docs)
        if max_df < 1:
            max_df = 1
        aceptado = {}
        total_aceptados = 0
        for t in df:
            if (self.min_df <= df[t] <= max_df) or n_docs < 3:
                aceptado[t] = True
                total_aceptados = total_aceptados + 1

        # 3. Vocabulario: columnas en orden de primera aparición
        posiciones = np.empty(siguiente, dtype=object)
        for t in orden:
            posiciones[orden[t]] = t
        self.terminos = np.empty(total_aceptados, dtype=object)
        self.vocabulario = {}
        j = 0
        for t in posiciones:
            if t in aceptado:
                self.vocabulario[t] = j
                self.terminos[j] = t
                j = j + 1
        return self

    def transformar(self, documentos):
        """Matriz documento-término de conteos (n_documentos x tamaño_vocabulario)."""
        matriz = np.zeros((len(documentos), len(self.terminos)), dtype=np.int32)
        i = 0
        for tokens in documentos:
            for t in tokens:
                if t in self.vocabulario:
                    matriz[i, self.vocabulario[t]] = matriz[i, self.vocabulario[t]] + 1
            i = i + 1
        return matriz

    def ajustar_transformar(self, documentos):
        return self.ajustar(documentos).transformar(documentos)
