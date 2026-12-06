import os
import joblib
import pandas as pd


class IAFinanceira:

    nome_arquivo = 'models/modelo_balanceado.joblib'

    colunas_x = [
        'person_age',
        'person_income',
        'loan_amnt',
        'loan_percent_income',
        'cb_person_default_on_file'
    ]

    def __init__(self):
        # Carrega o modelo balanceado já treinado
        if not os.path.exists(self.nome_arquivo):
            raise FileNotFoundError(
                f'Modelo não encontrado: {self.nome_arquivo}. '
                'Execute treinar_modelo.py primeiro.'
            )

        artefato = joblib.load(self.nome_arquivo)

        self.__modelo = artefato['modelo']
        self.__threshold = artefato['threshold']

        print('Modelo balanceado carregado com sucesso!')
        print(f'Threshold: {self.__threshold}')

    def __preparar_dados(self, idade, salario, valor,
                         porcentual_renda, nome_limpo):

        # A interface envia 0 ou 1.
        # O Pipeline espera N ou Y.
        if nome_limpo == 0:
            nome_limpo = 'N'
        elif nome_limpo == 1:
            nome_limpo = 'Y'

        dados_cliente = pd.DataFrame(
            [[idade, salario, valor, porcentual_renda, nome_limpo]],
            columns=self.colunas_x
        )

        return dados_cliente

    def calcular_probabilidade_aprovado(
        self, idade, salario, valor, porcentual_renda, nome_limpo
    ):

        dados = self.__preparar_dados(
            idade, salario, valor, porcentual_renda, nome_limpo
        )

        probabilidades = self.__modelo.predict_proba(dados)

        print(probabilidades)

        indice_aprovado = list(self.__modelo.classes_).index(0)

        return probabilidades[0][indice_aprovado]

    def calcular_probabilidade_reprovado(
        self, idade, salario, valor, porcentual_renda, nome_limpo
    ):

        dados = self.__preparar_dados(
            idade, salario, valor, porcentual_renda, nome_limpo
        )

        probabilidades = self.__modelo.predict_proba(dados)

        print(probabilidades)

        indice_reprovado = list(self.__modelo.classes_).index(1)

        return probabilidades[0][indice_reprovado]

    def prever(
        self, idade, salario, valor, porcentual_renda, nome_limpo
    ):

        dados = self.__preparar_dados(
            idade, salario, valor, porcentual_renda, nome_limpo
        )

        probabilidades = self.__modelo.predict_proba(dados)

        indice_risco = list(self.__modelo.classes_).index(1)

        probabilidade_risco = probabilidades[0][indice_risco]

        # Classe 1 representa risco de inadimplência.
        # Se atingir 0.60, a proposta será reprovada.
        return probabilidade_risco < self.__threshold
