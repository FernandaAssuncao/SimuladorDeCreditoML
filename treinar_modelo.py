
import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder


# ==================================================
# 1. CONFIGURAÇÕES
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CAMINHO_DADOS = os.path.join(
    BASE_DIR, 'data', 'credit_risk_dataset.csv'
)

CAMINHO_MODELO = os.path.join(
    BASE_DIR, 'models', 'modelo_balanceado.joblib'
)

COLUNAS_X = [
    'person_age',
    'person_income',
    'loan_amnt',
    'loan_percent_income',
    'cb_person_default_on_file'
]

COLUNA_CATEGORICA = ['cb_person_default_on_file']

THRESHOLD = 0.60


# ==================================================
# 2. CARREGAMENTO DOS DADOS
# ==================================================

dados = pd.read_csv(CAMINHO_DADOS)

dados = dados[COLUNAS_X + ['loan_status']].dropna().copy()

X = dados[COLUNAS_X]
y = dados['loan_status']


# ==================================================
# 3. PRÉ-PROCESSAMENTO
# ==================================================

preprocessamento = ColumnTransformer(
    transformers=[
        (
            'codificacao',
            OrdinalEncoder(
                categories=[['N', 'Y']],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ),
            COLUNA_CATEGORICA
        )
    ],
    remainder='passthrough'
)


# ==================================================
# 4. MODELO BALANCEADO
# ==================================================

modelo = Pipeline(steps=[
    ('preprocessamento', preprocessamento),

    ('modelo', RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])


# ==================================================
# 5. TREINAMENTO DEFINITIVO
# ==================================================

modelo.fit(X, y)


# ==================================================
# 6. SALVAMENTO DO MODELO E DO THRESHOLD
# ==================================================

os.makedirs(os.path.dirname(CAMINHO_MODELO), exist_ok=True)

artefato = {
    'modelo': modelo,
    'threshold': THRESHOLD
}

joblib.dump(artefato, CAMINHO_MODELO)

print('Modelo balanceado salvo com sucesso!')
print(f'Caminho: {CAMINHO_MODELO}')
print(f'Threshold configurado: {THRESHOLD}')
