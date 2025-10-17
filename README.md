# Sprint 4 (2025) — Face Login & Events

> Evolução da POC da Sprint 3 com **reconhecimento facial integrado** à aplicação final.  
> Pipeline: OpenCV/LBPH → **API (FastAPI + SQLite)** → **Dashboard (Streamlit)** → **Login Gate**.

## 1) Visão Geral

- `recognize.py` detecta e reconhece rostos (Haar frontal/profile + LBPH + tracker CSRT).
- Cada tentativa gera um **evento** com metadados (quem, confiança, dispositivo, etc.).
- O evento é enviado via **POST /events** para a **API** (FastAPI), gravado em **SQLite** e exposto para consumo.
- **dash.py** apresenta KPIs e tabela (auditoria).
- **login_gate.py** simula a tela de **login**: escolhe a conta alvo e aguarda um evento de **sucesso** para **autorizar** ou **negar** o acesso.


---

## 2) Arquitetura

```
[Vídeo/Webcam] ──> recognize.py ── POST /events ──> FastAPI (server.py) ──> SQLite (face_events.db)
                                                     ├─ GET /events/recent  ──> dash.py (KPIs/Tabela)
                                                     └─ GET /events/recent  ──> login_gate.py (aprova/nega)
```

**Evento (resumo):**
```json
{
  "ts": "2025-03-11T10:22:15Z",
  "user_name": "guilherme",       
  "decision": "known|unknown",
  "confidence": 62.3,            
  "target_user": "guilherme",    
  "outcome": "success|fail_known_other|fail_unknown"
}
```

---

## 3) Estrutura de Pastas

```
repo/
  iot/
    face_app/
      data/
        guilherme/                  
        User2/
      haar/
        haarcascade_frontalface_default.xml
        haarcascade_profileface.xml
      models/
        lbph.yml
        labels.json
      videos/
        Vargas.mov
        guilherme_recognize.mov
      collect.py
      train.py
      recognize.py
      server.py
      dash.py
      login_gate.py
  requirements.txt
  README.md
```

---

## 4) Requisitos

- **Python 3.11** (recomendado no Windows para evitar build de OpenCV)
- Windows/PowerShell, macOS ou Linux

---

## 5) Instalação

### 5.1 Ambiente virtual

**Windows (PowerShell):**
```powershell
# na raiz do projeto (onde está requirements.txt)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

**macOS/Linux (Terminal):**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 5.2 `requirements.txt` (sugerido)
```txt
opencv-contrib-python==4.10.0.84
numpy==1.26.4
fastapi==0.110.0
pydantic==2.7.1
uvicorn[standard]==0.29.0
requests==2.32.3
streamlit==1.36.0
pandas==2.2.2
```

---

## 6) Preparação do Modelo (uma vez por usuário)

1. Coloque um vídeo do usuário em `iot/face_app/videos/`.
2. Edite `iot/face_app/collect.py`:
   - `USER_NAME = "guilherme"`
   - `VIDEO = "videos/guilherme_recognize.mov"`
3. Rode (na pasta `iot/face_app`):
```powershell
python collect.py
python train.py
```
> Ao final, `models/lbph.yml` e `models/labels.json` são gerados.

---

## 7) Execução (três janelas)

> Rode **todos** na pasta `iot/face_app`.

### 7.1 API
```powershell
python -m uvicorn server:app --port 8000
```

### 7.2 Dashboard
```powershell
streamlit run dash.py
```

### 7.3 Reconhecedor
Config no topo de `recognize.py`:
```python
TARGET_ACCOUNT = "guilherme"     # conta alvo
# VIDEO aponta para um .mov/.mp4 em iot/face_app/videos
```
Rode:
```powershell
python recognize.py
```

**Outcomes possíveis:**
- `success` — reconheceu o dono da conta (`predicted_name == TARGET_ACCOUNT`)
- `fail_known_other` — reconheceu outra pessoa
- `fail_unknown` — ninguém reconhecido

---

## 8) Login Gate (prova prática de integração)

O `login_gate.py` simula a tela de login da aplicação:

```powershell
streamlit run login_gate.py
```

**Fluxo:**
1. Selecione a **conta alvo** (o gate sugere a partir de `data/`).
2. Clique **Validar por Face** e rode o `recognize.py` em paralelo.
3. O gate aguarda por *N* segundos um evento com `target_user=<conta>` e `outcome=success`.
4. Se chegar → **Acesso concedido** (senão, **negado** com diagnóstico).

---

## 9) Como o Reconhecimento se conecta ao App

1. `recognize.py` consolida a predição (frontal/profile + voto + tracker)  
2. Gera um **evento** `{target_user, outcome, ...}`  
3. Envia para `server.py` → **SQLite** grava; endpoints expõem os dados  
4. `dash.py` (BI) e `login_gate.py` (autenticação) **consomem** os eventos  
5. Arquitetura **desacoplada**: dá para trocar SQLite por BigQuery/Postgres e Streamlit por Web/Mobile sem mexer no reconhecedor.

---

## 10) Endpoints da API

- `POST /events`  
  Recebe um evento JSON. Exemplo:
  ```json
  {
    "event_id": "uuid",
    "ts": "2025-03-11T10:22:15Z",
    "user_name": "guilherme",
    "label_id": 0,
    "confidence": 62.3,
    "decision": "known",
    "source": "videos/Vargas.mov",
    "frame": 1542,
    "device_id": "lab-notebook-01",
    "notes": "tracker:on;clahe:off",
    "target_user": "guilherme",
    "outcome": "success"
  }
  ```

- `GET /events/recent?limit=200`  
  Retorna os últimos eventos (para o dash e o gate).

**Esquema (SQLite: `face_events`)**
```
event_id TEXT (PK), ts TEXT, user_name TEXT, label_id INT, confidence REAL,
decision TEXT, source TEXT, frame INT, device_id TEXT, notes TEXT,
target_user TEXT, outcome TEXT
```

---

## 11) Troubleshooting

- **cv2.face não existe** → instale `opencv-contrib-python` .
- **Porta ocupada (8000/8501)**  
  `netstat -ano | findstr :8000` → `Stop-Process -Id <PID> -Force`
- **Nada reconhecido**  
  - Iluminação e ângulo importam.  
  - Tente `USE_CLAHE = True` em `recognize.py`.  
  - Ajuste `THRESHOLD` (80 ± 10) e `SMOOTH_N` (7–9).  
- **DB sem tabela** → suba o `server.py` uma vez (ele cria no startup).  
- **Migrar colunas (caso necessário)**:
  ```powershell
  python -c "import sqlite3;c=sqlite3.connect('iot/face_app/face_events.db');c.execute('ALTER TABLE face_events ADD COLUMN target_user TEXT');c.commit();c.close()"
  python -c "import sqlite3;c=sqlite3.connect('iot/face_app/face_events.db');c.execute('ALTER TABLE face_events ADD COLUMN outcome TEXT');c.commit();c.close()"
  ```

---

## 14) Licença
Uso acadêmico/educacional.


## 📜 Nota ética (uso de dados faciais)
- Este projeto roda **localmente** e não envia dados para terceiros.  
- Utilize apenas com **consentimento explícito** das pessoas filmadas.  
- Evite armazenar vídeos/recortes desnecessários; prefira **descartar após o treino**.  
- Não utilize para **discriminação**, **vigilância abusiva** ou fins que violem leis aplicáveis (ex.: LGPD).  
