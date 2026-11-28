# Stima del Prezzo delle Abitazioni — Machine Learning & Simulatore Web

Progetto completo di **analisi predittiva immobiliare** basato su un dataset reale di **545 compravendite residenziali** descritte da **12 caratteristiche** (superficie, stanze, bagni, piani, parcheggi, stato dell'arredamento, posizione e dotazioni impiantistiche).

Il repository unisce due componenti complementari:
1. **Notebook di Data Science (`progetto_machine_learning_abitazione.jpynb.ipynb`)**: l'intero flusso di esplorazione dati, preparazione anti-*data leakage*, ricerca degli iperparametri, selezione del modello in Cross-Validation e diagnostica degli errori.
2. **Applicazione Web Interattiva (`index.html`)**: un calcolatore pensato per **utenti non tecnici, clienti e agenzie immobiliari**, che traduce i coefficienti del modello in una stima immediata, una fascia di prezzo prudenziale e un preventivo trasparente voce per voce.

---

## Struttura del Repository

```text
├── README.md                                          # Documentazione del progetto
├── progetto_machine_learning_abitazione.jpynb.ipynb   # Analisi, addestramento e validazione dei modelli
└── index.html                                         # Simulatore web standalone per utenti finali
```

---

## Cosa Abbiamo Usato (Stack Tecnologico)

### 1. Analisi Dati e Machine Learning (Python)
* **Python 3** e **Jupyter Notebook** per lo sviluppo riproducibile passo dopo passo.
* **`pandas`** e **`numpy`** per il caricamento del dataset CSV, le statistiche esplorative e il calcolo numerico.
* **`matplotlib`** e **`seaborn`** per i grafici esplorativi, la matrice di correlazione, le curve al variare di `alpha`, l'analisi dei residui e la *Learning Curve*.
* **`scikit-learn`** per l'intera architettura di modellazione:
  * `train_test_split` per separare subito Training Set (80%, 436 case) e Test Set (20%, 109 case);
  * `ColumnTransformer` + `Pipeline` con `OneHotEncoder(drop='first')` e `StandardScaler` per evitare qualsiasi *data leakage*;
  * `KFold(n_splits=5, shuffle=True, random_state=0)` e `GridSearchCV` per la validazione incrociata e la ricerca di `alpha` su scala logaritmica ($10^{-3}$ – $10^6$);
  * Modelli confrontati: **`LinearRegression`**, **`Ridge` (L2)**, **`Lasso` (L1)** ed **`ElasticNet` (L1 + L2)**.

### 2. Interfaccia Web Interattiva (Frontend Standalone)
* **HTML5 semantico** e **CSS3 responsive** (layout adattivo desktop/mobile e foglio di stile dedicato alla stampa `@media print`).
* **JavaScript Vanilla (ES6+)** senza dipendenze o server esterni: replica esattamente in locale i calcoli della `Pipeline` addestrata (`OneHotEncoder` + `StandardScaler` + pesi lineari) e salva le simulazioni nel browser tramite `localStorage`.

---

## Come Funziona

### Parte 1 — Il Flusso del Notebook di Machine Learning
1. **Esplorazione Dati (EDA) e Correlazioni**:
   * Verifica dell'assenza di valori mancanti su tutte le 545 righe.
   * Analisi della distribuzione dei prezzi (asimmetrica verso l'alto, fino a 13,3M €) e scoperta che il CSV originale è **ordinato per prezzo decrescente**, rendendo indispensabile il mescolamento delle righe (`shuffle=True`) durante la validazione.
   * Analisi della variabile `furnishingstatus`: il codice `1` (*parzialmente arredata*) presenta un prezzo medio superiore al codice `2` (*arredata*) e al codice `0` (*vuota*). Per non forzare un falso ordine lineare viene codificata tramite **One-Hot Encoding**.
   * Creazione esplicita della tabella esplorativa `df_eda` comprensiva del target `price` per generare senza errori la **matrice di correlazione**.
2. **Preparazione in `Pipeline`**:
   * Lo `StandardScaler` e il `OneHotEncoder` sono inseriti dentro la `Pipeline` di ciascun modello: medie e deviazioni standard vengono calcolate **solo sui fold di training**, evitando *data leakage* e rendendo equa la penalizzazione sui coefficienti.
3. **Ricerca di `alpha` e Scelta del Modello in Cross-Validation**:
   * Gli iperparametri vengono cercati sul solo Training Set con Cross-Validation a 5 fold.
   * Il confronto tra i quattro modelli viene effettuato **guardando esclusivamente l'errore in Cross-Validation**, senza toccare il Test Set.
   * **Risultato chiave**: in Cross-Validation le differenze tra `ElasticNet`, `Ridge`, `Lasso` e `LinearRegression` sono **minime (meno dell'1% sull'MSE, ~0,53%)**, un valore molto più piccolo della variabilità naturale tra i fold (~12,2%). Non c'è quindi un modello nettamente superiore agli altri; viene adottato `ElasticNet` (`alpha ≈ 0,1874`, `l1_ratio = 0,5`, praticamente ex aequo con `Ridge`) come scelta prudenziale per il leggero smorzamento dei pesi.
4. **Verifica Finale sul Test Set e Analisi dei Residui**:
   * **Solo a scelta conclusa** i modelli vengono valutati sui 109 immobili del Test Set, ottenendo un errore medio assoluto (**MAE**) di circa **700.167 €** (`RMSE ≈ 974.306 €`, $R^2 \approx 0,671$).
   * L'analisi dei residui per fascia di prezzo e la *Learning Curve* mostrano che non c'è grave *overfitting*, ma evidenziano una **sottostima sistematica nella fascia lusso (> 6M €)** dovuta a caratteristiche di pregio non presenti nel dataset (finiture, vista, stato manutentivo).

### Parte 2 — Il Simulatore Web (`index.html`)
Per rendere il modello comprensibile anche a chi **non si occupa di Data Science**, l'applicazione web traduce i concetti statistici in strumenti pratici:
* **Profili rapidi e conversione in m²**: quattro tipologie pronte (*Appartamento Semplice*, *Casa per Famiglia*, *Villa Residenziale*, *Dimora Esclusiva*) e indicazione automatica dei metri quadrati approssimativi accanto ai piedi quadrati del dataset.
* **Fascia di prezzo realistica e avvisi intelligenti**: oltre al valore stimato mostra una forchetta prudenziale basata sullo scarto medio reale (±700k €) e avvisa automaticamente l'utente quando configura immobili oltre i 6 milioni € o fuori dai limiti storici.
* **Preventivo trasparente ("Perché la casa vale questa cifra?")**: parte dal valore di una casa media (~4,78M €) e mostra con barre verdi e rosse quanti euro aggiunge o toglie ciascuna delle 12 caratteristiche.
* **Simulatore di valorizzazione, confronto e stampa**: suggerisce i 3 interventi che aumenterebbero di più il valore, mostra che tutti e 4 i metodi statistici forniscono stime quasi identiche e permette di salvare o stampare la scheda immobile.

---

## Come Avviare il Progetto in Locale

### Usare subito il Simulatore Web
Non serve installare nulla: apri direttamente il file `index.html` con qualsiasi browser moderno (Chrome, Edge, Firefox, Safari) — funziona anche pubblicandolo tramite **GitHub Pages**.

### Rieseguire il Notebook dall'inizio
1. Clona il repository:
   ```bash
   git clone <URL_DEL_TUO_REPOSITORY>
   cd <NOME_CARTELLA_REPO>
   ```
2. Crea un ambiente virtuale e installa le librerie richieste:
   ```bash
   python -m venv .venv
   # Su Windows:
   .venv\Scripts\activate
   # Su macOS / Linux:
   source .venv/bin/activate

   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
3. Avvia Jupyter ed esegui tutte le celle dall'inizio (*Restart & Run All*):
   ```bash
   jupyter notebook progetto_machine_learning_abitazione.jpynb.ipynb
   ```
