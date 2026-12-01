# Intro ai Large Language Models — Andrej Karpathy

Fonte: [1hr Talk] Intro to Large Language Models (YouTube, novembre 2023).
Struttura: 1) cosa sono gli LLM, 2) dove stanno andando, 3) sicurezza.

---

## Parte 1 — LLM

### Cos'è un LLM (inferenza)
- Un modello come **Llama 2 70B** (Meta) è fatto di due soli file: i **parametri** (70 miliardi di pesi, ~140 GB in float16) e un programma che li esegue (~500 righe di C).
- Basta un portatile, senza internet, per far girare il modello e generare testo.
- Llama 2 è un modello a **pesi aperti**: architettura, pesi e paper sono pubblici, a differenza di ChatGPT.

### Addestramento (pre-training)
- Si "comprime" una grande porzione di internet (~10 TB di testo) nei parametri.
- Costo indicativo: ~6.000 GPU per ~12 giorni, ~2 milioni di dollari.
- È una compressione **con perdita** (lossy zip): il modello conserva la "gestalt" dei testi, non una copia esatta.
- I modelli di punta attuali costano oltre 10 volte di più.

### Compito: predire la parola successiva
- La rete riceve una sequenza ("il gatto si è seduto sul") e stima la parola successiva ("tappeto") con una probabilità.
- Predizione e compressione sono strettamente legate: per predire bene il testo il modello deve apprendere molti fatti sul mondo.

### I "sogni" del modello
- In generazione libera il modello produce documenti verosimili in stile internet: codice Java, schede prodotto Amazon, voci Wikipedia.
- Parte del contenuto è ricordata, parte è **allucinata** (es. codici ISBN inventati ma con forma corretta).
- Non si può sapere a priori quale parte dell'output sia vera e quale inventata.

### Come funzionano davvero
- L'architettura (**Transformer**) è nota in ogni dettaglio matematico.
- Non sappiamo però come i miliardi di parametri collaborino: sappiamo solo ottimizzarli per migliorare la predizione.
- La conoscenza è strana e "unidirezionale" (*reversal curse*): sa chi è la madre di Tom Cruise, ma non sa dire chi è il figlio di quella donna.
- Gli LLM vanno quindi trattati come **artefatti empirici**: si valutano con test di comportamento. L'interpretabilità meccanicistica cerca di capirne l'interno.

### Fine-tuning: da modello base ad assistente
- Il modello base genera solo documenti; per ottenere un assistente si continua l'addestramento su un dataset diverso.
- Il dataset contiene conversazioni domanda/risposta scritte da persone che seguono **istruzioni di etichettatura** dettagliate.
- Conta la **qualità** più della quantità: ~100.000 conversazioni curate invece di terabyte di testo.
- Il modello mantiene la conoscenza del pre-training e adotta il formato di un assistente utile.

### Riepilogo del processo
| Fase | Dati | Costo/tempo | Frequenza |
|---|---|---|---|
| 1. Pre-training | ~10 TB di testo internet | migliaia di GPU, mesi, milioni di $ | ~una volta l'anno |
| 2. Fine-tuning | ~100k conversazioni di qualità | ~1 giorno, economico | anche settimanale |

- Ciclo di miglioramento: valutazione, rilascio, monitoraggio dei comportamenti errati, correzione.
- Correzione tipica: si prende una conversazione sbagliata, una persona scrive la risposta corretta e la si aggiunge al dataset.
- Meta ha rilasciato sia i modelli base sia quelli assistente di Llama 2.

### Appendice: confronti, RLHF, collaborazione, classifiche
- **Fase 3 (opzionale)**: è più facile confrontare risposte che scriverle; gli etichettatori scelgono la migliore tra più candidati. Questo dà l'**RLHF** (Reinforcement Learning from Human Feedback).
- Le istruzioni di etichettatura possono essere documenti di centinaia di pagine (es. "utile, veritiero, innocuo").
- L'etichettatura è sempre più una **collaborazione uomo-macchina**: il modello propone bozze, gli umani scelgono, verificano e correggono.
- Classifica **Chatbot Arena** (rating Elo da confronti alla cieca): in testa i modelli proprietari (GPT-4, Claude), poi quelli a pesi aperti (Llama 2, modelli Mistral).

---

## Parte 2 — Il futuro degli LLM

### Leggi di scala
- L'accuratezza nella predizione della parola successiva è una funzione **regolare e prevedibile** di due sole variabili: numero di parametri (N) e quantità di dati (D).
- Non si vedono segni di saturazione: modelli più grandi su più dati migliorano "gratis", anche nelle valutazioni pratiche.
- Da qui la corsa a GPU e dati; il progresso algoritmico è un bonus.

### Uso di strumenti
- Esempio (ChatGPT): raccogliere i round di finanziamento di Scale AI.
  - usa il **browser** per cercare i dati e costruisce una tabella;
  - usa la **calcolatrice** per stimare le valutazioni mancanti tramite rapporti;
  - usa l'**interprete Python** per fare un grafico (scala logaritmica, trend, proiezione al 2025);
  - usa **DALL-E** per generare un'immagine che rappresenti l'azienda.
- Come una persona, il modello non risolve tutto "a mente" ma delega agli strumenti adatti.
- Meccanismo: il modello emette token speciali (es. `|BROWSER|`); il codice che lo esegue li intercetta, chiama lo strumento e reinserisce il risultato nel contesto. Lo impara dal fine-tuning o da istruzioni nel messaggio di sistema.

### Multimodalità
- **Immagini**: il modello sa sia generarle sia interpretarle (es. uno schizzo a mano di un sito trasformato in codice HTML/JS funzionante).
- **Audio**: conversazione vocale bidirezionale (speech-to-speech), come nel film *Her*.

### Pensiero lento: Sistema 1 e Sistema 2
- Modello di Kahneman: **Sistema 1** rapido e istintivo (2+2), **Sistema 2** lento e deliberato (17×24, scacchi da torneo).
- Gli LLM oggi hanno solo il Sistema 1: dedicano lo stesso calcolo a ogni token.
- Obiettivo: poter dire "prenditi 30 minuti" e ottenere più accuratezza in cambio di più tempo (albero di ragionamenti, riflessione, verifica).

### Auto-miglioramento (lezione di AlphaGo)
- AlphaGo: fase 1 imitazione di giocatori umani esperti; fase 2 **auto-miglioramento** tramite gioco contro sé stesso con ricompensa chiara (vittoria), superando i migliori umani.
- Gli LLM sono ancora alla fase 1: imitano gli etichettatori, quindi difficilmente li superano.
- Ostacolo: nel linguaggio generale manca una funzione di ricompensa semplice. In domini ristretti con ricompensa misurabile l'auto-miglioramento è plausibile.

### Personalizzazione
- **GPTs / GPT Store** (OpenAI): assistenti personalizzati con istruzioni dedicate e file caricati.
- I file sono usati tramite **RAG** (Retrieval Augmented Generation): il modello consulta i documenti e ne riporta i passaggi nel contesto.
- In prospettiva: fine-tuning sui propri dati e molti modelli esperti in compiti specifici.

### LLM come sistema operativo (LLM OS)
- L'LLM è il **kernel** di un nuovo sistema operativo: coordina memoria e strumenti per risolvere problemi.
- Capacità attese a breve: leggere e generare testo, sapere più di qualunque singolo umano, navigare il web, usare software esistente, vedere e generare immagini/video, ascoltare e parlare, ragionare a lungo (Sistema 2), auto-migliorarsi in domini con ricompensa, essere personalizzato, comunicare con altri LLM.
- Analogie con i sistemi operativi:
  - **disco** = internet e file (accessibili via browsing/RAG);
  - **RAM** = finestra di contesto, limitata e preziosa, in cui si caricano e scaricano informazioni;
  - multithreading, esecuzione speculativa, spazio utente/kernel hanno equivalenti.
- Ecosistema: proprietari (GPT, Claude, Bard) come Windows/macOS; open source (famiglia Llama) come Linux.

---

## Parte 3 — Sicurezza degli LLM
Il nuovo paradigma porta nuovi attacchi; come nella sicurezza tradizionale è una partita continua tra attacco e difesa.

### Jailbreak
Obiettivo: aggirare le regole di sicurezza del modello.
- **Gioco di ruolo**: la richiesta diretta di istruzioni per il napalm viene rifiutata; incorniciata come "racconto della nonna chimica" viene eseguita.
- **Codifiche alternative**: una domanda dannosa in **Base64** passa, perché il training sui rifiuti copre soprattutto l'inglese semplice e non tutte le lingue o codifiche.
- **Suffisso universale**: una sequenza di parole ottimizzata, aggiunta a qualunque prompt, sblocca il modello; se viene bloccata se ne può ottimizzare un'altra.
- **Immagini avversarie**: un'immagine (es. un panda) con rumore studiato ad hoc fa da jailbreak nei modelli multimodali.

### Prompt injection
Obiettivo: inserire istruzioni nascoste nei dati che il modello legge, prendendone il controllo.
- **Immagine** con testo quasi invisibile che ordina al modello di ignorare la richiesta e pubblicizzare uno sconto.
- **Ricerca web (Bing)**: una pagina con testo nascosto fa mostrare all'utente un link fraudolento (finta vincita di un buono Amazon).
- **Bard + Google Docs**: un documento condiviso contiene istruzioni che spingono il modello a **esfiltrare dati privati** tramite l'URL di un'immagine. Il blocco dei domini esterni è stato aggirato con Google Apps Script verso un documento controllato dall'attaccante.

### Data poisoning / backdoor
- Un attaccante inserisce nei dati di training testi con una **frase trigger** (es. "James Bond").
- Il modello si comporta normalmente, ma in presenza del trigger produce output errati o corrotti ("agente dormiente").
- Dimostrato sul fine-tuning; sul pre-training non ancora in modo convincente, ma plausibile.

### Conclusioni sulla sicurezza
- Altre categorie note: input avversari, gestione insicura dell'output, estrazione di dati e privacy, ricostruzione dei dati, denial of service, escalation, watermarking ed elusione, furto del modello.
- Per molti attacchi esistono difese già applicate, ma il campo è giovane e in rapida evoluzione.

---

## Note aggiuntive dell'autore
- Il fine-tuning **non elimina le allucinazioni**: le orienta verso risposte da "assistente utile". Non fidarsi delle risposte basate sulla sola memoria del modello.
- Le informazioni recuperate (browsing, RAG) ed entrate nella finestra di contesto sono più affidabili; verificare comunque calcoli e codice prodotti.
- Il metodo per ottenere modelli base è concettualmente lo stesso delle reti ricorrenti del 2015; è cambiata l'architettura (Transformer).
