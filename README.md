# infer-gpu & infer-eval

**Compagnon « boîte blanche » pour comprendre *pourquoi* un benchmark d'inférence LLM donne ces chiffres**, accompagné d'un banc multi-moteurs léger (`infer-eval`).

Les générateurs de charge spécialisés (**AIPerf**, **GuideLLM**, **vllm-bench**, **InferenceX**) excellent pour saturer un serveur et tracer des courbes de latence/débit. Ce dépôt ne cherche pas à les concurrencer : il apporte la couche de **diagnostic matériel GPU** qui explique ce qui se passe sous le capot — limite de bande passante mémoire (dense ou MoE), bridage thermique ou énergétique, GPU inactif entre requêtes, matérialisation intermédiaire de poids décompressés, occupation et vagues de noyaux CUDA — en particulier sur **stations de travail**, **DGX Spark** (1 à 2 nœuds) et **moteurs locaux ou quantifiés** (`llama.cpp`, `vLLM`, `SGLang`).

Le dépôt regroupe deux paquets Python indépendants sous `src/` :
- **`infer-gpu`** (`src/infer_gpu`, aucune dépendance vers `infer_eval`) : enregistrement NVML hors-GIL aligné sur l'horloge monotone, roofline dense/MoE, compteurs matériels Nsight Systems (GPU Metrics), analyse d'occupation/vagues Nsight Compute et collecte multi-nœuds SSH.
- **`infer-eval`** (`src/infer_eval`) : banc d'évaluation tout-en-un léger pour orchestrer des campagnes reproductibles sur `llama.cpp`, `vLLM` et `SGLang`, câblé nativement avec `infer-gpu`.

## Installation

```bash
cd infer-eval
uv sync --extra gpu --extra plot   # recommandé : infer-gpu (NVML) + graphiques + infer-eval
uv sync --extra hf                 # optionnel : tokenizers Hugging Face (tokenizer: hf:<repo>)
uv run infer-gpu --help
uv run infer-eval --help
```

Les moteurs d'inférence ne sont **pas** installés dans cet environnement : ils tournent dans leurs propres binaires ou conteneurs.

---

## `infer-gpu` : diagnostic boîte blanche du GPU

`infer-gpu` s'utilise **autour de n'importe quel banc ou serveur** (AIPerf, `vllm bench`, `llama-batched-bench`, trafic réel) ou directement sur les résultats d'une campagne `infer-eval`.

```bash
uv run infer-gpu info                                                 # GPU, limites, bande passante crête estimée, GPM
uv run infer-gpu doctor [--campaign examples/spark2-*.yaml]           # pré-vol NVML, permissions Nsight, DCGM, SSH/NTP
uv run infer-gpu record -o trace.csv --hz 20 --duration 300           # enregistrement autonome (ex. trafic de prod)
uv run infer-gpu record -o trace.csv -- vllm bench latency ...        # ou autour de n'importe quelle commande
uv run infer-gpu analyze trace.csv --from 60 --plot trace.png         # fenêtre, diagnostic, chronogramme
uv run infer-gpu counters -d 10 -o gm                                 # compteurs matériels (SM, tensor, DRAM) sur 10 s
uv run infer-gpu metrics rapport.nsys-rep                             # synthèse depuis un rapport nsys avec GPU Metrics
uv run infer-gpu kernels results/.../kernels.nsys-rep                 # temps GPU par catégorie de noyau CUDA
uv run infer-gpu ncu run -o results/<c>/ncu/decode --skip 2000 --count 30 -- <commande>
uv run infer-gpu ncu show results/<c>/ncu/decode.ncu-rep              # unités matérielles, occupation, ressource limitante, vagues
uv run infer-gpu report results/l1-bonsai [--peak-bw-gbs 273] [--peak-tflops 165]
```

### Ce que mesure et diagnostique `infer-gpu`

| Mesure | Source | Ce qu'elle tranche |
| --- | --- | --- |
| Puissance, énergie, J/token, tok/s par W | NVML (puissance instantanée, compteur d'énergie vérifié) | coût énergétique de chaque palier ; gain réel du batching |
| Horloge SM, part du temps bridé (`sw_power_cap`, thermique, `hw_slowdown`) | NVML clock-event reasons | si le débit est limité par l'alimentation ou le refroidissement, pas par les noyaux |
| Pente de température (°C/min) | NVML | si le régime thermique était stabilisé pendant le warmup |
| Phases : attente du 1er token / décodage seul | requêtes × échantillons alignés au monotone (`CLOCK_MONOTONIC`) | puissance et activité GPU séparées entre préremplissage et décodage |
| GPU inactif avec des requêtes en vol | NVML ou GPM | temps perdu hors GPU (HTTP, tokenisation, ordonnanceur, échantillonnage CPU) |
| MBU (décodage), TFLOPS et MFU (préremplissage) | taille des poids (dense ou experts actifs MoE) × pas/s | distance au roofline : borne inférieure, cache KV exclu |
| Temps GPU par catégorie (GEMM, attention, norm, comm...) | Nsight Systems (traces CUDA) | où part le temps, lancements/s, durée moyenne des noyaux |
| SM actifs, tensor actifs, DRAM lecture/écriture, warps en vol | Nsight Systems GPU Metrics (~10 kHz, système entier) | compute- vs memory-bound mesuré ; détection de **matérialisation intermédiaire** (`dram_write ≥ 0,5 × dram_read`) |
| % du pic par unité, occupation, ressource limitante, vagues | Nsight Compute (`infer-gpu ncu`) | verdict *memory-*, *compute-*, *occupancy-* ou *latency-bound* noyau par noyau |

La taille des poids vient du fichier GGUF (y compris découpé `-00001-of-0000N.gguf`) ou du cache Hugging Face s'ils sont locaux, sinon de `params_b` × précision. Pour les **modèles MoE**, renseigner `active_params_b` dans `examples/models.yaml` : les octets lus par pas de décodage sont pondérés par `active_params_b / params_b` (borne inférieure dès que plusieurs requêtes routent vers des experts distincts). La bande passante crête estimée par NVML (largeur de bus × horloge mémoire) convient aux GPU GDDR/HBM, mais pas à la mémoire unifiée LPDDR (DGX Spark / GB10) : passez alors `--peak-bw-gbs`.

### Compteurs matériels (Nsight Systems & Nsight Compute)

NVML indique *combien* le GPU travaille ; les compteurs matériels indiquent *quelles unités* travaillent :

| Source | Ce qu'elle donne | Coût | RTX 4070 (AD104) | RTX PRO 6000 (GB202) | DGX Spark (GB10) |
| --- | --- | --- | --- | --- | --- |
| NVML GPM (`gpm_*`) | SM, tensor, DRAM | nul | non (Hopper+ datacenter) | à vérifier (`infer-gpu info`) | non (vérifié sur `sm_121`) |
| Nsight Systems GPU Metrics (`infer-gpu counters`, `gpu.metrics`) | SM actifs, émission d'instructions, tensor, DRAM R/W, warps, PCIe (~10 kHz) | faible (moteur non tracé) | oui | oui | oui (`gb20b` : SM, tensor, warps ; pas de DRAM/PCIe) |
| Nsight Compute (`infer-gpu ncu`) | par noyau : % du pic SM/mémoire/DRAM/L2/tensor, occupation th/ach, ressource limitante, vagues | très élevé (rejoue chaque noyau) | oui | oui | oui (48 SM ; `mem` OK, `DRAM` n/a) |

Prérequis communs à `nsys` et `ncu` :
- accès aux compteurs de performance : root, ou option pilote `NVreg_RestrictProfilingToAdminUsers=0` (sinon `ERR_NVGPUCTRPERM`) ;
- aucun autre profileur actif : arrêter `dcgm-exporter` / DCGM pendant la capture (« Already under profiling ») ;
- `nsys profile --gpu-metrics-devices=help` liste les GPU pris en charge.

**Nsight Systems GPU Metrics :** capturés via une session `nsys` dédiée qui n'exécute qu'un `sleep` (sans instrumenter le moteur, compatible Docker et mode `attach`). Quand l'écriture DRAM atteint au moins la moitié de la lecture (lecture ≥ 15 % du pic), `infer-gpu` signale une **matérialisation intermédiaire** (poids décompressés en tampon avant un GEMM cuBLAS forcé sur un modèle quantifié).

**Nsight Compute (`infer-gpu ncu`) :** ne jamais l'utiliser pour mesurer des latences (il sérialise le GPU). Appliquez-le à une commande courte et autonome, puis placez le `.ncu-rep` dans `results/<campagne>/ncu/` pour l'intégrer au rapport :

```bash
# Décodage llama.cpp à 1 utilisateur (sauter le préremplissage et le début du décodage)
uv run infer-gpu ncu run -o results/l1-bonsai/ncu/decode-n1 --skip 2000 --count 30 -- \
  ~/llama.cpp/build-cuda/bin/llama-batched-bench -m ~/models/Bonsai-8B.gguf -ngl 999 -c 4096 -npp 32 -ntg 256 -npl 1

# Préremplissage (1 seul token généré)
uv run infer-gpu ncu run -o results/l1-bonsai/ncu/prefill-2048 --count 30 -- \
  ~/llama.cpp/build-cuda/bin/llama-batched-bench -m ~/models/Bonsai-8B.gguf -ngl 999 -c 4096 -npp 2048 -ntg 1 -npl 1

# vLLM
uv run infer-gpu ncu run -o results/x/ncu/vllm-decode --skip 5000 --count 30 -- \
  vllm bench latency --model Qwen/Qwen3-1.7B --input-len 32 --output-len 256 --batch-size 1 --num-iters 1
```

`--kernels` filtre les noyaux par expression régulière (GEMM et attention par défaut) ; `--skip` compte les lancements filtrés. `infer-gpu ncu show` lit aussi `Occupancy` et `LaunchStats` (`occ th/ach`, `blk/SM`, `limited by`, `waves`) et recalcule analytiquement les vagues depuis la grille, les blocs/SM et le nombre de SM (contournant notamment la virgule décimale `0,50` émise par `ncu 2025.4` sous locale française).

### Multi-nœuds SSH (ex. deux DGX Spark en parallélisme de tenseurs)

Sur une configuration à plusieurs nœuds (serveur lancé par sa propre recette en mode `attach`), les GPU distants sont enregistrés par `ssh` :

```yaml
gpu:
  hz: 5
  remote: [{host: spark-2, workdir: ~/infer-eval}]   # options : run, gpus, ssh_args
```

À chaque palier, `infer-gpu record --until-stdin-eof` tourne sur chaque nœud distant puis sa trace est rapatriée en `gpu_trace.<hôte>.csv` et replacée sur l'horloge locale via l'heure système (synchronisation NTP requise, `chronyc tracking` à quelques ms). Si `gpu.metrics` est actif, `infer-gpu counters --start-at` collecte aussi les GPU Metrics sur place et rapatrie le résumé et le `.nsys-rep`. Le rapport somme puissance, énergie et bande passante crête sur tous les GPU (`--peak-bw-gbs` s'entend par GPU).

Campagnes prêtes : `examples/spark-bonsai.yaml`, `examples/spark-gptoss120b.yaml` (1 Spark, llama.cpp), `examples/spark2-deepseek-v4-flash.yaml` (2 Spark, vLLM en `attach`).

---

## Étude de cas : optimisation CUDA `mul_mat_q` sur Bonsai-8B

Le dossier [`case-studies/mul_mat_q/`](case-studies/mul_mat_q/index.md) documente une utilisation complète de `infer-gpu` en conditions réelles sur un noyau quantifié (`mul_mat_q`, Q1_0 sur RTX 4070 Laptop) :

- **Diagnostic initial :** à 16 utilisateurs en décodage, `infer-gpu ncu show` fait apparaître le passage de `mul_mat_q` de *balanced* à *occupancy-bound* — plafond à 2 blocs/SM (registres + mémoire partagée), occupation théorique 33 %, atteinte 17 %, parce que la grille stream-K ne lance que 36 blocs (0,5 vague) quand 72 empliraient les deux emplacements par SM.
- **Itérations mesurées sous protocole verrouillé (`scripts/ab.sh`) :** alternance A/B et B/A, refroidissement contrôlé (`COOL_C`), horloge SM verrouillée (`-lgc`), traces NVML par run et compteurs d'attente `ncu` détaillés dans [`index.md`](case-studies/mul_mat_q/index.md), [`optim-mul_mat_q.md`](case-studies/mul_mat_q/optim-mul_mat_q.md) et [`optim-mul_mat_q-etape3.md`](case-studies/mul_mat_q/optim-mul_mat_q-etape3.md).

---

## `infer-eval` : banc multi-moteurs léger inclus

Lorsque vous n'avez pas besoin d'un orchestrateur externe, `infer-eval` fournit un banc autonome pour **llama.cpp**, **vLLM** et **SGLang** avec reprise sur interruption, enregistrement GPU hors-GIL intégré et rapport consolidé.

```bash
uv run infer-eval run examples/l1-bonsai.yaml --dry-run   # plan et commandes sans exécuter
uv run infer-eval check examples/l1-bonsai.yaml           # démarre chaque moteur, vérifie requêtes et métriques
uv run infer-eval run examples/l1-bonsai.yaml             # lance la campagne (relancer reprend au dernier palier)
uv run infer-eval report results/l1-bonsai                # recalcule summary.csv, levels.csv et report.md
```

`--model` et `--engine` filtrent une campagne.

### Configuration et scénarios

- **Registre de modèles (`examples/models.yaml`) :** poids par moteur (GGUF pour llama.cpp, repo HF pour vLLM/SGLang), précision, `active_params_b` pour les MoE et tokenizer (`server` ou `hf:<repo>`).
- **Campagne (`examples/l1-bonsai.yaml`, `examples/multi-engine.yaml`) :** modèles, moteurs (`launch` ou `attach`), fenêtre de mesure (`warmup_s`, `duration_s`, `repeats`, `cool_below_c`), SLO (`ttft_ms`, `itl_ms`), bloc `gpu:` et scénarios :

| Scénario (`kind`) | Ce qu'il mesure |
| --- | --- |
| `prefill` | 1 utilisateur, prompts de `P` tokens, 1 token généré : TTFT et vitesse de préremplissage |
| `decode` | Prompt court, sortie longue, `N` utilisateurs : ITL et vitesse de décodage |
| `closed` | Boucle fermée, `N` utilisateurs simultanés : débit, latences, part dans le SLO, capacité |
| `open` | Arrivées de Poisson à chaque débit de `rates` (générateur unique, débit offert vérifié) |
| `native` | Micro-banc natif sans HTTP (`llama-batched-bench`) : plafond S_PP / S_TG et prédiction boucle fermée |

### Moteurs pris en charge

| | `launch` | `attach` | Données serveur lues |
| --- | --- | --- | --- |
| **llama.cpp** | `llama-server` local (`binary:`) ou `image:` Docker | URL lancée avec `--metrics` | `timings` par réponse + `/metrics` |
| **vLLM** | `vllm serve` local ou `image:` Docker (prefix cache désactivé) | URL | Histogrammes préremplissage, décodage, file |
| **SGLang** | `python -m sglang.launch_server` ou `image:` (`--enable-metrics --disable-radix-cache`) | URL avec ces options | TTFT, ITL, file (`tokenizer: hf:<repo>` requis) |

### Intégration `gpu:` dans une campagne

Avec l'extra `gpu` installé, chaque palier lance l'enregistreur NVML dans un **processus dédié** (zéro contention GIL avec le client asyncio) partageant `time.perf_counter()` (`CLOCK_MONOTONIC`). Sans NVML, `infer-eval` retombe sur `nvidia-smi` à 1 Hz.

```yaml
gpu:
  hz: 20            # 20-50 Hz suffisent ; NVML moyenne l'utilisation sur 1/6 s à 1 s
  gpus: [0]         # indices NVML (défaut : tous)
  kernels:          # optionnel : capture Nsight Systems (moteurs locaux, hors Docker)
    scenarios: [prefill, decode]
    levels: [P2048-O1-N1, P32-O512-N1, P32-O512-N16]
    capture_s: 5
  metrics:          # optionnel : GPU Metrics Nsight Systems (tout moteur, Docker et attach compris)
    scenarios: [prefill, decode, sweep]
    capture_s: 5
    hz: 10000
    # set: ad10x    # défaut : premier jeu adapté au GPU (nsys profile --gpu-metrics-set=help)
```

Les captures `kernels` s'exécutent dans les dernières secondes du warmup si `warmup_s ≥ capture_s + 10` (afin de ne pas polluer la fenêtre mesurée par l'écriture du `.nsys-rep`) ; sinon elles ont lieu pendant la fenêtre et le rapport le signale.

### Arborescence des résultats

```text
results/<campagne>/
  manifest.json            machine, GPU, pilote, campagne figée
  summary.csv              une ligne par palier et répétition
  levels.csv               médiane des répétitions par palier
  native.csv               micro-bancs natifs
  report.md                tableaux par modèle × moteur × scénario, capacité SLO
  gpu-report.md, gpu_levels.csv, gpu_runs.csv, gpu_plots/   (infer-gpu report)
  ncu/                     rapports .ncu-rep optionnels agrégés par infer-gpu report
  <modèle>/<moteur>/<scénario>/
    server.log
    <palier>/r<n>/requests.jsonl, summary.json, server_metrics_{before,after}.prom,
                 gpu_trace.csv + gpu_trace.meta.json (ou gpu.csv),
                 kernels.json + kernels.nsys-rep, gpu_metrics*.json
```

---

## Organisation du dépôt et tests

```text
src/infer_gpu/           paquet de diagnostic matériel GPU (autonome)
src/infer_eval/          banc d'évaluation multi-moteurs léger
examples/                registre de modèles et campagnes YAML (workstation, 1–2 DGX Spark)
scripts/                 outillage d'expériences contrôlées A/B (horloge verrouillée, refroidissement)
case-studies/mul_mat_q/  étude CUDA Bonsai-8B Q1_0 (journaux et scripts dédiés)
tests/                   tests unitaires et bout-en-bout (faux moteurs, fake NVML/nsys/ncu/ssh)
```

Le groupe `dev` inclut `infer-eval[gpu,plot]` : la suite complète passe directement sur un environnement neuf :

```bash
uv run pytest -q
```

Les tests utilisent un faux serveur (`tests/mock_engine.py`) imitant les trois moteurs en modes `attach` et `launch`, ainsi que des simulateurs pour NVML (`tests/fake_nvml/pynvml.py`), `nsys`, `ncu` et `ssh`.

## Limites connues

- **Générateur de charge `infer-eval` :** client Python `httpx` + `asyncio` adapté aux stations de travail et petits clusters (1–2 DGX Spark) ; pour saturer un cluster à très haute concurrence ou rejouer des traces agentiques, lancez `infer-gpu record` autour d'AIPerf ou `vllm-bench`.
- **Micro-banc natif :** pris en charge pour `llama.cpp` uniquement (`llama-batched-bench`).
- **Compteurs matériels :** NVML, Nsight Systems et Nsight Compute ont été validés sur RTX 4070 Laptop (AD104) et DGX Spark (GB10 / `sm_121`, 48 SM : NVML ~10 Hz sans VRAM/PCIe/GPM → passer `--peak-bw-gbs 273`, `nsys` jeu `gb20b` sans compteurs DRAM/PCIe, `ncu` complet via `memory_pct`) ; les chemins GPM (`nvmlGpmMetricsGet`) et les métriques de RTX PRO 6000 (GB202) restent à vérifier sur cible via `infer-gpu doctor` et `infer-gpu counters`. En multi-GPU, les chronogrammes tracent le premier GPU tandis que les tableaux agrègent l'ensemble.
