# infer-eval

Banc d'évaluation d'inférence multi-moteurs : latence, débit, préremplissage et décodage, pour **llama.cpp**, **vLLM** et **SGLang**, sur n'importe quel modèle texte qu'ils savent servir.

Prototype du jalon 1 du document de conception *infer-eval — conception d'un banc d'évaluation multi-moteurs*.

## Installation

```bash
cd infer-eval
uv sync                 # httpx + pyyaml
uv sync --extra hf      # en plus : tokenizers Hugging Face (tokenizer: hf:<repo>)
uv sync --extra gpu --extra plot   # infer-gpu : enregistreur NVML et graphiques du rapport GPU
uv run infer-eval --help
```

Les moteurs ne sont **pas** installés dans cet environnement : ils tournent dans leurs propres binaires ou conteneurs.

## Utilisation

```bash
uv run infer-eval run examples/l1-bonsai.yaml --dry-run   # commandes de lancement et plan, sans rien exécuter
uv run infer-eval check examples/l1-bonsai.yaml           # lance chaque moteur, envoie une requête, vérifie longueurs et métriques
uv run infer-eval run examples/l1-bonsai.yaml             # la campagne ; relancer la même commande reprend là où elle s'est arrêtée
uv run infer-eval report results/l1-bonsai                # recalcule summary.csv, levels.csv et report.md
```

`--model` et `--engine` restreignent une campagne à certains modèles ou moteurs.

## Fichiers de configuration

- **Registre de modèles** (`examples/models.yaml`) : un modèle, ses poids par moteur (GGUF pour llama.cpp, dépôt Hugging Face pour vLLM et SGLang), leur précision et le tokenizer à utiliser (`server` ou `hf:<repo>`).
- **Campagne** (`examples/l1-bonsai.yaml`, `examples/multi-engine.yaml`) : modèles, moteurs (`launch` ou `attach`), mesure, SLO et scénarios.

| Scénario (`kind`) | Ce qu'il mesure |
| --- | --- |
| `prefill` | Un utilisateur, prompts de P tokens, 1 token généré : TTFT et vitesse de préremplissage (client et serveur) |
| `decode` | Prompt court, sortie longue, N utilisateurs : délai entre tokens et vitesse de décodage |
| `closed` | Boucle fermée, N utilisateurs simultanés : débit, latences, part des requêtes dans le SLO, capacité |
| `open` | Arrivées de Poisson à chaque débit de `rates` (un seul générateur, débit réel vérifié) : capacité sous trafic aléatoire |
| `native` | Micro-banc du moteur sans HTTP (`llama-batched-bench` dans ce prototype) : plafond S_PP / S_TG par taille de lot, et prédiction du débit en boucle fermée |

Chaque palier dure `warmup_s` (exclu des mesures) puis `duration_s`, répété `repeats` fois ; avec `cool_below_c`, l'outil attend que le GPU refroidisse avant chaque palier.

## Moteurs

| | `launch` | `attach` | Données serveur lues |
| --- | --- | --- | --- |
| llama.cpp | `llama-server` local (`binary:` = dossier des binaires) ou `image:` Docker | URL d'un serveur lancé avec `--metrics` | `timings` de chaque réponse + compteurs `/metrics` |
| vLLM | `vllm serve` local ou `image:` Docker (cache de préfixe désactivé) | URL | Histogrammes de préremplissage, décodage, file d'attente |
| SGLang | `python -m sglang.launch_server` local ou `image:` (`--enable-metrics --disable-radix-cache`) | URL d'un serveur lancé avec ces deux options | TTFT, ITL, file d'attente (préremplissage ≈ TTFT − file) |

SGLang n'expose pas d'endpoint de tokenisation : donne au modèle `tokenizer: hf:<repo>`.

## Résultats

```text
results/<campagne>/
  manifest.json            machine, GPU, pilote, campagne complète
  summary.csv              une ligne par palier et répétition
  levels.csv               médiane des répétitions par palier
  native.csv               micro-bancs natifs
  report.md                tableaux par modèle × moteur × scénario, capacité dans le SLO
  <modèle>/<moteur>/<scénario>/
    server.log
    <palier>/r<n>/requests.jsonl, summary.json, server_metrics_{before,after}.prom,
                 gpu_trace.csv + gpu_trace.meta.json (infer-gpu) ou gpu.csv (nvidia-smi, 1 Hz),
                 kernels.json + kernels.nsys-rep (capture Nsight, si activée)
  gpu-report.md, gpu_levels.csv, gpu_runs.csv, gpu_plots/   (infer-gpu report)
```

Une requête respecte le SLO si son TTFT **et** son délai moyen entre tokens tiennent les cibles. Un palier dont les sorties sont plus courtes que `max_tokens` est signalé : le moteur a ignoré `ignore_eos` ou `max_tokens`, et les chiffres ne sont pas comparables.

## infer-gpu : comportement du GPU pendant l'inférence

`infer-gpu` est livré dans le même dépôt (paquet `src/infer_gpu`, sans dépendance vers `infer_eval`). Il répond à la question que les latences seules ne tranchent pas : **pourquoi** un palier donne ces chiffres (limite de puissance, thermique, bande passante mémoire, GPU inactif faute de travail, etc.).

```bash
uv run infer-gpu info                                  # GPU, limites, bande passante crête estimée, métriques disponibles (GPM ?)
uv run infer-gpu record -o trace.csv --hz 20 --duration 300        # enregistrement autonome (ex. trafic réel sur un vLLM de prod)
uv run infer-gpu record -o trace.csv -- vllm bench latency ...     # ou autour d'une commande
uv run infer-gpu analyze trace.csv --from 60 --plot trace.png      # fenêtre, diagnostic, chronogramme
uv run infer-gpu report results/l1-bonsai [--peak-bw-gbs 273] [--peak-tflops 165]   # rapport de campagne
uv run infer-gpu kernels results/.../kernels.nsys-rep              # temps GPU par catégorie de kernel
uv run infer-gpu counters -d 10 -o gm                              # compteurs matériels (SM, tensor, DRAM) pendant 10 s, sur tout le système
uv run infer-gpu metrics rapport.nsys-rep                          # mêmes chiffres depuis n'importe quel rapport nsys avec GPU Metrics
uv run infer-gpu ncu run -o results/<c>/ncu/decode --skip 2000 --count 30 -- <commande>   # unités matérielles par kernel
uv run infer-gpu ncu show results/<c>/ncu/decode.ncu-rep
```

### Intégration à infer-eval

Avec l'extra `gpu` installé, chaque palier lance l'enregistreur NVML **dans un processus séparé** (pour ne pas disputer le GIL au client de charge) à `gpu.hz` Hz. Les échantillons et les requêtes partagent la même horloge (`perf_counter`, soit `CLOCK_MONOTONIC` sous Linux) : `summary.json` contient `t0_perf`, et chaque échantillon GPU se place exactement sur la chronologie des requêtes. Sans NVML, infer-eval retombe sur `nvidia-smi` à 1 Hz comme avant. `infer-gpu report` lit aussi les anciens `gpu.csv`, avec un alignement approximatif (±1 s).

```yaml
gpu:
  hz: 20            # 20-50 Hz suffisent ; NVML moyenne l'utilisation sur 1/6 s à 1 s
  gpus: [0]         # indices NVML (défaut : tous)
  kernels:          # optionnel : capture Nsight Systems (moteurs lancés en local, pas en Docker)
    scenarios: [prefill, decode]
    levels: [P2048-O1-N1, P32-O512-N1, P32-O512-N16]   # défaut : tous les paliers des scénarios cités
    capture_s: 5
  metrics:          # optionnel : compteurs matériels Nsight Systems (GPU Metrics), tout moteur, Docker et attach compris
    scenarios: [prefill, decode, sweep]
    capture_s: 5    # dans la fenêtre de mesure, premier passage de chaque palier
    hz: 10000
    # set: ad10x    # jeu de métriques (nsys profile --gpu-metrics-set=help) ; défaut : le premier adapté au GPU
```

### Modèles MoE

Pour un modèle à experts (MoE), chaque token ne lit que les experts vers lesquels il est routé. Renseigner `active_params_b` dans le registre (`examples/models.yaml`) : le rapport calcule alors les octets lus par pas de décodage comme taille des poids × actifs / total, au lieu de la taille complète. Avec plusieurs utilisateurs, leurs tokens touchent des experts différents : le chiffre devient une borne inférieure. Les GGUF découpés (`-00001-of-0000N.gguf`) sont comptés en entier.

### Plusieurs nœuds (ex. deux DGX Spark en parallélisme de tenseurs)

infer-eval tourne sur le nœud principal et se connecte au serveur en mode `attach` (le serveur multi-nœuds est lancé par sa propre recette). Les GPU des autres nœuds sont enregistrés par `ssh` :

```yaml
gpu:
  hz: 5
  remote: [{host: spark-2, workdir: ~/infer-eval}]   # options : run, gpus, ssh_args
```

À chaque palier, `infer-gpu record --until-stdin-eof` est lancé sur le nœud distant ; il s'arrête quand la session ssh se ferme, puis sa trace est rapatriée en `gpu_trace.<hôte>.csv`. Les horloges monotones différant d'une machine à l'autre, les échantillons distants sont replacés sur l'horloge locale via l'heure système : les nœuds doivent être synchronisés en NTP (`chronyc tracking`, écart de quelques ms). Prérequis : connexion ssh par clé du nœud principal vers les autres (déjà en place après la configuration de cluster NVIDIA), et infer-eval installé sur chaque nœud (`uv sync --extra gpu`). Le rapport additionne puissance et énergie de tous les GPU, et prend la somme des bandes passantes crêtes pour le calcul de bande passante utilisée (`--peak-bw-gbs` s'entend par GPU).

Si `gpu.metrics` est activé, les GPU Metrics Nsight sont aussi capturées sur chaque nœud distant : `infer-gpu counters` y est lancé par ssh au début du palier avec `--start-at` (heure système de début de la fenêtre de capture) ; il échantillonne, exporte et résume la capture sur place, puis le résumé (`gpu_metrics_summary.<hôte>.json`) et le rapport (`gpu_metrics.<hôte>.nsys-rep`) sont rapatriés. Le début réel de la collecte est daté par l'heure UTC de la session nsys, puis replacé sur l'horloge locale comme les traces NVML. Le rapport affiche une ligne par nœud dans le tableau des unités matérielles et préfixe les diagnostics distants par `[hôte]`. Prérequis supplémentaires sur le nœud distant : nsys dans le `PATH` et accès aux compteurs (section suivante). Les chronogrammes ne montrent que les GPU Metrics du nœud principal.

Campagnes prêtes : `examples/spark-bonsai.yaml` et `examples/spark-gptoss120b.yaml` (un Spark, llama.cpp), `examples/spark2-deepseek-v4-flash.yaml` (deux Spark, vLLM en attach).

### Quelles parties du GPU travaillent : les compteurs matériels

NVML dit *combien* le GPU travaille (puissance, horloges, taux d'occupation). Pour savoir *quelles unités* sont sollicitées, il faut les compteurs matériels, que seuls les outils Nsight lisent sur les GPU grand public et pro :

| Source | Ce qu'elle donne | Coût | RTX 4070 (AD104) | RTX PRO 6000 (GB202) | DGX Spark (GB10) |
| --- | --- | --- | --- | --- | --- |
| NVML GPM (`gpm_*`) | SM, tensor, DRAM | nul | non (réservé Hopper+ datacenter) | à vérifier (`infer-gpu info`) | à vérifier |
| Nsight Systems GPU Metrics (`gpu.metrics`, `infer-gpu counters`) | SM actifs, émission d'instructions, tensor actifs, DRAM lecture/écriture, warps en vol, PCIe, à ~10 kHz, sur tout le système | faible : le moteur n'est pas tracé | oui | oui | probable, à vérifier |
| Nsight Compute (`infer-gpu ncu`) | par kernel : % du pic des SM, mémoire, DRAM, L2, tensor, occupation théorique et atteinte, ressource limitante, vagues, verdict compute/memory/occupancy/latency-bound | très élevé : rejoue chaque kernel | oui | oui | oui |

Prérequis communs aux deux outils Nsight :
- accès aux compteurs de performance : root, ou l'option du pilote `NVreg_RestrictProfilingToAdminUsers=0` ; sinon erreur `ERR_NVGPUCTRPERM` ;
- aucun autre profileur ne doit les tenir : arrêter `dcgm-exporter` / le profilage DCGM pendant la campagne (« Already under profiling ») ;
- `nsys profile --gpu-metrics-devices=help` liste les GPU pris en charge sur la machine.

Les GPU Metrics sont capturés dans la fenêtre de mesure de chaque palier, via une session nsys dédiée qui n'exécute qu'un `sleep` : le moteur n'est pas instrumenté. Diagnostic « matérialisation intermédiaire » : quand l'écriture DRAM atteint au moins la moitié de la lecture (lecture ≥ 15 % du pic), les données sont écrites puis relues — typiquement des poids décompressés dans un tampon avant un GEMM (cuBLAS forcé sur un modèle quantifié) — et le diagnostic « poids lus une fois par pas » n'est plus donné. Le début de la capture est placé sur la chronologie du palier au moment où `nsys start` rend la main (à quelques dixièmes de seconde près) ; le rapport donne donc les moyennes par palier et une courbe dans le chronogramme, pas d'attribution fine par phase.

Nsight Compute ne doit jamais servir à mesurer des latences : il sérialise le GPU. On l'applique à un programme court et autonome, et on place le rapport dans `results/<campagne>/ncu/` pour que `infer-gpu report` l'ajoute. Exemples :

```bash
# décodage llama.cpp à 1 utilisateur : sauter le préremplissage et le début du décodage
uv run infer-gpu ncu run -o results/l1-bonsai/ncu/decode-n1 --skip 2000 --count 30 -- \
  ~/llama.cpp/build-cuda/bin/llama-batched-bench -m ~/models/Bonsai-8B.gguf -ngl 99 -c 4096 -npp 32 -ntg 256 -npl 1
# préremplissage : un seul token généré
uv run infer-gpu ncu run -o results/l1-bonsai/ncu/prefill-2048 --count 30 -- \
  ~/llama.cpp/build-cuda/bin/llama-batched-bench -m ~/models/Bonsai-8B.gguf -ngl 99 -c 4096 -npp 2048 -ntg 1 -npl 1
# vLLM
uv run infer-gpu ncu run -o results/x/ncu/vllm-decode --skip 5000 --count 30 -- \
  vllm bench latency --model Qwen/Qwen3-1.7B --input-len 32 --output-len 256 --batch-size 1 --num-iters 1
```

`--kernels` change la sélection (expression régulière sur le nom des kernels ; par défaut, GEMM et attention). `--skip` compte les lancements qui correspondent au filtre.

`infer-gpu ncu show` (et la section Nsight Compute du rapport) lit aussi les sections Occupancy et LaunchStats :

| Colonne | Source | Lecture |
| --- | --- | --- |
| `occ th/ach` | `sm__maximum_warps_per_active_cycle_pct` / `sm__warps_active` | occupation que permettent les ressources du lancement / occupation mesurée |
| `blk/SM`, `limited by` | `launch__occupancy_limit_{registers,shared_mem,warps,blocks}` | blocs par SM : le plus petit des plafonds, et la ou les ressources qui le fixent ; `/ grid` si la grille a moins de blocs que les SM n'en accueilleraient |
| `waves` | `launch__waves_per_multiprocessor` | moins de 1 : une partie des SM (ou des emplacements de blocs) reste vide |

Verdicts : *memory-bound* / *compute-bound* quand un côté domine ; *occupancy-bound* quand aucune unité ne dépasse 60 % et que moins de 25 % des emplacements de warps sont occupés (trop peu de warps pour masquer la latence) ; *latency-bound* quand aucune unité ne dépasse 40 % alors que les warps sont là. Pour les kernels lourds (≥ 5 % du temps, `--min-share`) ou limités par l'occupation, une explication suit le tableau : forme du lancement, plafond de blocs par SM, écart théorique / atteint, nombre de blocs qu'il faudrait. Les résumés mis en cache à côté des `.ncu-rep` par une version antérieure sont recalculés. Les vagues sont recalculées à partir de la grille, des blocs par SM et du nombre de SM, et cette valeur remplace celle de ncu en cas de désaccord (ncu 2025.4 sous locale française écrit `0,50` avec une virgule décimale pour cette seule métrique, qui est aussi lue correctement). La mémoire partagée affichée est `launch__shared_mem_per_block` (dynamique + statique + réserve du pilote).

Exemple (décodage à 16 utilisateurs, RTX 4070 Laptop, Bonsai-8B) : `mul_mat_q` passe de *balanced* à *occupancy-bound* — 2 blocs par SM au plus (registres et mémoire partagée), occupation théorique 33 %, atteinte 17 % parce que la grille stream-K n'a que 36 blocs (0,5 vague) quand 72 rempliraient les deux emplacements.

### Ce que mesure le rapport (`gpu-report.md`)

| Mesure | Source | Ce qu'elle dit |
| --- | --- | --- |
| Puissance, énergie, J/token, tok/s par W | NVML (puissance instantanée, compteur d'énergie) | coût énergétique de chaque palier ; effet du batching |
| Horloge SM, part du temps bridé (`sw_power_cap`, thermique, `hw_slowdown`) | NVML clock-event reasons | si le débit est limité par la puissance ou le refroidissement, pas par les kernels |
| Pente de température (°C/min) | NVML | si l'échauffement a atteint son régime pendant le warmup |
| Phases : attente du 1er token / décodage seul | requêtes × échantillons alignés | puissance et activité du GPU pendant le préremplissage et le décodage |
| GPU inactif avec des requêtes en vol | NVML ou GPM | temps passé hors GPU (HTTP, tokenisation, ordonnanceur, échantillonnage CPU) |
| SM actifs, tensor cores, bande passante DRAM | GPM (Hopper et plus récents) | compute-bound ou memory-bound, mesuré et non déduit |
| MBU (décodage), TFLOPS et MFU (préremplissage) | taille des poids × pas/s ; 2 × paramètres × tok/s | distance au plafond (roofline) : borne inférieure, cache KV exclu |
| Temps GPU par catégorie (GEMM, attention, norm, communication...) | Nsight Systems (traces CUDA) | où part le temps, lancements/s, taille moyenne des kernels |
| SM actifs, tensor actifs, DRAM, warps en vol, part des SM inactifs | Nsight Systems GPU Metrics | quelles unités travaillent, palier par palier ; compute- ou memory-bound mesuré |
| % du pic par unité et par kernel, verdict | Nsight Compute | pourquoi un kernel donné va à cette vitesse |

La taille des poids vient du fichier GGUF ou du cache Hugging Face s'ils sont sur la machine, sinon de `params_b` × précision. La bande passante crête est estimée par NVML (largeur de bus × horloge mémoire), ce qui est juste pour GDDR6/6X et HBM mais pas pour la mémoire unifiée LPDDR (DGX Spark/GB10) : passer alors `--peak-bw-gbs`.

La capture Nsight se fait dans les dernières secondes du warmup quand il est assez long (`warmup_s ≥ capture_s + 10`), pour que l'écriture du rapport nsys ne tombe pas dans la fenêtre mesurée ; sinon elle a lieu dans la fenêtre et le rapport le signale. Le serveur tourne sous `nsys launch` pendant tout le scénario : pour mesurer ce surcoût, comparer avec une campagne sans `kernels`.

## Tests

```bash
uv run pytest -q
```

Les tests lancent un faux serveur (`tests/mock_engine.py`) qui imite les trois moteurs (endpoints, timings, métriques Prometheus), en mode `attach` et en mode `launch`. Ceux d'infer-gpu remplacent NVML par un GPU simulé (`tests/fake_nvml/pynvml.py`), `nsys` et `ncu` par de faux CLI (`tests/fake_nsys.py`, `tests/fake_ncu.py`) : ils vérifient l'enregistrement, l'alignement des horloges, l'analyse et le câblage de la capture, mais pas les valeurs d'un vrai GPU.

## Limites du prototype

- Micro-banc natif pour llama.cpp seulement ; `sglang.bench_one_batch` et `vllm bench latency` viennent au jalon 3.
- Les noms de commandes et d'options de vLLM et SGLang suivent leur documentation actuelle : vérifier avec `infer-eval check` sur la version épinglée.
- Pas encore de rapport HTML ni de commande `compare` (jalon 5).
- infer-gpu : les chemins GPM (`nvmlGpmMetricsGet`), Nsight Systems (traces et GPU Metrics) et Nsight Compute n'ont été exécutés que contre des simulateurs ; les noms de métriques GPU Metrics varient selon la version de nsys et la puce, ils sont reconnus par motifs (`infer-gpu metrics` affiche la correspondance) ; à valider avec `infer-gpu info` puis une courte campagne sur le GPU cible. En multi-GPU, les chronogrammes ne montrent que le premier GPU (les tableaux agrègent tous les GPU).
