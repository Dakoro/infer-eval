# infer-eval

Banc d'évaluation d'inférence multi-moteurs : latence, débit, préremplissage et décodage, pour **llama.cpp**, **vLLM** et **SGLang**, sur n'importe quel modèle texte qu'ils savent servir.

Prototype du jalon 1 du document de conception *infer-eval — conception d'un banc d'évaluation multi-moteurs*.

## Installation

```bash
cd infer-eval
uv sync                 # httpx + pyyaml
uv sync --extra hf      # en plus : tokenizers Hugging Face (tokenizer: hf:<repo>)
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
    <palier>/r<n>/requests.jsonl, summary.json, gpu.csv, server_metrics_{before,after}.prom
```

Une requête respecte le SLO si son TTFT **et** son délai moyen entre tokens tiennent les cibles. Un palier dont les sorties sont plus courtes que `max_tokens` est signalé : le moteur a ignoré `ignore_eos` ou `max_tokens`, et les chiffres ne sont pas comparables.

## Tests

```bash
uv run pytest -q
```

Les tests lancent un faux serveur (`tests/mock_engine.py`) qui imite les trois moteurs (endpoints, timings, métriques Prometheus), en mode `attach` et en mode `launch`.

## Limites du prototype

- Micro-banc natif pour llama.cpp seulement ; `sglang.bench_one_batch` et `vllm bench latency` viennent au jalon 3.
- Les noms de commandes et d'options de vLLM et SGLang suivent leur documentation actuelle : vérifier avec `infer-eval check` sur la version épinglée.
- Pas encore de rapport HTML ni de commande `compare` (jalon 5).
