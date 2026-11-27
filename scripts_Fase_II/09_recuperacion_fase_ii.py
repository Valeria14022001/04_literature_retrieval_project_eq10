"""Recuperación de fase I con resultados de fase II e inspección de ensayos."""
import argparse
import csv
import html
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE_I = ROOT / "referencias/fase_I"
RESULTS = ROOT / "resultados"
NAMES = {"KMeans": "K-Means", "Agglomerative": "Aglomerativo", "LDA": "LDA", "NMF": "NMF"}


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def annotations():
    clusters = defaultdict(list)
    topics = defaultdict(dict)
    for row in read_tsv(RESULTS / "clustering_results.tsv"):
        fid = row["fragment_id"]
        note = row["assignment_note"]
        clusters[fid].append({
            "algorithm": row["algorithm"], "experiment_id": row["experiment_id"],
            "split": row["split"], "cluster_id": int(row["cluster_id"]) if row["cluster_id"] else None,
            "assignment_note": note, "approximate": note.startswith("approx_"),
        })
    for row in read_tsv(RESULTS / "topic_results.tsv"):
        fid = row["fragment_id"]
        entry = topics[fid].setdefault(row["algorithm"], {
            "algorithm": row["algorithm"], "experiment_id": row["experiment_id"],
            "split": row["split"], "weight_kind": row["weight_kind"], "weights": [],
        })
        entry["weights"].append({
            "topic_id": int(row["topic_id"]),
            "topic_weight": float(row["topic_weight"]) if row["topic_weight"] else None,
            "row_normalized_weight": float(row["row_normalized_weight"]) if row["row_normalized_weight"] else None,
        })
    return clusters, topics


def weight(value):
    return "sin dato" if value is None else f"{value:.4f}"


def labels(row):
    phase = row["fase_ii"]
    lines = []
    for cluster in phase["clustering"]:
        group = cluster["cluster_id"]
        value = "sin asignación" if group is None else f"grupo {group}"
        note = " · asignación aproximada por centroide de train" if cluster["approximate"] else ""
        lines.append(f"{NAMES[cluster['algorithm']]} ({cluster['experiment_id']}, {cluster['split']}): {value}{note}")
    for topic in phase["topics"]:
        algorithm = topic["algorithm"]
        values = []
        for entry in topic["weights"]:
            raw = weight(entry["topic_weight"])
            if algorithm == "NMF":
                raw += f" (normalizado: {weight(entry['row_normalized_weight'])})"
            values.append(f"{entry['topic_id']} = {raw}")
        kind = "proporciones" if algorithm == "LDA" else "factores crudos y normalizados por fila"
        lines.append(f"{algorithm} ({topic['experiment_id']}, {topic['split']}, {kind}): " + " · ".join(values))
    return lines or ["Sin resultados de fase II para este fragmento."]


def save_search(legacy, result, directory):
    legacy.guardar(result, directory)
    page_path = directory / "informe.html"
    page = page_path.read_text(encoding="utf-8")
    start = 0
    for row in result["resultados"]:
        marker = '<details><summary>Leer fragmento original completo</summary>'
        position = page.index(marker, start)
        items = "".join(f"<li>{html.escape(line)}</li>" for line in labels(row))
        block = f'<section aria-label="Resultados de fase II"><ul>{items}</ul></section>'
        page = page[:position] + block + page[position:]
        start = position + len(block) + len(marker)
    page_path.write_text(page, encoding="utf-8")


def search(args):
    sys.path.insert(0, str(PHASE_I / "scripts"))
    legacy = importlib.import_module("09_recuperar_fragmentos")
    clusters, topics = annotations()
    engine = legacy.Buscador(args.vectorizacion)
    result = engine.buscar(args.consulta, args.contenido, args.ngrama, args.representacion, args.query_id)
    for warning in result["avisos"]:
        print(f"AVISO: {warning}")
    for row in result["resultados"]:
        fid = row["document_id"]
        row["fase_ii"] = {"clustering": clusters[fid], "topics": list(topics[fid].values())}
        print(f"{row['rank']:2}. {row['score']:.8f} | {fid} | {row['title']} | {row['author']}")
        for line in labels(row):
            print(f"    {line}")
        print("    " + " ".join(row["text"].split())[:220])
    save_search(legacy, result, args.salida)
    print(f"Archivos: {args.salida}")


def inspect(args):
    experiments = [
        row for row in read_tsv(RESULTS / "experimentos.tsv")
        if (args.algoritmo is None or row["algorithm"] == args.algoritmo)
        and (args.ensayo is None or row["experiment_id"] == args.ensayo)
        and (args.ensayo is not None or args.todos or row["selected"] == "yes")
    ]
    if not experiments:
        raise ValueError("No se encontraron ensayos con esos filtros.")
    evidence = {}
    for task in {row["task"] for row in experiments}:
        cluster = task == "clustering"
        directory = RESULTS / ("clustering" if cluster else "temas")
        prefix = "cluster" if cluster else "topic"
        evidence[task] = (prefix + "_id", read_tsv(directory / f"{prefix}_words.tsv"),
                          read_tsv(directory / "representative_passages.tsv"))
    for row in experiments:
        eid = row["experiment_id"]
        print(f"\n{eid} · {NAMES[row['algorithm']]} · {row['status']}")
        print(f"  {row['normalizacion']} · {row['representacion']} · n-gramas {row['ngram_range']}")
        params = ("n_clusters", "svd", "init", "n_init", "max_iter", "linkage", "metric_algoritmo",
                  "min_df", "max_df", "max_features", "n_components", "learning_method",
                  "doc_topic_prior", "topic_word_prior", "alpha_W", "alpha_H", "l1_ratio")
        print("  " + " · ".join(f"{key}={row[key]}" for key in params if row.get(key)))
        print(f"  {row['metric'] or 'Métrica sin dato'} | train {row['train_metric'] or 'sin dato'}"
              f" | dev {row['dev_metric'] or 'sin dato'} | test {row['test_metric'] or 'sin dato'}")
        if row["sensitivity_test_metric"]:
            print(f"  Sensibilidad en test corregido: {row['sensitivity_test_metric']}")
        if row["dev_assignment"].startswith("approx_"):
            print("  Dev y test, cuando corresponda: asignación aproximada por centroide de train.")
        group, words, passages = evidence[row["task"]]
        ranked = defaultdict(list)
        for item in words:
            if item["experiment_id"] == eid:
                ranked[item[group]].append(item)
        if not ranked:
            print(f"  Sin palabras ni pasajes representativos. {row['warnings']}")
        for key, items in ranked.items():
            terms = ", ".join(item["word"] for item in sorted(items, key=lambda item: int(item["rank"])))
            print(f"  {'Grupo' if group == 'cluster_id' else 'Tema'} {key} · {terms}")
            for item in passages:
                if item["experiment_id"] == eid and item[group] == key:
                    excerpt = item["text"] if args.texto_completo else " ".join(item["text"].split())[:240]
                    print(f"    {item['fragment_id']} · {item['title']} · {item['author']}\n    {excerpt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    query = commands.add_parser("buscar", help="Recuperar pasajes y mostrar sus resultados de fase II.")
    query.add_argument("--consulta", required=True)
    query.add_argument("--contenido", choices=["titulo", "texto"], default="texto")
    query.add_argument("--ngrama", type=int, choices=[1, 2], default=1)
    query.add_argument("--representacion", choices=["frecuencia", "binaria", "tfidf"], default="tfidf")
    query.add_argument("--query-id", default="Q01")
    query.add_argument("--vectorizacion", type=Path, default=PHASE_I / "vectorizacion")
    query.add_argument("--salida", type=Path, default=RESULTS / "consultas/ultima_consulta")
    query.set_defaults(action=search)
    details = commands.add_parser("inspeccionar", help="Consultar métricas, palabras y pasajes de train.")
    details.add_argument("--algoritmo", choices=list(NAMES))
    trials = details.add_mutually_exclusive_group()
    trials.add_argument("--ensayo", help="Identificador de un ensayo, por ejemplo C042 o T013.")
    trials.add_argument("--todos", action="store_true", help="Mostrar también los ensayos exploratorios.")
    details.add_argument("--texto-completo", action="store_true")
    details.set_defaults(action=inspect)
    args = parser.parse_args()
    try:
        args.action(args)
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
