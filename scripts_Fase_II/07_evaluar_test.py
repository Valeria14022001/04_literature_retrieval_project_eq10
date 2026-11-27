"""Evalúa exclusivamente las configuraciones fijadas en seleccion_dev.json."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(root, relative, expected):
    path = root / relative
    if digest(path) != expected:
        raise ValueError(f"Huella distinta: {relative}")
    return path


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, output):
    sys.path.insert(0, str(root / "scripts"))
    from clustering_core import asignar_aproximado, espacio_modelo

    selection_path = root / "documentacion/seleccion_dev.json"
    selection = read_json(selection_path)
    partitions = read_json(root / "documentacion/reporte_particiones.json")
    prep = read_json(root / "config/preprocesamiento.json")
    docs_path = checked(root, "datos/procesados/documents.tsv", partitions["sha256_documents"])
    docs = read_tsv(docs_path)
    test = [row for row in docs if row["split"] == "test"]
    assert len(test) == partitions["particiones"]["test"]["fragmentos"] == 45
    assert len({row["fragment_id"] for row in test}) == len(test)
    assert {row["book_id"] for row in test}.isdisjoint(
        row["book_id"] for row in docs if row["split"] != "test"
    )
    meta = {row["book_id"]: row for row in read_tsv(
        root / "documentacion/metadatos_corregidos_por_obra.tsv"
    )}
    sets = {"clustering": [], "topic": []}
    summaries = {}
    distribution = []
    for algorithm, config in selection["selected"].items():
        eid = config["experiment_id"]
        is_cluster = algorithm in {"KMeans", "Agglomerative"}
        family = "clustering" if is_cluster else "temas"
        manifest = read_json(root / f"documentacion/manifiesto_{family}.json")
        path = config["model_path"]
        model = joblib.load(checked(root, path, manifest[path]))
        norm = config["parameters"]["norm"]
        relative = f"datos/procesados/preprocesamiento/{norm}.tsv"
        rows = read_tsv(checked(root, relative, prep["resultados"][norm]["sha256"]))
        heldout = [row for row in rows if row["split"] == "test"]
        assert [row["fragment_id"] for row in heldout] == [row["fragment_id"] for row in test]
        tokens = [row["tokens_json"] for row in heldout]
        X = espacio_modelo(model, tokens) if is_cluster else model[:-1].transform(tokens)
        squared_lengths = np.asarray(X.multiply(X).sum(axis=1)).ravel() if hasattr(X, "multiply") else np.sum(X**2, axis=1)
        valid = squared_lengths > 0
        count = config["parameters"]["k"]
        labels = np.full(len(test), -1)
        summary = {
            "experiment_id": eid, "model_sha256": manifest[path],
            "dev_metric": config["dev_metric"], "n_test": len(test),
            "zero_vectors": int((~valid).sum()), "feature_count": X.shape[1],
        }

        def base(row):
            return dict(fragment_id=row["fragment_id"], split="test", algorithm=algorithm, experiment_id=eid)

        if is_cluster:
            note = config["dev_assignment"]
            if algorithm == "KMeans":
                labels[valid] = model.named_steps["clustering"].predict(X[valid])
            else:
                approx = config["approximation_path"]
                saved = joblib.load(checked(root, approx, manifest[approx]))
                labels[valid] = asignar_aproximado(X[valid], saved["centroids"], saved["metric"])
                summary["approximation_sha256"] = manifest[approx]
            for row, label in zip(test, labels, strict=True):
                sets["clustering"].append(dict(
                    **base(row), cluster_id=int(label) if label >= 0 else "",
                    assignment_note=note if label >= 0 else "zero_vector",
                ))
            metric = config["metric"]
            observed = len(set(labels[valid]))
            summary["test_metric"] = float(silhouette_score(
                X[valid], labels[valid], metric=metric
            )) if 1 < observed < valid.sum() else None
            summary.update(metric=f"silhouette_{metric}", assignment=note)
        else:
            estimator = model.named_steps["topic_modeling"]
            weights = estimator.transform(X[valid])
            assert np.isfinite(weights).all() and (weights >= 0).all()
            sums = weights.sum(axis=1)
            if algorithm == "LDA":
                assert np.allclose(sums, 1)
                score = estimator.perplexity(X[valid])
            else:
                score = np.linalg.norm(X[valid].toarray() - weights @ estimator.components_)
            summary.update(metric=config["metric"], test_metric=float(score),
                           zero_weight_rows=int((sums == 0).sum()))
            idx = np.flatnonzero(valid)
            labels[idx[sums > 0]] = weights[sums > 0].argmax(axis=1)
            by_row = dict(zip(idx, weights, strict=True))
            for i, row in enumerate(test):
                values = by_row.get(i)
                total = values.sum() if values is not None else 0
                for topic in range(count):
                    sets["topic"].append(dict(
                        **base(row), topic_id=topic,
                        topic_weight=float(values[topic]) if values is not None else "",
                        row_normalized_weight=float(values[topic] / total) if total > 0 else "",
                        weight_kind="probability_LDA" if algorithm == "LDA" else "nonnegative_factor_NMF",
                    ))
        summary["test_sizes"] = np.bincount(labels[labels >= 0], minlength=count).tolist()
        books = [row["book_id"] for row, label in zip(test, labels, strict=True) if label >= 0]
        authors = [meta[book]["autor_principal"] for book in books]
        if books:
            summary["external_book_ari"] = float(adjusted_rand_score(books, labels[labels >= 0]))
            summary["external_book_nmi"] = float(normalized_mutual_info_score(books, labels[labels >= 0]))
            summary["external_author_nmi"] = float(normalized_mutual_info_score(authors, labels[labels >= 0]))
        for (label, book), n in sorted(Counter(zip(labels[labels >= 0], books)).items()):
            distribution.append(dict(algorithm=algorithm, experiment_id=eid, group_id=int(label),
                                     book_id=book, title=meta[book]["titulo_normalizado"],
                                     author=meta[book]["autor_principal"], n=n))
        summaries[algorithm] = summary

    assert len(sets["clustering"]) == 90 and len(sets["topic"]) == 270
    output.mkdir(parents=True, exist_ok=False)
    write_tsv(output / "clustering_results.tsv", sets["clustering"])
    write_tsv(output / "topic_results.tsv", sets["topic"])
    write_tsv(output / "distribucion_por_obra.tsv", distribution)
    write_tsv(output / "metricas_test.tsv", [
        dict(algorithm=algorithm, experiment_id=s["experiment_id"], metric=s["metric"],
             dev=s["dev_metric"], test=s["test_metric"], n_test=s["n_test"],
             zero_vectors=s["zero_vectors"], test_sizes=json.dumps(s["test_sizes"]))
        for algorithm, s in summaries.items()
    ])
    (output / "evaluacion_test.json").write_text(json.dumps({
        "selection_sha256": digest(selection_path), "documents_sha256": digest(docs_path),
        "versions": {name: importlib.metadata.version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")},
        "results": summaries,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.proyecto, args.salida or args.proyecto / "resultados/evaluacion_test")
