"""Sensibilidad de test a erratas confirmadas de Sonata de estío."""
import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

CORRECTIONS = {
    "F0288": [("de-seos", "deseos"), ("m¡ sangre", "mi sangre"), ("e Imperiosa", "e imperiosa")],
    "F0290": [("señor'?", "señor?"), ("intensa-mente", "intensamente"), (",ente?", "gente?"),
              ("recor-daba", "recordaba"), ("du-nas", "dunas")],
    "F0291": [("al fondo (le la celda", "al fondo de la celda"),
              ("tro-pical", "tropical"), ("estre-chó", "estrechó"), ("iDebemos", "¡Debemos")],
    "F0292": [("que-dan", "quedan"), ("angustia del marco", "angustia del mareo"),
              ("dbs jarochos", "dos jarochos"), ("juga-ban", "jugaban"), ("mu-sitando", "musitando")],
    "F0293": [("basto-nes", "bastones"), ("Áfri-ca", "África"), ("tam-bién", "también"), ("no'", "no")],
}
DOCS = "datos/procesados/documents.tsv"
SPLIT = "documentacion/reporte_particiones.json"
PREP = "config/preprocesamiento.json"
SELECTION = "documentacion/seleccion_dev.json"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(root, output):
    sys.path.insert(0, str(root / "scripts"))
    evaluation = importlib.import_module("07_evaluar_test")
    preprocess = importlib.import_module("03_preprocesar")
    read_tsv, read_json = evaluation.read_tsv, evaluation.read_json
    digest, write_tsv = evaluation.digest, evaluation.write_tsv
    selection = read_json(root / SELECTION)
    original_dir = root / "resultados/evaluacion_test"
    original = read_json(original_dir / "evaluacion_test.json")
    assert original["selection_sha256"] == digest(root / SELECTION)
    split = read_json(root / SPLIT)
    prep = read_json(root / PREP)
    assert digest(root / DOCS) == split["sha256_documents"] == original["documents_sha256"]

    docs = read_tsv(root / DOCS)
    corrected = {row["fragment_id"]: row.copy() for row in docs if row["fragment_id"] in CORRECTIONS}
    assert len(corrected) == len(CORRECTIONS)
    changes = []
    for fid, replacements in CORRECTIONS.items():
        row = corrected[fid]
        assert row["split"] == "test" and row["book_id"].startswith("sonata_de_estio-")
        for before, after in replacements:
            assert row["text"].count(before) == 1, (fid, before)
            row["text"] = row["text"].replace(before, after, 1)
            changes.append(dict(fragment_id=fid, anterior=before, corregido=after))
        row["n_words"] = str(len(row["text"].split()))

    output.mkdir(parents=True, exist_ok=False)
    version = output / "corpus"
    version.mkdir()
    derived = [corrected.get(row["fragment_id"], row) for row in docs]
    write_tsv(version / "documents.tsv", derived)
    assert read_tsv(version / "documents.tsv") == derived
    write_tsv(version / "cambios.tsv", changes)
    if (root / "datos/originales/literature_raw_corpus.tsv").is_file():
        raw = read_tsv(root / "datos/originales/literature_raw_corpus.tsv")
        for row in raw:
            if row["fragment_id"] in corrected:
                row.update({key: corrected[row["fragment_id"]][key] for key in ("text", "n_words")})
        write_tsv(version / "literature_raw_corpus.tsv", raw)

    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        paths = [SELECTION, "documentacion/metadatos_corregidos_por_obra.tsv",
                 "documentacion/manifiesto_clustering.json", "documentacion/manifiesto_temas.json",
                 "scripts/clustering_core.py", "scripts/representaciones.py"]
        for config in selection["selected"].values():
            paths.append(config["model_path"])
            if "approximation_path" in config:
                paths.append(config["approximation_path"])
        for relative in paths:
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, destination)
        (stage / DOCS).parent.mkdir(parents=True)
        shutil.copyfile(version / "documents.tsv", stage / DOCS)
        split["sha256_documents"] = digest(stage / DOCS)
        write_json(stage / SPLIT, split)
        processor = preprocess.Preprocesador()
        policies = {c["parameters"]["norm"] for c in selection["selected"].values()}
        for norm in sorted(policies):
            relative = f"datos/procesados/preprocesamiento/{norm}.tsv"
            rows = read_tsv(evaluation.checked(root, relative, prep["resultados"][norm]["sha256"]))
            for row in rows:
                fid = row["fragment_id"]
                if fid not in corrected:
                    continue
                previous = next(doc["text"] for doc in docs if doc["fragment_id"] == fid)
                assert processor.tokens(previous, norm) == json.loads(row["tokens_json"])
                tokens = processor.tokens(corrected[fid]["text"], norm)
                row.update(text_processed=" ".join(tokens), tokens_json=json.dumps(tokens, ensure_ascii=False),
                           n_tokens=len(tokens), is_empty=int(not tokens))
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            write_tsv(target, rows)
            prep["resultados"][norm]["sha256"] = digest(target)
            write_tsv(version / f"tokens_{norm}_corregidos.tsv",
                      [row for row in rows if row["fragment_id"] in corrected])
        (stage / PREP).parent.mkdir()
        write_json(stage / PREP, prep)
        evaluation.evaluate(stage, output / "test_corregido")

    fixed_dir = output / "test_corregido"
    fixed = read_json(fixed_dir / "evaluacion_test.json")
    assert fixed["selection_sha256"] == original["selection_sha256"]
    summary = []
    for name, start in original["results"].items():
        end = fixed["results"][name]
        assert start["model_sha256"] == end["model_sha256"]
        assert start.get("approximation_sha256") == end.get("approximation_sha256")
        assert start["n_test"] == end["n_test"] == 45
        summary.append(dict(algorithm=name, experiment_id=start["experiment_id"], metric=start["metric"],
                            original=start["test_metric"], corrected=end["test_metric"],
                            delta=end["test_metric"]-start["test_metric"],
                            original_sizes=json.dumps(start["test_sizes"]),
                            corrected_sizes=json.dumps(end["test_sizes"])))
    write_tsv(output / "comparacion.tsv", summary)
    differences = []
    for filename, value in [("clustering_results.tsv", "cluster_id"), ("topic_results.tsv", "topic_weight")]:
        before, after = read_tsv(original_dir / filename), read_tsv(fixed_dir / filename)
        for left, right in zip(before, after, strict=True):
            keys = ("experiment_id", "fragment_id", "topic_id") if value == "topic_weight" else ("experiment_id", "fragment_id")
            assert all(left[key] == right[key] for key in keys)
            delta = float(right[value]) - float(left[value])
            if left["fragment_id"] not in corrected:
                assert abs(delta) < 1e-12
                continue
            differences.append(dict(algorithm=left["algorithm"], experiment_id=left["experiment_id"],
                                    fragment_id=left["fragment_id"], topic_id=left.get("topic_id", ""),
                                    value=value, original=left[value], corrected=right[value], delta=delta))
    write_tsv(output / "cambios_por_pasaje.tsv", differences)
    write_json(version / "version.json", dict(
        version="fase_II_base_1.0_test_editorial_1", parent_documents_sha256=original["documents_sha256"],
        documents_sha256=fixed["documents_sha256"], changed_ids=list(CORRECTIONS),
        replacements=len(changes), purpose="analisis_de_sensibilidad", refit=False,
        selection_sha256=original["selection_sha256"],
        files={path.name: digest(path) for path in sorted(version.iterdir())},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    root = args.proyecto.resolve()
    with threadpool_limits(limits=1):
        run(root, args.salida or root / "resultados/sensibilidad_test_editorial")
