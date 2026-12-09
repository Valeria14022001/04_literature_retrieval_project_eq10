"""Fase III · Interfaz de línea de comandos integrada (Recuperación léxica/semántica + BERTopic).

Cumple con la Sección 10 de 04_literary_Stage_III_Final.pdf:
1. Permite alternar entre la mejor recuperación léxica de Fase I (texto_1_frecuencia)
   y la recuperación semántica de Fase III (intfloat/multilingual-e5-small), o compararlas.
2. Muestra el Top-10 con IDs, puntuaciones, obra, autor y tema asignado.
3. Permite inspeccionar cualquier pasaje del corpus mostrando su tema asignado de BERTopic,
   el nombre temático manual, las palabras representativas (o su condición de outlier -1) y
   sus asignaciones dominantes de Fase II (LDA T013 y NMF T002).
4. Muestra las tablas comparativas oficiales de recuperación y modelado temático.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
CONFIG_PATH = FASE_III / "config" / "fase_iii_config.json"
NAMES_PATH = FASE_III / "config" / "nombres_temas.json"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def cargar_contexto() -> dict[str, Any]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    corpus = read_tsv(ROOT / cfg["rutas"]["corpus_raw"])
    corpus_by_id = {r["fragment_id"]: r for r in corpus}

    names = {}
    if NAMES_PATH.exists():
        names = json.loads(NAMES_PATH.read_text(encoding="utf-8"))

    # Asignaciones BERTopic
    bt_assign: dict[str, dict[str, int]] = defaultdict(dict)
    assign_path = FASE_III / "resultados" / "modelado_tematico" / "topic_assignments.tsv"
    if assign_path.exists():
        for row in read_tsv(assign_path):
            bt_assign[row["model"]][row["document_id"]] = int(row["topic_id"])

    # Palabras representativas
    reps: dict[str, dict[int, str]] = defaultdict(dict)
    rep_path = FASE_III / "resultados" / "modelado_tematico" / "topic_representations.tsv"
    if rep_path.exists():
        for row in read_tsv(rep_path):
            reps[row["model"]][int(row["topic_id"])] = row["keywords"]

    # Fase II LDA/NMF pesos dominantes por pasaje
    f2_dom: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    f2_path = ROOT / cfg["rutas"]["fase_ii_topic_results"]
    if f2_path.exists():
        grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in read_tsv(f2_path):
            grouped[(row["fragment_id"], row["algorithm"])].append(row)
        for (fid, algo), rows in grouped.items():
            best = max(rows, key=lambda r: float(r["topic_weight"]))
            f2_dom[fid][algo] = {
                "experiment_id": best["experiment_id"],
                "topic_id": int(best["topic_id"]),
                "weight": float(best["topic_weight"]),
                "norm_weight": float(best["row_normalized_weight"]),
                "split": best["split"],
            }

    return {
        "cfg": cfg,
        "corpus": corpus,
        "corpus_by_id": corpus_by_id,
        "names": names,
        "bt_assign": bt_assign,
        "reps": reps,
        "f2_dom": f2_dom,
    }


def describir_tema_pasaje(ctx: dict[str, Any], doc_id: str, bt_model: str) -> dict[str, Any]:
    tid = ctx["bt_assign"].get(bt_model, {}).get(doc_id)
    if tid is None:
        return {"model": bt_model, "topic_id": None, "name": "Sin datos (ejecute 02_modelado_tematico_bertopic.py)", "keywords": ""}
    if tid == -1:
        return {
            "model": bt_model,
            "topic_id": -1,
            "name": "Outlier / ruido (-1, sin tema asignado)",
            "keywords": "N/A (pasaje clasificado como atípico por HDBSCAN)",
        }
    name = ctx["names"].get(bt_model, {}).get(str(tid), f"Tema {tid} (sin etiqueta manual)")
    kws = ctx["reps"].get(bt_model, {}).get(tid, "")
    return {"model": bt_model, "topic_id": tid, "name": name, "keywords": kws}


def buscar_semantico(ctx: dict[str, Any], consulta: str, query_id: str, top_k: int = 10) -> list[dict[str, Any]]:
    from sentence_transformers import SentenceTransformer

    cfg_emb = ctx["cfg"]["embedding"]
    emb_path = FASE_III / "datos" / "corpus_embeddings.npy"
    ids_path = FASE_III / "datos" / "corpus_ids.tsv"
    if not emb_path.exists():
        raise FileNotFoundError("No existen los embeddings cacheados. Ejecute 01_recuperacion_semantica.py.")

    doc_embs = np.load(emb_path).astype(np.float32)
    doc_ids = [r["fragment_id"] for r in read_tsv(ids_path)]

    model = SentenceTransformer(cfg_emb["checkpoint"], device="cpu")
    q_vec = model.encode(
        [f"{cfg_emb['query_prefix']}{consulta}"],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)[0]

    scores = doc_embs @ q_vec
    order = sorted(range(len(doc_ids)), key=lambda i: (-float(scores[i]), doc_ids[i]))[:top_k]
    results = []
    for rank, idx in enumerate(order, 1):
        did = doc_ids[idx]
        doc = ctx["corpus_by_id"][did]
        results.append(
            {
                "query_id": query_id,
                "document_id": did,
                "rank": rank,
                "score": float(scores[idx]),
                "title": doc["title"],
                "author": doc["author"],
                "text": doc["text"],
            }
        )
    return results


def buscar_lexico_fase_i(ctx: dict[str, Any], consulta: str, query_id: str, representacion: str = "frecuencia") -> list[dict[str, Any]]:
    """Reutiliza el buscador exacto de Fase I (scripts/09_recuperar_fragmentos.py) sin modificarlo."""
    venv_f1 = ROOT / ".venv" / "Scripts" / "python.exe"
    py_exec = str(venv_f1) if venv_f1.exists() else sys.executable
    script_f1 = ROOT / "scripts" / "09_recuperar_fragmentos.py"

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "res"
        cmd = [
            py_exec,
            str(script_f1),
            "--consulta",
            consulta,
            "--contenido",
            "texto",
            "--ngrama",
            "1",
            "--representacion",
            representacion,
            "--query-id",
            query_id,
            "--salida",
            str(out_dir),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Error al invocar recuperación léxica de Fase I:\n{proc.stderr}\n{proc.stdout}")
        data = json.loads((out_dir / "consulta.json").read_text(encoding="utf-8"))
        return [
            {
                "query_id": r["query_id"],
                "document_id": r["document_id"],
                "rank": int(r["rank"]),
                "score": float(r["score"]),
                "title": r["title"],
                "author": r["author"],
                "text": r["text"],
            }
            for r in data["resultados"]
        ]


def imprimir_resultados(ctx: dict[str, Any], etiqueta: str, resultados: list[dict[str, Any]], bt_model: str) -> None:
    print(f"\n=== {etiqueta} (Top-{len(resultados)}) ===")
    tabla = []
    for r in resultados:
        tinfo = describir_tema_pasaje(ctx, r["document_id"], bt_model)
        f2 = ctx["f2_dom"].get(r["document_id"], {})
        lda_str = f"T{f2['LDA']['topic_id']}" if "LDA" in f2 else "N/A"
        nmf_str = f"T{f2['NMF']['topic_id']}" if "NMF" in f2 else "N/A"
        tabla.append(
            [
                r["rank"],
                r["document_id"],
                f"{r['score']:.4f}",
                r["title"][:30],
                f"{bt_model}:{tinfo['topic_id']} ({tinfo['name'][:28]})",
                f"LDA:{lda_str} / NMF:{nmf_str}",
            ]
        )
    print(tabulate(tabla, headers=["Rank", "ID", "Score", "Obra", f"Tema {bt_model}", "Fase II dom."], tablefmt="github"))


def exportar_consulta_html(ctx: dict[str, Any], consulta: str, modo: str, bt_model: str, bloques: list[tuple[str, list[dict[str, Any]]]], salida: Path) -> None:
    salida.mkdir(parents=True, exist_ok=True)
    payload = {"consulta": consulta, "modo": modo, "modelo_temas": bt_model, "resultados": {}}
    sections = []
    for etiqueta, res in bloques:
        payload["resultados"][etiqueta] = []
        cards = []
        for r in res:
            tinfo = describir_tema_pasaje(ctx, r["document_id"], bt_model)
            entry = dict(r)
            entry["tema_bertopic"] = tinfo
            payload["resultados"][etiqueta].append({k: v for k, v in entry.items() if k != "text"})
            cards.append(
                f"<article><h3>{r['rank']}. {html.escape(r['document_id'])} — {html.escape(r['title'])}</h3>"
                f"<p><strong>Autor:</strong> {html.escape(r['author'])} · <strong>Score:</strong> {r['score']:.6f}</p>"
                f"<p><strong>{html.escape(bt_model)} Tema {tinfo['topic_id']}:</strong> {html.escape(tinfo['name'])}<br>"
                f"<em>Palabras clave:</em> {html.escape(tinfo['keywords'])}</p>"
                f"<details><summary>Ver pasaje</summary><pre>{html.escape(r['text'])}</pre></details></article>"
            )
        sections.append(f"<section><h2>{html.escape(etiqueta)}</h2>{''.join(cards)}</section>")

    (salida / "consulta_fase_iii.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    page = (
        "<!doctype html><html lang='es'><meta charset='utf-8'><title>Interfaz Fase III</title>"
        "<style>body{font:16px/1.6 system-ui;max-width:1050px;margin:32px auto;padding:16px;color:#1a2433}"
        "article{border-top:1px solid #d5dce6;padding:12px 0}pre{white-space:pre-wrap;font:15px/1.6 Georgia}</style>"
        f"<h1>Recuperación Literaria · Fase III</h1><p><strong>Consulta:</strong> {html.escape(consulta)} · "
        f"<strong>Modo:</strong> {html.escape(modo)} · <strong>Modelo temático:</strong> {html.escape(bt_model)}</p>"
        f"{''.join(sections)}</html>"
    )
    (salida / "informe_fase_iii.html").write_text(page, encoding="utf-8")


def cmd_buscar(args: argparse.Namespace) -> None:
    ctx = cargar_contexto()
    bloques: list[tuple[str, list[dict[str, Any]]]] = []
    if args.modo in ("lexico", "comparar"):
        res_lex = buscar_lexico_fase_i(ctx, args.consulta, args.query_id, representacion=args.rep_lexica)
        bloques.append((f"Fase I Léxico (texto_1_{args.rep_lexica})", res_lex))
        imprimir_resultados(ctx, bloques[-1][0], res_lex, args.modelo_temas)
    if args.modo in ("semantico", "comparar"):
        res_sem = buscar_semantico(ctx, args.consulta, args.query_id, top_k=10)
        bloques.append(("Fase III Semántico (intfloat/multilingual-e5-small)", res_sem))
        imprimir_resultados(ctx, bloques[-1][0], res_sem, args.modelo_temas)
    if args.salida:
        exportar_consulta_html(ctx, args.consulta, args.modo, args.modelo_temas, bloques, args.salida)
        print(f"\nSalida exportada en: {args.salida}")


def cmd_pasaje(args: argparse.Namespace) -> None:
    ctx = cargar_contexto()
    did = args.id.strip().upper()
    if did not in ctx["corpus_by_id"]:
        raise ValueError(f"Identificador '{did}' no encontrado en el corpus congelado.")
    doc = ctx["corpus_by_id"][did]
    print(f"\n=== Pasaje {did} ===")
    print(f"Obra   : {doc['title']}")
    print(f"Autor  : {doc['author']}")
    print(f"Posic. : {doc['chapter_position']} ({doc['n_words']} palabras)")

    for bt_model in ("BT01", "BT02"):
        tinfo = describir_tema_pasaje(ctx, did, bt_model)
        print(f"\n[{bt_model}] Tema {tinfo['topic_id']} — {tinfo['name']}")
        print(f"  Palabras representativas: {tinfo['keywords']}")

    f2 = ctx["f2_dom"].get(did, {})
    print("\n[Fase II — Asignaciones dominantes]")
    for algo in ("LDA", "NMF"):
        if algo in f2:
            info = f2[algo]
            kws = ctx["reps"].get(algo, {}).get(info["topic_id"], "")
            print(
                f"  {algo} ({info['experiment_id']}, split={info['split']}): Tema {info['topic_id']} "
                f"(peso={info['weight']:.4f}, norm={info['norm_weight']:.4f}) | {kws}"
            )

    texto = doc["text"] if args.texto_completo else (" ".join(doc["text"].split())[:420] + "...")
    print(f"\nExtracto:\n{texto}\n")


def cmd_comparar(args: argparse.Namespace) -> None:
    comp_dir = FASE_III / "resultados" / "comparaciones"
    avg_path = comp_dir / "retrieval_averages.tsv"
    top_path = comp_dir / "topic_comparison.tsv"

    print("\n=== COMPARACIÓN DE RECUPERACIÓN (FASE I vs FASE III) ===")
    if avg_path.exists():
        rows = read_tsv(avg_path)
        print(tabulate(rows, headers="keys", tablefmt="github"))
    else:
        print("Aún no se genera retrieval_averages.tsv.")

    print("\n=== COMPARACIÓN DE MODELADO TEMÁTICO (FASE II vs BERTopic) ===")
    if top_path.exists():
        rows = read_tsv(top_path)
        print(tabulate(rows, headers="keys", tablefmt="github"))
    else:
        print("Aún no se genera topic_comparison.tsv.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Interfaz CLI integrada de Fase III (Recuperación + BERTopic).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_buscar = sub.add_parser("buscar", help="Buscar Top-10 pasajes en modo léxico, semántico o comparativo.")
    p_buscar.add_argument("--consulta", required=True, help="Texto libre de la consulta en español.")
    p_buscar.add_argument("--modo", choices=["lexico", "semantico", "comparar"], default="semantico")
    p_buscar.add_argument("--rep-lexica", choices=["frecuencia", "tfidf", "binaria"], default="frecuencia")
    p_buscar.add_argument("--modelo-temas", choices=["BT01", "BT02"], default="BT01")
    p_buscar.add_argument("--query-id", default="Q_CUSTOM")
    p_buscar.add_argument("--salida", type=Path, default=None, help="Carpeta opcional para guardar JSON y HTML.")
    p_buscar.set_defaults(func=cmd_buscar)

    p_pasaje = sub.add_parser("pasaje", help="Inspeccionar tema asignado y metadatos de un pasaje por fragment_id.")
    p_pasaje.add_argument("--id", required=True, help="Identificador del pasaje (ej. F0025).")
    p_pasaje.add_argument("--texto-completo", action="store_true")
    p_pasaje.set_defaults(func=cmd_pasaje)

    p_comp = sub.add_parser("comparar", help="Mostrar tablas comparativas de recuperación y modelado temático.")
    p_comp.set_defaults(func=cmd_comparar)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
