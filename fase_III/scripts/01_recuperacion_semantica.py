"""Fase III · Tarea A: Recuperación semántica de pasajes literarios con embeddings.

Implementa:
1. Validación estricta del corpus congelado (datos/literature_raw_corpus.tsv) y del
   benchmark congelado de Fase I (benchmark/queries.tsv y benchmark/qrels.tsv).
2. Segmentación (chunking) por tokens con ventanas solapadas y agregación ponderada
   normalizada (L2) para pasajes que exceden el límite de tokens del modelo.
3. Codificación con intfloat/multilingual-e5-small aplicando prefijos oficiales
   ('passage: ' y 'query: ') y caché reproducible de embeddings.
4. Recuperación Top-10 por similitud coseno con desempate determinista por ID.
5. Evaluación exacta con las métricas de Fase I (P@10, R@10, F1@10, RR/MRR, nDCG@10)
   y comparación global, por consulta y por nivel de dificultad contra la mejor
   configuración léxica de Fase I (texto_1_frecuencia) y referencia secundaria
   (texto_1_tfidf).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
CONFIG_PATH = FASE_III / "config" / "fase_iii_config.json"


def configurar_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fase_iii.recuperacion_semantica")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def fijar_semillas(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cargar_y_validar_entradas(cfg: dict[str, Any], logger: logging.Logger):
    corpus_path = ROOT / cfg["rutas"]["corpus_raw"]
    queries_path = ROOT / cfg["rutas"]["benchmark_queries"]
    qrels_path = ROOT / cfg["rutas"]["benchmark_qrels"]

    corpus = read_tsv(corpus_path)
    queries = read_tsv(queries_path)
    qrels = read_tsv(qrels_path)

    if len(corpus) != 300:
        raise ValueError(f"Se esperaban 300 pasajes en el corpus, se encontraron {len(corpus)}.")
    doc_ids = [r["fragment_id"] for r in corpus]
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Existen fragment_id duplicados en el corpus.")
    if any(not r.get("text", "").strip() for r in corpus):
        raise ValueError("Existen pasajes con campo text vacío.")

    if len(queries) != 15 or Counter(q["difficulty_level"] for q in queries) != {"1": 5, "2": 5, "3": 5}:
        raise ValueError("El benchmark debe tener 15 consultas (5 por cada nivel 1, 2 y 3).")
    qids = [q["query_id"] for q in queries]
    if len(set(qids)) != 15:
        raise ValueError("Existen query_id duplicados.")

    doc_id_set = set(doc_ids)
    qid_set = set(qids)
    judgments: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrels:
        qid = row["query_id"]
        did = row["document_id"]
        rel = int(row["relevance"])
        if qid not in qid_set or did not in doc_id_set or rel not in (1, 2) or did in judgments[qid]:
            raise ValueError(f"Juicio inválido o duplicado en qrels: {row}")
        judgments[qid][did] = rel

    for qid in qids:
        rels = judgments[qid]
        if not (10 <= len(rels) <= 15) or set(rels.values()) != {1, 2}:
            raise ValueError(f"Distribución de qrels inválida para {qid}: n={len(rels)}")

    hashes = {
        "corpus_sha256": sha256_file(corpus_path),
        "queries_sha256": sha256_file(queries_path),
        "qrels_sha256": sha256_file(qrels_path),
    }
    logger.info(
        "Entradas validadas: %d documentos, %d consultas, %d juicios qrels (corpus sha256=%s).",
        len(corpus),
        len(queries),
        len(qrels),
        hashes["corpus_sha256"][:16],
    )
    return corpus, queries, judgments, hashes


def calcular_metricas(docs: list[str], rel_map: dict[str, int], k: int = 10) -> dict[str, float]:
    """Definición exacta heredada de Fase I (scripts/10_evaluar_benchmark.py)."""
    if len(docs) != k or len(set(docs)) != k:
        raise ValueError(f"El ranking debe contener exactamente {k} documentos distintos.")
    labels = [rel_map.get(d, 0) for d in docs]
    total_rel = sum(v > 0 for v in rel_map.values())
    if total_rel == 0:
        raise ValueError("Consulta sin documentos relevantes en qrels.")
    hits = sum(v > 0 for v in labels)
    p_at_k = hits / k
    r_at_k = hits / total_rel
    f1_at_k = (2 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0 else 0.0
    rr = next((1.0 / i for i, v in enumerate(labels, 1) if v > 0), 0.0)

    def dcg(values: list[int]) -> float:
        return sum(((2 ** v) - 1) / math.log2(i + 1) for i, v in enumerate(values, 1))

    ideal = dcg(sorted(rel_map.values(), reverse=True)[:k])
    ndcg = dcg(labels) / ideal if ideal > 0 else 0.0
    return {
        "P_at_10": p_at_k,
        "R_at_10": r_at_k,
        "F1_at_10": f1_at_k,
        "RR": rr,
        "nDCG_at_10": ndcg,
    }


def verificar_consistencia_metricas_fase_i(
    cfg: dict[str, Any],
    judgments: dict[str, dict[str, int]],
    logger: logging.Logger,
) -> None:
    """Verifica que nuestras métricas coincidan exactamente con las de Fase I."""
    rankings_path = ROOT / cfg["rutas"]["fase_i_mejor_rankings"]
    metrics_path = ROOT / cfg["rutas"]["fase_i_mejor_metricas"]
    rankings = read_tsv(rankings_path)
    expected = {r["query_id"]: r for r in read_tsv(metrics_path)}
    by_q: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rankings:
        by_q[row["query_id"]].append(row)
    for qid, rows in by_q.items():
        rows_sorted = sorted(rows, key=lambda r: int(r["rank"]))
        docs = [r["document_id"] for r in rows_sorted]
        calc = calcular_metricas(docs, judgments[qid], k=10)
        ref = expected[qid]
        mapping = [
            ("P_at_10", "P@10"),
            ("R_at_10", "R@10"),
            ("F1_at_10", "F1@10"),
            ("RR", "RR"),
            ("nDCG_at_10", "nDCG@10"),
        ]
        for k_calc, k_ref in mapping:
            if not math.isclose(calc[k_calc], float(ref[k_ref]), rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(
                    f"Discrepancia de métrica en verificación Fase I ({qid}, {k_calc}): "
                    f"calculado={calc[k_calc]} vs esperado={ref[k_ref]}"
                )
    logger.info("Verificación exacta contra métricas de Fase I (texto_1_frecuencia): OK (error < 1e-12).")


def segmentar_documento_por_tokens(
    texto: str,
    tokenizer,
    chunk_tokens: int,
    overlap_tokens: int,
) -> tuple[list[str], list[int], int]:
    """Divide un pasaje largo en ventanas solapadas de tokens sin truncamiento silencioso."""
    token_ids = tokenizer.encode(texto, add_special_tokens=False)
    total_tokens = len(token_ids)
    if total_tokens == 0:
        return [texto], [1], 0

    stride = chunk_tokens - overlap_tokens
    if stride <= 0:
        raise ValueError("overlap_tokens debe ser estrictamente menor que chunk_tokens.")

    if total_tokens <= chunk_tokens:
        return [texto], [total_tokens], total_tokens

    chunks_text: list[str] = []
    chunks_len: list[int] = []
    start = 0
    while start < total_tokens:
        end = min(start + chunk_tokens, total_tokens)
        window_ids = token_ids[start:end]
        chunk_str = tokenizer.decode(window_ids, skip_special_tokens=True).strip()
        if chunk_str:
            chunks_text.append(chunk_str)
            chunks_len.append(len(window_ids))
        if end >= total_tokens:
            break
        start += stride
    return chunks_text, chunks_len, total_tokens


def codificar_documentos_con_chunking(
    model: SentenceTransformer,
    corpus: list[dict[str, str]],
    cfg_emb: dict[str, Any],
    logger: logging.Logger,
) -> tuple[np.ndarray, dict[str, Any]]:
    tokenizer = model.tokenizer
    doc_prefix = cfg_emb["document_prefix"]
    chunk_tokens = int(cfg_emb["chunking"]["chunk_tokens"])
    overlap_tokens = int(cfg_emb["chunking"]["overlap_tokens"])
    batch_size = int(cfg_emb["batch_size"])

    all_chunk_inputs: list[str] = []
    doc_slices: list[tuple[int, int, list[int]]] = []
    token_counts: list[int] = []
    chunk_counts: list[int] = []

    for row in corpus:
        chunks_text, chunks_len, total_toks = segmentar_documento_por_tokens(
            row["text"], tokenizer, chunk_tokens, overlap_tokens
        )
        start_idx = len(all_chunk_inputs)
        for c in chunks_text:
            all_chunk_inputs.append(f"{doc_prefix}{c}")
        end_idx = len(all_chunk_inputs)
        doc_slices.append((start_idx, end_idx, chunks_len))
        token_counts.append(total_toks)
        chunk_counts.append(len(chunks_text))

    logger.info(
        "Segmentación completada: %d documentos -> %d chunks totales (media=%.2f chunks/doc, "
        "tokens min=%d, med=%d, media=%.1f, max=%d, docs > 512 tokens=%d/%d).",
        len(corpus),
        len(all_chunk_inputs),
        float(np.mean(chunk_counts)),
        min(token_counts),
        int(np.median(token_counts)),
        float(np.mean(token_counts)),
        max(token_counts),
        sum(t > cfg_emb["max_seq_length"] for t in token_counts),
        len(corpus),
    )

    t0 = time.perf_counter()
    chunk_embeddings = model.encode(
        all_chunk_inputs,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    elapsed_chunks = time.perf_counter() - t0

    dim = chunk_embeddings.shape[1]
    doc_embeddings = np.zeros((len(corpus), dim), dtype=np.float32)
    for idx, (s, e, lens) in enumerate(doc_slices):
        weights = np.asarray(lens, dtype=np.float32)
        weights = weights / weights.sum()
        vec = np.average(chunk_embeddings[s:e], axis=0, weights=weights)
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0 or not np.isfinite(norm):
            raise ValueError(f"Norma inválida al agregar embeddings del documento índice {idx}.")
        doc_embeddings[idx] = (vec / norm).astype(np.float32)

    if not np.isfinite(doc_embeddings).all():
        raise ValueError("Se detectaron valores no finitos en doc_embeddings.")

    stats = {
        "n_documents": len(corpus),
        "n_total_chunks": len(all_chunk_inputs),
        "chunks_per_doc_min": int(min(chunk_counts)),
        "chunks_per_doc_median": float(np.median(chunk_counts)),
        "chunks_per_doc_mean": float(np.mean(chunk_counts)),
        "chunks_per_doc_max": int(max(chunk_counts)),
        "tokens_per_doc_min": int(min(token_counts)),
        "tokens_per_doc_median": float(np.median(token_counts)),
        "tokens_per_doc_mean": float(np.mean(token_counts)),
        "tokens_per_doc_max": int(max(token_counts)),
        "docs_exceeding_max_seq_length": int(sum(t > cfg_emb["max_seq_length"] for t in token_counts)),
        "encoding_seconds": round(elapsed_chunks, 3),
        "embedding_dim": int(dim),
    }
    return doc_embeddings, stats


def cache_es_valido(meta_path: Path, emb_path: Path, qemb_path: Path, ids_path: Path, cfg: dict[str, Any], hashes: dict[str, str], expected_ids: list[str]) -> bool:
    if not (meta_path.exists() and emb_path.exists() and qemb_path.exists() and ids_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_ids = [r["fragment_id"] for r in read_tsv(ids_path)]
        return (
            meta.get("checkpoint") == cfg["embedding"]["checkpoint"]
            and meta.get("corpus_sha256") == hashes["corpus_sha256"]
            and meta.get("queries_sha256") == hashes["queries_sha256"]
            and meta.get("chunking") == cfg["embedding"]["chunking"]
            and cached_ids == expected_ids
        )
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase III · Tarea A: Recuperación semántica con embeddings.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--forzar-recalculo", action="store_true", help="Recalcula embeddings ignorando el caché.")
    parser.add_argument("--smoke-test", action="store_true", help="Ejecuta prueba rápida con 10 documentos y 2 consultas.")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    logger = configurar_logger(FASE_III / "logs" / "recuperacion_semantica.log")
    t_start = time.perf_counter()

    seed = int(cfg["semilla_global"])
    fijar_semillas(seed)

    corpus, queries, judgments, hashes = cargar_y_validar_entradas(cfg, logger)
    verificar_consistencia_metricas_fase_i(cfg, judgments, logger)

    cfg_emb = cfg["embedding"]
    checkpoint = cfg_emb["checkpoint"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Cargando modelo '%s' en dispositivo=%s (semilla=%d).", checkpoint, device, seed)

    if args.smoke_test:
        model = SentenceTransformer(checkpoint, device=device)
        sub_corpus = corpus[:10]
        sub_queries = queries[:2]
        doc_emb, stats = codificar_documentos_con_chunking(model, sub_corpus, cfg_emb, logger)
        q_texts = [f"{cfg_emb['query_prefix']}{q['query']}" for q in sub_queries]
        q_emb = model.encode(q_texts, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        sims = q_emb @ doc_emb.T
        assert doc_emb.shape == (10, cfg_emb["dimension"]), f"Dimensión inesperada: {doc_emb.shape}"
        assert q_emb.shape == (2, cfg_emb["dimension"]), f"Dimensión de consultas inesperada: {q_emb.shape}"
        assert np.isfinite(sims).all(), "Similitudes no finitas en smoke test."
        logger.info(
            "SMOKE TEST EXITOSO: doc_emb=%s, q_emb=%s, sim_min=%.4f, sim_max=%.4f, tiempo=%.2fs.",
            doc_emb.shape,
            q_emb.shape,
            float(sims.min()),
            float(sims.max()),
            time.perf_counter() - t_start,
        )
        return 0

    datos_dir = FASE_III / "datos"
    datos_dir.mkdir(parents=True, exist_ok=True)
    doc_emb_path = datos_dir / "corpus_embeddings.npy"
    q_emb_path = datos_dir / "query_embeddings.npy"
    ids_path = datos_dir / "corpus_ids.tsv"
    meta_path = datos_dir / "embeddings_metadata.json"

    doc_ids = [r["fragment_id"] for r in corpus]
    reused_cache = False

    if not args.forzar_recalculo and cache_es_valido(meta_path, doc_emb_path, q_emb_path, ids_path, cfg, hashes, doc_ids):
        doc_embeddings = np.load(doc_emb_path)
        query_embeddings = np.load(q_emb_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        reused_cache = True
        logger.info("Embeddings cargados desde caché verificado (%s).", doc_emb_path)
    else:
        t_load = time.perf_counter()
        model = SentenceTransformer(checkpoint, device=device)
        load_seconds = round(time.perf_counter() - t_load, 3)
        logger.info(
            "Modelo cargado en %.2fs (max_seq_length=%s, dim=%s).",
            load_seconds,
            model.max_seq_length,
            model.get_sentence_embedding_dimension(),
        )

        doc_embeddings, doc_stats = codificar_documentos_con_chunking(model, corpus, cfg_emb, logger)

        t_q = time.perf_counter()
        query_inputs = [f"{cfg_emb['query_prefix']}{q['query']}" for q in queries]
        query_embeddings = model.encode(
            query_inputs,
            batch_size=int(cfg_emb["batch_size"]),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        q_seconds = round(time.perf_counter() - t_q, 3)

        if not np.isfinite(query_embeddings).all():
            raise ValueError("Valores no finitos en query_embeddings.")

        np.save(doc_emb_path, doc_embeddings)
        np.save(q_emb_path, query_embeddings)
        write_tsv(
            ids_path,
            [{"row_index": i, "fragment_id": r["fragment_id"], "book_id": r["book_id"], "title": r["title"], "author": r["author"]} for i, r in enumerate(corpus)],
            ["row_index", "fragment_id", "book_id", "title", "author"],
        )

        import sentence_transformers
        import transformers

        meta = {
            "checkpoint": checkpoint,
            "model_max_seq_length": int(model.max_seq_length),
            "embedding_dim": int(doc_embeddings.shape[1]),
            "query_prefix": cfg_emb["query_prefix"],
            "document_prefix": cfg_emb["document_prefix"],
            "chunking": cfg_emb["chunking"],
            "seed": seed,
            "device": device,
            "corpus_sha256": hashes["corpus_sha256"],
            "queries_sha256": hashes["queries_sha256"],
            "qrels_sha256": hashes["qrels_sha256"],
            "doc_encoding_stats": doc_stats,
            "query_encoding_seconds": q_seconds,
            "model_load_seconds": load_seconds,
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Embeddings guardados en %s y %s.", doc_emb_path, q_emb_path)

    # Recuperación por similitud coseno (vectores con norma L2=1)
    sim_matrix = query_embeddings @ doc_embeddings.T
    if not np.isfinite(sim_matrix).all():
        raise ValueError("Matriz de similitud coseno contiene valores no finitos.")

    k = int(cfg["recuperacion"]["top_k"])
    corpus_by_id = {r["fragment_id"]: r for r in corpus}
    rankings_rows: list[dict[str, Any]] = []
    emb_metrics_rows: list[dict[str, Any]] = []

    for q_idx, q in enumerate(queries):
        qid = q["query_id"]
        scores = sim_matrix[q_idx]
        order = sorted(range(len(corpus)), key=lambda i: (-float(scores[i]), corpus[i]["fragment_id"]))[:k]
        top_doc_ids = [corpus[i]["fragment_id"] for i in order]
        for rank, doc_idx in enumerate(order, 1):
            rankings_rows.append(
                {
                    "query_id": qid,
                    "document_id": corpus[doc_idx]["fragment_id"],
                    "rank": rank,
                    "score": f"{float(scores[doc_idx]):.6f}",
                }
            )
        m = calcular_metricas(top_doc_ids, judgments[qid], k=k)
        emb_metrics_rows.append(
            {
                "query_id": qid,
                "difficulty_level": q["difficulty_level"],
                "model": "Embeddings",
                "P_at_10": m["P_at_10"],
                "R_at_10": m["R_at_10"],
                "F1_at_10": m["F1_at_10"],
                "RR": m["RR"],
                "nDCG_at_10": m["nDCG_at_10"],
            }
        )

    rec_dir = FASE_III / "resultados" / "recuperacion_semantica"
    comp_dir = FASE_III / "resultados" / "comparaciones"
    rec_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    # 1. embeddings_rankings.tsv (archivo requerido)
    write_tsv(
        rec_dir / "embeddings_rankings.tsv",
        rankings_rows,
        ["query_id", "document_id", "rank", "score"],
    )

    # 2. Métricas detalladas de embeddings
    write_tsv(
        rec_dir / "embeddings_metricas.tsv",
        [
            {
                "query_id": r["query_id"],
                "difficulty_level": r["difficulty_level"],
                "model": r["model"],
                "P_at_10": f"{r['P_at_10']:.6f}",
                "R_at_10": f"{r['R_at_10']:.6f}",
                "F1_at_10": f"{r['F1_at_10']:.6f}",
                "RR": f"{r['RR']:.6f}",
                "nDCG_at_10": f"{r['nDCG_at_10']:.6f}",
            }
            for r in emb_metrics_rows
        ],
        ["query_id", "difficulty_level", "model", "P_at_10", "R_at_10", "F1_at_10", "RR", "nDCG_at_10"],
    )

    # 3. Comparación contra la MEJOR configuración léxica de Fase I (texto_1_frecuencia)
    stage1_best_raw = {r["query_id"]: r for r in read_tsv(ROOT / cfg["rutas"]["fase_i_mejor_metricas"])}
    stage1_tfidf_raw = {r["query_id"]: r for r in read_tsv(ROOT / cfg["rutas"]["fase_i_tfidf_metricas"])}

    comparison_rows: list[dict[str, Any]] = []
    emb_by_q = {r["query_id"]: r for r in emb_metrics_rows}

    for q in queries:
        qid = q["query_id"]
        s1 = stage1_best_raw[qid]
        em = emb_by_q[qid]
        comparison_rows.append(
            {
                "query_id": qid,
                "model": "Stage I best (texto_1_frecuencia)",
                "P_at_10": f"{float(s1['P@10']):.6f}",
                "R_at_10": f"{float(s1['R@10']):.6f}",
                "F1_at_10": f"{float(s1['F1@10']):.6f}",
                "RR": f"{float(s1['RR']):.6f}",
                "nDCG_at_10": f"{float(s1['nDCG@10']):.6f}",
            }
        )
        comparison_rows.append(
            {
                "query_id": qid,
                "model": "Embeddings (multilingual-e5-small)",
                "P_at_10": f"{em['P_at_10']:.6f}",
                "R_at_10": f"{em['R_at_10']:.6f}",
                "F1_at_10": f"{em['F1_at_10']:.6f}",
                "RR": f"{em['RR']:.6f}",
                "nDCG_at_10": f"{em['nDCG_at_10']:.6f}",
            }
        )

    write_tsv(
        comp_dir / "retrieval_comparison.tsv",
        comparison_rows,
        ["query_id", "model", "P_at_10", "R_at_10", "F1_at_10", "RR", "nDCG_at_10"],
    )

    # 4. Tabla de promedios globales y por dificultad (incluye referencia secundaria texto_1_tfidf)
    def promediar(registros: list[dict[str, float]]) -> dict[str, float]:
        n = len(registros)
        return {
            "P_at_10": sum(r["P_at_10"] for r in registros) / n,
            "R_at_10": sum(r["R_at_10"] for r in registros) / n,
            "F1_at_10": sum(r["F1_at_10"] for r in registros) / n,
            "MRR": sum(r["RR"] for r in registros) / n,
            "nDCG_at_10": sum(r["nDCG_at_10"] for r in registros) / n,
        }

    s1_best_list = [
        {
            "query_id": q["query_id"],
            "difficulty_level": q["difficulty_level"],
            "P_at_10": float(stage1_best_raw[q["query_id"]]["P@10"]),
            "R_at_10": float(stage1_best_raw[q["query_id"]]["R@10"]),
            "F1_at_10": float(stage1_best_raw[q["query_id"]]["F1@10"]),
            "RR": float(stage1_best_raw[q["query_id"]]["RR"]),
            "nDCG_at_10": float(stage1_best_raw[q["query_id"]]["nDCG@10"]),
        }
        for q in queries
    ]
    s1_tfidf_list = [
        {
            "query_id": q["query_id"],
            "difficulty_level": q["difficulty_level"],
            "P_at_10": float(stage1_tfidf_raw[q["query_id"]]["P@10"]),
            "R_at_10": float(stage1_tfidf_raw[q["query_id"]]["R@10"]),
            "F1_at_10": float(stage1_tfidf_raw[q["query_id"]]["F1@10"]),
            "RR": float(stage1_tfidf_raw[q["query_id"]]["RR"]),
            "nDCG_at_10": float(stage1_tfidf_raw[q["query_id"]]["nDCG@10"]),
        }
        for q in queries
    ]

    averages_rows: list[dict[str, Any]] = []
    grupos = [("ALL", None), ("1_facil", "1"), ("2_media", "2"), ("3_dificil", "3")]
    modelos_eval = [
        ("Stage I best (texto_1_frecuencia)", s1_best_list),
        ("Stage I baseline a-priori (texto_1_tfidf)", s1_tfidf_list),
        ("Embeddings (multilingual-e5-small)", emb_metrics_rows),
    ]
    for scope_name, lvl in grupos:
        for model_name, data in modelos_eval:
            subset = data if lvl is None else [r for r in data if r["difficulty_level"] == lvl]
            avg = promediar(subset)
            averages_rows.append(
                {
                    "scope": scope_name,
                    "model": model_name,
                    "n_queries": len(subset),
                    "P_at_10": f"{avg['P_at_10']:.6f}",
                    "R_at_10": f"{avg['R_at_10']:.6f}",
                    "F1_at_10": f"{avg['F1_at_10']:.6f}",
                    "MRR": f"{avg['MRR']:.6f}",
                    "nDCG_at_10": f"{avg['nDCG_at_10']:.6f}",
                }
            )
        # Fila de diferencia (Embeddings - Stage I best)
        sub_b = s1_best_list if lvl is None else [r for r in s1_best_list if r["difficulty_level"] == lvl]
        sub_e = emb_metrics_rows if lvl is None else [r for r in emb_metrics_rows if r["difficulty_level"] == lvl]
        ab, ae = promediar(sub_b), promediar(sub_e)
        averages_rows.append(
            {
                "scope": scope_name,
                "model": "Delta (Embeddings - Stage I best)",
                "n_queries": len(sub_e),
                "P_at_10": f"{ae['P_at_10'] - ab['P_at_10']:+.6f}",
                "R_at_10": f"{ae['R_at_10'] - ab['R_at_10']:+.6f}",
                "F1_at_10": f"{ae['F1_at_10'] - ab['F1_at_10']:+.6f}",
                "MRR": f"{ae['MRR'] - ab['MRR']:+.6f}",
                "nDCG_at_10": f"{ae['nDCG_at_10'] - ab['nDCG_at_10']:+.6f}",
            }
        )

    write_tsv(
        comp_dir / "retrieval_averages.tsv",
        averages_rows,
        ["scope", "model", "n_queries", "P_at_10", "R_at_10", "F1_at_10", "MRR", "nDCG_at_10"],
    )

    # 5. Análisis detallado por consulta para interpretación y análisis de errores
    s1_best_rankings = defaultdict(list)
    for row in read_tsv(ROOT / cfg["rutas"]["fase_i_mejor_rankings"]):
        s1_best_rankings[row["query_id"]].append(row)
    emb_rankings_by_q = defaultdict(list)
    for row in rankings_rows:
        emb_rankings_by_q[row["query_id"]].append(row)

    error_analysis = []
    for q in queries:
        qid = q["query_id"]
        s1m = {k_new: float(stage1_best_raw[qid][k_old]) for k_new, k_old in [("P_at_10", "P@10"), ("R_at_10", "R@10"), ("F1_at_10", "F1@10"), ("RR", "RR"), ("nDCG_at_10", "nDCG@10")]}
        em = {k: emb_by_q[qid][k] for k in ["P_at_10", "R_at_10", "F1_at_10", "RR", "nDCG_at_10"]}
        delta_ndcg = em["nDCG_at_10"] - s1m["nDCG_at_10"]
        delta_p10 = em["P_at_10"] - s1m["P_at_10"]

        def enriquecer(rows_rank):
            out = []
            for r in sorted(rows_rank, key=lambda x: int(x["rank"])):
                did = r["document_id"]
                doc = corpus_by_id[did]
                out.append(
                    {
                        "rank": int(r["rank"]),
                        "document_id": did,
                        "score": float(r["score"]),
                        "relevance": int(judgments[qid].get(did, 0)),
                        "title": doc["title"],
                        "author": doc["author"],
                        "excerpt": " ".join(doc["text"].split())[:220],
                    }
                )
            return out

        error_analysis.append(
            {
                "query_id": qid,
                "difficulty_level": q["difficulty_level"],
                "query": q["query"],
                "n_relevant_qrels": len(judgments[qid]),
                "stage_i_best": s1m,
                "embeddings": em,
                "delta_nDCG_at_10": round(delta_ndcg, 6),
                "delta_P_at_10": round(delta_p10, 6),
                "delta_RR": round(em["RR"] - s1m["RR"], 6),
                "outcome_ndcg": "mejor" if delta_ndcg > 1e-6 else ("peor" if delta_ndcg < -1e-6 else "igual"),
                "top10_stage_i_best": enriquecer(s1_best_rankings[qid]),
                "top10_embeddings": enriquecer(emb_rankings_by_q[qid]),
            }
        )

    resumen = {
        "checkpoint": checkpoint,
        "reused_cache": reused_cache,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "global_stage_i_best": promediar(s1_best_list),
        "global_stage_i_tfidf": promediar(s1_tfidf_list),
        "global_embeddings": promediar(emb_metrics_rows),
        "queries_improved_ndcg": sum(1 for x in error_analysis if x["outcome_ndcg"] == "mejor"),
        "queries_equal_ndcg": sum(1 for x in error_analysis if x["outcome_ndcg"] == "igual"),
        "queries_worse_ndcg": sum(1 for x in error_analysis if x["outcome_ndcg"] == "peor"),
        "per_query": error_analysis,
    }
    (rec_dir / "error_analysis.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    g_b = resumen["global_stage_i_best"]
    g_e = resumen["global_embeddings"]
    logger.info(
        "RESUMEN GLOBAL | Stage I best: P@10=%.4f R@10=%.4f F1@10=%.4f MRR=%.4f nDCG@10=%.4f",
        g_b["P_at_10"], g_b["R_at_10"], g_b["F1_at_10"], g_b["MRR"], g_b["nDCG_at_10"],
    )
    logger.info(
        "RESUMEN GLOBAL | Embeddings  : P@10=%.4f R@10=%.4f F1@10=%.4f MRR=%.4f nDCG@10=%.4f",
        g_e["P_at_10"], g_e["R_at_10"], g_e["F1_at_10"], g_e["MRR"], g_e["nDCG_at_10"],
    )
    logger.info(
        "Consultas (nDCG@10): mejor=%d, igual=%d, peor=%d. Tiempo total=%.2fs.",
        resumen["queries_improved_ndcg"],
        resumen["queries_equal_ndcg"],
        resumen["queries_worse_ndcg"],
        resumen["total_elapsed_seconds"],
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
