"""Fase III · Tarea B: Modelado temático semántico con BERTopic y comparación contra Fase II.

Implementa:
1. Reutilización verificada de los embeddings de Tarea A (intfloat/multilingual-e5-small),
   preservando el orden e identificadores exactos del corpus congelado (300 pasajes).
2. Dos configuraciones de BERTopic variando únicamente min_cluster_size:
   - BT01: min_cluster_size=10, min_samples=5
   - BT02: min_cluster_size=20, min_samples=5
   manteniendo UMAP fijo (n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', seed=42)
   y HDBSCAN euclídeo (min_samples=5), con representación c-TF-IDF de unigramas en español.
3. Evaluación homogénea (LDA T013, NMF T002, BT01 y BT02) sobre una tokenización y vocabulario
   de referencia común del corpus completo (300 pasajes), aplicando estrictamente la regla de
   elegibilidad (>= 10 palabras distintas válidas en el vocabulario de referencia común).
4. Cálculo de coherencia C_v (Röder et al., 2015 / Gensim), NPMI (ventana deslizante),
   diversidad temática (palabras únicas / (10 * temas elegibles)) y tasa de outliers (tópico -1).
5. Exportación de todos los TSV requeridos, perfiles temáticos, pasajes representativos y
   artefactos para visualizaciones.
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
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import hdbscan
import numpy as np
import umap
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
CONFIG_PATH = FASE_III / "config" / "fase_iii_config.json"

# Stopwords en español (artículos, preposiciones, pronombres, conjunciones, auxiliares y
# adverbios puramente funcionales) para que c-TF-IDF capture vocabulario de contenido literario.
SPANISH_STOPWORDS = sorted(
    {
        "a", "acá", "ahí", "al", "algo", "algún", "alguna", "algunas", "alguno", "algunos",
        "allá", "allí", "ambos", "ante", "antes", "aquel", "aquella", "aquellas", "aquello",
        "aquellos", "aquí", "arriba", "así", "atrás", "aun", "aún", "aunque", "bajo", "bastante",
        "bien", "cada", "casi", "como", "cómo", "con", "conmigo", "conseguir", "consigo",
        "consigue", "consiguen", "consigues", "contigo", "contra", "cual", "cuál", "cuales",
        "cuáles", "cualquier", "cualquiera", "cuando", "cuándo", "cuanto", "cuánto", "cuanta",
        "cuánta", "cuantos", "cuántos", "cuantas", "cuántas", "cuyo", "cuya", "cuyos", "cuyas",
        "de", "del", "demás", "demasiado", "dentro", "desde", "donde", "dónde", "dos", "durante",
        "e", "el", "él", "ella", "ellas", "ello", "ellos", "en", "encima", "entonces", "entre",
        "era", "erais", "éramos", "eran", "eras", "eres", "es", "esa", "esas", "ese", "eso",
        "esos", "esta", "está", "estaba", "estabais", "estábamos", "estaban", "estabas", "estad",
        "estada", "estadas", "estado", "estados", "estamos", "estando", "estar", "estará",
        "estarán", "estarás", "estaré", "estaréis", "estaremos", "estaría", "estaríais",
        "estaríamos", "estarían", "estarías", "estas", "estás", "este", "esté", "estéis",
        "estemos", "estén", "estés", "esto", "estos", "estoy", "estuve", "estuviera",
        "estuvierais", "estuviéramos", "estuvieran", "estuvieras", "estuvieron", "estuviese",
        "estuvieseis", "estuviésemos", "estuviesen", "estuvieses", "estuvimos", "estuviste",
        "estuvisteis", "estuviéramos", "estuvo", "ex", "excepto", "fue", "fuera", "fuerais",
        "fuéramos", "fueran", "fueras", "fueron", "fuese", "fueseis", "fuésemos", "fuesen",
        "fueses", "fui", "fuimos", "fuiste", "fuisteis", "ha", "había", "habíais", "habíamos",
        "habían", "habías", "habéis", "haber", "habido", "habiendo", "habrá", "habrán", "habrás",
        "habré", "habréis", "habremos", "habría", "habríais", "habríamos", "habrían", "habrías",
        "hace", "hacéis", "hacemos", "hacen", "hacer", "haces", "hacía", "hacíais", "hacíamos",
        "hacían", "hacías", "hacia", "hago", "han", "has", "hasta", "hay", "haya", "hayáis",
        "hayamos", "hayan", "hayas", "he", "hecho", "hemos", "hizo", "hubiera", "hubierais",
        "hubiéramos", "hubieran", "hubieras", "hubieron", "hubiese", "hubieseis", "hubiésemos",
        "hubiesen", "hubieses", "hubimos", "hubiste", "hubisteis", "hubo", "igual", "incluso",
        "ir", "iba", "iban", "ibas", "íbamos", "ido", "la", "las", "le", "les", "lo", "los",
        "luego", "más", "mas", "me", "menos", "mi", "mí", "mía", "mías", "mientras", "mío",
        "míos", "mis", "misma", "mismas", "mismo", "mismos", "mucho", "mucha", "muchos", "muchas",
        "muy", "nada", "nadie", "ni", "ningún", "ninguna", "ningunas", "ninguno", "ningunos",
        "no", "nos", "nosotras", "nosotros", "nuestra", "nuestras", "nuestro", "nuestros", "nunca",
        "o", "os", "otra", "otras", "otro", "otros", "para", "parece", "pero", "poca", "pocas",
        "poco", "pocos", "podemos", "poder", "podía", "podían", "podrá", "podrán", "podría",
        "podrían", "por", "porque", "porqué", "primero", "puede", "pueden", "puedo", "pues",
        "que", "qué", "quien", "quién", "quienes", "quiénes", "quizá", "quizás", "sabe", "saben",
        "saber", "sabía", "se", "sé", "sea", "seáis", "seamos", "sean", "seas", "según", "ser",
        "será", "serán", "serás", "seré", "seréis", "seremos", "sería", "seríais", "seríamos",
        "serían", "serías", "si", "sí", "sido", "siempre", "siendo", "sin", "sino", "sobre",
        "sois", "solamente", "solo", "sólo", "somos", "son", "soy", "su", "sus", "suya", "suyas",
        "suyo", "suyos", "tal", "tales", "también", "tampoco", "tan", "tanta", "tantas", "tanto",
        "tantos", "te", "tenéis", "tenemos", "tener", "tenga", "tengáis", "tengamos", "tengan",
        "tengas", "tengo", "tenía", "teníais", "teníamos", "tenían", "tenías", "tenido", "teniendo",
        "ti", "tiene", "tienen", "tienes", "toda", "todas", "todavía", "todo", "todos", "tras",
        "tres", "tu", "tú", "tus", "tuya", "tuyas", "tuyo", "tuyos", "tuve", "tuviera",
        "tuvieran", "tuvieron", "tuviese", "tuvimos", "tuviste", "tuvo", "u", "un", "una", "unas",
        "uno", "unos", "usted", "ustedes", "va", "vais", "vamos", "van", "varias", "varios",
        "vaya", "veces", "vez", "vos", "vosotras", "vosotros", "voy", "vuestra", "vuestras",
        "vuestro", "vuestros", "y", "ya", "yo",
        # Formas ortográficas arcaicas o editoriales frecuentes en el corpus decimonónico
        "á", "é", "ó", "ú", "vd", "vds", "habia", "habian", "estaba", "decía", "dijo", "había",
        "podía", "tenía", "hacía", "sabía", "quería", "debía", "hubiera", "habría", "sería",
        "entonces", "después", "ahora", "aquí", "allí", "así", "aún", "bien", "casi", "donde",
        "mientras", "nunca", "siempre", "también", "tampoco", "todavía", "aunque", "sino",
        "hacia", "sobre", "entre", "desde", "hasta", "contra", "hizo", "dicho", "hecho",
        "haber", "hacer", "poder", "deber", "tener", "estar", "decir", "ver", "dar", "ir",
        "venir", "llegar", "pasar", "quedar", "poner", "parecer", "creer", "saber", "querer",
    }
)


def configurar_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fase_iii.bertopic")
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


def tokenizar_referencia(textos: list[str], pattern: str, min_len: int = 2) -> list[list[str]]:
    """Tokenización de referencia común en minúsculas sobre el corpus original."""
    regex = re.compile(pattern)
    docs_tokens: list[list[str]] = []
    for t in textos:
        toks = [w for w in regex.findall(t.lower()) if len(w) >= min_len]
        docs_tokens.append(toks)
    return docs_tokens


def calcular_coherencia_cv_y_npmi(
    topics_words: list[list[str]],
    docs_tokens: list[list[str]],
    window_cv: int = 110,
    window_npmi: int = 10,
    logger: logging.Logger | None = None,
) -> tuple[float | None, float | None, str]:
    """Calcula C_v y C_npmi usando Gensim si está disponible o implementación exacta Röder et al. (2015)."""
    if not topics_words:
        return None, None, "none"

    try:
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel

        dictionary = Dictionary(docs_tokens)
        cm_cv = CoherenceModel(
            topics=topics_words,
            texts=docs_tokens,
            dictionary=dictionary,
            coherence="c_v",
            window_size=window_cv,
            processes=1,
        )
        cm_npmi = CoherenceModel(
            topics=topics_words,
            texts=docs_tokens,
            dictionary=dictionary,
            coherence="c_npmi",
            window_size=window_npmi,
            processes=1,
        )
        cv_val = float(cm_cv.get_coherence())
        npmi_val = float(cm_npmi.get_coherence())
        if logger:
            logger.info("Coherencia calculada con Gensim CoherenceModel (c_v=%.4f, c_npmi=%.4f).", cv_val, npmi_val)
        return cv_val, npmi_val, "gensim"
    except ImportError:
        if logger:
            logger.info("Gensim no disponible en el entorno; usando implementación exacta Röder et al. (2015) / Palmetto.")

    # Implementación exacta equivalente a Gensim / Palmetto (Röder, Both & Hinneburg, WSDM 2015):
    # - C_v: ventanas deslizantes de tamaño 110 (si len(doc) < window -> 1 ventana del doc),
    #   probabilidades por presencia booleana en ventana, NPMI con eps=1e-12, vectores de contexto
    #   gamma=1 (NPMI(w_i, w_j) para cada j en el tópico) y similitud coseno entre v(w_i) y v_set (suma).
    # - C_npmi: ventanas deslizantes de tamaño 10, promedio de NPMI(w_i, w_j) para i < j.
    target_vocab = {w for topic in topics_words for w in topic}

    def conteos_ventanas(window_size: int) -> tuple[int, dict[str, int], dict[tuple[str, str], int]]:
        n_windows = 0
        single_counts: dict[str, int] = defaultdict(int)
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        for doc in docs_tokens:
            L = len(doc)
            if L == 0:
                continue
            if L <= window_size:
                windows = [doc]
            else:
                windows = [doc[i : i + window_size] for i in range(L - window_size + 1)]
            n_windows += len(windows)
            for win in windows:
                present = sorted(set(win).intersection(target_vocab))
                for idx_a, wa in enumerate(present):
                    single_counts[wa] += 1
                    for idx_b in range(idx_a + 1, len(present)):
                        wb = present[idx_b]
                        pair_counts[(wa, wb)] += 1
        return n_windows, single_counts, pair_counts

    eps = 1e-12

    def npmi_score(wa: str, wb: str, n_win: int, sc: dict[str, int], pc: dict[tuple[str, str], int]) -> float:
        p_a = sc.get(wa, 0) / n_win
        p_b = sc.get(wb, 0) / n_win
        if wa == wb:
            p_ab = p_a
        else:
            key = (wa, wb) if wa < wb else (wb, wa)
            p_ab = pc.get(key, 0) / n_win
        denom = -math.log(p_ab + eps)
        if denom == 0.0:
            return 0.0
        pmi = math.log((p_ab + eps) / ((p_a * p_b) + eps))
        return pmi / denom

    # 1. C_v (ventana 110)
    n_win_cv, sc_cv, pc_cv = conteos_ventanas(window_cv)
    cv_scores = []
    for topic in topics_words:
        k = len(topic)
        mat = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                mat[i, j] = npmi_score(topic[i], topic[j], n_win_cv, sc_cv, pc_cv)
        # En Röder et al. (2015) s_one_set: vector de cada palabra vs vector suma del tópico
        v_set = mat.sum(axis=0)
        norm_set = float(np.linalg.norm(v_set))
        for i in range(k):
            v_i = mat[i]
            norm_i = float(np.linalg.norm(v_i))
            if norm_i > 0.0 and norm_set > 0.0:
                cv_scores.append(float(np.dot(v_i, v_set) / (norm_i * norm_set)))
            else:
                cv_scores.append(0.0)
    cv_val = float(np.mean(cv_scores)) if cv_scores else None

    # 2. C_npmi (ventana 10)
    n_win_npmi, sc_npmi, pc_npmi = conteos_ventanas(window_npmi)
    npmi_scores = []
    for topic in topics_words:
        k = len(topic)
        for i in range(k):
            for j in range(i + 1, k):
                npmi_scores.append(npmi_score(topic[i], topic[j], n_win_npmi, sc_npmi, pc_npmi))
    npmi_val = float(np.mean(npmi_scores)) if npmi_scores else None

    if logger:
        logger.info("Coherencia calculada (implementación Röder et al. 2015): c_v=%.4f, c_npmi=%.4f.", cv_val, npmi_val)
    return cv_val, npmi_val, "roder2015_exact"


def evaluar_modelo_tematico(
    model_name: str,
    topics_dict: dict[int, list[str]],
    docs_tokens: list[list[str]],
    ref_vocab: set[str],
    outlier_rate: float | None,
    cfg_eval: dict[str, Any],
    logger: logging.Logger,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aplica la regla estricta de elegibilidad y calcula C_v, NPMI y diversidad."""
    req_words = int(cfg_eval["eligibility_min_valid_words"])
    num_topics = len(topics_dict)
    eligible_topics: list[list[str]] = []
    eligibility_details: list[dict[str, Any]] = []

    for tid in sorted(topics_dict.keys()):
        raw_words = topics_dict[tid][:req_words]
        # Regla estricta del cuaderno/especificación: 10 palabras distintas válidas
        # presentes exactamente en el vocabulario de referencia común (minúsculas, alfabéticas).
        valid_words = []
        invalid_words = []
        seen = set()
        for w in raw_words:
            if w in ref_vocab and w not in seen:
                valid_words.append(w)
                seen.add(w)
            else:
                invalid_words.append(w)
        is_eligible = len(valid_words) == req_words
        if is_eligible:
            eligible_topics.append(valid_words)
        eligibility_details.append(
            {
                "topic_id": tid,
                "n_raw": len(raw_words),
                "n_valid": len(valid_words),
                "eligible": is_eligible,
                "invalid_or_oov_words": invalid_words,
            }
        )

    n_elig = len(eligible_topics)
    if n_elig == 0:
        cv_val, npmi_val, diversity, backend = None, None, None, "no_eligible_topics"
    else:
        cv_val, npmi_val, backend = calcular_coherencia_cv_y_npmi(
            eligible_topics,
            docs_tokens,
            window_cv=int(cfg_eval["window_size_cv"]),
            window_npmi=int(cfg_eval["window_size_npmi"]),
            logger=logger,
        )
        unique_words = len({w for t in eligible_topics for w in t})
        diversity = unique_words / (req_words * n_elig)

    row = {
        "model": model_name,
        "num_topics": num_topics,
        "eligible_topics": n_elig,
        "coherence_cv": "N/A" if cv_val is None else f"{cv_val:.4f}",
        "npmi": "N/A" if npmi_val is None else f"{npmi_val:.4f}",
        "diversity": "N/A" if diversity is None else f"{diversity:.4f}",
        "outlier_rate": "N/A" if outlier_rate is None else f"{outlier_rate:.4f}",
    }
    diag = {
        "model": model_name,
        "backend": backend,
        "num_topics": num_topics,
        "eligible_topics": n_elig,
        "coherence_cv": cv_val,
        "npmi": npmi_val,
        "diversity": diversity,
        "outlier_rate": outlier_rate,
        "per_topic_eligibility": eligibility_details,
    }
    return row, diag


def cargar_temas_fase_ii(cfg: dict[str, Any]) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """Carga las 10 palabras originales (sin modificar) de LDA T013 y NMF T002 de Fase II."""
    tw_path = ROOT / cfg["rutas"]["fase_ii_topic_words"]
    lda_id = cfg["rutas"]["fase_ii_lda_id"]
    nmf_id = cfg["rutas"]["fase_ii_nmf_id"]

    lda_raw: dict[int, list[tuple[int, str]]] = defaultdict(list)
    nmf_raw: dict[int, list[tuple[int, str]]] = defaultdict(list)

    for row in read_tsv(tw_path):
        eid = row["experiment_id"]
        tid = int(row["topic_id"])
        rank = int(row["rank"])
        word = row["word"]
        if eid == lda_id:
            lda_raw[tid].append((rank, word))
        elif eid == nmf_id:
            nmf_raw[tid].append((rank, word))

    lda_topics = {tid: [w for _, w in sorted(items)][:10] for tid, items in sorted(lda_raw.items())}
    nmf_topics = {tid: [w for _, w in sorted(items)][:10] for tid, items in sorted(nmf_raw.items())}
    if not lda_topics or not nmf_topics:
        raise ValueError("No se encontraron las representaciones originales de LDA T013 o NMF T002.")
    return lda_topics, nmf_topics


def ejecutar_bertopic(
    exp_cfg: dict[str, Any],
    texts: list[str],
    embeddings: np.ndarray,
    cfg_bt: dict[str, Any],
    seed: int,
    logger: logging.Logger,
):
    exp_id = exp_cfg["experiment_id"]
    min_cluster_size = int(exp_cfg["min_cluster_size"])
    min_samples = int(exp_cfg["min_samples"])

    fijar_semillas(seed)
    t0 = time.perf_counter()

    umap_cfg = cfg_bt["umap"]
    umap_model = umap.UMAP(
        n_neighbors=int(umap_cfg["n_neighbors"]),
        n_components=int(umap_cfg["n_components"]),
        min_dist=float(umap_cfg["min_dist"]),
        metric=str(umap_cfg["metric"]),
        random_state=int(umap_cfg["random_state"]),
    )
    hdbscan_cfg = cfg_bt["hdbscan"]
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=str(hdbscan_cfg["metric"]),
        cluster_selection_method=str(hdbscan_cfg["cluster_selection_method"]),
        prediction_data=bool(hdbscan_cfg["prediction_data"]),
    )
    vec_cfg = cfg_bt["vectorizer"]
    vectorizer_model = CountVectorizer(
        ngram_range=tuple(vec_cfg["ngram_range"]),
        token_pattern=str(vec_cfg["token_pattern"]),
        min_df=int(vec_cfg["min_df"]),
        stop_words=SPANISH_STOPWORDS if vec_cfg.get("use_spanish_stopwords", True) else None,
        lowercase=True,
    )
    ctfidf_cfg = cfg_bt["ctfidf"]
    ctfidf_model = ClassTfidfTransformer(
        bm25_weighting=bool(ctfidf_cfg["bm25_weighting"]),
        reduce_frequent_words=bool(ctfidf_cfg["reduce_frequent_words"]),
    )

    topic_model = BERTopic(
        language="multilingual",
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        top_n_words=int(cfg_bt["top_n_words"]),
        calculate_probabilities=True,
        verbose=False,
    )

    topics, probs = topic_model.fit_transform(texts, embeddings=embeddings)
    elapsed = round(time.perf_counter() - t0, 3)

    topic_ids_sorted = sorted(t for t in set(topics) if t != -1)
    n_outliers = sum(1 for t in topics if t == -1)
    outlier_rate = n_outliers / len(topics)

    logger.info(
        "%s completado en %.2fs | min_cluster_size=%d, min_samples=%d | temas=%d, outliers=%d (%.2f%%).",
        exp_id,
        elapsed,
        min_cluster_size,
        min_samples,
        len(topic_ids_sorted),
        n_outliers,
        100.0 * outlier_rate,
    )
    return topic_model, [int(t) for t in topics], probs, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase III · Tarea B: Modelado temático con BERTopic.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    logger = configurar_logger(FASE_III / "logs" / "modelado_tematico.log")
    t_start = time.perf_counter()
    seed = int(cfg["semilla_global"])
    fijar_semillas(seed)

    # 1. Cargar corpus y verificar correspondencia exacta con embeddings de Tarea A
    corpus_path = ROOT / cfg["rutas"]["corpus_raw"]
    corpus = read_tsv(corpus_path)
    doc_ids = [r["fragment_id"] for r in corpus]
    texts = [r["text"] for r in corpus]

    emb_path = FASE_III / "datos" / "corpus_embeddings.npy"
    ids_path = FASE_III / "datos" / "corpus_ids.tsv"
    meta_path = FASE_III / "datos" / "embeddings_metadata.json"
    if not (emb_path.exists() and ids_path.exists() and meta_path.exists()):
        raise FileNotFoundError("Faltan los embeddings de Tarea A. Ejecute primero 01_recuperacion_semantica.py.")

    cached_ids = [r["fragment_id"] for r in read_tsv(ids_path)]
    if cached_ids != doc_ids:
        raise ValueError("El orden de fragment_id en corpus_ids.tsv no coincide con literature_raw_corpus.tsv.")
    emb_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if emb_meta["corpus_sha256"] != sha256_file(corpus_path):
        raise ValueError("El SHA-256 del corpus no coincide con embeddings_metadata.json.")

    embeddings = np.load(emb_path).astype(np.float32)
    if embeddings.shape[0] != len(corpus) or not np.isfinite(embeddings).all():
        raise ValueError(f"Matriz de embeddings inválida: shape={embeddings.shape}")
    logger.info(
        "Embeddings reutilizados de Tarea A: shape=%s, checkpoint=%s.",
        embeddings.shape,
        emb_meta["checkpoint"],
    )

    # 2. Preparar tokenización y vocabulario de referencia común (300 pasajes)
    cfg_eval = cfg["evaluacion_temas"]
    docs_tokens = tokenizar_referencia(
        texts,
        pattern=str(cfg_eval["reference_token_pattern"]),
        min_len=int(cfg_eval["reference_min_token_len"]),
    )
    ref_vocab = {w for doc in docs_tokens for w in doc}
    logger.info(
        "Vocabulario de referencia común: %d tipos únicos, %d tokens totales en %d documentos.",
        len(ref_vocab),
        sum(len(d) for d in docs_tokens),
        len(docs_tokens),
    )

    # 3. Cargar representaciones originales de Fase II (LDA T013 y NMF T002) sin modificar
    lda_topics, nmf_topics = cargar_temas_fase_ii(cfg)

    # 4. Ejecutar BT01 y BT02
    cfg_bt = cfg["bertopic"]
    mod_dir = FASE_III / "resultados" / "modelado_tematico"
    comp_dir = FASE_III / "resultados" / "comparaciones"
    modelos_dir = FASE_III / "modelos"
    mod_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)
    modelos_dir.mkdir(parents=True, exist_ok=True)

    experiments_rows: list[dict[str, Any]] = []
    assignments_rows: list[dict[str, Any]] = []
    representations_rows: list[dict[str, Any]] = []
    profiles_rows: list[dict[str, Any]] = []
    rep_passages_rows: list[dict[str, Any]] = []
    word_scores_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}

    # Representaciones originales de Fase II primero (sin modificar)
    for model_label, tdict in [("LDA", lda_topics), ("NMF", nmf_topics)]:
        for tid, words in sorted(tdict.items()):
            representations_rows.append(
                {
                    "model": model_label,
                    "topic_id": tid,
                    "keywords": " | ".join(words[:10]),
                }
            )
        comp_row, diag = evaluar_modelo_tematico(
            model_label, tdict, docs_tokens, ref_vocab, outlier_rate=None, cfg_eval=cfg_eval, logger=logger
        )
        comparison_rows.append(comp_row)
        diagnostics[model_label] = diag

    # Proyección UMAP 2D fija sobre los embeddings para mapa de documentos y distancias intertemáticas
    umap_2d = umap.UMAP(
        n_neighbors=int(cfg_bt["umap"]["n_neighbors"]),
        n_components=2,
        min_dist=0.1,
        metric=str(cfg_bt["umap"]["metric"]),
        random_state=seed,
    )
    coords_2d = umap_2d.fit_transform(embeddings)

    bt_topics_by_exp: dict[str, list[int]] = {}
    bt_models_summary: dict[str, Any] = {}

    for exp_cfg in cfg_bt["experimentos"]:
        exp_id = exp_cfg["experiment_id"]
        topic_model, topics, probs, elapsed = ejecutar_bertopic(
            exp_cfg, texts, embeddings, cfg_bt, seed, logger
        )
        bt_topics_by_exp[exp_id] = topics

        experiments_rows.append(
            {
                "experiment_id": exp_id,
                "checkpoint": emb_meta["checkpoint"],
                "seed": seed,
                "n_neighbors": cfg_bt["umap"]["n_neighbors"],
                "n_components": cfg_bt["umap"]["n_components"],
                "min_cluster_size": exp_cfg["min_cluster_size"],
                "min_samples": exp_cfg["min_samples"],
            }
        )

        # Guardar modelo ligero (sin duplicar pesos del modelo de embeddings)
        save_path = modelos_dir / f"bertopic_{exp_id}"
        try:
            topic_model.save(str(save_path), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
        except Exception as exc:
            logger.warning("Guardado safetensors falló para %s (%s); intentando pickle.", exp_id, exc)
            topic_model.save(str(save_path) + ".pkl", serialization="pickle", save_embedding_model=False)

        # Asignaciones documento-tópico (incluye -1)
        for idx, (doc, tid) in enumerate(zip(corpus, topics)):
            assignments_rows.append(
                {
                    "document_id": doc["fragment_id"],
                    "model": exp_id,
                    "topic_id": tid,
                }
            )

        # Extraer palabras c-TF-IDF (excluye -1)
        bt_topics_words: dict[int, list[str]] = {}
        valid_tids = sorted(t for t in set(topics) if t != -1)

        # Calcular centroides en espacio de embeddings para ordenar pasajes representativos
        for tid in valid_tids:
            tw_pairs = topic_model.get_topic(tid) or []
            top10 = tw_pairs[:10]
            words_only = [w for w, _ in top10]
            bt_topics_words[tid] = words_only

            representations_rows.append(
                {
                    "model": exp_id,
                    "topic_id": tid,
                    "keywords": " | ".join(words_only),
                }
            )

            for rank_w, (w, sc) in enumerate(top10, 1):
                word_scores_rows.append(
                    {
                        "model": exp_id,
                        "topic_id": tid,
                        "rank": rank_w,
                        "word": w,
                        "ctfidf_score": f"{float(sc):.6f}",
                    }
                )

            # Perfil temático y pasajes representativos (ordenados por similitud al centroide del tópico)
            member_indices = [i for i, t in enumerate(topics) if t == tid]
            member_embs = embeddings[member_indices]
            centroid = member_embs.mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 0:
                centroid = centroid / c_norm
            sims_to_centroid = member_embs @ centroid

            book_counts = Counter(corpus[i]["title"] for i in member_indices)
            author_counts = Counter(corpus[i]["author"] for i in member_indices)
            top_book, top_book_n = book_counts.most_common(1)[0]
            top_author, top_author_n = author_counts.most_common(1)[0]

            profiles_rows.append(
                {
                    "model": exp_id,
                    "topic_id": tid,
                    "n_documents": len(member_indices),
                    "share_corpus": f"{len(member_indices) / len(corpus):.4f}",
                    "n_distinct_books": len(book_counts),
                    "top_book": top_book,
                    "top_book_share": f"{top_book_n / len(member_indices):.4f}",
                    "top_author": top_author,
                    "top_author_share": f"{top_author_n / len(member_indices):.4f}",
                    "keywords": " | ".join(words_only),
                }
            )

            # Top 5 pasajes más cercanos al centroide del tema
            ranked_members = sorted(
                zip(member_indices, sims_to_centroid.tolist()),
                key=lambda x: (-x[1], corpus[x[0]]["fragment_id"]),
            )[:5]
            for r_idx, (doc_idx, sim_c) in enumerate(ranked_members, 1):
                doc = corpus[doc_idx]
                prob_val = None
                if probs is not None:
                    if probs.ndim == 2 and tid < probs.shape[1]:
                        prob_val = float(probs[doc_idx, tid])
                    elif probs.ndim == 1:
                        prob_val = float(probs[doc_idx])
                rep_passages_rows.append(
                    {
                        "model": exp_id,
                        "topic_id": tid,
                        "rank": r_idx,
                        "fragment_id": doc["fragment_id"],
                        "title": doc["title"],
                        "author": doc["author"],
                        "centroid_cosine": f"{sim_c:.6f}",
                        "hdbscan_prob": "" if prob_val is None else f"{prob_val:.6f}",
                        "excerpt": " ".join(doc["text"].split())[:320],
                    }
                )

        # Perfil de outliers (-1) si existen
        outlier_indices = [i for i, t in enumerate(topics) if t == -1]
        if outlier_indices:
            ob = Counter(corpus[i]["title"] for i in outlier_indices).most_common(1)[0]
            oa = Counter(corpus[i]["author"] for i in outlier_indices).most_common(1)[0]
            profiles_rows.append(
                {
                    "model": exp_id,
                    "topic_id": -1,
                    "n_documents": len(outlier_indices),
                    "share_corpus": f"{len(outlier_indices) / len(corpus):.4f}",
                    "n_distinct_books": len({corpus[i]["title"] for i in outlier_indices}),
                    "top_book": ob[0],
                    "top_book_share": f"{ob[1] / len(outlier_indices):.4f}",
                    "top_author": oa[0],
                    "top_author_share": f"{oa[1] / len(outlier_indices):.4f}",
                    "keywords": "(outliers — excluido de métricas léxicas)",
                }
            )

        outlier_rate = len(outlier_indices) / len(corpus)
        comp_row, diag = evaluar_modelo_tematico(
            exp_id, bt_topics_words, docs_tokens, ref_vocab, outlier_rate=outlier_rate, cfg_eval=cfg_eval, logger=logger
        )
        comparison_rows.append(comp_row)
        diagnostics[exp_id] = diag

        bt_models_summary[exp_id] = {
            "min_cluster_size": exp_cfg["min_cluster_size"],
            "min_samples": exp_cfg["min_samples"],
            "elapsed_seconds": elapsed,
            "num_topics": len(valid_tids),
            "n_outliers": len(outlier_indices),
            "outlier_rate": round(outlier_rate, 6),
        }

    # Guardar coordenadas 2D de documentos con asignaciones BT01 y BT02
    coords_rows = []
    for idx, doc in enumerate(corpus):
        coords_rows.append(
            {
                "document_id": doc["fragment_id"],
                "title": doc["title"],
                "author": doc["author"],
                "umap_x": f"{float(coords_2d[idx, 0]):.6f}",
                "umap_y": f"{float(coords_2d[idx, 1]):.6f}",
                "BT01_topic": bt_topics_by_exp["BT01"][idx],
                "BT02_topic": bt_topics_by_exp["BT02"][idx],
            }
        )

    # Exportar todos los archivos requeridos y auxiliares
    write_tsv(
        mod_dir / "bertopic_experiments.tsv",
        experiments_rows,
        ["experiment_id", "checkpoint", "seed", "n_neighbors", "n_components", "min_cluster_size", "min_samples"],
    )
    write_tsv(
        mod_dir / "topic_assignments.tsv",
        assignments_rows,
        ["document_id", "model", "topic_id"],
    )
    write_tsv(
        mod_dir / "topic_representations.tsv",
        representations_rows,
        ["model", "topic_id", "keywords"],
    )
    write_tsv(
        comp_dir / "topic_comparison.tsv",
        comparison_rows,
        ["model", "num_topics", "eligible_topics", "coherence_cv", "npmi", "diversity", "outlier_rate"],
    )
    write_tsv(
        mod_dir / "topic_profiles.tsv",
        profiles_rows,
        ["model", "topic_id", "n_documents", "share_corpus", "n_distinct_books", "top_book", "top_book_share", "top_author", "top_author_share", "keywords"],
    )
    write_tsv(
        mod_dir / "representative_passages.tsv",
        rep_passages_rows,
        ["model", "topic_id", "rank", "fragment_id", "title", "author", "centroid_cosine", "hdbscan_prob", "excerpt"],
    )
    write_tsv(
        mod_dir / "topic_word_scores.tsv",
        word_scores_rows,
        ["model", "topic_id", "rank", "word", "ctfidf_score"],
    )
    write_tsv(
        mod_dir / "umap_2d_coords.tsv",
        coords_rows,
        ["document_id", "title", "author", "umap_x", "umap_y", "BT01_topic", "BT02_topic"],
    )

    import importlib.metadata
    import bertopic as bertopic_pkg
    import sklearn

    summary_payload = {
        "checkpoint": emb_meta["checkpoint"],
        "seed": seed,
        "corpus_n_docs": len(corpus),
        "reference_vocab_size": len(ref_vocab),
        "reference_token_pattern": cfg_eval["reference_token_pattern"],
        "reference_min_token_len": cfg_eval["reference_min_token_len"],
        "window_size_cv": cfg_eval["window_size_cv"],
        "window_size_npmi": cfg_eval["window_size_npmi"],
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "bertopic_runs": bt_models_summary,
        "comparison_table": comparison_rows,
        "diagnostics": diagnostics,
        "versions": {
            "python": platform.python_version(),
            "bertopic": importlib.metadata.version("bertopic"),
            "umap_learn": importlib.metadata.version("umap-learn"),
            "hdbscan": importlib.metadata.version("hdbscan"),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    (mod_dir / "bertopic_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info("=== TABLA COMPARATIVA DE MODELADO TEMÁTICO ===")
    for row in comparison_rows:
        logger.info(
            "%-6s | topics=%-2s | eligible=%-2s | C_v=%-8s | NPMI=%-8s | div=%-8s | outliers=%s",
            row["model"],
            row["num_topics"],
            row["eligible_topics"],
            row["coherence_cv"],
            row["npmi"],
            row["diversity"],
            row["outlier_rate"],
        )
    logger.info("Ejecución completada en %.2fs.", summary_payload["total_elapsed_seconds"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
