"""Fase III · Generación de visualizaciones académicas reproducibles.

Produce figuras en alta resolución (300 DPI) en fase_III/resultados/visualizaciones/:
1. comparacion_recuperacion.png — Comparativa global y por nivel de dificultad (Fase I vs Fase III).
2. delta_ndcg_por_consulta.png — Diferencia por consulta (Δ nDCG@10 y Δ P@10) entre Embeddings y Stage I best.
3. mapa_distancia_intertematica.png — Mapa de distancia intertemática (MDS/2D sobre centroides c-TF-IDF y embeddings)
   para la configuración BERTopic justificada (se omite explícitamente si hay < 2 temas).
4. barras_palabras_tema.png — Gráfico de barras de puntuaciones c-TF-IDF por tema (Top-10 palabras).
5. mapa_documentos_umap.png — Proyección UMAP 2D de los 300 pasajes literarios con asignación temática y outliers (-1).
6. comparacion_temas_metricas.png — Comparación visual de C_v, NPMI, diversidad y tasa de outliers (LDA, NMF, BT01, BT02).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import MDS

ROOT = Path(__file__).resolve().parents[2]
FASE_III = ROOT / "fase_III"
NAMES_PATH = FASE_III / "config" / "nombres_temas.json"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def configurar_estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafbfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def graficar_comparacion_recuperacion(out_dir: Path) -> None:
    avg_rows = read_tsv(FASE_III / "resultados" / "comparaciones" / "retrieval_averages.tsv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Métricas globales
    metrics = ["P_at_10", "R_at_10", "F1_at_10", "MRR", "nDCG_at_10"]
    metric_labels = ["P@10", "R@10", "F1@10", "MRR", "nDCG@10"]
    models_plot = [
        ("Stage I best (texto_1_frecuencia)", "#475569", "Fase I mejor (texto_1_frecuencia)"),
        ("Stage I baseline a-priori (texto_1_tfidf)", "#94a3b8", "Fase I ref. (texto_1_tfidf)"),
        ("Embeddings (multilingual-e5-small)", "#1d4ed8", "Fase III (multilingual-e5-small)"),
    ]

    ax = axes[0]
    x = np.arange(len(metrics))
    width = 0.25
    for idx, (mkey, color, label) in enumerate(models_plot):
        row = next(r for r in avg_rows if r["scope"] == "ALL" and r["model"] == mkey)
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=label, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, min(1.05, max(float(r["MRR"]) for r in avg_rows if r["scope"] == "ALL" and not r["model"].startswith("Delta")) + 0.18))
    ax.set_ylabel("Puntuación media (15 consultas)")
    ax.set_title("A. Desempeño global en el benchmark congelado")
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: nDCG@10 por nivel de dificultad
    ax2 = axes[1]
    scopes = [("1_facil", "Nivel 1\n(Fácil)"), ("2_media", "Nivel 2\n(Media)"), ("3_dificil", "Nivel 3\n(Difícil)")]
    x2 = np.arange(len(scopes))
    for idx, (mkey, color, label) in enumerate(models_plot):
        vals = [
            float(next(r for r in avg_rows if r["scope"] == sc and r["model"] == mkey)["nDCG_at_10"])
            for sc, _ in scopes
        ]
        bars = ax2.bar(x2 + (idx - 1) * width, vals, width, label=label, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in scopes])
    max_ndcg = max(
        float(r["nDCG_at_10"])
        for r in avg_rows
        if r["scope"] in {"1_facil", "2_media", "3_dificil"} and not r["model"].startswith("Delta")
    )
    ax2.set_ylim(0, min(1.05, max_ndcg + 0.16))
    ax2.set_ylabel("nDCG@10 medio (5 consultas/nivel)")
    ax2.set_title("B. nDCG@10 por nivel de dificultad")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle("Recuperación de pasajes literarios: Fase I (léxica) vs. Fase III (semántica)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "comparacion_recuperacion.png", dpi=300)
    plt.close(fig)


def graficar_delta_por_consulta(out_dir: Path) -> None:
    err = json.loads((FASE_III / "resultados" / "recuperacion_semantica" / "error_analysis.json").read_text(encoding="utf-8"))
    per_q = err["per_query"]

    qids = [f"{x['query_id']} (N{x['difficulty_level']})" for x in per_q]
    deltas_ndcg = [float(x["delta_nDCG_at_10"]) for x in per_q]
    s1_vals = [float(x["stage_i_best"]["nDCG_at_10"]) for x in per_q]
    em_vals = [float(x["embeddings"]["nDCG_at_10"]) for x in per_q]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    y = np.arange(len(qids))

    # Panel A: nDCG@10 por consulta lado a lado
    ax = axes[0]
    h = 0.36
    ax.barh(y + h / 2, s1_vals, height=h, color="#64748b", label="Stage I best (texto_1_frecuencia)")
    ax.barh(y - h / 2, em_vals, height=h, color="#1d4ed8", label="Embeddings (multilingual-e5-small)")
    ax.set_yticks(y)
    ax.set_yticklabels(qids)
    ax.invert_yaxis()
    ax.set_xlabel("nDCG@10")
    ax.set_xlim(0, min(1.05, max(s1_vals + em_vals) + 0.12))
    ax.set_title("A. nDCG@10 por consulta (Fase I vs. Fase III)")
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel B: Delta nDCG@10 (Embeddings - Stage I best)
    ax2 = axes[1]
    colors = ["#15803d" if d > 1e-6 else ("#b91c1c" if d < -1e-6 else "#64748b") for d in deltas_ndcg]
    bars = ax2.barh(y, deltas_ndcg, color=colors, edgecolor="white")
    ax2.axvline(0, color="#0f172a", linewidth=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(qids)
    ax2.invert_yaxis()
    lim = max(0.15, max(abs(d) for d in deltas_ndcg) + 0.12)
    ax2.set_xlim(-lim, lim)
    for b, d in zip(bars, deltas_ndcg):
        ha = "left" if d >= 0 else "right"
        offset = 0.012 if d >= 0 else -0.012
        ax2.text(d + offset, b.get_y() + b.get_height() / 2, f"{d:+.3f}", va="center", ha=ha, fontsize=8.2)
    ax2.set_xlabel("Δ nDCG@10 (Embeddings − Stage I best)")
    ax2.set_title("B. Ganancia o pérdida por consulta (nDCG@10)")

    fig.tight_layout()
    fig.savefig(out_dir / "delta_ndcg_por_consulta.png", dpi=300)
    plt.close(fig)


def graficar_barras_palabras_tema(out_dir: Path, bt_model: str, topic_names: dict[str, str]) -> None:
    ws_rows = [r for r in read_tsv(FASE_III / "resultados" / "modelado_tematico" / "topic_word_scores.tsv") if r["model"] == bt_model]
    by_topic: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for r in ws_rows:
        by_topic[int(r["topic_id"])].append((r["word"], float(r["ctfidf_score"])))

    tids = sorted(by_topic.keys())
    if not tids:
        print(f"AVISO: {bt_model} no generó temas; se omite gráfico de barras.")
        return

    n = len(tids)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), dpi=300)
    axes_flat = np.atleast_1d(axes).ravel()
    palette = plt.cm.tab10(np.linspace(0, 1, max(10, n)))

    for idx, tid in enumerate(tids):
        ax = axes_flat[idx]
        items = by_topic[tid][:10]
        words = [w for w, _ in items][::-1]
        scores = [s for _, s in items][::-1]
        ax.barh(words, scores, color=palette[idx % len(palette)], alpha=0.88, edgecolor="white")
        short_name = topic_names.get(str(tid), f"Tema {tid}")
        if len(short_name) > 34:
            short_name = short_name[:31] + "..."
        ax.set_title(f"Tema {tid}: {short_name}", fontsize=10.5)
        ax.set_xlabel("Peso c-TF-IDF", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=9)

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(f"Palabras representativas por tema (c-TF-IDF) — BERTopic {bt_model}", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_dir / f"barras_palabras_tema_{bt_model}.png", dpi=300)
    plt.close(fig)


def graficar_mapa_intertematico(out_dir: Path, bt_model: str, topic_names: dict[str, str]) -> bool:
    profiles = [
        r for r in read_tsv(FASE_III / "resultados" / "modelado_tematico" / "topic_profiles.tsv")
        if r["model"] == bt_model and int(r["topic_id"]) != -1
    ]
    if len(profiles) < 2:
        print(f"AVISO: {bt_model} tiene menos de 2 temas ({len(profiles)}); se omite mapa de distancia intertemática.")
        return False

    embs = np.load(FASE_III / "datos" / "corpus_embeddings.npy")
    ids = [r["fragment_id"] for r in read_tsv(FASE_III / "datos" / "corpus_ids.tsv")]
    assign = {
        r["document_id"]: int(r["topic_id"])
        for r in read_tsv(FASE_III / "resultados" / "modelado_tematico" / "topic_assignments.tsv")
        if r["model"] == bt_model
    }

    tids = sorted(int(r["topic_id"]) for r in profiles)
    counts = {int(r["topic_id"]): int(r["n_documents"]) for r in profiles}
    centroids = []
    for tid in tids:
        idxs = [i for i, did in enumerate(ids) if assign.get(did) == tid]
        c = embs[idxs].mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-12)
        centroids.append(c)
    centroids_arr = np.vstack(centroids)

    # Distancia coseno entre centroides temáticos + proyección MDS 2D determinista
    cos_sim = np.clip(centroids_arr @ centroids_arr.T, -1.0, 1.0)
    dist_mat = np.maximum(0.0, 1.0 - cos_sim)
    np.fill_diagonal(dist_mat, 0.0)

    if len(tids) == 2:
        d = float(dist_mat[0, 1]) / 2.0
        coords = np.array([[-d, 0.0], [d, 0.0]])
    else:
        mds = MDS(n_components=2, metric_mds=True, metric="precomputed", init="classical_mds", random_state=42)
        coords = mds.fit_transform(dist_mat)

    fig, ax = plt.subplots(figsize=(11.2, 6.0), dpi=300)
    palette = plt.cm.tab10(np.linspace(0, 1, max(10, len(tids))))
    max_n = max(counts.values())
    sizes = [420 + (counts[tid] / max_n) * 2600 for tid in tids]

    ax.axhline(0, color="#94a3b8", linewidth=0.9, linestyle=":")
    ax.axvline(0, color="#94a3b8", linewidth=0.9, linestyle=":")

    for idx, tid in enumerate(tids):
        x, y = coords[idx, 0], coords[idx, 1]
        color = palette[idx % len(palette)]
        tname = topic_names.get(str(tid), f"Tema {tid}")
        ax.scatter(
            x,
            y,
            s=sizes[idx],
            color=color,
            alpha=0.72,
            edgecolors="#0f172a",
            linewidths=1.4,
            zorder=3,
            label=f"T{tid} (n={counts[tid]}): {tname}",
        )
        ax.text(
            x,
            y,
            f"T{tid}\n(n={counts[tid]})",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72),
        )

    span_x = max(float(coords[:, 0].max() - coords[:, 0].min()), 1e-4)
    span_y = max(float(coords[:, 1].max() - coords[:, 1].min()), 1e-4)
    ax.set_xlim(coords[:, 0].min() - span_x * 0.28, coords[:, 0].max() + span_x * 0.28)
    ax.set_ylim(coords[:, 1].min() - span_y * 0.28, coords[:, 1].max() + span_y * 0.28)
    ax.set_xlabel("Dimensión MDS 1 (distancia coseno entre centroides semánticos)")
    ax.set_ylabel("Dimensión MDS 2")
    ax.set_title(f"Mapa de distancia intertemática — BERTopic {bt_model}", fontsize=12.5, fontweight="bold")
    leg = ax.legend(
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        fontsize=8.2,
        frameon=True,
        title="Temas descubiertos (tamaño ∝ n pasajes)",
        title_fontsize=8.8,
        markerscale=0.35,
    )
    for handle in leg.legend_handles:
        handle.set_sizes([80.0])
    fig.tight_layout()
    fig.savefig(out_dir / f"mapa_distancia_intertematica_{bt_model}.png", dpi=300)
    plt.close(fig)
    return True


def graficar_umap_documentos(out_dir: Path, bt_model: str, topic_names: dict[str, str]) -> None:
    rows = read_tsv(FASE_III / "resultados" / "modelado_tematico" / "umap_2d_coords.tsv")
    col = f"{bt_model}_topic"
    xs = np.array([float(r["umap_x"]) for r in rows])
    ys = np.array([float(r["umap_y"]) for r in rows])
    ts = np.array([int(r[col]) for r in rows])

    fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=300)
    # Outliers primero en gris claro
    out_mask = ts == -1
    if out_mask.any():
        ax.scatter(xs[out_mask], ys[out_mask], s=28, color="#cbd5e1", alpha=0.75, label=f"Outliers (-1, n={out_mask.sum()})", edgecolors="#64748b", linewidths=0.4)

    valid_tids = sorted(t for t in set(ts.tolist()) if t != -1)
    palette = plt.cm.tab10(np.linspace(0, 1, max(10, len(valid_tids))))
    for idx, tid in enumerate(valid_tids):
        m = ts == tid
        tname = topic_names.get(str(tid), f"Tema {tid}")
        if len(tname) > 28:
            tname = tname[:25] + "..."
        ax.scatter(xs[m], ys[m], s=42, color=palette[idx % len(palette)], alpha=0.88, edgecolors="white", linewidths=0.4, label=f"T{tid}: {tname} (n={m.sum()})")

    ax.set_xlabel("UMAP-1 (métrica coseno sobre embeddings multilingual-e5-small)")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"Distribución semántica de los 300 pasajes literarios — {bt_model}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"mapa_documentos_umap_{bt_model}.png", dpi=300)
    plt.close(fig)


def graficar_comparacion_temas(out_dir: Path) -> None:
    rows = read_tsv(FASE_III / "resultados" / "comparaciones" / "topic_comparison.tsv")
    models = [r["model"] for r in rows]

    def parse_val(s: str) -> float:
        return np.nan if s == "N/A" else float(s)

    cv = [parse_val(r["coherence_cv"]) for r in rows]
    npmi = [parse_val(r["npmi"]) for r in rows]
    div = [parse_val(r["diversity"]) for r in rows]
    out_r = [parse_val(r["outlier_rate"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300)
    colors = ["#64748b", "#94a3b8", "#1d4ed8", "#0284c7"]

    panels = [
        (axes[0], cv, "Coherencia $C_v$ (elegibles)", (0, 1.0)),
        (axes[1], npmi, "Coherencia NPMI (elegibles)", (-0.35, 0.55)),
        (axes[2], div, "Diversidad temática (elegibles)", (0, 1.12)),
    ]

    for ax, vals, title, ylim in panels:
        x = np.arange(len(models))
        plot_vals = [0.0 if np.isnan(v) else v for v in vals]
        bars = ax.bar(x, plot_vals, color=colors[: len(models)], edgecolor="white", width=0.58)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            if np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, 0.03, "N/A\n(0 eleg.)", ha="center", va="bottom", fontsize=8.5, color="#b91c1c", fontweight="bold")
            else:
                va = "bottom" if v >= 0 else "top"
                offset = 0.02 if v >= 0 else -0.02
                ax.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:.3f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
        if ylim[0] < 0:
            ax.axhline(0, color="#0f172a", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(*ylim)
        ax.set_title(title)

    fig.suptitle("Comparación de modelado temático: Fase II (LDA T013, NMF T002) vs. Fase III (BERTopic BT01, BT02)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "comparacion_temas_metricas.png", dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera visualizaciones reproducibles de Fase III.")
    parser.add_argument("--modelo-bt", choices=["BT01", "BT02"], default="BT01", help="Configuración BERTopic seleccionada para las figuras detalladas.")
    args = parser.parse_args()

    configurar_estilo()
    out_dir = FASE_III / "resultados" / "visualizaciones"
    out_dir.mkdir(parents=True, exist_ok=True)

    names_all = json.loads(NAMES_PATH.read_text(encoding="utf-8")) if NAMES_PATH.exists() else {}
    topic_names = names_all.get(args.modelo_bt, {})

    graficar_comparacion_recuperacion(out_dir)
    graficar_delta_por_consulta(out_dir)
    graficar_barras_palabras_tema(out_dir, args.modelo_bt, topic_names)
    graficar_mapa_intertematico(out_dir, args.modelo_bt, topic_names)
    graficar_umap_documentos(out_dir, args.modelo_bt, topic_names)
    graficar_comparacion_temas(out_dir)
    print(f"Visualizaciones generadas correctamente en: {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
