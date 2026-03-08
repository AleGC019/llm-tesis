"""
analizar_glosses.py
Analiza WLASL_v0.3.json para encontrar glosses con mas URLs directas.
"""

import json
import urllib.request
from collections import Counter

WLASL_GITHUB_JSON = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)

YT_DOMAINS = ("youtube.com", "youtu.be", "vimeo.com")


def is_direct(url: str) -> bool:
    lower = url.lower()
    return not any(d in lower for d in YT_DOMAINS)


def main():
    print("Descargando WLASL_v0.3.json ...")
    req = urllib.request.Request(
        WLASL_GITHUB_JSON,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    print(f"Total glosses en WLASL: {len(data)}\n")

    results = []
    for entry in data:
        gloss = entry.get("gloss", "")
        instances = entry.get("instances", [])
        direct = sum(1 for i in instances if is_direct(i.get("url", "")))
        youtube = len(instances) - direct
        results.append((gloss, direct, youtube, len(instances)))

    # Ordenar por numero de URLs directas
    results.sort(key=lambda x: x[1], reverse=True)

    print(f"{'#':>3}  {'Gloss':<25} {'Directas':>8} {'YouTube':>8} {'Total':>6}")
    print("-" * 60)
    for i, (gloss, direct, yt, total) in enumerate(results[:30], 1):
        print(f"{i:3d}  {gloss:<25} {direct:8d} {yt:8d} {total:6d}")

    print(f"\n--- Resumen ---")
    all_direct = sum(r[1] for r in results)
    all_total = sum(r[3] for r in results)
    print(f"URLs directas totales: {all_direct}")
    print(f"URLs totales: {all_total}")
    print(f"Glosses con 10+ directas: {sum(1 for r in results if r[1] >= 10)}")
    print(f"Glosses con 5+ directas: {sum(1 for r in results if r[1] >= 5)}")


if __name__ == "__main__":
    main()
