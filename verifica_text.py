"""Verificare pentru autor (nu face parte din analiză): caută în celulele Markdown ale caietelor
numere care arată a rezultate scrise de mână (zecimale, procente). Rezultatele trebuie să vină din
variabile, prin celulele care apelează scrie(f"..."), ca să rămână la zi dacă se schimbă ceva.

Rulare:  python verifica_text.py
"""
import json, glob, re

TIPAR = re.compile(r"(?<![\w.])\d+[,.]\d{2,}(?![\w])|\d+(?:[,.]\d+)?\s?%")
# Rânduri care conțin constante sau citate din literatură, nu rezultate ale proiectului
IGNORA = ("http", "Laboratorul", "articolul susține", "|r| >", "capcană statistică", "| 0,143 |", "| 0,500 |", "scalată robust", "puși deoparte")

def verifica():
    total = 0
    for fisier in sorted(glob.glob("[0-9][0-9]_*.ipynb")):
        nb = json.load(open(fisier, encoding="utf-8"))
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "markdown":
                continue
            for linie in "".join(c["source"]).splitlines():
                gasite = [m for m in TIPAR.findall(linie) if not any(x in linie for x in IGNORA)]
                if gasite:
                    total += 1
                    print(f"{fisier}  celula {i}: {', '.join(gasite)}   ←  {linie.strip()[:110]}")
    print(f"\n{total} rânduri de verificat." if total else "Nicio cifră scrisă de mână în Markdown.")

if __name__ == "__main__":
    verifica()
