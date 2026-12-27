"""Conversie EEG brut (EDF) → atributele setului BRMH (AB = putere absolută, COH = coerență),
după rețeta din Park et al. (2021): 19 canale 10–20, 128 Hz, epoci de 2 s (256 de puncte),
fereastră cosinus, rezoluție 0,5 Hz; coerența din spectre încrucișate cu pas de 64 de puncte (75% suprapunere)."""
import numpy as np, pandas as pd, mne, re
from scipy.signal import resample_poly
mne.set_log_level("ERROR")

ELECTROZI = ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4",
             "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
BENZI_HZ = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 25), "highbeta": (25, 30), "gamma": (30, 40)}
FS, NFFT, PAS_COH = 128, 256, 64
PRAG_PP_UV = 150.0      # epocă respinsă dacă un canal depășește 150 µV vârf-la-vârf
NUME_ALTERNATIVE = {"FP1": ["Fp1", "FP1"], "FP2": ["Fp2", "FP2"], "T3": ["T3", "T7"], "T4": ["T4", "T8"],
                    "T5": ["T5", "P7"], "T6": ["T6", "P8"]}


def citeste(cale):
    '''EDF → matrice 19 × timp, în µV, ordinea electrozilor din BRMH, la 128 Hz, filtrată 0,5–45 Hz.'''
    r = mne.io.read_raw_edf(cale, preload=True)
    canale = {re.sub(r"^EEG\s*|[-\s]?(LE|REF|Ref|A1|A2|M1|M2)$", "", c).strip(): c for c in r.ch_names}
    alese = []
    for e in ELECTROZI:
        for n in NUME_ALTERNATIVE.get(e, [e]):
            gasit = next((orig for curat, orig in canale.items() if curat.upper() == n.upper()), None)
            if gasit:
                alese.append(gasit); break
        else:
            raise ValueError(f"{cale}: lipsește electrodul {e}; canale: {r.ch_names}")
    r.pick(alese)
    r.filter(0.5, 45.0, fir_design="firwin")
    x = r.get_data() * 1e6                                    # V → µV
    fs0 = int(round(r.info["sfreq"]))
    g = np.gcd(fs0, FS)
    return resample_poly(x, FS // g, fs0 // g, axis=1)


def epoci_curate(x):
    '''Epoci de 2 s, fără suprapunere; respinge epocile cu amplitudini extreme sau plate.'''
    n = x.shape[1] // NFFT
    ep = x[:, :n * NFFT].reshape(x.shape[0], n, NFFT).transpose(1, 0, 2)     # epoci × canale × timp
    pp = ep.max(axis=2) - ep.min(axis=2)
    bune = (pp.max(axis=1) < PRAG_PP_UV) & (pp.min(axis=1) > 0.5)
    # plus: epoci cu varianță atipică pentru acel subiect (|z| > 3 pe log-varianță medie)
    lv = np.log(ep.var(axis=2).mean(axis=1))
    z = (lv - np.median(lv)) / (1.4826 * np.median(np.abs(lv - np.median(lv))) + 1e-12)
    bune &= np.abs(z) < 3
    return bune, n


def atribute(x):
    '''Întoarce (dicționar AB pe bandă × electrod, dicționar COH pe bandă × pereche, info calitate).'''
    bune, n = epoci_curate(x)
    w = np.hanning(NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / FS)                               # pas 0,5 Hz
    # Puterea: FFT pe epocile curate, densitate în µV²/Hz, mediată pe epoci
    ep = x[:, :n * NFFT].reshape(x.shape[0], n, NFFT).transpose(1, 0, 2)[bune]
    ep = ep - ep.mean(axis=2, keepdims=True)
    X = np.fft.rfft(ep * w, axis=2)
    psd = (np.abs(X) ** 2).mean(axis=0) / (FS * (w ** 2).sum())
    psd[:, 1:-1] *= 2
    # Coerența: ferestre de 256 de puncte cu pas de 64, doar în interiorul epocilor curate consecutive
    segmente, start = [], None
    for i, b in enumerate(list(bune) + [False]):
        if b and start is None: start = i
        if not b and start is not None: segmente.append((start, i)); start = None
    ferestre = []
    for a, b in segmente:
        seg = x[:, a * NFFT:b * NFFT]
        for s in range(0, seg.shape[1] - NFFT + 1, PAS_COH):
            ferestre.append(seg[:, s:s + NFFT])
    F = np.fft.rfft((np.stack(ferestre) - np.stack(ferestre).mean(axis=2, keepdims=True)) * w, axis=2)
    S = np.einsum("wif,wjf->ijf", F, F.conj()) / len(ferestre)       # spectre încrucișate 19 × 19 × frecvențe
    ab, coh = {}, {}
    for banda, (lo, hi) in BENZI_HZ.items():
        m = (f >= lo) & (f < hi)
        putere = psd[:, m].sum(axis=1) * (f[1] - f[0])               # µV² în bandă
        for k, e in enumerate(ELECTROZI):
            ab[(banda, e)] = putere[k]
        Sb = S[:, :, m]
        num = np.abs(Sb) ** 2
        den = np.real(np.einsum("iif->if", Sb))[:, None, :] * np.real(np.einsum("jjf->jf", Sb))[None, :, :]
        c = np.sqrt((num / den).mean(axis=2)) * 100                    # |coerența| în procente — aceeași scară ca BRMH
        for i in range(19):
            for j in range(i + 1, 19):
                coh[(banda, ELECTROZI[i], ELECTROZI[j])] = coh[(banda, ELECTROZI[j], ELECTROZI[i])] = c[i, j]
    info = {"epoci totale": int(n), "epoci curate": int(bune.sum()), "secunde curate": int(bune.sum() * 2),
            "ferestre coerență": len(ferestre)}
    return ab, coh, info


def ca_brmh(ab, coh, coloane_ab, coloane_coh):
    '''Așază valorile în exact coloanele din CSV-ul BRMH (ex. AB.C.alpha.j.Cz, COH.A.delta.a.FP1.b.FP2).'''
    rand = {}
    for c in coloane_ab:
        p = c.split(".")
        rand[c] = ab[(p[2], p[4])]
    for c in coloane_coh:
        p = c.split(".")
        rand[c] = coh[(p[2], p[4], p[6])]
    return rand
