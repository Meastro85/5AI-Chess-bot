# Spec: eindspel (evaluatie, overgang vanuit het middenspel, tablebases)

Bron: `fase_overgangen_plan.md` (stap 2, 3 en 4).

## 1. Fasewaarde en overgang middenspel -> eindspel
- Fasewaarde zoals Stockfish: niet-pionmateriaal met gewichten paard/loper 1, toren 2, dame 4, startwaarde 24. `phase_value = som / 24` (0 = kale koningen, 1 = alle stukken).
- Eindspel in: `phase_value <= ENDGAME_ENTER` (start 0,33), of geen dames en `phase_value <= 0,45`.
- Terug naar middenspel pas bij `phase_value >= ENDGAME_EXIT` (0,40): hysterese tegen flikkeren door promoties of schijnbare ruilen. Bij een echte promotie naar dame mag de fase terug.
- Fase uit het bord afleiden (UCI is stateloos).

## 2. Zachte overdracht
In de overgangszone (2 zetten): zelfde zoeker, maar de evaluatie wordt ingeblend:
`eval = (1-p) * eval_middenspel + p * eval_eindspel`, met p = 1 - phase_value, genormaliseerd binnen de zone.

## 3. Eindspel-evaluatie
Materiaal + koning centraliseren + vrijpionnen (afstand tot promotie) + toren achter de vrijpion. Dieper zoeken dan in het middenspel (minder zetten per stelling).

## 4. Geen tablebases
Dit project gebruikt geen externe bibliotheken of tablebases (geen Syzygy). Eindspelkennis zit in eigen herkenners en eigen mini-tabellen: zie `02_eindspel_heuristiek.md`.

## 5. Tests
- Hysterese: fasewaarde rond 0,33 tot 0,40 flipt niet bij elke zet.
- Bekende eindspelen: Lucena, Philidor, oppositie in pionneneindspelen.
- Kalibratie van `ENDGAME_ENTER/EXIT` met `calibrate_phase.py` op gescheiden partijen.
