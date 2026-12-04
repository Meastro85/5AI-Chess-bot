# Spec: middenspel (zoeker, evaluatie, overgang vanuit de opening)

Bron: `fase_overgangen_plan.md` (stap 1, 3 en 4). Opening -> middenspel staat uitgewerkt in `../opening/02_einde_opening_tests_kalibratie.md`.

## 1. Veiligheid in alle fases
- `ChessAgent.calculate_move`: eerst `SafetyFilter.filter(board)`, daarna pas de fase-agent op de overgebleven zetten.
- Is niets veilig (alles verliest): kies de zet met de hoogste `scores()`-waarde, niet willekeurig.
- Mat-in-1 voor de eigen kant altijd spelen.
- In het middenspel is de filter niet gretig: alleen zetten die materiaal weggeven vallen weg (anders blijft 15.Qxb7?? Qf2+ over).

## 2. Zoekmodule `search/alphabeta.py` (gedeeld met het eindspel)
- Negamax met alpha-beta, iteratieve verdieping met tijdslimiet (`time_limit_move` strikt respecteren).
- Zetordening: MVV-LVA, killer moves, SEE.
- Quiescence-search over captures met SEE >= 0 en schaakopheffingen (hergebruik `see.py`).
- Optioneel later: transpositietabel.

## 3. Middenspel-evaluatie
Materiaal + piece-square-tabellen + koningsveiligheid (schild, open lijnen) + mobiliteit. Later te vervangen door een klein netwerk (768 invoerwaarden, vanuit de speler aan zet).

## 4. Overgangszone na de opening
- De eerste 4 plies (2 zetten) na de opening: de policy stelt top-5 voor, de zoeker beslist ("policy stelt voor, zoeker beslist").
- Dit voorkomt een stijlbreuk in het kwetsbaarste moment.

## 5. Tests
- FEN-regressies uit de verloren partij: geen 8.Nxd5, geen 9.Qxd5 als de dame verloren gaat, geen 10.Ng5 na 9...Nxd5.
- Mat-in-1 gespeeld en ontweken in beide richtingen.
- Zoeker vindt bekende tactieken (enkele EPD-puzzels: mat-in-2, vork, pen).
