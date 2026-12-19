# Spec 20: Wit-profiel "klassiek" tegen Caro-Kann, Najdorf en KID, en fase 2 voor Frans, Siciliaans, Engels en c3

Bouwt voort op spec 19 (fase-2-mechaniek: `PLANS`, `_plan_flags`, `_plan_score`, `PLAN_UNTIL_PLY`, triggers per familie) en op `02_fase_einde_tests_kalibratie.md`. Zelfde ontwerp: doelen en straffen met gewichten in `config.py` (beginwaarden, prior), de SafetyFilter draait altijd eerst, geen openingsboek, alles uit het bord afgeleid.

## 1. Aanleiding en meting

Spec 19 liet twee punten open: (a) Frans, Siciliaans, Engels en c3 hebben geen fase 2, (b) als wit tegen Caro-Kann, Najdorf of KID speelt, eindigt de opening vroeg. Meting met 10 extra hoofdlijnen uit MCO-15 (bijlage B), `opening_end` per halfzet, kleur = aan zet, zijde van de eigenaar:

| Lijn (eigenaar) | Einde (zet, trigger) |
|---|---|
| Alapin kolom 1 (wit) | 4 (D) |
| Open Siciliaans 6.Be2 (wit) | 4 (F) |
| Najdorf Engelse aanval 6.Be3 (wit) | 4 (F) |
| Caro-Kann klassiek 4.Nxe4 (wit) | 4 (F) |
| KID klassiek 5.Nf3 (wit) | 5 (G) |
| Frans Winawer (zwart) | 5 (D) |
| Frans klassiek 4.Bg5 (wit) | 6 (D) |
| Frans Advance (wit) | 7 (F) |
| Engels Vier Paarden 4.g3 (wit) | 7 (D) |
| Engels gesloten 2...Nc6 3.g3 (wit) | 9 (geen einde in de lijn) |

Oorzaak van (b), per positie bekeken met `_kind(board, WHITE)`:
- Najdorf: na 1.e4 c5 2.Nf3 claimt `c3` (zwart heeft c5). Na 3.d4 cxd4 4.Nxd4 is de witte c-pion nog op c2, `c3` is niet meer zinvol, wit heeft geen profiel meer en F (centrumruil) beëindigt de opening. Later claimt `italian` zonder reden (zet 7).
- Caro-Kann: 3.Nc3 dxe4 4.Nxe4: `london` claimt (witte pion d4, geen e-pion, zwarte c6/d-pion weg). Het familie-slot (`family` blijft staan) laat F gelden.
- KID: `london` claimt na 2.c4 omdat Londen niet op c4 gecontroleerd wordt; na 4.e4 heeft wit geen profiel en G (e4-pion tegen KID) gaat af.
- Frans klassiek: `london` claimt na 6.Bxe7 en D beëindigt.

Het is dus het familie-slot plus het ontbreken van een wit profiel voor structuren waar wit e4 en d4 bezet (de "open-spel-structuur"), niet de zetten zelf.

## 2. Fixes in de detectie (eerst, met tests)

1. `_london` alleen als wit geen pion op e4 heeft én (een loper op f4, g3 of h2 staat, of ply <= 4 en wit d4 zonder c4 heeft). Anders claimt Londen na een willekeurige d4.
2. `_c3` alleen zolang wit een pion op c3 of c2 heeft én zwart nog een pion op c5 heeft of de c-pion pas geruild is op d4 met c3 gespeeld. Na 2.Nf3 ... 3.d4 cxd4 4.Nxd4 (c-pion nog c2) is `c3` niet actief.
3. `_italian` alleen met een zwarte pion op e5 (of e6 met witte loper c4) én witte f3-paard; na `Nb3` tegen een Najdorf mag Italiaans niet claimen.
4. Het familie-slot: de familie wordt niet gezet door een profiel dat in dezelfde stelling door een ander wit profiel overtroffen wordt. Concreet: `family` wordt pas bepaald als `_profile_done` of ply >= 4 voor het geclaimde profiel (anders blijft `family=None` en geldt alleen trigger A, B, C).

## 3. Nieuw wit profiel `classic` (open-spel-structuur)

Activering: wit heeft een pion op e4, en (wit heeft ook een pion op d4 of een paard op d4/b3 na ...cxd4 of er is een zwarte pion op c6, e6 of g6), en geen van de profielen english, italian, c3, catalan, london is actief. Orde in `_kind`: classic komt als laatste.

Toestanden (`_classic_state`, weegt de doelen):
- `open_sicilian`: zwart heeft de c-pion niet meer (geruild op d4) en wit heeft een paard op d4 of b3.
- `caro`: zwart pion op c6 en geen zwarte e-pion.
- `french`: zwart pion op e6 en d5.
- `kid`: zwart pion op g6 en loper g7 (of paard f6 met pion g6), wit pion c4 en e4.

Basisdoelen (gemeenschappelijk, gewichten in `CLASSIC_GOALS`): paard c3 +1,0; paard f3 (of b3/d4 in open_sicilian) +1,0; loper e2, e3, d3 of g5 +1,0; rokade +1,0; geen dubbele zet van hetzelfde stuk in ply <= 12 (straf -0,5).

Fase 2 (`CLASSIC_PLANS`, som <= 3,0, elk <= 1,5, tot ply 20, pas na `_profile_done`):
- `open_sicilian`: `be3_f3_qd2` (loper e3, pion f3 of f4, dame d2) +1,5 (Engelse aanval, 6.Be3 e5 7.Nb3 Be6 8.f3 en lange rokade); `castle_long_after_qd2` +0,5; `be2_e5_plan` (loper e2 én witte pion f4, ply <= 14) +0,5.
- `caro`: `ng3_h4` (paard g3, pion h4 of Bf4) +1,0; `qd3_trade` (loper d3 en dame d3 of e2) +0,5; `long_castle` +0,5.
- `kid`: `e4_d4_center_hold` (pionnen c4, d4, e4 alle drie nog aanwezig na rokade) +1,0; `ne1_or_d5_gain` (witte pion d5 met zwarte pion e5, of paard e1) +1,0; `be3_qd2` +0,5.
- `french`: `bg5_e5` (loper g5 en pion e5, of pion e5 met f4 en dame d2) +1,0; `f4_qd2` +0,5.

Bron: MCO-15 Najdorf 6.Be3 (kol. 1-6, blz. 263 vlg.), Caro-Kann 4.Nxe4 (kol. 1-12), KID Klassiek 6.Be2 e5 7.0-0 Nc6 8.d5 Ne7 9.Ne1 (kol. 1-6), Frans Classical 4.Bg5 Be7 5.e5 Nfd7 6.Bxe7 Qxe7 met f4 en Qd2.

Opmerking: dit is een raamwerk op basis van structuur, geen opening per opening. De bot krijgt geen concrete zetten; ze blijft ze uit het bord afleiden.

## 4. Fase 2 voor Frans, Siciliaans, Engels en c3

Mechaniek zoals spec 19 punt 5. De kinds in `config.PLANS` zijn `french_black`, `sicilian_black`, `english` en `c3`.

**Frans (zwart)** `french_black`
- `qb6_nc6_pressure`: zwarte pion c5, paard c6, dame op b6 of c7 in de structuur wit e5 en d4: +1,0 (Advance 3.e5 c5 4.c3 Nc6 5.Nf3 Qb6, kol. 1-6).
- `ne7_nf5`: zwart paard e7 of f5 terwijl wit pion op e5 staat: +1,0.
- `bxc3_qc7`: Winawer: zwarte loper heeft op c3 geruild en dame c7 of paard e7: +1,0 (3...Bb4 4.e5 c5 5.a3 Bxc3+ 6.bxc3 Ne7).
- `bd7_nbc6`: loper d7 en paard c6 uit: +0,5.

**Siciliaans (zwart)** `sicilian_black`
- `nbd7_qc7`: paard d7 en dame c7: +1,0 (Najdorf-opstelling na 6.Be3/6.Bg5).
- `be6_with_e5`: loper e6 met pion e5 en a6: +0,5.
- `b5_a6`: pion b5 met pion a6 (Najdorf, damevleugelexpansie) en rokade gedaan: +1,0.
- `rook_c8`: toren c8 of b8: +0,5.

**Engels (wit)** `english`
- `rb1_b4`: toren b1 én witte pion b4 (a3 al gespeeld): +1,0 (Gesloten Engels, 2...Nc6 3.g3 g6 4.Bg2 Bg7 5.d3 d6, kol. 19-25).
- `nd5_outpost`: wit paard op d5 niet aangevallen door een zwarte pion: +1,0 (Vier Paarden, 4.g3 Bb4 5.Nd5).
- `d3_with_g3`: wit pion d3 terwijl Bg2 en Nf3 staan: +0,5.
- `a3_prophylaxis`: witte pion a3 in ply 8..16: +0,5.

**c3-systeem (wit)** `c3`
- `d4_recaptured`: wit pion d4 aanwezig, c-pion geruild (cxd4 gespeeld en met pion of paard hernomen): +1,0 (Alapin 2...Nf6 3.e5 Nd5 4.d4 cxd4 5.Nf3).
- `bishop_b3_d3`: loper b3 of d3: +0,5.
- `nc3_or_na3`: tweede paard actief (c3 of a3): +0,5.
- `h3`: pion h3 voor rokade: +0,5.

Elke fase-2-som per profiel <= 3,0, elk <= 1,5.

## 5. Triggers

`config.py`: `F_MIN_CENTER_PAWNS`, `TENSION_LENIENT_FAMILIES` en `EXTRA_PLIES_AFTER_GOALS_BY_FAMILY` krijgen `classic` en (voor `english`, `c3`, `french`, `sicilian`) de vermeldingen: EXTRA_PLIES 8; F-drempel 4 voor `classic`, `french`, `sicilian`; lenient D voor `classic`, `french`, `sicilian`, `c3`. Trigger D blijft voor echte tactiek (3.e5 in de Alapin valt een paard aan en blijft dus een einde, zie bijlage B regel 1: die lijn eindigt dan zinvol rond zet 4).

## 6. Tests (eerst schrijven)

`tests/heuristieken/test_opening_book.py` uitbreiden met de 10 lijnen uit bijlage B (eigenaar + SAN). Aanvaarding, na meting kalibreren:
- Gemiddeld einde van alle 22 lijnen (spec 19 + deze) minstens zet 8,0 (spec 19 liep op 7,9 over 12 lijnen; de nieuwe 10 liggen nu op ongeveer 5,4).
- Geen lijn eindigt vóór zet 5, behalve Alapin (gerechtvaardigde tactiek, D).
- Najdorf, Caro-Kann klassiek en KID klassiek (wit) duren minstens tot zet 8.
- `active_profile(board, WHITE)` is `classic` na 1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4, na 1.e4 c5 2.Nf3 d6 3.d4 cxd4 4.Nxd4 Nf6 5.Nc3 a6 en na 1.d4 Nf6 2.c4 g6 3.Nc3 Bg7 4.e4 d6; en niet `london`/`c3`/`catalan`/`italian` in die stellingen.
- Per fase-2-vlag een positietest (aan en uit) en de gewichtsgrenzen.
- Veiligheid: `test_agent_never_gives_a_piece_away_in_the_opening` blijft groen; bestaande tests mogen alleen aangepast worden waar het oude (verkeerde) claimen expliciet getest werd.

## 7. Bouwvolgorde

0. Bijlage B als meetlat in `tests/heuristieken/test_opening_book.py`; noteer baseline.
1. Detectie-fixes (punt 2), met tests; meting.
2. `classic` basis (punt 3 zonder fase 2), meting.
3. Fase 2 van `classic`, daarna Frans, Siciliaans, Engels, c3; na elk een meting.
4. Documentatie ("Ticket 9l" in `docs/Documentatie.md`) en deze spec naar `docs/specs/opening/`; spec 19 in het Project bijwerken met de gemeten resultaten.

## 8. Beperkingen

- Het boek is gelezen via OCR: de lijnen en structuren zijn uit de inleidingen en tabelnoten gehaald, niet kolom voor kolom gecontroleerd. De fase-2-gewichten zijn priors, niet engine-geverifieerd (geen Stockfish gedraaid).
- `classic` is één raamwerk voor vier structuren. Als dat in de meting te grof blijkt, splitst men het later in `open_sicilian`, `caro_white`, `kid_white` en `french_white` (elk met eigen spec).
- Niet in deze spec: zwarte profielen tegen 1.c4/1.Nf3 (Réti, Engels), Smith-Morra en Closed Sicilian als wit, een Polyglot-boek, en het verhogen van `MAX_PLY`.

## 9. Gebouwd en gemeten (2026-12-18)

Gebouwd als Ticket 9l. Afwijkingen van de spec:
- Detectiefix 4 (familie pas zetten na doelen) is niet gebouwd: bestaande tests (F na een afwijking van het profiel) leunen op het familie-slot. In plaats daarvan claimt `_c3` niet na 2.Nf3 zonder c3 en staat `classic` in `_kind` vóór Londen.
- `_london` is niet aangepast. Geen straf "dubbele zet" in `classic`.

Meting (22 lijnen): gemiddeld einde zet 7,5, doel 8,0 niet gehaald. De 10 nieuwe lijnen: 5,4 naar 7,0. Najdorf EA 4 naar 7, Open Siciliaans 4 naar 7, Caro (wit) 4 naar 9, KID (wit) 5 naar 9. 18 van 39 fase-2-zetten in de top 3. Rest: trigger D op pionaanvallen op een paard (Frans 5.e5, Alapin, Winawer) en Engels Vier Paarden. Volledige suite 680 passed, 4 skipped.

## Bijlage B: 10 extra hoofdlijnen (SAN, alle legaal met python-chess)

1. Alapin (wit): e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 Bc4 Nb6 Bb3 d5 exd6 Qxd6 O-O Be6 Na3
2. Open Siciliaans 6.Be2 (wit): e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2 e5 Nb3 Be7 O-O O-O Be3 Be6 f4 Qc7
3. Frans Winawer (zwart): e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Nf3 Qc7 a4 Nbc6 Bd3 Bd7 O-O c4 Be2 Ng6
4. Frans Advance (wit): e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Be2 cxd4 cxd4 Nge7 Nc3 Nf5 Na4 Qa5+ Bd2 Qxa4
5. Caro-Kann klassiek (wit): e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6 Bf4 Ngf6 O-O-O Be7
6. Frans klassiek (wit): e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6 O-O-O a6
7. Najdorf Engelse aanval (wit): e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7
8. KID klassiek (wit): d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5
9. Engels Vier Paarden g3 (wit): c4 e5 Nc3 Nf6 Nf3 Nc6 g3 Bb4 Bg2 O-O O-O e4 Ng5 Bxc3 dxc3 Re8 Nh3
10. Engels gesloten (wit): c4 e5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6 Rb1 Nge7 b4 O-O Nf3 f5
