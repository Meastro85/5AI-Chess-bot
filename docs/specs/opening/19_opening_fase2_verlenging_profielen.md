# Spec 19: Openingsfase verlengen naar ~10 zetten (fase-2-doelen) en twee detectiefouten herstellen

Bouwt voort op de specs 1 tot en met 18 en op `02_fase_einde_tests_kalibratie.md`. Zelfde ontwerp: doelen en straffen met gewichten in `config.py` (beginwaarden, prior), de SafetyFilter draait altijd eerst, geen openingsboek, alles uit het bord afgeleid. Deze spec voegt geen nieuw profiel toe. Ze past bestaande profielen aan zodat de bot in de opening blijft tot ongeveer zet 10 (ply 20) in plaats van zet 5 tot 7.

## 1. Aanleiding en meting

In eigen partijen kent de bot de opening hooguit tot zet 6. Een meting met 12 hoofdlijnen van 10 tot 12 zetten bevestigt dat, met de huidige code (`opening_end`, kleur = aan zet, zoals de agent):

| Lijn | Einde (zet, trigger) |
|---|---|
| c3 Alapin | 3 (D) |
| Caro-Kann hoofdlijn, Siciliaans Najdorf | 4 (F) |
| Frans klassiek, Engels (Vier Paarden), Koningsindisch klassiek | 5 (D, D, G) |
| Catalaans open, Frans Advance | 7 (F, F) |
| Italiaans rustig, QGD orthodox, Londen | 9 (H, D, D) |
| Siciliaans gesloten | >= 9 |
| Gemiddeld | 6,7 |

Waarom: `MAX_PLY` (24) is niet de beperking. Het zijn de triggers die op een eerste pionruil in het centrum (F), op spanning (D) of op een profielspecifieke gebeurtenis (G, H) afgaan. In het boek (MCO-15) zijn die ruilen juist de hoofdtheorie (...dxe4 in Caro-Kann, ...cxd4 in het Siciliaans, ...dxc4 in het Catalaans). Een proef met alleen versoepelde triggers (F pas bij de tweede ruil, D zonder "onbeschermd") bracht het gemiddelde op 7,5. Er moet dus ook iets zijn dat de bot na de basisopstelling nog stuurt.

Tweede probleem: na de basisopstelling zijn alle doelen gehaald en krijgen alle zetten dezelfde bonus. Boekzetten uit zet 7 tot 10 komen daardoor laag in `rank_moves`: Londen Ne5 op plaats 42, Catalaans ...dxc4 op 30 en Qxc4 op 38, Italiaans ...a6 op 15 en Bb3 op 8.

Twee fouten in de detectie veroorzaken eigen verkortingen (punt 2 en 3).

## 2. Fix A: `_caro` mag de KID niet overnemen

Probleem: na 1.d4 Nf6 2.c4 g6 3.Nc3 Bg7 4.e4 voldoet de stelling aan de ruime voorwaarde in `_caro` (zwart heeft nog c7 en d7, geen e6, en wit heeft e4). Het zwarte profiel wordt `caro_black` en na 4...d6 eindigt de opening direct met trigger G, terwijl het boek zegt dat deze hoofdlijn tot zet 25 theorie is.

Eis: `_caro` is onwaar als zwart een pion op g6 heeft of een loper op g7. Orde in `_kind` voor zwart blijft verder zoals nu.

## 3. Fix B: het c3-profiel alleen tegen ...c5

Probleem: spec 17 liet het c3-systeem ook toe tegen 1...e6 (Frans) en 1...c6 (Caro-Kann). In het boek is 2.d4 daar de hoofdlijn (Caro kolommen 1 tot 30, Frans 3.Nc3 en 3.e5). De bot geeft 2.d4 plaats 6 en 3.Nc3 plaats 26 omdat `c3` actief is.

Eis:
- `_c3` actief alleen als zwart een pion op c5 heeft (en de overige voorwaarden uit spec 17 gelden).
- Verwijder uit `STATE_FACTORS` en `_c3_state` de toestanden `c3_french` en `c3_caro`.
- Wit tegen 1...e6 of 1...c6 krijgt geen profiel meer en speelt op de algemene heuristiek. Een eigen wit profiel tegen Frans en Caro valt buiten deze spec.

## 4. Triggers per familie instelbaar

Nieuwe waarden in `config.py`:

- `F_MIN_CENTER_PAWNS`: dict familie naar drempel. Standaard 6 (eerste centrumruil beëindigt, zoals nu). Voor `caro`, `sicilian`, `french`, `catalan` en `qgd`: 4 (pas de tweede centrumruil beëindigt). In `_trigger` vervangt `cfg.F_MIN_CENTER_PAWNS.get(family, 6)` de vaste 6. De Catalaanse uitzondering ("geen F zolang zwart een pion op c4 heeft") blijft.
- `TENSION_LENIENT_FAMILIES`: tuple van families. Voor deze families telt in `_tension` alleen "aangevallen door een minder waardevol stuk"; "onbeschermd" telt niet. Standaard: `("caro", "sicilian", "french", "catalan", "qgd", "london")`.
- `EXTRA_PLIES_AFTER_GOALS_BY_FAMILY`: dict familie naar aantal. Standaard 4 (zoals nu). Voor profielen met fase 2 (punt 5): 8, zodat de opening ongeveer vier zetten na de basisopstelling doorloopt.
- `MAX_PLY_BY_FAMILY`: blijft; voor families met fase 2 minimaal 24 (nu 24 standaard, 26 voor london, qgd en catalan).
- Trigger G van Londen (paard gedekt op e5) wordt geen einde meer: het wordt fase-2-doel (punt 5). De f4-pion blijft wel trigger G. Trigger H van KID (...f5 met e5 en wit e4) gaat pas af vanaf ply 20.

Trigger D blijft voor echte tactiek behouden (bv. 3.e5 in de Alapin valt een paard aan, dat blijft een einde).

## 5. Fase-2-doelen per profiel

Mechaniek (alle profielen met een fase 2):
- Een fase-2-doel telt pas als `_profile_done` waar is voor dat profiel (de basisdoelen uit de eigen spec zijn gehaald), en alleen tot ply 20.
- Gewichten staan in `config.py` als `<NAAM>_PLANS = {...}`; de som van de fase-2-doelen per profiel is hoogstens 3,0 (altijd lager dan het totaal van fase 1), en elk afzonderlijk doel is hoogstens 1,5.
- Alles is uit het bord afgeleid in `_xxx_flags(b, p)`; de nieuwe vlaggen komen in dezelfde dict als de bestaande en worden in `profile_score` meegeteld via `weights`.
- Zwart-profielen spiegelen niet: de vlaggen staan in zwart perspectief.

Herkomst: de lijnen en de plannen zijn gelezen uit MCO-15 (inleidingen en hoofdlijntabellen) en aangevuld met standaardtheorie. Het zijn priors, niet engine-geverifieerd.

**Londen (wit)** `LONDON_PLANS`
- `ne5`: wit paard op e5, wit pion op d4, en geen zwarte d6- of f6-pion die e5 aanvalt: +1,5. (Vervangt trigger G.)
- `bd3_queen`: loper op d3 én dame op e2, c2 of f3: +0,5.
- `rook_open`: toren op c1, d1 of e1: +0,5.
Bron: in de KID-"London Attack" (blz. 626 tot 627) komen Nbd2, c3, h3, Bd3/Be2 en Ne5 terug als plannen.

**Catalaans (wit)** `CATALAN_PLANS`
- `c4_pressure`: zwarte pion op c4 en die wordt aangevallen door een witte dame (c2, a4, d1 met loper), loper g2 of paard (d2, e5): +1,0.
- `c4_regained`: zwarte pion niet meer op c4 én het pionnenaantal van wit en zwart is gelijk: +1,0. (Het terugwinnen van c4 wordt zo beloond.)
- `a4_pawn`: witte pion op a4 terwijl een zwarte pion op c4 staat: +0,5.
- `rook_d1_c1`: toren op d1 of c1: +0,5.
Bron: Open Variation 3...d5 4.Bg2 dxc4 5.Nf3 Be7 6.0-0 0-0 7.Qc2 a6, daarna 8.a4 of 8.Qxc4 (kolommen 1 tot 12).

**Italiaans (wit en zwart)** `ITALIAN_PLANS`
- Wit: `bb3` (loper op b3 nadat c3 gespeeld is): +0,5; `h3`: +0,5; `nbd2`: paard op d2: +1,0.
- Zwart: `a6` en `ba7` samen: +1,0; `h6`: +0,5.
Bron: de rustige lijn met 4.c3 en 5.d3 (kolommen 7 tot 12), met `...a6`, `Bb3`, `h3` en Nbd2.

**Koningsindisch (zwart)** `KID_PLANS`
- `ne7_after_d5`: zwart paard op e7 terwijl wit een pion op d5 heeft en zwart een pion op e5: +1,0.
- `nd7`: zwart paard op d7 in die structuur: +0,5.
- `f5_storm`: zwarte pion op f5 in die structuur: +1,5. (Daarom H later; zie punt 4.)
Bron: Klassiek 6.Be2 e5 7.0-0 Nc6 8.d5 Ne7 9.Ne1 (kolommen 1 tot 6; het boek zegt dat dit tot zet 25 doorloopt).

**Caro-Kann (zwart)** `CARO_PLANS`
- `nd7_nf6`: beide zwarte paarden op f6 en d7 uit: +1,0.
- `be7_after_bf5`: loper op e7 nadat de loper naar f5 of g6 is gegaan: +0,5.
Bron: Hoofdlijn 4.Nxe4 Bf5 5.Ng3 Bg6 (kolommen 1 tot 12).

**QGD (zwart)** `QGD_PLANS`
- `nbd7_c6`: paard op d7 en pion op c6: +1,0.
- `capablanca`: zwart paard op d5 nadat ...dxc4 gespeeld is: +1,0.
Bron: Orthodoxe verdediging, Capablanca-manoeuvre ...dxc4 en ...Nd5 gevolgd door ...e5 (kolommen 1 tot 6).

Niet in deze spec: Frans, Siciliaans, Engels en het c3-systeem. Doel: eerst de zes bovenstaande bouwen en meten; daarna dezelfde procedure voor de rest.

## 6. Tests (eerst schrijven)

Bestand `tests/heuristieken/test_opening_book.py` (nieuw):
- De 12 hoofdlijnen uit bijlage A als geparametriseerde test. Per lijn wordt `opening_end` per halfzet berekend (kleur = aan zet) en de plaats van de boekzet in `rank_moves` zolang de opening duurt.
- Aanvaarding (kalibreren na eerste meting, doelen):
  - Gemiddeld einde van de 12 lijnen minstens zet 8,5 (nu 6,7).
  - Geen enkele lijn eindigt vóór zet 3.
  - Minstens 60% van de boekzetten in fase 2 (zet 6 tot 10) staat in de top 3 van `rank_moves` (baseline: eerst meten, zie stap 0 in punt 8).
- De KID-hoofdlijn (bijlage A) blijft actief tot minstens zet 8, en `active_profile` voor zwart is `kid_black` na 4.e4.
- Het c3-profiel is niet actief na 1.e4 e6 en 1.e4 c6; wel na 1.e4 c5 (bestaande tests aanpassen).
- Per fase-2-vlag een kleine test met een positie waar de vlag aan en uit staat, plus de gewichtsgrenzen (som <= 3,0, elk <= 1,5).
- Londen: het paard op e5 beëindigt de opening niet meer (alleen een f4-pion nog).
- Veiligheid: `test_agent_never_gives_a_piece_away_in_the_opening` blijft groen; een fase-2-doel mag geen stuk laten hangen.
- Alle bestaande tests blijven groen, behalve de tests die de oude c3-toestanden of de oude Londen-trigger G verwachten; pas ze bewust aan en noem dat in de documentatie.

## 7. Kalibratie en validatie

- Stockfish: controleer elke fase-2-stelling uit bijlage A en elke nieuwe testpositie op legaliteit (python-chess) en, als er een Stockfish-binary beschikbaar is, op evaluatie (verschil tussen boekzet en de gekozen zet kleiner dan 0,5 pion). Zonder binary: vermeld dat in de documentatie als niet geverifieerd.
- Wedstrijd: `scripts/match/play_match.py` met en zonder openingsheuristiek, minstens 50 partijen per variant, W/D/L met interval. De uitkomst is een signaal, geen bewijs.
- Gewichten na supervised training: zakken de fase-2-gewichten naar bijna 0, dan zijn het priors zonder winst; leg dat vast.

## 8. Bouwvolgorde

0. Meetlat vooraf: de 12 lijnen als script en test; noteer baseline (gemiddeld einde en top-3-aandeel).
1. Fix A en Fix B (punt 2 en 3), met tests.
2. Triggers per familie (punt 4), meting opnieuw.
3. Fase-2-doelen in de volgorde Londen, Catalaans, Italiaans, KID, Caro-Kann, QGD; na elk profiel de meetlat draaien.
4. Documentatie ("Ticket 9k" in `docs/Documentatie.md`, formaat zoals 9f) en deze spec naar `docs/specs/opening/`.

## 9. Beperkingen en wat het boek wel en niet zegt

- Londen: in MCO-15 is het geen onderdeel van het Engels. De index noemt "London System" alleen in het Réti-hoofdstuk (blz. 718 tot 721) voor 1.Nf3 d5 2.c4 c6 3.b3 Nf6 4.g3 Bf5, een andere opstelling, en "London Attack" tegen het Koningsindisch (blz. 626 tot 627). Voor Londen tegen 1...d5 is er geen boekhoofdstuk. Londen blijft dus op spec 14 en op eigen inschatting rusten.
- De 12 lijnen: Italiaans rustig, Caro-hoofdlijn, Catalaans open, KID klassiek en Gesloten Siciliaans zijn tegen het boek gecontroleerd. De overige zeven (Najdorf, Frans klassiek, Frans Advance, Alapin, QGD orthodox, Engels, Londen) komen uit standaardtheorie en de inleidingen, niet uit de tabellen kolom voor kolom.
- Alle fase-2-vlaggen zijn priors. De SafetyFilter (diepte 2, materiaal) vangt blunders, geen positionele fouten.
- Niet in deze spec: een wit profiel tegen Frans en Caro-Kann, fase 2 voor Frans, Siciliaans, Engels en c3, een Polyglot-openingsboek, en het verhogen van `MAX_PLY`.

## Bijlage A: de 12 hoofdlijnen (SAN, alle legaal met python-chess)

1. Italiaans rustig: e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O Re1 a6 Bb3 Ba7 h3 h6 Nbd2 Re8
2. Caro-Kann hoofdlijn: e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6 Bf4 Ngf6 O-O-O Be7
3. Frans klassiek: e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6 O-O-O a6
4. Frans Advance: e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Be2 cxd4 cxd4 Nge7 Nc3 Nf5 Na4 Qa5+ Bd2 Qxa4
5. Siciliaans Najdorf: e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7
6. Siciliaans gesloten: e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6 Be3 e6 Qd2 Nge7 Nf3 O-O O-O Nd4
7. c3 Alapin: e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5 dxe5 Nxe5 Bd7
8. QGD orthodox: d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Rc1 c6 Bd3 dxc4 Bxc4 Nd5 Bxe7 Qxe7 O-O N5f6
9. Catalaans open: d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O O-O dxc4 Qc2 a6 Qxc4 b5 Qc2 Bb7 Bd2 Be4 Qc1 Bxb1
10. Koningsindisch klassiek: d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5
11. Engels (omgekeerd Siciliaans): c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nb6 O-O Be7 a3 O-O b4 f5
12. Londen: d4 d5 Bf4 Nf6 e3 c5 c3 Nc6 Nd2 e6 Ngf3 Bd6 Bg3 O-O Bd3 b6 Ne5 Bb7 O-O Qe7
