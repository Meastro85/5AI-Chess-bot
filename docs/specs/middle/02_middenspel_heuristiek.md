# Spec: Middenspel-heuristiek (evaluatiefunctie)

Hoort bij `fase_overgangen_plan.md` (stap 4: zoeker en middenspel-evaluatie) en volgt dezelfde stijl als de openingsprofielen: doelen met gewichten, straffen, aanpassing aan de situatie, tests en kalibratie. Alle gewichten staan in `config.py` en zijn beginwaarden (prior in centipawns). De SafetyFilter draait altijd eerst; deze evaluatie wordt gebruikt in de bladeren van de alpha-beta-zoeker (na quiescence). Geen openingsboek en geen tablebase nodig: alles uit het bord afleiden (python-chess).

Idee: één functie `evaluate_middlegame(board) -> float` (centipawns, vanuit de speler aan zet) die statische kenmerken optelt. De heuristiek beschrijft *wat een goede stelling is*, niet welke zet je speelt: de zoeker kiest de zet. Een aanpassingslaag (punt 3) past de gewichten aan de structuur van de stelling aan.

## 1. Basisfuncties

Per kleur wordt een score berekend; de uitkomst is `score(aan zet) - score(tegenstander)`. Rapporteer vanuit de speler aan zet.

1. Materiaal (cp): pion 100, paard 320, loper 330, toren 500, dame 900. Loperpaar: +30.
2. Piece-square-tabellen (PST): kleine bonus voor goede velden (paard centraal, loper op lange diagonaal, toren op open lijn). Gebruik middenspel-tabellen; het eindspel krijgt eigen tabellen.
3. Tempo: +10 voor de speler aan zet (initiatief).

## 2. Kenmerken (doelen en straffen, beginwaarden in cp)

### 2.1 Koningsveiligheid (zwaarste factor in het middenspel)
- Pionnenschild: per pion voor de gerokeerde koning (f/g/h of a/b/c) +10; ontbrekende schildpion -15.
- Open of halfopen lijn naar de koning (geen eigen pion op de lijn): -20 per lijn.
- Aanvallers in de koningszone (velden rond de koning plus één rij vooruit): gewogen aantal aanvallende stukken (paard 2, loper 2, toren 3, dame 5). Straf = tabel (0, 0, 10, 25, 50, 80, 120) per totaalgewicht, met steun van minstens twee aanvallers.
- Koning blijft in het centrum terwijl het centrum open is (geen rokade meer mogelijk en open e/d-lijn): -50.
- Verdedigers dichtbij (eigen stukken in de koningszone): +10 per stuk.

### 2.2 Stukactiviteit en mobiliteit
- Veilige mobiliteit: aantal velden dat een stuk kan bereiken zonder dat een tegenstanderspion ze dekt. Bonus per veld: paard +4, loper +5, toren +2, dame +1. Trek een basisniveau af (bv. paard 4, loper 6, toren 7, dame 14), zodat er ook straffen zijn.
- Slecht geplaatste stukken: toren in de hoek zonder open lijn: -10; paard aan de rand (a/h-lijn): -15; loper opgesloten achter eigen pionnen: -15.

### 2.3 Pionstructuur
- Dubbele pion: -12 per extra pion op een lijn.
- Geïsoleerde pion: -15 (op de damevleugel iets minder, -12).
- Achtergebleven pion (kan niet veilig vooruit en staat achter): -10.
- Vrijpion: bonus naar rij (rang 4: +20, 5: +35, 6: +60, 7: +100); +50% als beschermd; +25% als de tegenstander geen stukken heeft die hem kunnen stoppen (voor het eindspel; in het middenspel half gewicht).
- Pionketen en pionbreuk: +5 per verbonden pion; een voorbereide, veilige pionbreuk (bv. ...c5, ...f5, d4) +10.

### 2.4 Open lijnen en sleutelvelden
- Toren op open lijn: +20; halfopen lijn: +10.
- Verdubbelde torens op één lijn: +15; toren op de 7e rij (voor de tegenstander: 2e rij): +25.
- Controle over de centrumvelden d4, e4, d5, e5: +8 per veld bezet door een pion of aangevallen door minstens twee stukken.
- Buitenpost (outpost): paard of loper op een veld dat geen tegenstanderspion kan aanvallen en dat door een eigen pion wordt gesteund: +25 (paard) / +15 (loper).

### 2.5 Dreigingen en hangende stukken (naast de quiescence)
- Eigen stuk aangevallen en onvoldoende gedekt (SEE < 0): -50% van de stukwaarde, tenzij de zoeker het oplost.
- Tegenstanderstuk aangevallen en onvoldoende gedekt: +25% van de stukwaarde (de zoeker bevestigt dit).
- Schaak en dubbele aanval zijn geen statische kenmerken; laat die aan de zoeker.

### 2.6 Dubbele telling vermijden
- Mobiliteit en outposts overlappen: tel een outpost alleen als bonus bovenop de PST, niet ook als extra mobiliteit.
- Koningsveiligheid en pionnenschild overlappen met de bestaande `pionnenschild`-feature: één bron van waarheid, niet twee.

## 3. Aanpassing aan de stelling (plankeuze)

De heuristiek verandert de *weging* van de kenmerken afhankelijk van de structuur, niet de basisregels. Classificeer uit het bord:

- `open_center`: geen centrumpionnen of ze zijn geruild. Weging: lopers, torens, open lijnen en mobiliteit x1,3; koningsveiligheid x1,2.
- `closed_center`: vergrendelde centrumpionnen (bv. e4-e5 tegenover e6-e5-structuur). Weging: paarden, outposts en pionbreuken x1,3; mobiliteit van lopers x0,8.
- `same_side_castling`: beide koningen aan dezelfde kant. Weging: centrum, pionstructuur en ruil x1,2.
- `opposite_castling`: tegengestelde rokade. Weging: koningsveiligheid x1,5 en een extra bonus voor pionnen die richting de vijandelijke koning oprukken (+5 per rij voorbij de middenlijn); snelheid telt (tempo +20).
- `material_ahead`: je staat meer dan +150 cp voor. Weging: bonus voor ruilen (+10 per geruild stuk) en een penalty voor het open laten van de eigen koning.
- `material_behind`: je staat meer dan -150 cp achter. Weging: bonus voor spanning en complicaties (+5 per aangevallen stuk) en een penalty voor ruilen.

Meerdere structuren tegelijk kan; combineer door te vermenigvuldigen en begrens elke weging tussen 0,5 en 2,0.

## 4. Samenwerking met de rest van de bot

- Fases: opening -> middenspel loopt via `PhaseTracker` (zie `../opening/02_einde_opening_tests_kalibratie.md`). Middenspel -> eindspel via de fasewaarde (`phase_value`); in de overgangszone: `eval = (1-p) * eval_middenspel + p * eval_eindspel`.
- Zoeker: negamax met alpha-beta, iteratieve verdieping, quiescence, zetordening (MVV-LVA, killers, SEE). De evaluatie wordt alleen in rustige bladeren aangeroepen.
- SafetyFilter: vóór de zoeker; in het middenspel niet gretig (alleen zetten die materiaal weggeven vallen weg).
- Snelheid: python-chess is traag. Cache aanvalsmaskers per stelling (`board.attacks_mask`) en bereken kenmerken met bitboards; houd de evaluatie onder ongeveer 100 µs per aanroep als doel, en meet het.

## 5. Afstemming met data (gewichten leren)

De waarden hierboven zijn een prior. Leer ze bij:
1. Verzamel middenspel-stellingen (ply 16 tot de fase-drempel) uit zelfspel en Stockfish-partijen.
2. Label met Stockfish (winstkans uit de evaluatie, bv. via een logistische functie).
3. Pas een lineair model toe: `winstkans ≈ sigmoid(w · features)` (zoals stap 3 van de bouwvolgorde in `samenvatting_chessbot.md`).
4. Gebruik regularisatie naar de prior (L2-anker naar de beginwaarden), zodat de gewichten betekenis houden.
5. Splits op partij-id (nooit trainen en testen op dezelfde partijen).

Later kan een klein netwerk (768 invoerwaarden) dezelfde taak overnemen; de lineaire versie is de baseline om tegen te meten.

## 6. Tests (eerst schrijven)

- Symmetrie: `evaluate(board) == -evaluate(spiegelbeeld met gewisselde kleuren)`.
- Startpositie: score ongeveer gelijk aan het tempo-voordeel (+10), geen groot verschil.
- Materiaal: dame meer geeft veel meer dan pion meer; loperpaar telt.
- Koningsveiligheid: dezelfde stelling met open h-lijn en aanvallers in de zone scoort lager voor de aangevallen kant.
- Vrijpion: dezelfde pion op rang 6 scoort hoger dan op rang 4; beschermd hoger dan onbeschermd.
- Outpost: paard op een gesteunde, niet aanvalbare buitenpost scoort hoger dan op een aanvalbaar veld.
- Aanpassing: bij `opposite_castling` neemt het gewicht van koningsveiligheid toe; de uitkomst blijft begrensd.
- Regressie op de partij: de middenspel-stellingen uit de verloren partij (geen 8.Nxd5, 9.Qxd5, 10.Ng5): de zoeker met deze evaluatie en de SafetyFilter kiest die zetten niet.
- Concrete stellingen die je als test gebruikt: controleer de verwachte uitkomst eerst met Stockfish (geen waarden uit het hoofd).

## 7. Kalibratie en acceptatie

- Maak een kenmerkenablatie: meet voor elk kenmerk het verschil in correlatie met de Stockfish-evaluatie (met en zonder) op een aparte testset. Houd alleen kenmerken die iets toevoegen.
- Vergelijk drie versies: alleen materiaal, materiaal + PST, volledige heuristiek. De volledige versie moet beter zijn dan materiaal + PST (hogere correlatie en lager winstkans-regret).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3, W/D/L met interval. Verander één kenmerk of weging per run en leg het vast in een experimentenlogboek.
- Meet ook snelheid (diepte per seconde); een te trage evaluatie kost meer dan ze oplevert.

## 8. Suggesties voor het totaalbeeld

- Begin met punten 1, 2.1, 2.2 en 2.3 (materiaal, koningsveiligheid, mobiliteit, pionstructuur). Dat dekt het grootste deel van de winst; voeg de rest één voor één toe en meet elke stap.
- Gebruik de aanpassingslaag (punt 3) pas nadat de basis werkt; anders weet je niet welke weging helpt.
- Schakel de heuristiek later uit voor een netwerk: dezelfde interface (`evaluate_middlegame`) maakt dat een vervanging in één plaats.
- Houd de eindspel-evaluatie apart (spec `end_game/`): de wegingen verschillen sterk (koning actief, vrijpionnen zwaarder).
