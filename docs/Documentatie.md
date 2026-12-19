# Minimax-agent: ticketlog

Algemene documentatie van de opbouw van `ChessAgent`. Elk ticket wordt afgewerkt en hier genoteerd voordat het volgende start.

Testen draaien: `python -m pytest -q tests` (vanuit de map `5AI-Chess-bot-main`).

## Overzicht

| # | Ticket | Status |
|---|--------|--------|
| 1 | Skelet: 1 zet vooruit kijken | klaar |
| 2 | Minimax zonder snoeien (met mat en pat) | klaar |
| 3 | Alpha-beta | klaar |
| 4 | Zetordening (schaakslagen eerst) | klaar |
| 5 | Willekeurige keuze bij gelijke zetten + `Depth`-optie | klaar |
| 6 | Iteratieve verdieping met tijdslimiet | klaar |
| 6, uitbreiding | Tijdsbeheer per fase (dieper zoeken in middenspel en eindspel) | stap 2 en 3 gebouwd (tests groen: 290 + 37); stap 1 (meting met klok) en 4 (kalibratie) nog te doen |
| 7 | Wedstrijdscript tegen Stockfish (de meetlat) | klaar |
| 7b | Meerdere partijen tegelijk (`--workers`) | klaar (getest met de nep-engine; nog niet met het echte Stockfish) |
| 8 | Quiescence-search | klaar (meting: geen meetbaar verschil) |
| 9 | Heuristics: basis en openingsheuristic (Engelse opening, algemene regels) | klaar (eerste meting: geen verschil in score; schone meting met `--opening-plies 0` nog te doen) |
| 9b | Italiaanse opening als tweede openingsprofiel | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish) |
| 9c | Caro-Kann als zwart openingsprofiel | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish) |
| 9d | Frans als zwart openingsprofiel | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish) |
| 9e | Siciliaans als zwart openingsprofiel | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish) |
| 10 | Heuristics: middenspel (evaluatie: materiaal, koningsveiligheid, mobiliteit, pionstructuur) | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish) |
| 11 | Heuristics: eindspel (mat-technieken, vrijpionnen, remise-schalen, overgang vanuit het middenspel) | klaar (tests en mutatiecontrole; nog niet gemeten tegen Stockfish; KPK-tabel, toreneindspelen en zoekaanpassingen niet gebouwd) |
| 12 | Dataset genereren met Stockfish als leraar | pijplijn klaar voor middenspel en eindspel (Lichess-evaluaties); nog niet gedraaid op de echte dataset; opening nog open |
| 12, uitbreiding | Getrainde gewichten bewaren en standaard gebruiken (`actief.json`, ook in En Croissant) | gebouwd (tests groen: 333; En Croissant en een echte match met `actief.json` nog niet geprobeerd) |
| 12b | Middenspel-data klaarmaken: filters, pseudo-partijen, split train/val/test | klaar (getest op de huidige 20 000 rijen; nog te draaien op een grotere ruwe dataset) |
| 13 | Netwerken trainen (opening: zetten rangschikken; middenspel en eindspel: evaluatie) | open |
| 13 fase 1 | Middenspelgewichten leren (lineair model) en vastzetten; `--mg-gewichten` in `play_match.py` | klaar (getraind op 23 174 rijen; validatieverlies -9 %; nog geen match tegen Stockfish) |
| 13 fase 2a | MLP als correctie op de features (`--fase 2a`), lineaire gewichten vast | gebouwd; tests en training nog niet gedraaid |
| 13 fase 2b | Eén JSON-formaat, verder trainen, cnn met cp en diepte, freeze, cnn in de bot | gebouwd; torch-tests, labelen en training nog niet gedraaid |
| 14 | Netwerken in de bot en meten tegen Stockfish | deel 1 gebouwd (correctie 2a in de bot, `--mg-correctie`); meten tegen Stockfish nog te doen |
| Spec 10 | Eén vast evaluatiemodel: bevroren heuristiek + NNUE met een kop per fase | stap 1 tot 5 gebouwd; kwaliteit gehaald met `nnue_v2`; snelheid, `SAFETY_MARGIN` en 200 partijen nog te meten |

**Richting sinds 30 november 2026.** Het eerdere plan (tickets 9 tot 13: dataset, 768-codering, `NeuralUtility`, policy-netwerk, RL) is vervangen. Reden: de bot krijgt eerst heuristics met algemene regels per fase, en het neurale netwerk verbetert die heuristics. Stockfish is de leraar bij supervised learning: het beoordeelt stellingen en kiest nooit een zet voor de bot.

- Opening: de heuristic stelt kandidaatzetten voor volgens algemene regels van de Engelse opening. Een netwerk rangschikt die zetten en leert variaties. Het leersignaal is de Stockfish-beoordeling van de stelling na de zet, als verschil met de beste kandidaat.
- Middenspel: de heuristic levert features en tactische kandidaten (schaak, slagen, vorken, hangende stukken). Een netwerk leert een evaluatie en een zetordening. De zoekboom vindt de tactiek zelf.
- Eindspel: de zoekboom met exacte features voor boekenmatten (twee torens, ladder), en een netwerk voor algemene eindspellen. Meetbaar met het aantal zetten tot mat vanuit vaste stellingen.

De openingsheuristic bestaat sinds ticket 9. Ticket 10 en 11 maken die voor middenspel en eindspel, ticket 12 tot 14 laten het netwerk ze verbeteren.

---

## Ticket 1: Skelet, 1 zet vooruit kijken

**Doel.** Een werkende `ChessAgent` die elke legale zet probeert, de stelling erna evalueert en de beste zet kiest. Dit is de nulmeting en controleert de aansluiting op `Utility` en op de UCI-engine.

**Waarom eerst dit.** Zonder recursie kan je de zet-lus, de score-richting (wit hoog, zwart laag) en het terugzetten van zetten apart bekijken, voordat de zoekboom erbij komt.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: opnieuw geschreven, alleen `calculate_move`.
- `fiveaichess/engines/example_engine.py`: bouwt `ChessAgent(MaterialUtility(), 5.0)`.
- `tests/zoeker/test_chess_agent.py`: 3 tests.
- Al eerder gedaan bij de opruiming: RL-bestanden verwijderd, `utilities/material_utility.py` toegevoegd.

**Hoe het werkt**
1. Lijst van legale zetten; geen zetten gaat een `ValueError`.
2. `flip_value` is +1 voor wit en -1 voor zwart. `Utility.board_value` geeft scores vanuit wit, dus na vermenigvuldigen met `flip_value` is hoger altijd beter voor de speler aan zet.
3. Voor elke zet: `board.push(move)`, waarde bepalen, `board.pop()`.
4. De zet met de hoogste waarde wint. Bij gelijkstand blijft de eerste zet staan (verbeterd in ticket 5).

**Evaluatie.** `MaterialUtility`: pion 1, paard 3, loper 3, toren 5, dame 9, wit min zwart. De koning telt niet mee.

**Tests**
- Wit pakt een gratis dame.
- Zwart pakt een gratis dame.
- De gekozen zet is legaal en het bord is na afloop ongewijzigd.

**Bekende beperkingen (bewust nog niet opgelost)**
- Kijkt maar 1 zet vooruit: de bot ziet niet dat een geslagen stuk direct teruggepakt wordt (horizoneffect).
- Herkent mat en pat niet als speciale waarde.
- `time_limit_move` wordt nog niet gebruikt.
- Altijd de eerste van de gelijke zetten.


---

## Ticket 2: Minimax zonder snoeien

**Doel.** `ChessAgent` zoekt `depth` plies diep met een recursieve functie `minimax(board, depth)`. Nog geen snoeien: dit is de simpelste correcte versie en de referentie voor ticket 3.

**Waarom nu.** Dit is de kern van de bot. Het lost het horizoneffect van ticket 1 op: bij diepte 2 ziet de bot dat een dame die een verdedigd stuk slaat meteen wordt teruggepakt.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: `minimax()` toegevoegd, `calculate_move` roept die aan, nieuwe parameter `depth` (standaard 2) en teller `nodes`.
- `tests/zoeker/test_chess_agent.py`: de tests van ticket 1 draaien op diepte 1, vijf nieuwe tests erbij (8 in totaal).

**Hoe het werkt**
1. `minimax(board, depth)` geeft altijd een score vanuit wit. De `flip_value`-truc uit ticket 1 is vervangen door max/min per niveau: is wit aan zet, dan het maximum van de scores van alle zetten, is zwart aan zet, dan het minimum.
2. Volgorde van de controles in `minimax`: eerst schaakmat, dan pat en onvoldoende materiaal, dan `depth == 0` (evaluatie via `utility.board_value`), anders recursie.
3. Schaakmat geeft `-(MATE_SCORE + depth)` als wit mat staat en `MATE_SCORE + depth` als zwart mat staat, met `MATE_SCORE = 10000`. De `+ depth` zorgt dat een snellere mat (meer diepte over) extremer scoort, zodat de kortste mat gekozen wordt.
4. Pat en onvoldoende materiaal geven 0.
5. `calculate_move` doet de wortel zelf: elke zet pushen, `minimax(board, depth - 1)` aanroepen, poppen en de beste (max voor wit, min voor zwart) bijhouden. Een gelijke score vervangt de huidige beste zet niet (willekeur komt in ticket 5).
6. `nodes` telt het aantal `minimax`-aanroepen per `calculate_move`.

**Tests (nieuw)**
- Mat in 1 voor wit en voor zwart.
- Dame niet weggeven aan een pion: diepte 1 speelt Qxd5 (horizoneffect, zoals bedoeld), diepte 2 niet.
- Pat vermijden wanneer wit wint (Qc7 zou pat zijn).
- Telling op de beginstelling bij diepte 2: 20 + 20 x 20 = 420 aanroepen. Dit is de meetlat voor ticket 3.

**Bekende beperkingen (bewust nog niet opgelost)**
- Geen snoeien: elke extra diepte vermenigvuldigt het werk met ongeveer 30 (ticket 3).
- Geen zetordening (ticket 4).
- Bij gelijke scores wordt de eerste zet gekozen (ticket 5).
- `depth` is nog niet instelbaar via UCI (ticket 5).
- `time_limit_move` wordt nog niet gebruikt (ticket 6).
- De evaluatie telt alleen materiaal; er is nog geen quiescence-search, dus aan de zoekhorizon kan de bot een ruil verkeerd inschatten.


---

## Ticket 3: Alpha-beta

**Doel.** Dezelfde uitkomst als ticket 2, maar met minder werk: takken die de keuze niet meer kunnen veranderen worden overgeslagen.

**Waarom nu.** Het is een pure versnelling zonder nieuwe schaakkennis, dus goed controleerbaar: alpha-beta mag nooit een andere score geven dan gewone minimax.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: `minimax(board, depth, alpha, beta)` heeft twee extra parameters en `calculate_move` werkt alpha en beta ook op de wortel bij.
- `tests/zoeker/test_chess_agent.py`: de teltest van ticket 2 is vervangen door drie tests voor alpha-beta (10 tests in totaal).

**Hoe het werkt**
- `alpha`: de beste score die wit hierboven al zeker kan afdwingen. `beta`: de beste score die zwart hierboven al zeker kan afdwingen. Start: `alpha = -oneindig`, `beta = +oneindig`.
- Wit aan zet (maximaliseren): na elke zet `alpha = max(alpha, waarde)`. Bij `alpha >= beta` stopt de lus (`break`): zwart laat deze tak nooit toe.
- Zwart aan zet (minimaliseren): na elke zet `beta = min(beta, waarde)`. Bij `alpha >= beta` stopt de lus: wit laat deze tak nooit toe.
- Op de wortel: `alpha` stijgt als wit een betere zet vindt, `beta` daalt als zwart een betere zet vindt. Zo snoeit ook het eerste niveau.
- De teller `nodes` blijft het aantal `minimax`-aanroepen tellen.

**Waarom `>=` en niet `>`.** Bij gelijke waarden kan de bovenliggende speler er niets mee winnen, want die heeft al een even goede zet. Doorzoeken kan de score dus niet verbeteren en kost alleen tijd. De waarde die zo'n afgebroken tak teruggeeft is een grens, niet de exacte waarde, maar dat verandert de gekozen zet niet. (Een gevolg: bij exact gelijke zetten blijft de eerste zet staan; ticket 5 voegt willekeur toe.)

**Resultaat (aantal `minimax`-aanroepen per `calculate_move`)**

Beginstelling, diepte 2: 420 zonder snoeien, 59 met alpha-beta.
Beginstelling, diepte 3: 9322 zonder snoeien, 580 met alpha-beta.
Middenspelstelling (na 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6), diepte 2: 963 zonder snoeien, 484 met alpha-beta.
Middenspelstelling, diepte 3: 31505 zonder snoeien, 1854 met alpha-beta.

In de beginstelling is de winst extra groot omdat alle eerste antwoorden even veel waard zijn. Bij echte materiaalverschillen is de winst kleiner. Dat verschil is waar ticket 4 voor dient.

**Tests (nieuw)**
- Gelijkwaardigheid: op 10 willekeurige stellingen geeft `minimax` met alpha-beta op diepte 3 exact dezelfde score als een gewone minimax zonder snoeien (referentie in de test).
- De gekozen zet heeft dezelfde waarde als de beste zet volgens de referentie.
- De beginstelling op diepte 2 gebruikt minder dan 420 aanroepen.

**Bekende beperkingen (bewust nog niet opgelost)**
- Geen zetordening: de snoei werkt het best als de beste zet eerst komt (ticket 4).
- Bij gelijke scores wordt de eerste zet gekozen (ticket 5).
- `depth` is nog niet instelbaar via UCI (ticket 5).
- `time_limit_move` wordt nog niet gebruikt (ticket 6).
- Nog geen quiescence-search.


---

## Ticket 4: Zetordening (schaakslagen eerst)

**Doel.** Meer snoeien door de zetten in een betere volgorde te bekijken, zonder dat de gekozen zet of de score verandert.

**Waarom nu.** Alpha-beta snoeit pas veel als de beste zet vroeg aan bod komt. `board.legal_moves` heeft een vaste volgorde die niets met de kwaliteit van de zet te maken heeft. Schaakslagen zijn vaak de beste of de forcerendste zet, dus die gaan eerst.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: nieuwe `_ordered_moves(board)` en `_capture_score(move)`; `calculate_move` en beide lussen in `minimax` gebruiken `_ordered_moves` in plaats van `board.legal_moves`. Nieuwe constante `ORDER_VALUES`.
- `tests/zoeker/test_chess_agent.py`: vijf nieuwe tests (15 in totaal).

**Hoe het werkt**
1. `_capture_score` geeft 0 voor een gewone zet. Voor een slag geeft het `1000 + 10 * waarde(slachtoffer) - waarde(aanvaller)`. Dit is MVV-LVA: most valuable victim, least valuable attacker. Pion x dame gaat vóór dame x dame, en dame x dame gaat vóór dame x pion.
2. `ORDER_VALUES`: pion 1, paard en loper 3, toren 5, dame 9, koning 100. De koning als aanvaller is het duurst, dus een koningsslag komt laatst onder de slagen.
3. Bij en passant staat er geen stuk op het doelveld. Het slachtoffer is dan altijd een pion en dat wordt apart afgehandeld.
4. `_ordered_moves` sorteert de legale zetten op `-_capture_score`. De sortering is stabiel, dus zetten met dezelfde score blijven in de volgorde van `legal_moves` (willekeur komt in ticket 5).

**Resultaat (aantal `minimax`-aanroepen per `calculate_move`)**

Beginstelling, diepte 2: 59 (ticket 3) en 59 (ticket 4).
Beginstelling, diepte 3: 580 en 580.
Middenspelstelling (na 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6), diepte 2: 484 en 94.
Middenspelstelling, diepte 3: 1854 en 1482.

In de beginstelling is er niets te ordenen, want er zijn geen slagzetten. In het middenspel zie je het effect. Zonder snoeien (ticket 2) waren het 963 en 31505.

**Tests (nieuw)**
- Pion x dame komt vóór dame x dame (MVV-LVA, kleinste aanvaller eerst).
- Een groter slachtoffer eerst: Nxe5 (dame) vóór Nxd4 (pion).
- In een middenspelstelling staan alle slagen vóór alle gewone zetten, en de verzameling zetten is ongewijzigd.
- En passant wordt als pionslag geordend.
- De score van alpha-beta met ordening is gelijk aan gewone minimax op 10 willekeurige stellingen (diepte 3).

**Bekende beperkingen (bewust nog niet opgelost)**
- Alleen slagen worden voorgetrokken. Promoties, schaakzetten, killer moves en de beste zet van een vorige diepte worden niet gebruikt.
- Bij gelijke scores wordt de eerste zet gekozen (ticket 5).
- `depth` is nog niet instelbaar via UCI (ticket 5).
- `time_limit_move` wordt nog niet gebruikt (ticket 6).
- Nog geen quiescence-search.


---

## Ticket 5: Willekeur bij gelijke zetten en instelbare diepte

**Doel.** (A) Bij gelijke scores niet steeds de eerste zet spelen. (B) De zoekdiepte instelbaar maken vanuit de GUI.

**Waarom nu.** In de proefpartij speelde de bot op 1.e4 e5 steeds `g1h3`: alle zetten waren gelijk, dus de eerste uit de lijst won. Dat geeft een zwakke opening en maakt elke partij identiek. En de diepte kon alleen in de code veranderd worden.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: `rng` en parameter `seed`, schudden in `_ordered_moves`, `option_definitions` met `Depth`, `set_option`, en `calculate_move` leest `constraints["depth"]`. Nieuwe constanten `DEFAULT_DEPTH = 2`, `MIN_DEPTH = 1`, `MAX_DEPTH = 5`.
- `tests/zoeker/test_chess_agent.py`: zes nieuwe tests (21 in totaal).
- `uci_engine.py` is niet aangepast.

**Hoe het werkt**

Deel A, willekeur
1. `_ordered_moves` schudt de lijst met `self.rng.shuffle` en sorteert daarna stabiel op `-_capture_score`. Zetten met dezelfde ordeningsscore blijven in de geschudde volgorde. De bot kiest de eerste van de beste zetten en dat is dus een willekeurige.
2. Het schudden komt vóór het sorteren. Schudden na het sorteren zou de slagzetten door elkaar halen met gewone zetten en daarmee de zetordening van ticket 4 tenietdoen.
3. Waarom niet "verzamel alle beste zetten en kies er een"? Door alpha-beta geven zetten die niet beter zijn dan de huidige beste een grens terug en geen exacte waarde. Gelijke zetten herken je dus niet betrouwbaar aan hun score. Schudden is goedkoop en werkt.
4. Kanttekening: de willekeur geldt binnen groepen met dezelfde ordeningsscore. Het is niet perfect uniform over alle beste zetten.
5. `ChessAgent(..., seed=42)` maakt een eigen `random.Random(42)`, zodat tests en partijen herhaalbaar zijn. Zonder seed is het echt willekeurig.

Deel B, diepte
1. `option_definitions = {"Depth": spin, standaard 2, min 1, max 5}`. `UCIEngine` leest die zelf via `getattr` en meldt de optie aan de GUI. Controle: `uci` geeft `option name Depth type spin default 2 min 1 max 5`.
2. `set_option("Depth", waarde)` zet `self.depth`, met `int(value)` omdat UCI tekst doorgeeft, en begrenst tot 1 tot 5.
3. `calculate_move` gebruikt `constraints["depth"]` als die er is (`go depth N`), anders `self.depth`. Ook die waarde wordt tot 1 tot 5 begrensd. Zo kan een GUI die `go depth 20` stuurt de bot niet laten vastlopen.
4. De bovengrens is 5 omdat dieper zoeken in Python zonder tijdslimiet te traag wordt. Dat is ticket 6.

**Tests (nieuw)**
- Dezelfde seed geeft op de beginstelling dezelfde zet.
- Over 20 seeds worden verschillende openingszetten gekozen.
- Met willekeur heeft de gekozen zet nog steeds de beste waarde volgens de gewone-minimax-referentie (5 seeds, diepte 3).
- `set_option` zet de diepte, accepteert tekst en begrenst naar 1 en 5.
- `go depth 1` gaat voor op de ingestelde diepte (20 aanroepen op de beginstelling).
- De optiedefinitie klopt: type `spin` en standaardwaarde binnen bereik en gelijk aan de agentdiepte.

**UCI-controle (handmatig).** Met de volgorde `uci`, `setoption name Depth value 3`, `isready`, `position startpos moves e2e4 e7e5` en `go` komt er een `bestmove` terug. In mijn proef was dat `f1b5` en in plaats van `g1h3` verschilt de zet nu per start. `go depth 1` werkt ook.

**Bekende beperkingen (bewust nog niet opgelost)**
- `time_limit_move` en de tijdsinstelling van de GUI (`movetime`, `wtime`, `btime`) worden nog genegeerd (ticket 6).
- Nog geen quiescence-search.
- De evaluatie telt alleen materiaal, dus de opening blijft positioneel willekeurig.


---

## Ticket 6: Iteratieve verdieping met tijdslimiet

**Doel.** `time_limit_move` en de klok van de GUI gebruiken. De bot zoekt diepte 1, 2, 3, ... tot de tijd op is en speelt de beste zet van de laatste volledig afgewerkte diepte, zodat hij altijd tijdig een zet teruggeeft.

**Waarom nu.** Tot ticket 5 was de diepte vast: te diep is traag, te ondiep is zwak, en `time_limit_move` en `wtime`/`movetime` werden genegeerd. Met een tijdsbudget zoekt de bot in eenvoudige stellingen dieper en in drukke stellingen minder diep, zonder dat de partij vastloopt.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: herschreven in drie delen: `calculate_move` kiest de modus, `_iterative_deepening` + `_search_root` doen de zoeklus, `_time_budget` rekent de denktijd uit. Nieuwe uitzondering `SearchTimeout`, nieuwe parameter `timed`, nieuwe velden `last_depth` en `_deadline`. `MAX_DEPTH` was 8 (was 5); sinds het inrichten van En Croissant is het 30, zodat de klok de diepte bepaalt.
- `fiveaichess/engines/example_engine.py`: `ChessAgent(MaterialUtility(), 5.0, depth=8, timed=True)`.
- `README.md`: sectie Minimax-agent bijgewerkt.
- `tests/zoeker/test_chess_agent.py`: negen nieuwe tests (30 in totaal) en twee tests aangepast aan `MAX_DEPTH`.

**Hoe het werkt**

Modi in `calculate_move`
1. `go depth N` zoekt altijd op vaste diepte N (begrensd tot 1 tot 8), zonder klok. Dat is de UCI-betekenis.
2. `timed=False` zoekt op de vaste diepte `self.depth`, zoals in ticket 1 tot 5 (herhaalbaar voor tests en experimenten).
3. `timed=True` zoekt iteratief met een tijdsbudget. Dit is hoe `example_engine.py` draait.
4. De agent werkt op een kopie van het bord (`board.copy(stack=False)`). Een time-out midden in de zoekboom laat zo nooit een half teruggezet bord achter bij de aanroeper.

Iteratieve verdieping (`_iterative_deepening`)
1. Voor diepte 1, 2, ... tot `self.depth`: zoek met `_search_root`.
2. Diepte 1 krijgt geen deadline. Zo is er altijd een zet, ook bij bijna geen tijd.
3. `minimax` controleert elke 64 aanroepen de klok en gooit `SearchTimeout` als de deadline voorbij is. Een onvolledige diepte wordt weggegooid; de beste zet van de vorige diepte blijft staan.
4. De beste zet van de vorige diepte wordt op de wortel als eerste bekeken. Het resultaat is dezelfde zet, maar de snoei werkt beter.
5. Stopcriteria: een gedwongen mat is gevonden (score van minstens 10000), of er is al meer dan de helft van het budget gebruikt. Een volgende diepte kost een veelvoud van de vorige en zou toch afgebroken worden.

Het budget (`_time_budget`, in seconden)
1. `movetime` van de GUI: `movetime / 1000 - 0.05`.
2. Anders de klok van de speler aan zet: `resterend / movestogo + 0.8 * increment`, met `movestogo` standaard 30 en nooit meer dan 90% van de resterende tijd.
3. Zonder klokinfo (bijvoorbeeld `go infinite`): `time_limit_move`.
4. In alle gevallen is het budget minimaal 0,05 s en maximaal `time_limit_move` (5,0 s in `example_engine.py`). `time_limit_move` is dus het maximum per zet.

De `Depth`-optie. Standaard is dit de vaste diepte. In `timed`-modus is het de maximale diepte, en de optiedefinitie staat nu per agent, zodat de standaardwaarde de ingestelde diepte is. In `example_engine.py` meldt de bot `option name Depth type spin default 8 min 1 max 8`.

**Resultaat (metingen op mijn computer)**

Bereikte diepte en tijd voor `movetime`:
Beginstelling, 100 ms: diepte 4 in 0,05 s.
Beginstelling, 500 ms: diepte 5 in 0,35 s.
Beginstelling, 2000 ms: diepte 5 in 1,95 s (diepte 6 begon nog en werd afgebroken).
Middenspelstelling, 100 ms: diepte 3 in 0,03 s.
Middenspelstelling, 500 ms: diepte 4 in 0,45 s.
Middenspelstelling, 2000 ms: diepte 5 in 0,98 s.

In een proef van 10 partijen met 100 ms per zet tegen een willekeurige bot (wit en zwart afwisselend): 9 winst, 1 remise, 0 verlies, langste zet 0,05 s. Dit is een proef, geen meting met betrouwbaarheidsinterval. De remise komt van de evaluatie, die alleen materiaal telt en daardoor een gewonnen eindspel niet altijd kan afmaken.

UCI-controle: `go wtime 60000 btime 60000`, `go movetime 300` en `go depth 3` geven alle drie een `bestmove`.

**Tests (nieuw)**
- Budget uit `movetime`, met `time_limit_move` als maximum.
- Budget uit de klok voor wit en voor zwart (`wtime`/`btime`, `winc`).
- Budget zonder klokinfo, en met bijna geen tijd (minimum 0,05 s).
- Een gezochte zet met `movetime` 300 duurt minder dan 1 s, is legaal, laat het bord ongewijzigd en haalt minstens diepte 2.
- Met `movetime` 1 komt diepte 1 toch klaar en is de zet legaal.
- Een verstreken deadline gooit de onvolledige diepte weg en geeft een legale zet.
- Iteratieve verdieping op diepte 3 geeft een zet met dezelfde waarde als de gewone-minimax-referentie.
- Bij mat in 1 stopt de zoektocht op diepte 1.
- `go depth 1` in `timed`-modus is een vaste diepte (20 aanroepen).

**Bekende beperkingen (bewust nog niet opgelost)**
- Nog geen quiescence-search: aan de horizon kan een ruil verkeerd ingeschat worden (aangepakt in ticket 8, standaard uit).
- De evaluatie telt alleen materiaal. Er zijn geen positionele termen, dus de opening en het eindspel blijven zwak.
- Er is geen transpositietabel, dus dezelfde stelling wordt meermaals doorgerekend.
- De tijdscontrole kijkt elke 64 aanroepen naar de klok. Bij zeer korte `movetime` kan de bot daardoor een paar milliseconden overschrijden.
- De bot geeft geen `info`-regels (diepte, score) door aan de GUI.


### Ticket 6, uitbreiding: tijdsbeheer per fase (stap 2 en 3 gebouwd, nog niet gemeten)

**Doel.** De bot gebruikt meer denktijd waar het nodig is (middenspel, daarna eindspel) en zoekt daar dus dieper dan de huidige ~3 plies, zonder de klok te overschrijden. De zoeklus van `_iterative_deepening` blijft hetzelfde; het gaat om `_time_budget` en de stopregel.

**Wat er nu gebeurt (uit de code gelezen, nog niet gemeten)**
- `example_engine.py` maakt de agent aan als `ChessAgent(EndgameUtility(), 60, depth=30, timed=True, use_opening=True, use_quiescence=True)`. De "3" is geen ingestelde grens: `depth=30` is alleen een bovengrens. De bereikte diepte volgt uit budget en snelheid. (De tekst hierboven over `MaterialUtility()`, 5,0 s en `depth=8` is de toestand van toen.)
- `_time_budget` geeft in elke fase hetzelfde: `resterend / movestogo + 0.8 * increment`, met `movestogo = 30`, gecapt op `time_limit_move` en 90 % van de resterende tijd. Er zit geen fase in.
- In de opening speelt `_opening_move` (heuristiek, geen zoeken). Met een echte klok (`wtime`/`btime`) blijft die tijd op de klok staan en zit ze later in `resterend`. Met `movetime` (zoals `match.py` nu doet) gaat ze verloren.
- De stopregel `budget * 0.5` stopt vaak na diepte 3 of 4 terwijl er tijd over is.
- De snelheid (knopen per seconde in Python) bepaalt ook hoe ver een budget komt; dat valt buiten deze uitbreiding.

**Stappen**
1. **Meten (baseline), nog niets veranderen.** Bewaar per zet `last_budget`, `last_elapsed`, `last_depth`, `nodes` en `phase_value` (uit `heuristics/endgame.py`); laat `match.py` dit naar `reports/tijd_baseline.csv` schrijven. Speel met een echte klok (bv. 60 s + 1 s increment), niet met `movetime`: anders kan tijd niet naar het middenspel schuiven. Rapporteer gemiddelde `last_depth`, knopen per seconde en het aandeel van het budget dat echt gebruikt wordt, per fasebucket (middenspel `phase >= EG_BLEND_FROM`, blendzone, eindspel `phase <= EG_BLEND_TO`).
2. **Budget per fase.** Alleen in de klok-tak van `_time_budget` (`movetime` blijft gelijk). Nieuwe constanten in `heuristics/config.py`: `TIME_FACTOR_MG` en `TIME_FACTOR_EG` (beginwaarden 1,5 en 1,2, gokken die je in stap 4 kalibreert). De factor wordt net als in `evaluate_game` lineair gemengd tussen `EG_BLEND_FROM` en `EG_BLEND_TO`, zodat het budget niet springt. Daarna dezelfde caps als nu. Controleer in de CSV dat het budget in zet 12 hoger is dan in zet 2 bij dezelfde klokstart (de openingstijd zit in `resterend`).
3. **Slimmere stopregel.** Vervang `budget * 0.5` door een schatting: houd `t(d)` en `t(d-1)` bij, schat `b = t(d) / t(d-1)` (tussen 2 en 8) en start diepte `d+1` alleen als `t(d) * b` kleiner is dan de rest van het budget. Diepte 1 blijft zonder deadline; `SearchTimeout` en `_tick` blijven ongewijzigd (ze vangen een foute schatting op).
4. **Kalibratie.** Stap 2 en 3 afzonderlijk meten tegen de baseline (één ding tegelijk). Probeer `TIME_FACTOR_MG` = 1,0 / 1,5 / 2,0. Let op `last_depth`, partijen waarin de klok onder ~5 s komt, en de uitslag. Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 en tegen de vorige versie, zelfde klok, W/D/L met interval, verloren op tijd = 0.

**Wat er gebouwd is (4 december)**
- `heuristics/config.py`: `TIME_FACTOR_MG = 1.5`, `TIME_FACTOR_EG = 1.2` (gokken, te kalibreren).
- `chess_agent.py`: `_time_factor(board)` (lineaire blend op `phase_value`, zelfde grenzen als `evaluate_game`), gebruikt in de klok-tak van `_time_budget`; `_next_depth_fits(t, t_prev, rest)` vervangt de regel `budget * 0.5` in `_iterative_deepening`.
- Nog niet gedaan: stap 1 (CSV met `last_budget`, `last_depth`, knopen per seconde en een match met echte klok) en stap 4 (kalibratie, wedstrijden). Zonder die meting is niet bewezen dat het middenspel dieper zoekt.
- Gevolg voor oude tests: `test_budget_from_clock_white_and_black` verwacht nu het budget maal `TIME_FACTOR_MG` (startstelling = fase 1,0).

**Tests (eerst schrijven)** in `tests/zoeker/test_tijdsbeheer.py`
- `_time_budget` met `movetime` geeft hetzelfde als vroeger.
- Met `wtime` is het budget in een middenspelstelling groter dan in een eindspelstelling, en verschilt het van de oude waarde met precies de factor.
- Continuïteit: een kleine stap in fase geeft een kleine stap in budget (ook bij `EG_BLEND_FROM` en `EG_BLEND_TO`).
- Caps: nooit meer dan `0.9 * resterend` of `time_limit_move`, nooit minder dan `MIN_BUDGET`.
- Stopregel met vaste `t(d)`-waarden (nep-klok): `d+1` start niet als de schatting groter is dan de rest, wel als ze kleiner is.
- Diepte 1 komt altijd klaar, ook bij `MIN_BUDGET`.
- `timed=False` en `go depth N` blijven ongewijzigd en deterministisch; alle bestaande tests blijven groen.

**Klaar als** de baseline-CSV en de nieuwe CSV bestaan (`reports/`), de gemiddelde `last_depth` in het middenspel hoger is dan in de baseline zonder verloren-op-tijd-partijen, de wedstrijd tegen de vorige versie niet slechter is (interval vermeld), en deze sectie is aangevuld met de cijfers.

**Buiten deze uitbreiding (later, apart):** snelheid van de zoeker (transpositietabel, killer moves en history, nullmove-pruning, aspiration windows), die bij gelijk budget meer diepte geeft; tijd verlengen als de beste zet tussen twee dieptes verandert, met een harde grens van 2x het budget.

---

## Ticket 7: Wedstrijdscript tegen Stockfish (de meetlat)

**Doel.** Meten hoe goed de bot is door hem partijen tegen Stockfish te laten spelen en daar een score met interval van te maken. Elk volgend ticket (quiescence, netwerk, policy, RL) wordt hiermee vergeleken.

**Waarom nu.** Zonder meting weet je niet of een verbetering echt helpt. Een proef van 10 partijen met 9 winst gaf eerder een interval van 71 tot 100%. Daarmee zie je geen verbetering. Dit ticket bouwt het gereedschap, volgens je eigen regels: minstens 20 partijen, met interval, één verandering tegelijk.

**Wat er veranderd is**
- `fiveaichess/match/wedstrijd.py` (nieuw): de logica, testbaar zonder Stockfish.
- `scripts/match/play_match.py` (nieuw): het opdrachtregel-script.
- `tests/match/test_match.py` en `tests/match/fake_uci_engine.py` (nieuw): 20 tests en een nep-UCI-engine (50 tests in totaal).
- `README.md`: rij in de scriptstabel en een korte sectie.

**Hoe het werkt**

Partijen (`play_game`, `run_match`)
1. De bot en de tegenstander zijn functies `bord -> zet of remiseclaim`. De bot krijgt via `movetime` een vaste denktijd per zet (`--bot-time`).
2. De kleuren wisselen af. Partij 0 heeft de bot als wit, partij 1 als zwart, enzovoort.
3. Elke partij start met een paar willekeurige zetten (`--opening-plies`, standaard 4). Dat is geen openingsboek. Gepaarde openingen: partij 2k en 2k+1 hebben dezelfde opening met omgewisselde kleuren, zodat een gunstige of ongunstige opening de uitslag niet scheeftrekt. Daarom moet `--games` even zijn.
4. Automatische remises (zoals vijfvoudige herhaling of 75 zetten) eindigen direct. Een claimbare remise (drievoudige herhaling of 50 zetten) eindigt alleen als de speler aan zet haar claimt. ChessAgent vergelijkt de claim met zijn zoekscore; Stockfish claimt als zijn analyse geen voordeel laat zien. Na `--max-plies` (standaard 200) wordt een partij afgebroken en telt als remise, apart gemeld.
5. Een illegale zet of ongeldige remiseclaim van een speler geeft een duidelijke `ValueError`.
6. De score is steeds vanuit de bot: winst 1, remise 0,5, verlies 0.

Samenvatting (`summarize`, `break_even_level`)
1. Score = (winst + remise / 2) / aantal partijen.
2. Interval: bootstrap over de partijen (95%, 2000 herhalingen, vaste seed). Je trekt opnieuw steekproeven van gelijke grootte uit je uitslagen en kijkt hoe de score schommelt. Remises worden zo vanzelf goed behandeld.
3. Break-even niveau: het hoogste Skill Level waar de score minstens 0,5 is.

Stockfish (`StockfishPlayer`)
1. Start de engine via UCI, zet `Skill Level` en legt de naam vast die Stockfish zelf meldt (`id name`), voor het logboek.
2. Voor elke partij wordt een nieuw `game`-id doorgegeven, waardoor `ucinewgame` gestuurd wordt en de hash leeg begint.
3. Denktijd per zet: `--sf-time` (standaard 0,05 s).

**Wat Skill Level betekent (uit de broncode in jouw Stockfish-map)**
- In `search.h` staat dat Skill Level 0 tot 19 ruwweg overeenkomt met CCRL Blitz Elo 1320 tot 3190.
- `time_to_pick(depth)` is `depth == 1 + int(level)`: de zet wordt gekozen bij zoekdiepte niveau + 1, uit minstens 4 kandidaten (MultiPV) met een willekeurig element.
- Gevolg: bij lage niveaus doet extra denktijd van Stockfish er weinig toe, dus `--sf-time` mag klein blijven. De uitslag hangt wel af van de denktijd en diepte van de bot, die dus in het logboek staan.
- De betekenis van een niveau hangt van de Stockfish-versie af. Gebruik dus telkens dezelfde engine.

**Uitvoer**
- Terminal: per partij de uitslag, daarna per niveau W/R/V, score en interval, en het break-even niveau.
- `../reports/Games/match.pgn`: alle partijen (nieuw bestand bij elke run), met de header `SkillLevel` en een opmerking waar de willekeurige opening eindigt. Handig om verliezen na te kijken in En Croissant.
- `reports/results.csv`: één rij per niveau met datum, label, engineversie, instellingen van de bot, seed en uitslag. Dit is je experimentenlogboek; gebruik `--label` om de versie te benoemen.

**Gebruik** (vanuit de map `5AI-Chess-bot-main`, met de `.venv` waarin `python-chess` staat)

```
python scripts\match\play_match.py --stockfish "C:\Users\vande\OneDrive\Documenten\UA ingenieur\3de jaarsvakken\AI\ChessBot\stockfish-windows-x86-64-universal (1)\stockfish\stockfish-windows-x86-64-universal.exe" --games 20 --skills 0,2,4,6 --label "ticket 6"
```

Opties: `--skills` (0 tot 20), `--games` (even, standaard 20), `--bot-time` (0,1 s), `--bot-depth` (8), `--bot-fixed-depth N` (vaste diepte in plaats van de klok), `--sf-time` (0,05 s), `--opening-plies` (4), `--max-plies` (200), `--seed` (1), `--out`, `--csv`, `--label`. Het pad kan ook in `STOCKFISH_PATH` of `UCI_ENGINE_PATH` staan.

**Hoe je de uitslag leest**
- Met 20 partijen is het interval breed: bij een score van 90% loopt het ruwweg van 75 tot 100%. Een kleine verbetering zie je daar niet in. Voor "versie B is beter dan A" zijn 50 tot 100 partijen per niveau nodig (`--games 50` of meer).
- Een score van 1,00 met interval 1,00 tot 1,00 betekent dat dat niveau te makkelijk is. Kijk naar een hoger niveau.
- Het break-even niveau is de maatstaf om versies te vergelijken, bijvoorbeeld "ticket 6: niveau 3". Er is bewust geen Elo-schatting: die geeft schijnzekerheid bij kleine steekproeven en korte denktijden.
- Vergelijk alleen runs met dezelfde engine, `--bot-time`, `--sf-time`, `--opening-plies` en `--seed`.

**Tests (nieuw, 20 stuks)**
- Interval: 10 winsten geven score 1,0 met interval 1,0 tot 1,0; gelijk aantal winst en verlies geeft 0,5; remises tellen; meer partijen geven een smaller interval; dezelfde seed geeft hetzelfde interval.
- Break-even niveau en een lege lijst.
- Willekeurige opening is herhaalbaar en niet afgelopen.
- Uitslag vanuit de bot, voor zwart en voor wit (dwaas mat), afbreken op het maximum aantal plies, illegale zet, en de opening wordt eerst gespeeld.
- Een match is herhaalbaar, de openingen zijn gepaard en de kleuren wisselen.
- De ChessAgent wint minstens de helft tegen de willekeurige speler; callbacks worden aangeroepen.
- PGN is terug te lezen, het CSV-logboek krijgt de kop één keer.
- `StockfishPlayer` en het hele script werken met een nep-UCI-engine (`tests/match/fake_uci_engine.py`) die `Skill Level` en een naam kent. Slechte argumenten (oneven aantal partijen, niveau 25) geven een foutmelding.

**Nulmeting (ticket 6, eerste echte run).** Stockfish 19, 20 partijen per niveau, bot 0,1 s per zet (max. diepte 8), Stockfish 0,05 s per zet, 4 willekeurige openingszetten, seed 1:

- Skill Level 0: 0 winst, 4 remise, 16 verlies. Score 0,100 (interval 0,025 tot 0,200). 3 partijen afgebroken, gemiddeld 103 plies.
- Skill Level 2: score 0,050 (0,000 tot 0,125).
- Skill Level 4: score 0,000.
- Skill Level 6: score 0,025 (0,000 tot 0,075).

Conclusie: de bot verliest al tegen Skill Level 0. Dat ligt vooral aan de evaluatie, die alleen materiaal telt. De niveaus 2, 4 en 6 zeggen daarom nog niets; voor vergelijkingen tussen versies is `--skills 0 --games 50` bruikbaarder. De rijen staan in `reports/results.csv` met label `ticket 6`.

**Wat niet in mijn omgeving getest is.** Een run met de echte `stockfish-windows-x86-64-universal.exe` kon ik zelf niet starten (Windows-programma). De Stockfish-aansturing is getest met de nep-engine; de echte run is daarna door jou gedaan (zie de nulmeting hierboven).

**Bekende beperkingen (bewust nog niet opgelost)**
- Geen Elo-schatting en geen statistische toets tussen twee versies; je vergelijkt de intervallen.
- Geen parallelle partijen (opgelost in ticket 7b). Schatting (niet gemeten): 20 partijen op 0,1 s per zet duren ongeveer 2 minuten per niveau.
- Willekeurige openingen van 4 plies zijn geen gewogen openingsset; gepaarde kleuren compenseren dat grotendeels.
- Stockfish draait met standaardinstellingen (1 thread, 16 MB hash). `UCI_LimitStrength` en `UCI_Elo` worden niet gebruikt.
- `reports/` staat niet in `.gitignore`.


---

## Ticket 7b: Meerdere partijen tegelijk (`--workers`)

**Doel.** De metingen duurden lang, omdat de partijen na elkaar werden gespeeld. Met `--workers N` speelt het script N partijparen tegelijk.

**Wat er veranderd is**
- `scripts/match/play_match.py` heeft de optie `--workers` (standaard 1, minstens 1). Een paar is partij 2k en 2k+1: dezelfde willekeurige opening met omgewisselde kleuren. Elk paar draait in een eigen proces met een eigen bot en een eigen Stockfish, via een `multiprocessing.Pool` (bij 1 worker zonder pool).
- `run_match` in `fiveaichess/match/wedstrijd.py` heeft een optie `ids`, zodat een proces alleen zijn eigen partijnummers speelt. De opening hangt nog steeds van `seed` en het paarnummer af.
- Elk paar krijgt een eigen zaad voor de bot (`seed + paarnummer`). De uitslag hangt dus niet af van het aantal workers, maar dezelfde `--seed` geeft iets andere partijen dan vóór dit ticket.
- Partijen worden op de console getoond zodra een paar klaar is. In het PGN-bestand en het CSV-logboek staan ze daarna weer op volgorde.
- Test: `test_cli_workers_gives_same_games_as_sequential` (4 partijen met 1 en met 2 workers: zelfde aantal partijen, zelfde witspeler en zwartspeler per partij, en `--workers 0` wordt geweigerd). Totaal nu 252 tests.

**Gebruik**
```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --bot-midgame --workers 4 --label "openingen + middenspel" --out reports\m_open_mid.pgn
```

**Let op: de klok.** De bot zoekt met een tijdslimiet per zet. Staan er meer processen aan dan er vrije CPU-kernen zijn, dan krijgt de bot minder rekenkracht en speelt hij zwakker. Kies N rond je aantal kernen min 1 of 2, of meet met `--bot-fixed-depth`, waar dit niet speelt. Het script waarschuwt hiervoor bij `--workers` groter dan 1 zonder vaste diepte.

**Niet gecontroleerd**
- Niet gedraaid met het echte Stockfish.
- De test ziet niet of het zaad per paar goed doorgegeven wordt, omdat de nep-engine daar niet op reageert.
- De volgorde in het PGN is gecontroleerd via de spelers per partij, niet via de zetten zelf.

---

## Ticket 8: Quiescence-search

**Doel.** Aan de horizon van de zoekboom niet meteen de materiaalwaarde nemen, maar eerst de slagen laten uitspelen tot de stelling rustig is. Zo ziet de bot dat een geslagen stuk direct teruggepakt wordt (het horizoneffect uit ticket 1 en 6).

**Waarom nu.** Elke latere verbetering (netwerk, policy, RL) wordt gemeten op een bot die geen ruilen verkeerd inschat. Zonder dit meet je vooral hoe vaak de horizon een ruil verprutst.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py` (door jou geschreven, door mij nagekeken): `MAX_QUIESCENCE_DEPTH = 8`, de parameter `use_quiescence` (standaard `False`), `_capture_moves`, `_quiescence` en `quiescence_search`. In `minimax` roept `depth == 0` de quiescence aan als de optie aanstaat.
- `tests/zoeker/test_quiescence.py`: 32 tests (nieuw geschreven, zie hieronder). In totaal 82 tests.

**Hoe het werkt**
1. `_capture_moves` geeft alle legale slagzetten (en-passant inbegrepen, want `is_capture` telt die mee), beste slag eerst volgens MVV-LVA (`_capture_score` uit ticket 4).
2. `_quiescence(board, alpha, beta, depth)` is een negamax: score en venster zijn vanuit de speler aan zet.
   - Schaakmat voor de speler aan zet: `-MATE_SCORE`.
   - Stand pat: de statische waarde, voor zwart met omgekeerd teken. De speler aan zet mag besluiten niet te slaan. Is die waarde al `>= beta`, dan stopt de zoektocht (`return beta`). Anders wordt `alpha` minstens de stand pat.
   - Op diepte 0 of zonder slagzetten: `return alpha`.
   - Anders: elke slag uitspelen met `-_quiescence(-beta, -alpha, depth - 1)`; een score `>= beta` snijdt af, een betere score verhoogt `alpha`.
   - Dit is fail-hard: het resultaat ligt altijd tussen `alpha` en `beta`.
3. `quiescence_search` is de ingang voor `minimax`. `minimax` rekent vanuit wit, dus hier wordt het perspectief omgezet: voor zwart aan zet worden venster en resultaat gespiegeld (`-_quiescence(-beta, -alpha)`).
4. `_tick()` staat in `_quiescence`, zodat de tijdslimiet ook in de rustzoek werkt.

**Wat er onderweg fout liep (en nu opgelost is).** Dit staat hier omdat dezelfde fouten later makkelijk terugkomen:
- Perspectief: een negamax-functie in een minimax die vanuit wit rekent. Zonder omzetting van venster en resultaat krijgt zwart een verkeerd venster en een verkeerd teken, en snijdt de zoektocht verkeerd af.
- De matscore moest in negamax altijd negatief zijn voor de speler aan zet (`-MATE_SCORE`), ongeacht de kleur.
- `sort(..., reverse=True)` met een al negatieve sleutel draaide de ordening om: het paard keek eerst naar de pion in plaats van naar de dame.
- `_tick()` ontbrak, waardoor de bot de tijdslimiet kon overschrijden.
- De recursie riep `quiescence_search` aan in plaats van `_quiescence`. Het perspectief werd dan bij elke stap opnieuw omgezet (tweemaal een teken omdraaien heft zichzelf op), waardoor de slagzetten nooit iets opleverden.

**Tests (32, `tests/zoeker/test_quiescence.py`)**
- `_capture_moves`: leeg in de beginstelling, alleen slagen, beste slachtoffer eerst, en-passant erbij, bord ongewijzigd.
- Waarde: rustige stelling is gelijk aan de statische waarde; een vrije pion (+1); een hangende dame voor wit (+5) en voor zwart (-5); spiegelstellingen geven tegengestelde waarden; een beschermde pion wordt niet geslagen (wit en zwart); een slagreeks wordt gevolgd; diepte 0 is de stand pat.
- Mat: een slag die mat zet geeft `MATE_SCORE`; de speler aan zet die mat staat geeft de slechtste waarde, voor wit en zwart.
- Venster: `beta`-afsnijding, `alpha` als ondergrens, en het venster blijft vanuit wit gezien als zwart aan zet is.
- Referentie: een trage, onafhankelijke quiescence (gewone minimax over de slagzetten, zonder alpha-beta) geeft dezelfde waarde op 25 willekeurige stellingen, en met willekeurige vensters is het resultaat de ware waarde begrensd tot `[alpha, beta]`.
- Klok: knopen worden geteld en een verstreken deadline gooit `SearchTimeout`.
- Koppeling met minimax: de optie staat standaard uit; zonder quiescence slaat de dame op diepte 1 een beschermde pion (verliest de dame); met quiescence niet, voor wit en voor zwart; een gratis dame wordt nog steeds genomen; de bot speelt legale zetten en laat het bord ongewijzigd.
- Controle van de tests zelf: vijf bekende fouten (recursie via de buitenste functie, matscore met kleur, omgekeerde ordening, `_tick` weg, stand pat niet omdraaien voor zwart) zijn één voor één in een kopie ingebouwd. Elke fout laat minstens één test falen (1 tot 8 tests).

**Bevinding bij het nakijken.** `tests/zoeker/test_quiescence.py` bevatte op 30 november een kopie van `chess_agent.py` in plaats van tests (pytest vond daardoor 0 tests, zonder foutmelding). Het bestand is vervangen door de echte tests. Draai na elke wijziging `python -m pytest -q tests` en controleer dat het aantal tests klopt (nu 82).

**Gebruik.** `use_quiescence` staat standaard uit. In code: `ChessAgent(MaterialUtility(), 5.0, depth=8, timed=True, use_quiescence=True)`. In `scripts/match/play_match.py` zet je het aan met `--bot-quiescence` (nieuw; de uitvoer meldt dan "met quiescence"). `fiveaichess/engines/example_engine.py` zet de optie nog niet aan, dus de bot in En Croissant speelt nog zonder quiescence.

**Meting tegen Stockfish.** Stockfish 19, Skill Level 0, 50 partijen per run, bot 0,1 s per zet (max. diepte 8), Stockfish 0,05 s per zet, 4 willekeurige openingszetten, seed 1. Beide runs zijn identiek behalve de quiescence. Rijen in `reports/results.csv`, labels `ticket 8 zonder q` en `ticket 8 met q`.

- Zonder quiescence: 5 winst, 5 remise, 40 verlies. Score 0,150 (interval 0,060 tot 0,240). 1 partij afgebroken, gemiddeld 75,3 plies.
- Met quiescence: 6 winst, 1 remise, 43 verlies. Score 0,130 (interval 0,040 tot 0,220). 1 partij afgebroken, gemiddeld 72,1 plies.
- Ter vergelijking, ticket 6 (20 partijen, zonder quiescence): score 0,100 (0,025 tot 0,200).

**Conclusie.** Er is geen meetbaar verschil. De scores (0,150 en 0,130) liggen ver binnen elkaars interval, dus het verschil van 2 procentpunten is ruis. Quiescence maakt de bot hier dus niet aantoonbaar sterker, maar ook niet zwakker. Het ticket is wel af: de code is correct (tests) en de meting is gedaan.

**Mogelijke redenen (nog niet onderzocht, dus geen vaststaande verklaring)**
- De evaluatie telt alleen materiaal. Zolang een stelling slechts wordt beoordeeld op stukken tellen, wint de bot nauwelijks door ruilen beter in te schatten.
- Bij 0,1 s per zet kost de rustzoek extra knopen en haalt de bot daardoor minder diepte. De winst van rustige stellingen en het verlies aan diepte kunnen elkaar opheffen.
- De meting is gedaan bij Skill Level 0 (het zwakste niveau) en met één seed. Meer partijen of een tweede seed geven meer zekerheid.
- De remises verschillen (5 tegen 1), maar met deze aantallen is ook dat niet betrouwbaar.

**Hoe verder.** De volgende stap in het plan (dataset, netwerk-evaluatie) pakt het eerste punt aan: een betere evaluatie. Quiescence blijft zinvol zodra de evaluatie meer is dan materiaal tellen, omdat een netwerk dat rustige stellingen beter beoordeelt, die rustige stellingen ook nodig heeft. Daarom blijft `use_quiescence` in de code (standaard uit). Na ticket 11 kan de meting met dezelfde instellingen herhaald worden.

**Bekende beperkingen (bewust nog niet opgelost)**
- Staat de speler aan zet schaak, dan wordt toch "stand pat" toegestaan; de schaakontsnappingen worden niet bekeken.
- Alleen slagen worden verlengd, geen promoties en geen schaakzetten.
- Pat en onvoldoende materiaal worden in de rustzoek niet herkend (wel in `minimax` op het blad zelf).
- Geen delta-pruning of SEE; elke slag wordt bekeken, ook een kansloze.
- De rustzoek kost extra knopen, dus bij gelijke denktijd haalt de bot minder diepte.
- De docstring van `_capture_moves` zegt nog "in willekeurige volgorde", maar de lijst staat op MVV-LVA.

---

## Ticket 9: Heuristics, basis en Engelse openingsheuristic

**Doel.** De bot speelt de opening met algemene regels van de Engelse opening in plaats van vaste zetten, en weet wanneer de opening voorbij is. Het is de basis voor de heuristics in tickets 10 en 11: per stelling een score per zet uit regelgetallen, met gewichten in één configuratiebestand zodat het netwerk ze later kan bijsturen.

**Bronnen.** `claude/specs/01_engelse_opening_profiel.md` (profiel, doelen, reactie op de tegenstander), `claude/specs/02_fase_einde_tests_kalibratie.md` (einde van de opening) en `claude/fase_overgangen_plan.md`. Regels uit die specs: alles uit het bord afleiden, geen openingsboek, alle gewichten in een configbestand, veiligheid altijd eerst.

**Wat er veranderd is**
- `fiveaichess/heuristics/config.py` (nieuw): alle gewichten en drempels als beginwaarden.
- `fiveaichess/heuristics/opening.py` (nieuw): features, profiel, tegenstandertoestand, einde van de opening en `rank_moves`.
- `fiveaichess/agents/chess_agent.py`: nieuwe parameter `use_opening` (standaard `False`), `_safe_moves` en `_opening_move`. In `calculate_move` komt de openingscontrole vóór het kopiëren van het bord, omdat de zettenlijst nodig is om de opening te vergrendelen.
- `scripts/match/play_match.py`: schakelaar `--bot-opening`.
- `scripts/match/analyse_opening.py` (nieuw): meet de openingskwaliteit uit PGN-bestanden (materiaal, ontwikkeling, rokade, 1.c4).
- `tests/heuristieken/test_opening.py` (nieuw): 27 tests. In totaal 109 tests (met ticket 9b: zie daar).

**Hoe het werkt**

Score van een zet (`move_score`): de som van drie delen, bepaald op de stelling ná de zet, vanuit de speler die de zet doet.
1. Algemene features, elk met een gewicht uit `config.GENERAL`: eigen pionnen in het centrum, aantal middenvelden dat we aanvallen, ontwikkelingsvoorsprong (eigen ontwikkelde lichte stukken min die van de tegenstander), vroege dame, gerokeerd en rokaderecht kwijt zonder rokade.
2. Profielscore (`profile_score`): de som van de behaalde doelen min de straffen van het actieve profiel.
3. Een kleine drukbonus afhankelijk van de toestand van de tegenstander.

Profiel (`active_profile`), allemaal uit het bord:
- Wit: actief als er een pion op c4 staat en geen witte pion op d4 of e4. Een afwijking (bijvoorbeeld d4) schakelt het profiel af, en omdat de profielscore dan wegvalt, scoort zo'n zet duidelijk lager.
- Zwart tegen 1.c4: het omgekeerde profiel (...e5, ...Pc6, ...Pf6, ...d5 of ...g6 met ...Lg7).
- Zwart met een ...c5-opstelling: hetzelfde Engelse profiel via een gespiegeld bord (`board.mirror()`), zodat de regels maar één keer geschreven zijn.
- Doelen voor wit: c4 3,0; Pc3 2,0; g3 en Lg2 samen 2,0; Pf3 1,5; rokade vóór ply 14 0,5; pion op d3 of e3 1,0; Lg2 met open diagonaal 1,0. Straffen: eigen pion op e4 of f3 voor Lg2, en h- of f-pion verplaatst na de fianchetto, elk -1,0.
- Alle doelen tellen in elke volgorde (transpositie): de score hangt alleen van de stelling af.

Reactie op de tegenstander (`opponent_state`): `opp_center`, `opp_d5`, `opp_reversed`, `opp_symmetric`, `opp_flank`, afgeleid uit zijn pionnen. Alleen `opp_center` verhoogt de weging van centrumpionnen, centrumcontrole en ontwikkeling met 1,5; `opp_d5` en `opp_reversed` geven een bonus per eigen licht stuk dat d5 (en e5) aanvalt, maximaal 2 stukken.

Zet kiezen (`ChessAgent._opening_move`)
1. Veiligheid eerst (`_safe_moves`): voor elke zet een zoektocht van 2 plies met quiescence via de bestaande `minimax`. Zetten die meer dan 0,5 pion slechter zijn dan de beste (dus een weggegeven stuk of pion) vallen af. Er is geen aparte SEE-code nodig.
2. Van de overgebleven zetten rangschikt `rank_moves` alle legale zetten op score.
3. Zetten binnen 0,25 van de beste score gelden als gelijk; daaruit kiest de bot willekeurig met zijn eigen seed. Zo ontstaan variaties zonder vaste lijnen.

Einde van de opening (`opening_end`, geeft de letter van de trigger)
- A: ply 24 of meer.
- B: totale stukwaarde (start 78) kleiner dan of gelijk aan 90%. Eén ruil van lichte stukken (72) is nog opening, een tweede (66) niet.
- C: geen dames meer. In de praktijk valt dit samen met B, want zonder beide dames is het materiaal al 60.
- D: een stuk (geen pion) staat onder aanval door een minder waardevol stuk of is onbeschermd.
- E: beide kanten gerokeerd of zonder recht, minstens 4 ontwikkelde lichte stukken, en beide kanten met verbonden torens.
- Alleen als het profiel gespeeld is: F (minder dan 6 pionnen op de c-, d- en e-lijn samen, dus een centrumruil), G (eigen c-pion geruild) en H (doelen 1 tot en met 5 behaald en daarna 2 zetten gespeeld).
- Vergrendeld: `opening_end` loopt alle eerdere stellingen uit `board.move_stack` na. Zodra een trigger ooit afging, blijft de opening beëindigd, ook als de spanning later verdwijnt.

Daarna gebruikt de agent de gewone zoektocht.

**Zo ziet het eruit.** Drie openingen met de bot als wit en zwart (diepte 3, `use_opening=True`, seeds 1 tot 3) begonnen allemaal met 1.c4 e5 2.Pc3 Pc6 3.Pf3 Pf6. Daarna volgden g3, d3 of e3 (soms met Lg2), en bij twee van de drie partijen de rokade vóór zet 8. Dat lijkt op de Engelse opening, met variatie in de zetten na 3...Pf6. Na het einde van de opening (hier bij zet 7 tot 12, door trigger D) speelt de zoeker; die zetten zeggen niets over de heuristic.

**Tests (27, `tests/heuristieken/test_opening.py`)**
- Wit speelt 1.c4 als eerste zet, met duidelijk voorsprong op de rest. Zwart antwoordt op c4 met ...e5.
- Profiel actief na c4, uit na d4 of na c4 met d4; spiegeling voor zwart geeft dezelfde score.
- Transpositie: twee zettenvolgorden naar dezelfde stelling geven dezelfde score.
- Fianchetto: g3 en Lg2 samen leveren de gezamenlijke 2,0 op. Pion op f3 blokkeert Lg2 en verzwakt de vleugel (exacte score 5,0). Pion op e4 schakelt het profiel af.
- Tegenstandertoestand (zes gevallen) en de weging x1,5 bij `opp_center`.
- Einde van de opening: rustige stelling blijft opening; één lichte-stukruil nog, twee niet (B); ply 24 (A) en 23 niet; geen dames; pionruil op d5 (F); spanning (D) met vergrendeling na een terugtrekking; opstelling klaar met 2 zetten extra (H).
- Agent: speelt c4, laat het bord ongewijzigd, speelt nooit de loper die een stuk weggeeft (`...Lc5??` na 1.d4 e5 2.g3, terwijl de heuristic die zet net zo hoog scoort), geeft na de opening de zet aan de zoeker (gratis dame), staat standaard uit en speelt 16 legale zetten achter elkaar.
- Controle van de tests zelf: vier fouten zijn in een kopie ingebouwd (veiligheidsmarge op 1000, geen blokkeerstraf, geen vergrendeling, geen weging x1,5 bij `opp_center`). Elke fout laat minstens één test falen. De eerste versie van de veiligheids- en blokkeerstest ving de eerste twee fouten niet; ze zijn daarom herschreven.

**Eerste meting tegen Stockfish.** Stockfish 19, Skill Level 0, 50 partijen, bot 0,1 s per zet, 4 willekeurige openingszetten, seed 1, zonder quiescence. Label `ticket 9 met opening` in `reports/results.csv`.

- Met opening: 5 winst, 6 remise, 39 verlies. Score 0,160 (interval 0,080 tot 0,260), 3 afgebroken, gemiddeld 86,8 plies.
- Zonder opening (zelfde instellingen, ticket 8 zonder q): score 0,150 (0,060 tot 0,240), gemiddeld 75,3 plies.
- Conclusie: geen meetbaar verschil in score.

**Waarom deze meting de heuristic nauwelijks test.** `play_match.py` speelt eerst 4 willekeurige zetten voor beide kanten (bijvoorbeeld 1.b4 d6 2.f3 Pa6). Daarna pas begint de bot, in een stelling zonder pion op c4. Geteld in `../reports/Games/match_opening.pgn`: van de 2063 zetten van de bot kwamen er 159 (7,7%) van de heuristic, ongeveer 3 per partij. Alle andere zetten spelen de zoekboom en de veiligheidscontrole. De score meet dus vooral de zoeker.

**Openingskwaliteit (`scripts/match/analyse_opening.py`).** Dit script kijkt per partij naar de stelling 10 zetten (20 plies) nadat de willekeurige opening eindigde, vanuit de bot. Dezelfde 3 runs (50 partijen, 4 willekeurige zetten):

- Zonder opening (zonder q): gemiddeld 0,92 ontwikkelde lichte stukken, 0 keer gerokeerd, 7 partijen met 2 of meer materiaal verloren.
- Met quiescence: 1,06 ontwikkelde stukken, 0 keer gerokeerd, 5 partijen met materiaalverlies van 2 of meer.
- Met opening: 1,48 ontwikkelde stukken, 7 keer gerokeerd, 14 partijen met materiaalverlies van 2 of meer.

De heuristic ontwikkelt dus meer stukken en rokeert vaker, zoals bedoeld. Het aantal partijen met materiaalverlies is wel hoger (14 tegen 7). Dat komt niet door de heuristic: in 13 van de 14 partijen deed de zoekboom de zet die materiaal kostte, en maar 1 keer de heuristic. Met 50 partijen kan 14 tegen 7 ook toeval zijn, en de heuristic verandert de stellingen waarin de zoeker daarna speelt. Dit is dus geen bewijs voor of tegen, maar een reden om de volgende meting schoner op te zetten.

**Schone meting (nog te doen).** Draai twee runs met `--opening-plies 0`, één zonder en één met `--bot-opening` (commando's in `docs/Commands.md`). De bot speelt dan zelf vanaf de beginstelling, en `analyse_opening.py` telt hoe vaak de bot als wit met 1.c4 begint.

**Gebruik**
- In code: `ChessAgent(MaterialUtility(), 5.0, depth=8, timed=True, use_opening=True)`.
- Wedstrijd: `python scripts\match\play_match.py --stockfish "<pad>" --games 50 --skills 0 --bot-opening --label "ticket 9"` (de uitvoer meldt "met openingsheuristic").
- `example_engine.py` heeft de optie nog niet aan.

**Bewuste afwijkingen en beperkingen (niet verborgen)**
- g3 en Lg2 krijgen elk 1,0 in plaats van samen 2,0, anders is er geen gradient naar de fianchetto. De som blijft 2,0.
- Een pion op e4 schakelt het profiel af (spec 1, punt 2). De strafbepaling voor een geblokkeerde loper werkt daardoor in de praktijk alleen voor een pion op f3.
- Van de 10 features uit het oude project zijn er 6 gebouwd. Koningsrisico, pionnenschild, torenverbinding (als feature), randpionnen en herhaald stuk ontbreken. Herhaald stuk vraagt een zettenlijst, die de zoeker niet meekrijgt.
- Trigger D benadert "SEE > 0": een stuk onder aanval door een minder waardevol stuk of onbeschermd. Er is geen mat-in-2-controle.
- `opp_symmetric` en `opp_flank` worden herkend maar veranderen niets. `opp_gambit` bestaat niet: de veiligheidscontrole beslist.
- Het profiel schakelt niet apart af als de opstelling klaar is. Zolang de structuur blijft staan is de profielscore voor alle zetten gelijk, dus het stuurt niets meer.
- Zonder zettenlijst (positie uit een FEN) kan de opening alleen op de huidige stelling beoordeeld worden en is de vergrendeling niet mogelijk. In En Croissant en in `play_match.py` is er wel een zettenlijst.
- Alle gewichten zijn handgekozen beginwaarden. Er is nog niet gemeten of de bot hierdoor beter speelt, en het kalibratiescript (`calibrate_phase.py`) en de wedstrijdtest van spec 2 (minstens 50 partijen) zijn niet gebouwd.
- De FEN-regressie uit je eigen partij (8.Pxd5, 9.Dxd5, 10.Pg5) heb ik niet kunnen gebruiken omdat de FEN-reeks niet in deze map staat. De test met een stuk dat weggegeven zou worden vervangt hem.


## Ticket 9b: Italiaanse opening als tweede profiel

**Doel.** De openingsheuristic kent naast de Engelse opening ook de Italiaanse (1.e4 e5 2.Pf3 Pc6 3.Lc4), zodat de bot als wit meer dan één opening speelt en de ontwerpkeuzes van ticket 9 (profiel, toestand van de tegenstander, einde van de opening) voor een tweede, heel andere opening getest zijn.

**Bron.** `claude/specs/03_italiaans_opening_profiel.md`.

**Wat er veranderd is**
- `config.py`: `ITALIAN_GOALS`, `ITALIAN_BLACK_GOALS`, `ITALIAN_PENALTIES`, `E4_DEFENDED_BONUS`, de toestand `opp_d5_break` en `WHITE_PROFILES = ("english", "italian")`.
- `opening.py`: `_italian_flags` (wit) en `_italian_black_flags` (zwart), `_kind`/`active_profile(board, color, profiles)`, `_italian_state`, uitbreiding van `_profile_done` en `_trigger` (familie in plaats van een ja/nee), `rank_moves(board, profiles)`.
- `chess_agent.py`: bij zet 1 als wit kiest de bot willekeurig een profiel uit `WHITE_PROFILES` (met zijn eigen seed). Vanaf zet 2 beslist alleen het bord.
- `scripts/match/analyse_opening.py`: telt nu zowel 1.c4 als 1.e4 als eerste zet.
- `tests/heuristieken/test_opening.py`: 27 naar 43 tests. In totaal 125 tests.

**Hoe het werkt**
- Wit-profiel: actief met een pion op e4 zonder c4, zodra zwart ...e5 speelde (of direct na 1.e4). Doelen: e4 3,0; Pf3 2,0; loper op c4, b3 of a2 2,0; c3 1,0; d3 1,0; rokade vóór ply 14 0,5; Pbd2 of Te1 1,0. Straffen: Pg5 of d4 zonder c3 of een vroege h3/a4, telkens vóór 3 ontwikkelde lichte stukken.
- Zwart-profiel (bij 1.e4 e5): ...e5 3,0; ...Pf6 2,0; ...Pc6 1,0; loper op c5, b6 of a7 2,0; ...d6 1,0; rokade 0,5.
- Toestanden van zwart voor wit: `opp_d5_break`, `opp_bishop_attack` (...a6 of ...b5), `opp_early_queen`, `opp_two_knights` (e4 moet gedekt blijven, bonus 1,0) en `opp_symmetric`.
- Einde van de opening: dezelfde triggers als bij Engels. G betekent hier een open e-lijn, F een pionruil in het centrum, H de zeven doelen plus 4 plies.
- Een bord met pionnen op c4 én e4 heeft geen profiel (afwijking).

**Tests (16 nieuw).** Zwart antwoordt op 1.e4 met ...e5; profiel actief/uit (Siciliaans, d4, c4 plus e4); transpositie; terugtocht van de loper naar b3; Pg5 vroeg wel en later niet gestraft, plus de exacte straf (3,5); d4 zonder c3 en h3; vier toestanden en de vroege dame; e4 blijft gedekt na ...Pf6 (15 seeds); einde bij pionruil (F); H twee zetten na de opstelling; de agent kiest bij zet 1 zowel c4 als e4 en speelt na 1.e4 e5 een zet uit de Italiaanse lijst.
- Controle van de tests zelf: zes fouten in een kopie ingebouwd (alleen Engels repertoire, geen Pg5-straf, geen e4-bonus plus veiligheidsmarge 1000, geen ...e5-doel, loper-b3 telt niet, H-trigger weg). Twee overleefden eerst: de Pg5-straf (geen test voor de score) en de H-trigger (zwart haalde zijn eigen doelen en maskeerde het). Beide tests zijn aangescherpt; nu faalt bij elke fout minstens één test.

**Beperkingen**
- Zwart tegen de Italiaanse opening kent geen toestanden (`shortcut` in de code).
- `opening_end` gebruikt de zijde aan zet als standaardkleur; wie H voor een bepaalde kant wil testen, geeft die kleur mee.
- De bot kiest zijn eerste zet nu willekeurig tussen c4 en e4. Wie alleen Engels wil meten zet `WHITE_PROFILES = ("english",)` in `config.py`.
- Nog niet gemeten tegen Stockfish. De tests tonen dat de regels kloppen, niet dat de bot er sterker van wordt.


## Ticket 9c: Caro-Kann als zwart openingsprofiel

**Doel.** Een zwarte opening tegen 1.e4 (...c6 en ...d5, de lichtveldige loper naar buiten vóór ...e6), ook bruikbaar tegen 1.d4 als Slavisch. Het is het eerste profiel dat alleen voor zwart bestaat.

**Bron.** `claude/specs/04_caro_kann_opening_profiel.md`.

**Wat er veranderd is**
- `config.py`: `CARO_GOALS`, `CARO_PENALTIES`, `CARO_CASTLE_BEFORE_PLY` (16), `BLACK_VS_E4 = ("italian", "caro")` en twee toestandsfactoren (`opp_advance`, `opp_classical`).
- `opening.py`: `_caro` (profiel actief), `_caro_flags`, `_caro_state` (acht toestanden van wit), uitbreiding van `_kind`, `profile_score`, `opponent_state`, `_profile_done` en `_trigger` (familie `caro`).
- `chess_agent.py`: bij 1.e4 kiest de bot als zwart willekeurig tussen ...e5 en ...c6 (`BLACK_VS_E4`; met ticket 9d ook ...e6). Daarna beslist het bord.
- `tests/heuristieken/test_opening.py`: 43 naar 75 tests. In totaal 157 tests (met ticket 9d: zie daar).

**Hoe het werkt**
- Actief voor zwart: geen pion op e5 of c5, een d-pion op d7 of d5 (of al geruild, voor Klassiek), en ...c6 gespeeld of nog mogelijk met c7 en d7 op hun plek. Daarbij een witte pion op e4 of e5 (of een wit paard op e4), de Ruil-structuur (...cxd5), of de Slavische structuur (c6 en d5, nog geen ...e6). ...c6 gaat vóór ...d5 in het profiel, dus 1.e4 d5 (Scandinavisch) krijgt geen profiel en de bot kiest ...c6.
- Doelen: c6 3,0; d5 3,0; loper op f5, g4 of g6 2,0; ...e6 met de loper uit 1,5; paard op f6 of d7 2,0; tweede paard of loper op d6/e7 1,0; rokade vóór ply 16 0,5.
- Straffen: ...e6 met de loper nog op c8 -1,0; h-, g- of a-pion verplaatst vóór de basis klaar is -0,5; loper op f5 aangevallen zonder vrij veld op g6, g4 of d7 -1,0; ...f6 of ...b5 -0,5.
- Toestanden van wit (`_caro_state`): `opp_bishop_harass`, `opp_advance`, `opp_classical`, `opp_fantasy`, `opp_panov`, `opp_exchange`, `opp_slav_main`, `opp_london`, `opp_two_knights`. Alleen Advance en Klassiek verzwaren de ontwikkeling (x1,5); Advance ook de centrumpionnen. De overige worden herkend voor het netwerk later (ticket 13) maar wijzigen nu geen gewicht.
- Einde van de opening: de algemene triggers; F bij een pionruil in het centrum (bijvoorbeeld exd5 cxd5), G als de c-pion weg is, H twee zetten nadat doelen 1 tot en met 6 gehaald zijn.

**Tests (32 nieuw).** Activatie in elf stellingen (Caro, Advance, Ruil, Klassiek, Slavisch, Italiaans, ...c5, 1.c4 c6, Scandinavisch, 1.d4 d5, ...Dxd5); transpositie; 1.e4 met profiel Caro kiest ...c6 met ruime voorsprong; exacte scores (8,0 met loper vóór ...e6; 5,0 met ...e6 vóór de loper; 5,5 met ...h6); ...e6 ná de loper krijgt geen straf; loper zonder terugtrekveld; negen toestanden; weging x1,5 bij Advance; de e4-bonus van Italiaans geldt niet voor zwart; de loper blijft veilig tegen g4; einde F en H; de agent kiest na 1.e4 zowel ...e5 als ...c6 en speelt na 1.e4 c6 2.d4 de zet ...d5.
- Controle van de tests zelf: twaalf fouten in een kopie ingebouwd. Tien worden meteen gevangen. Eén (de controle of f5 echt wordt aangevallen bij `bishop_trapped`) overleefde en kreeg een nieuwe test met een niet-aangevallen loper; nu faalt die fout ook. G blijft over als dubbeling met F: valt de c-pion weg, dan zakt het aantal pionnen op c, d en e al onder de zes, dus G heeft in de praktijk geen eigen geval.

**Beperkingen**
- De varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish (de spec vraagt dat). Nog te doen.
- `opp_gambit` wordt niet herkend. Een ...c5-breuk zonder terugpakken schakelt het profiel af zonder aparte controle van de structuur.
- Niet gebouwd uit de spec: het afschakelen zodra de opstelling klaar én gerokeerd is, een eigen `max_ply` van 26 en de uitzondering op de straf voor ...e6 in de Advance-structuur.
- Een loper op g6 telt ook als "naar buiten" (de spec noemt f5 en g4), anders verliest de bot het doel zodra g4 de loper wegjaagt.
- Nog niet gemeten tegen Stockfish; de tests tonen dat de regels kloppen, niet dat de bot er sterker van wordt.


## Ticket 9d: Frans als zwart openingsprofiel

**Doel.** Een zwarte opening tegen 1.e4 met een pionketen (...e6 en ...d5), de pionbreuk ...c5 en een plan voor de passieve loper op c8. Het is de structuuropening naast het veiliger Caro-Kann.

**Bron.** `docs/specs/opening/05_frans_profiel.md`.

**Wat er veranderd is**
- `config.py`: `FRENCH_GOALS`, `FRENCH_PENALTIES`, `FRENCH_CASTLE_BEFORE_PLY` (16), vier toestandsfactoren en `BLACK_VS_E4 = ("italian", "caro", "french")`.
- `opening.py`: `_french` (profiel actief), `_french_flags`, `_french_state` (zeven toestanden van wit), uitbreiding van `_kind`, `profile_score`, `opponent_state`, `_profile_done` en `_trigger` (familie `french`). In `_caro` kwam de voorwaarde dat ...c6 nog mogelijk is alleen zolang zwart geen ...e6 speelde, zodat 1.e4 e6 niet naar Caro-Kann gaat.
- `tests/heuristieken/test_opening.py`: 75 naar 107 tests. In totaal 189 tests (met ticket 9e: zie daar).

**Hoe het werkt**
- Actief voor zwart: ...e6 gespeeld (of ...exd5), geen pion op e5, een d-pion op d7 of d5 (of geruild), en wit met een pion op e4 of e5 (of een paard op e4). Zonder ...d5 maar met ...c5 is het Siciliaans en blijft dat bij het Engelse profiel. ...c6 vóór ...e6 blijft Caro-Kann.
- Doelen: e6 3,0; d5 3,0; paard op f6 of c6 2,0; ...c5 (of c7 met paard op c6 en pion op d5) 2,0; tweede paard of loper op e7/d6 1,0; rokade vóór ply 16 0,5; plan voor de loper (niet meer op c8, of ...b6) 0,5.
- Straffen: ...dxe4 (d-lijn leeg zonder ruil) -0,5; h-, g- of a-pion vóór de basis klaar is -0,5; ...f5 of ...f6 vóór de basis klaar is -1,0; loper nog op c8 na ply 16 zonder ...b6 -0,5.
- Toestanden van wit, met prefix `fr_` omdat Caro-Kann dezelfde namen met andere gewichten gebruikt: `fr_kingside_attack` (Dg4, Dh5 of Pg5), `fr_advance`, `fr_winawer`, `fr_tarrasch`, `fr_classical`, `fr_exchange`, `fr_kia`. Gewicht x1,5: Advance op centrumcontrole (druk op d4), Tarrasch op ontwikkeling, Winawer en aanval op de koningsvleugel op rokade.
- Einde van de opening: de algemene triggers; F bij elke pionruil op de c-, d- of e-lijn (dxc5, exd5 exd5, ...dxe4); G als de f-pion geruild is (...fxe5), want dat laat F niet afgaan; H twee zetten nadat doelen 1 tot en met 6 gehaald zijn.

**Tests (32 nieuw).** Activatie in tien stellingen; ...e6 als eerste zet met ruime voorsprong; transpositie (1.d4 e6 2.e4 d5); exacte scores (8,0 met paard of ...c5; 5,5 na ...h6; 5,0 na ...f5; 10,0 na ...Pc6; 6,5 met ...b6; 9,5 met de loper nog op c8 na ply 16); ...dxe4 kost zijn straf (2,5); ...c5 in de Advance en dubbele pionnen na Lxc3+ bxc3 worden niet gestraft; zeven toestanden en de gewichten; de agent laat de loper op b4 niet staan na a3; einde F, G en H; de agent speelt ...d5 na 1.e4 e6 2.d4 en ...Pc6 daarna; na 1.e4 komen ...e5, ...c6 en ...e6 alle drie voor.
- Controle van de tests zelf: zestien fouten in een kopie ingebouwd. Vijf overleefden eerst (straf voor de loper op c8, plan voor de loper, de G-trigger en twee gewichten) en kregen een scherpere test. Daarna faalt bij elke fout minstens één test.

**Beperkingen**
- De varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish (de spec vraagt dat). Nog te doen.
- `opp_gambit` wordt niet herkend. `...c5 met steun` is een benadering (c7, paard op c6 en pion op d5). De Tarrasch-toestand is Pd2 met een witte pion op d4. De aanval op de koningsvleugel is Dg4, Dh5 of Pg5, zonder Ld3.
- Niet gebouwd uit de spec: het afschakelen zodra de opstelling klaar én gerokeerd is, een eigen `max_ply` van 26 en het onderscheid van een zinvolle ...dxe4 (de zoeker beslist).
- Na 1.e4 e6 2.d4 d5 3.Pc3 kiest de bot altijd ...Pc6 (10,0 tegen 8,0 voor ...Pf6 of ...c5). Dat is een gevolg van de beginwaarden en iets voor de training.
- Nog niet gemeten tegen Stockfish.


## Ticket 9e: Siciliaans als zwart openingsprofiel

**Doel.** De scherpste zwarte opening tegen 1.e4: ...c5, ...Pf6, steun in het centrum en snel rokeren, met een asymmetrische structuur na ...cxd4. Het is het zwaarste profiel van de set voor de veiligheidscontrole en de zoeker.

**Bron.** `docs/specs/opening/06_siciliaans_profiel.md`.

**Wat er veranderd is**
- `config.py`: `SICILIAN_GOALS`, `SICILIAN_PENALTIES`, `SICILIAN_CASTLE_BEFORE_PLY` (16), zes toestandsfactoren en `BLACK_VS_E4` met `"sicilian"`.
- `opening.py`: `_sicilian` (profiel actief), `_sicilian_flags`, `_sicilian_state` (zes toestanden van wit), uitbreiding van `_kind`, `profile_score`, `opponent_state`, `_profile_done` en `_trigger` (familie `sicilian`, met tegengestelde rokade). In `_caro` kwam de eis dat wit nog een d-pion heeft bij de Ruil-structuur, anders ziet de code een geruild Siciliaans als Caro-Kann.
- `tests/heuristieken/test_opening.py`: 107 naar 134 tests. In totaal 216 tests. Twee oude tests veranderden: 1.e4 c5 gaf eerder het gespiegelde Engelse profiel en geeft nu het Siciliaanse.

**Hoe het werkt**
- Actief voor zwart: een pion op c5 (of de c-pion is tegen wits d-pion geruild) terwijl wit een pion op e4 of e5 heeft. Het gaat vóór het Italiaanse profiel (Sveshnikov heeft c5 én e5), maar ná Caro-Kann en Frans. Zonder witte e4 blijft ...c5 het gespiegelde Engelse profiel (bijvoorbeeld 1.Pf3 c5).
- Doelen: c5 (of geruild) 3,0; paard op f6 2,0; pion op d6 of e6 2,0; paard op c6 of d7, of loper op g7, 2,0; loper op e7, g7 of e6 1,0; rokade vóór ply 16 1,0; tegenspel (toren c8, ...b5 of ...a6) 0,5.
- Straffen: ...d5 vóór de basis klaar is -0,5; ...e5 zonder ...Pc6 of ...d6 -0,5; koning in het centrum na ply 16 terwijl het centrum open is (minder dan 4 pionnen op de d- en e-lijn) -1,5; ...h6 of ...g5 vóór de rokade -0,5; ...Dxb2 met een ontwikkelingsachterstand -1,0.
- Toestanden van wit: `opp_attack` (Le3 met f3, g4 of Dd2), `opp_grand_prix`, `opp_rossolimo`, `opp_open`, `opp_alapin`, `opp_closed`. Gewicht x1,5: Open, Rossolimo en Alapin op ontwikkeling (Alapin ook op centrumpionnen), Gesloten op centrumpionnen, Grand Prix en aanval op rokade.
- Einde van de opening: de algemene triggers; F bij de eerste pionruil in het centrum (voor het Siciliaans is dat bijna altijd ...cxd4); H bij tegengestelde rokade, direct; I twee zetten nadat doelen 1 tot en met 6 gehaald zijn (de spec noemt dit I, omdat H hier de tegengestelde rokade is; bij de andere profielen blijft het H).

**Tests (27 nieuw).** Activatie in negen stellingen; de geruilde structuur wordt geen Caro-Kann; ...c5 wint als eerste zet met voorsprong; transpositie (e4 c5 Pf3 d6 en e4 d6 Pf3 c5); exacte scores (7,0; 5,5; 2,5 voor ...d5 en ...e5 zonder voorbereiding en ...h6; 5,0 als ...e5 voorbereid is; 3,5 tegen 5,0 voor de koning in het open centrum na ply 16; 4,0 voor ...Dxb2 bij achterstand; 10,0 voor de fianchetto); zes toestanden en gewichten; einde F, H en I; de agent kiest na 1.e4 alle vier ...e5, ...c6, ...e6 en ...c5.
- Controle van de tests zelf: vijftien fouten in een kopie ingebouwd. Vier overleefden eerst (straf voor de koning in het centrum, straf voor ...Dxb2, het doel voor de loper en een gewicht) en kregen een scherpere test met een exacte score. Daarna faalt bij elke fout minstens één test.

**Beperkingen**
- De varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish (de spec vraagt dat). Nog te doen.
- Niet gebouwd uit de spec: `opp_gambit` (Morra), het afschakelen van een vastzittende c-pion, het afschakelen zodra de opstelling klaar én gerokeerd is, de aparte trigger G (centrumbreuk; valt samen met F) en een eigen `max_ply` van 22.
- "Pionroof met de dame" is alleen ...Dxb2; andere gevallen vangt de gewone veiligheidscontrole. `opp_attack` is een benadering (Le3 met f3, g4 of Dd2), zonder de Nxe6-offerlijn.
- Het profiel is risicovol: de spec waarschuwt dat het zonder boek de meeste materiaalfouten geeft. Meet het apart (`BLACK_VS_E4 = ("sicilian",)`) vóór je het in het mengsel laat.
- Nog niet gemeten tegen Stockfish.


## Ticket 9f: Londen-systeem als wit openingsprofiel

**Doel.** Een derde witte opening, zodat wit ook na 1.d4 een profiel heeft: d4, de donkerveldige loper naar f4 vóór e3, Pf3, c3, Ld3, Pbd2 en rokade. Het is ook de test uit spec 2 of de profielstructuur generaliseert naar een tweede gesloten witte opening.

**Bron.** `docs/specs/opening/14_londen_profiel.md`.

**Wat er veranderd is**
- `config.py`: `LONDON_GOALS`, `LONDON_PENALTIES`, `LONDON_CASTLE_BEFORE_PLY` (16), `LONDON_MAX_PLY` (26), twee toestandsfactoren (`opp_e5_break`, `opp_c5_qb6`), twee drukbonussen (`opp_kid` op e5, `opp_dutch` op e4) en `WHITE_PROFILES` met `"london"`.
- `opening.py`: `_london` (profiel actief), `_london_flags`, `_london_state` (zes toestanden van zwart), uitbreiding van `FAMILY`, `_kind`, `profile_score`, `opponent_state`, `_profile_done` en `_trigger` (familie `london`: eigen `max_ply`, trigger G en I).
- `tests/heuristieken/test_opening.py`: 134 naar 157 tests. Drie oude asserts veranderden: 1.d4 gaf eerder geen profiel en geeft nu Londen, en de agent kiest bij zet 1 nu c4, e4 of d4.

**Hoe het werkt**
- Actief voor wit: een pion op d4 en geen witte pion op c4 of e4. Dat sluit Engels (c4 zonder d4) en Italiaans (e4) uit, dus de drie witte profielen overlappen niet. Geen zwarte versie.
- Doelen: d4 3,0; donkerveldige loper op f4, g3, h2 of e5 2,0; Pf3 2,0; e3 met de loper al buiten 1,0; c3 1,0; loper op d3 of e2 1,0; Pd2 1,0; rokade vóór ply 16 0,5; retraite voor de loper (h3 of een vrij veld g3) 0,5, alleen als d4, loper, Pf3 en e3 staan.
- Straffen: e3 met de loper nog op c1 -1,0; paard op c3 (blokkeert de c-pion) -0,5; b2 aangevallen door de zwarte dame en niet gedekt -0,5; a4, g4 of h4 vóór de basis klaar is -0,5.
- Toestanden van zwart: `opp_nh5` (paard valt Lf4 aan), `opp_e5_break` (x1,5 op centrumpionnen, centrumcontrole en ontwikkeling), `opp_c5_qb6` (x1,5 op ontwikkeling), `opp_dutch` (druk op e4), `opp_kid` (druk op e5), `opp_qgd`.
- Einde van de opening: de algemene triggers met A pas bij ply 26; F bij de eerste pionruil in het centrum (dekt ook de geopende c-lijn, trigger H uit de spec); G bij een paard op e5 gedekt door d4, of een witte pion op f4; I twee zetten nadat doelen 1 tot en met 8 gehaald zijn (zoals bij het Siciliaans).

**Tests (23 nieuw).** Activatie in zeven stellingen; d4 wint als eerste zet met voorsprong; transpositie; exacte scores (7,0; 4,0 voor e3 vóór Lf4; 4,5 voor Pc3 en h4; 8,5 met retraite; 12,0 voor de volledige opstelling); b2-straf (5,5) en weg na Dc1 of b3; zes toestanden; gewichten en druk op e5; einde F, G, I en A pas bij ply 26; de agent speelt 1.d4 als Londen gekozen is en volgt op met Lf4 of Pf3. De veiligheidstest met de volledige evaluatie (`test_nnue_bot`) draait nu ook over Londen.

**Beperkingen**
- De varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish (de spec vraagt dat). Nog te doen.
- Niet gebouwd uit de spec: `opp_gambit`, de dubbele weging van de retraite bij `opp_kid` (de weging werkt alleen op de algemene features; nu een drukbonus op e5), de uitzondering "Db3 is geen vroege dame", de uitzondering op de Pc3-straf na ...c5 en een ruil op d4, en het afschakelen na ruil van Lf4 met een verbroken c3-d4-e3.
- Doel 9 (retraite) telt bijna altijd zodra de basis staat, omdat g3 meestal vrij is. Dat staat zo in de spec; bekijk het bij de kalibratie.
- Nog niet gemeten tegen Stockfish. Meet het profiel apart (`WHITE_PROFILES = ("london",)`) vóór je het in het mengsel laat.

## Ticket 9g-9j: Damegambiet geweigerd, Koningsindisch, c3-systeem en Catalaans

**Doel.** Vier openingsprofielen erbij, op dezelfde manier als Londen (ticket 9f): zwart krijgt een antwoord op 1.d4 (QGD of KID), wit krijgt een antwoord op halfopen verdedigingen (c3-systeem) en een tweede d4-opening (Catalaans).

**Bron.** `docs/specs/opening/15_damegambiet_geweigerd_profiel.md`, `16_koningsindisch_profiel.md`, `17_c3_systeem_alapin_profiel.md`, `18_catalaans_profiel.md` (in het Project; nog niet naar `docs/specs/opening/` gekopieerd).

**Wat er veranderd is**
- `config.py`: `QGD_*`, `KID_*`, `C3_*`, `CATALAN_*` (doelen, straffen, ply-grenzen), `BLACK_VS_D4 = ("qgd", "kid")`, `"london"`/`"italian"`/`"english"` blijven in `WHITE_PROFILES`, `MAX_PLY_BY_FAMILY` (london, qgd, catalan: 26), nieuwe `STATE_FACTORS` (`qgd_*`, `kid_*`, `c3_*`, `cat_*`) en `STATE_PRESSURE` (`opp_kid`, `opp_dutch`).
- `opening.py`: per profiel `_xxx`, `_xxx_flags`, `_xxx_state`, plus `FAMILY`, `_kind`, `profile_score`, `opponent_state`, `_profile_done`, `_trigger`. Volgorde wit: english, italian, c3, catalan, london. Volgorde zwart: caro, french, sicilian, qgd, kid, reversed, italian, english. `_french` eist nu ook geen witte e-pion, anders zag het QGD-ruilstellingen als Frans.
- `chess_agent.py`: na 1.d4 kiest de agent één familie uit `BLACK_VS_D4`.
- Tests: `test_opening.py` 134 naar 232; `test_nnue_bot.py` en `test_chess_agent.py` licht aangepast (1.d4 is nu ook een profielzet).

**Hoe het werkt (afwijkingen van de specs staan onder Beperkingen)**
- QGD (zwart): d5, e6, Pf6, loper, rokade, e5/c5-breuk. KID (zwart): f6, g6, Lg7, rokade, d6, e5-breuk. c3 (wit tegen ...c5/e6/c6): e4, c3, d4 (telt alleen mét c3 of na cxd4), Pf3, loper, rokade. Catalaans (wit): d4, c4, g3, Lg2, Pf3, open diagonaal, rokade, damevleugel; ook actief na ...dxc4 met fianchetto, en na 1.d4 d5 2.c4 zonder ...e5/...c5 (ply 3).
- Einde: de algemene triggers; trigger F valt voor Catalaans weg zolang ...dxc4 op het bord staat; G bij e4 (Catalaans), I (QGD, KID, c3) twee zetten na de doelen.

**Tests (98 nieuw)** Activatie, exacte scores, straffen, toestanden, triggers en agentgedrag per profiel; de agent beantwoordt 1.e4 c5 met c3 of Nf3 en gambit nooit d4.

**Beperkingen**
- Niet met Stockfish gemeten, alleen op legaliteit en gedrag getest.
- Niet gebouwd: aparte instellingen `ZWART_TEGEN_D4` en `WIT_REPERTOIRE` (hergebruik van `BLACK_VS_D4`/`WHITE_PROFILES`), KID na 1.c4/1.Nf3, Pirc-aanval (`KI_PIRC_ACTIEF=False`), de dxc4-straf en Qb6-uitzondering van QGD, de trigger "gesloten centrum" van KID, `opp_iqp`, `opp_gambit` en de loper-d3-straf bij c3, `opp_gambit` bij Catalaans, Qa4+ als vroege dame.
- c3: de d4-doelbonus telt alleen met c3 (of zonder witte c-pion); de spec telt d4 los. Dat voorkomt dat de agent het d4-gambiet kiest.
- Catalaans staat niet in `WHITE_PROFILES`: het ontstaat uit 1.d4 d5 2.c4 en kiezen bij zet 1 is niet gebouwd; 1.d4 geeft dus Londen tot c4 gespeeld wordt.

## Ticket 9k: Openingsfase verlengen (fase-2-doelen) en twee detectiefouten

**Doel.** De openingsheuristiek stopte in eigen partijen na ongeveer zet 6. Doel: de bot langer in het profiel houden (richting zet 10) zonder de SafetyFilter los te laten.

**Bron.** `docs/specs/opening/19_opening_fase2_verlenging_profielen.md`.

**Wat er veranderd is**
- Fix A (`_caro`): een zwarte g6-pion of loper op g7 sluit Caro-Kann uit. Daardoor eindigt de KID-hoofdlijn niet meer na 4...d6 met trigger G.
- Fix B (`_c3`): het c3-systeem is alleen nog actief tegen ...c5. `c3_french` en `c3_caro` zijn weg uit `STATE_FACTORS` en `_c3_state`.
- `config.py`: `F_MIN_CENTER_PAWNS` (F pas bij de tweede centrumruil voor caro, sicilian, french, catalan, qgd), `TENSION_LENIENT_FAMILIES` (trigger D zonder "onbeschermd"), `EXTRA_PLIES_AFTER_GOALS_BY_FAMILY` (8 plies voor london, catalan, italian, kid, caro, qgd), `PLAN_UNTIL_PLY` (20), `KID_H_FROM_PLY` (20) en `PLANS` (fase-2-doelen per profiel).
- `opening.py`: `_plan_flags` en `_plan_score`; `profile_score` telt fase-2-doelen alleen als `_profile_done` waar is en vóór ply 20. `_tension` kreeg een `lenient`-parameter. Londen: het gedekte paard op e5 is een doel geworden in plaats van trigger G (de f4-pion blijft G); `_profile_done` laat Pe5 gelden als de Pf3-plek.
- Tests: `test_opening.py` 218 naar 255; nieuw `tests/heuristieken/test_opening_book.py` (9 tests, 12 hoofdlijnen). Volledige suite: 652 passed, 4 skipped.

**Resultaat (gemeten vanuit de kant die het profiel bezit, 12 lijnen)**
- Gemiddeld einde zet 7,9. Vóór de wijziging was de meting (beide kanten door elkaar) 6,7; die twee zijn niet exact vergelijkbaar. Het doel uit de spec (8,5) is niet gehaald.
- Italiaans en Londen blijven tot zet 11, Catalaans en QGD tot zet 9, KID en Caro-Kann tot zet 8.
- 12 van de 26 boekzetten vanaf zet 6 staan in de top 3 van `rank_moves` (46%; drempel in de test 40%).
- Wat nog vroeg stopt zijn echte tactische momenten: Alapin 3.e5 (zet 4, D), Frans klassiek 5.e5 (zet 5, D), Engels (zet 6, D). Trigger D uitbreiden voor english, kid, italian en c3 deed in de meting niets.

**Beperkingen**
- Niet met Stockfish gemeten; de fase-2-gewichten zijn priors uit MCO-15 en standaardtheorie.
- Frans, Siciliaans, Engels en c3 hadden nog geen fase-2-doelen (zie Ticket 9l).
- Wit krijgt tegen Caro-Kann, Najdorf of KID geen eigen profiel; de familie uit de eerste zetten (italian, london, catalan) blijft in `opening_end` hangen en kan de opening voor wit vroeg beëindigen. Dat staat buiten deze spec.
- De QGD-test voor de eerste ruil laat zowel `None` als `F` toe, omdat de uitkomst van de positie niet vastgelegd is.

## Ticket 9l: Wit-profiel "classic" en fase 2 voor Frans, Siciliaans, Engels en c3

**Doel.** Wit eindigde tegen Caro-Kann, Najdorf en KID de opening na zet 4 tot 5, omdat een verkeerd profiel de familie vastzette. Frans, Siciliaans, Engels en c3 hadden geen fase 2.

**Bron.** `docs/specs/opening/20_opening_wit_klassiek_en_fase2_overige.md` (MCO-15, via OCR gelezen).

**Wat er veranderd is**
- Nieuw wit-profiel `classic` (`_classic_state`, `_classic_flags`): structuren met e4 en d4 zonder eigen profiel. Toestanden: `open_sicilian`, `caro`, `french`, `kid`. Basisdoelen Pc3, Pf3 (of d4/b3/e2), loper uit, rokade; fase 2 per toestand in `PLANS["classic"]`. Staat in `_kind` vóór Londen, zodat Londen niet na ...dxe4 of Bxe7 claimt.
- `_c3`: geen c3-profiel na 2.Nf3 zonder c3 (Open Siciliaans); wel na ...cxd4 zolang wit c3 heeft of d4 bezet. `_italian` claimt niet meer als zwarts c-pion geruild is.
- `PLANS` voor `french_black`, `sicilian_black`, `english`, `c3`; `EXTRA_PLIES_AFTER_GOALS_BY_FAMILY`, `F_MIN_CENTER_PAWNS` en `TENSION_LENIENT_FAMILIES` kregen de nieuwe families.
- Tests: `test_opening.py` 255 naar 276 (aangepast: vier "twee zetten na de opstelling"-tests met `EXTRA_PLIES` op `{}`, de Open-Siciliaans-activatie nu `classic`, het c3-gewichtslimiet-test sluit `classic` uit omdat zijn vlaggen per toestand uitgesloten zijn); `test_opening_book.py` 22 lijnen. Volledige suite: 680 passed, 4 skipped.

**Resultaat (22 lijnen, kant van de eigenaar)**
- Gemiddeld einde zet 7,5 (was 7,9 over de oorspronkelijke 12; de 10 nieuwe lijnen gingen van 5,4 naar 7,0). Het doel uit de spec (8,0) is niet gehaald.
- Najdorf Engelse aanval 4 naar 7, Open Siciliaans 6.Be2 4 naar 7, Caro-Kann klassiek (wit) 4 naar 9, KID (wit) 5 naar 9, Engels gesloten blijft 9.
- 18 van 39 boekzetten in fase 2 staan in de top 3 (46%).
- Wat nog vroeg stopt is trigger D op een pion-aanval op een paard (Frans 5.e5 tegen ...Pf6, Alapin 3.e5, Winawer 4.e5) en Engels Vier Paarden (zet 7).

**Beperkingen**
- Niet met Stockfish gemeten; gewichten zijn priors. Het boek is via OCR gelezen, de lijnen zijn niet kolom voor kolom gecontroleerd.
- `classic` heeft geen straffen en geen tegenstandertoestanden (`opponent_state` geeft None).
- Het familie-slot blijft: een profiel dat afvalt laat zijn familie achter. Dat is bewust niet veranderd, want bestaande tests (F na een afwijking) leunen erop.

## Ticket 10: Heuristics, middenspel-evaluatie

**Doel.** Na de opening kent de bot nu alleen materiaal. Deze evaluatie geeft de zoeker een oordeel over een stelling: koningsveiligheid, mobiliteit en pionstructuur naast het materiaal. Dezelfde gewichten (in `config.py`) worden later door het netwerk bijgesteld.

**Bron.** `docs/specs/middle/02_middenspel_heuristiek.md` (punten 1, 2.1, 2.2, 2.3 en 2.6; de spec raadt zelf aan daarmee te beginnen) en de veiligheidsregel uit `01_middenspel_zoeker_en_overgang.md`.

**Wat er veranderd is**
- `fiveaichess/heuristics/middlegame.py` (nieuw): `features(board, kleur)` met de kenmerken en `evaluate_middlegame(board)` in centipion vanuit de speler aan zet.
- `fiveaichess/utilities/middlegame_utility.py` (nieuw): `MiddlegameUtility`, dezelfde `Utility`-interface als `MaterialUtility`; de waarde is in pionnen en vanuit wit, zodat zoeker en quiescence niets hoeven te weten.
- `config.py`: `MG_*`-waarden en `MG_WEIGHTS` (één gewicht per kenmerk).
- `chess_agent.py`: de veiligheidscontrole van de opening (`_safe_moves`) rekent altijd met materiaal, ook als de zoeker een andere evaluatie gebruikt. Anders zou een positionele term een goede openingszet laten afvallen.
- `scripts/match/play_match.py`: schakelaar `--bot-midgame`.
- `tests/heuristieken/test_middlegame.py` (nieuw): 34 tests. In totaal 251 tests.

**Wat de evaluatie telt (beginwaarden in cp)**
- Materiaal: pion 100, paard 320, loper 330, toren 500, dame 900; loperpaar +30; tempo +10 voor de speler aan zet.
- Plaatsing: paard +5 en loper +2 per stap naar het midden (een formule, geen tabel).
- Koningsveiligheid: schildpion +10, ontbrekende schildpion -15 (alleen met de koning op een vleugel), open lijn bij de koning -20, aanvallers in de koningszone volgens de tabel 0, 0, 10, 25, 50, 80, 120 (minstens twee aanvallers), koning in het open centrum zonder rokaderecht -50, verdedigers in de zone +10. Dit telt volledig bij veel stukken en neemt af tot 25% als het niet-pionmateriaal zakt naar 1000.
- Mobiliteit: veilige velden (niet gedekt door een vijandelijke pion) min een basisniveau, per veld paard 4, loper 5, toren 2, dame 1. Slecht geplaatst: toren in de hoek met een pion op de lijn -10, paard op de a- of h-lijn -15, loper met hooguit één veilig veld -15.
- Pionnen: dubbel -12 per extra pion, geïsoleerd -15 (a tot en met d: -12), achtergebleven -10, vrijpion 20/35/60/100 naar rang (x1,5 als beschermd), pionketen +5 per beschermde pion.

**Tests (34).** Elk kenmerk heeft een stelling met een exacte verwachting: schild en open lijn, minstens twee aanvallers (één aanvaller telt niet), verdedigers, koning in het centrum, mobiliteit en vijandelijke pionnen, slechte toren en loper, dubbele, geïsoleerde, achtergebleven en vrijpionnen (ook voor zwart), pionketen. Verder: elk kenmerk heeft een gewicht; de startstelling is precies het tempo; een gespiegelde stelling geeft dezelfde waarde (twaalf willekeurige stellingen); een dame meer is veel meer dan een pion meer; de schaal voor de koningsveiligheid; het teken van `MiddlegameUtility`; de agent pakt een gratis dame; de veiligheidscontrole geeft dezelfde zetten met beide evaluaties.
- Controle van de tests zelf: vijftien fouten in een kopie ingebouwd. Drie overleefden eerst (loperpaar, schild bij een koning in het midden en de steun bij een achtergebleven pion) en kregen een test. Daarna faalt bij elke fout minstens één test.

**Snelheid (gemeten, spec streeft naar ongeveer 100 µs).** Eén aanroep kost ongeveer 440 µs. In 5 seconden zoekt de bot in een middenspelstelling 11 400 knopen met de nieuwe evaluatie tegen 85 000 met alleen materiaal: ruim 7 keer minder. Bij 0,1 s per zet in de wedstrijden betekent dat waarschijnlijk 1 tot 2 plies minder diepte. Dat kan het voordeel van de evaluatie opheffen; meet dit tegen Stockfish voordat je erop bouwt.

**Beperkingen**
- Niet gebouwd uit de spec: de aanpassingslaag (punt 3: open of gesloten centrum, tegengestelde rokade, voor- of achterstand), open lijnen en buitenposten (2.4), hangende stukken (2.5), de vloeiende overgang naar het eindspel, het leren van de gewichten uit data (punt 5) en een regressietest op de verloren partij (die staat niet in het project).
- Plaatsing is een formule in plaats van tabellen. "Opgesloten loper" is een loper met hooguit één veilig veld. Het vrijpionbonus voor "geen stoppers" (+25%) ontbreekt.
- De stellingen in de tests zijn met python-chess gecontroleerd, niet met Stockfish (de spec vraagt dat).
- De evaluatie is alleen in de zoeker aangesloten (`--bot-midgame`); de agent gebruikt ze niet vanzelf, en `example_engine.py` heeft de optie niet.


---

## Ticket 11: Heuristics, eindspel-evaluatie

**Doel.** Een eigen eindspel-evaluatie (spec `docs/specs/end_game/01` en `02`, zonder tablebases of bibliotheek-functies voor eindspelkennis) die vloeiend overgaat uit de middenspel-evaluatie van ticket 10.

**Wat er gebouwd is**
- `fiveaichess/heuristics/endgame.py`:
  - `phase_value(board)`: niet-pionmateriaal (paard/loper 1, toren 2, dame 4) gedeeld door 24, dus 0 = kale koningen en 1 = alle stukken.
  - `insufficient_material(board)`: eigen versie (K tegen K, K+L, K+P, K+P+P tegen K, lopers op één kleur). Een stelling zonder matmogelijkheid geeft 0.
  - `_mopup`: bonus voor de winnaar als de tegenstander alleen een koning heeft en dame, toren of twee lopers van ongelijke kleur heeft: `10 * (6 - centraliteit van de verliezende koning) + 10 * (14 - afstand tussen de koningen)`. Bij loper + paard drijft hij de verliezende koning naar een hoek met de kleur van de loper.
  - `_general`: stukwaarden met pion 120, koning naar het midden (+10 per stap), vrijpionnen naar rang (25, 45, 80, 140), x1,5 als beschermd en x1,25 als de vijandelijke koning ver van het promotieveld staat, eigen koning bij de vrijpion, toren achter de vrijpion (+30) en op de 7e rij (+30), dubbele, geïsoleerde en achtergebleven pionnen, mobiliteit met factor 0,5 van het middenspelgewicht.
  - `_scale`: schaalfactor voor remisetendens: lopers van ongelijke kleur (0,3, of 0,5 bij twee of meer pionnen verschil), verkeerde loper met een randpion (0), dame tegen een pion op de 7e rij van de a-, c-, f- of h-lijn (0,2).
  - `evaluate_endgame`: algemene evaluatie plus mat-bonus, maal de schaal, plus tempo. Een herhaalde stelling kost de winnende kant 30 cp en geeft de verliezende kant 20 cp.
  - `evaluate_game`: blendt middenspel en eindspel lineair naar de fasewaarde: alleen middenspel boven 0,45, alleen eindspel onder 0,25. De overgang is stateloos (UCI geeft geen geschiedenis), en doordat hij continu is, is hysterese niet nodig.
- `fiveaichess/utilities/endgame_utility.py`: `EndgameUtility` (zelfde interface als `MiddlegameUtility`, in pionnen vanuit wit).
- `config.py`: alle `EG_*` gewichten.
- `scripts/match/play_match.py`: optie `--bot-endgame` (vervangt `--bot-midgame`; de eindspel-utility bevat het middenspel al).
- `fiveaichess/agents/chess_agent.py`: de zoeker werkt nu op `board.copy()` met zetgeschiedenis in plaats van `copy(stack=False)`, zodat herhaalde stellingen over de partij heen herkend worden.

**Afwijking van de spec.** De mop-up-weging voor de afstand tussen de koningen staat op 10 in plaats van 4. Met 4 won de bot K+T tegen K op diepte 3 maar 4 van de 6 keer (tegen een willekeurige verdediger), met 10 6 van de 6. K+D won hij steeds.

**Tests** (`tests/heuristieken/test_endgame.py`, 38; plus 1 in `tests/match/test_match.py`; totaal 291): fasewaarde, onvoldoende materiaal (11 stellingen), mop-up exact, loper + paard naar de juiste hoek, vrijpion exact, de modificaties met `monkeypatch` van de config (een gewicht moet de score alleen veranderen als de stelling erom vraagt), schaalfactoren, kleur wisselen en spiegelen geeft dezelfde waarde voor de speler aan zet, herhaling, blend en de utility. Twee partijtests: de bot geeft mat met K+D tegen een willekeurige verdediger binnen 50 zetten, en laat de toren niet staan.

**Mutatiecontrole.** 40 fouten in een kopie van `endgame.py` (omgekeerde kleur, verkeerde rij of hoek, `<` voor `<=`, weggelaten term, enzovoort): alle 40 worden door minstens één test gevangen.

**Snelheid.** Eén aanroep van `evaluate_endgame` kost ongeveer 100 tot 120 µs, dus sneller dan de middenspel-evaluatie (ongeveer 440 µs). In het eindspel kost de blend dus geen diepte.

**Niet gebouwd of niet gecontroleerd**
- De eigen KPK-tabel met retrograde analyse, de regel van het vierkant, oppositie en sleutelvelden (spec 1.3 en 1.8); de torenstellingen Lucena, Philidor en Vancura (1.5); de loper-tegen-paard- en paardeindspel-bonussen (1.7); de verre vrijpion en pionmeerderheid; "koning dicht bij de zwakke pionnen van de tegenstander"; de bonus voor een pionzet of slag bij een gewonnen stelling.
- Zoekaanpassingen (spec punt 4): null-move staat niet in de zoeker, dus daar is niets uit te zetten. Promotie-extensies en schaakzetten in quiescence zijn niet gebouwd.
- K+L+L tegen K wint de bot op diepte 3 maar 2 van de 6 keer en K+L+P tegen K niet gemeten; dat is een kwestie van zoekdiepte. Met de klok (0,1 s per zet) zoekt de bot in zulke stellingen dieper.
- De teststellingen zijn met python-chess gecontroleerd, niet met Stockfish; "dame tegen pion" volgt de lijst a-, c-, f- en h-pion uit de theorie (de spec noemt de c-pion twee keer, in beide groepen).
- `ENDGAME_ENTER`/`EXIT` en de blendgrenzen 0,45 en 0,25 zijn schattingen, niet gekalibreerd met `calibrate_phase.py`.
- Niet gemeten tegen Stockfish: dat is jouw volgende stap.


---

## Ticket 12: Dataset voor middenspel en eindspel (Lichess-evaluaties)

**Doel.** Trainingsdata (x = kenmerken, y = Stockfish-beoordeling) voor het middenspel- en het eindspelnetwerk, uit de open dataset `Lichess/chess-position-evaluations` (CC0). De dataset wordt gestreamd en niet gedownload. Dit ticket bouwt alleen de pijplijn voor middenspel en eindspel; de opening krijgt een eigen, kleine dataset met Stockfish als leraar (nog open).

**Wat er gebouwd is**
- `fiveaichess/trainingsdata/dataset.py` (alleen python-chess nodig):
  - `best_per_position`: per stelling de diepste evaluatie (rijen van dezelfde stelling moeten achter elkaar staan; een stelling die later terugkomt wordt overgeslagen).
  - `check_sign`: bepaalt of `cp` vanuit wit of vanuit de speler aan zet is, via de correlatie met het materiaalverschil.
  - `make_records`: laat mat, ontbrekende `cp`, te lage diepte, ongeldige of afgelopen stellingen en onvoldoende materiaal weg en telt waarom. De fasewaarde bepaalt of een stelling bij het middenspel (boven `--grens`, standaard 0,35) of het eindspel hoort. Het label is `cp` vanuit wit, afgekapt op `--clip` (standaard 1000).
  - `write_dataset`: schrijft `<fase>_train.csv` en `<fase>_test.csv`. De splitsing hangt van een hash van de FEN (zonder zetnummers) af, dus dezelfde stelling komt nooit in beide delen.
- `scripts/data/maak_dataset.py`: de opdrachtregel (stream via de bibliotheek `datasets`, of een lokaal parquet- of jsonl-bestand met `--bestand`). Zonder `--cp-van` weigert het te schrijven, zodat het teken van `cp` altijd eerst gecontroleerd wordt.
- `endgame.py` heeft nu `endgame_features` en `eg_weights`: dezelfde berekening als voorheen, maar de kenmerken en gewichten zijn los opvraagbaar. De eindspelscores zijn niet veranderd (de 38 bestaande tests slagen ongewijzigd).

**Wat een rij bevat.** `fen`, `aan_zet`, `diepte`, `fase`, `schaal`, `cp_wit` en daarna de kenmerken, elk als *wit min zwart*:
- middenspel: de kenmerken van `MG_WEIGHTS` (met de koningsveiligheid geschaald zoals in `evaluate_middlegame`). Dan geldt: som van gewicht maal kenmerk, plus `MG_TEMPO`, is de evaluatie vanuit de speler aan zet.
- eindspel: `material`, `king_centre`, `doubled`, `isolated`, `backward`, `mobility`, `rook_seventh`, `passed`, `king_near_passed`, `rook_behind` en `mopup`. De som van gewicht maal kenmerk, maal `schaal`, plus de tempo-bonus (maal `schaal`), is de evaluatie vanuit de speler aan zet. De kolom `schaal` is de remise-schaalfactor.
Dat dit klopt controleren de tests: ze rekenen de evaluatie na uit de kenmerken.

**Tests** (`tests/data/test_dataset.py`, 16; totaal 308): diepste rij en dubbele stellingen, vaste splitsing, teken van `cp`, filters met telling, label en afkappen, fasegrens, de nareken-tests voor middenspel en eindspel (inclusief weinig stukken en een verkeerde loper), het schrijven van bestanden zonder lek tussen train en test en de weigering zonder `--cp-van`.

**Mutatiecontrole.** 21 fouten in `dataset.py` en 10 in de nieuwe eindspelkenmerken: alle gevangen. Eerst overleefden er zeven; daarvoor kwamen vier extra tests (weinig stukken voor de koningsschaal, afkappen naar boven, rijen zonder `cp` en `mate`, ongeldige en onvoldoende stellingen) en één stelling met een verkeerde loper.

**Niet gedaan of niet gecontroleerd**
- Niet gedraaid op de echte dataset: de verbinding met Hugging Face en `datasets` zijn niet getest. Het script is alleen met nagemaakte rijen getest.
- Het teken van `cp` is niet gecontroleerd; dat doet `--controleer-teken` op de echte data.
- Of rijen van dezelfde stelling echt achter elkaar staan, is niet gecontroleerd. Zo niet, dan is de gekozen rij niet altijd de diepste.
- De eerste rijen van een gestreamde dataset zijn mogelijk niet representatief; `--max-rijen` en de verdeling in de uitvoer (gemiddelde `cp` en aandeel groot voordeel) helpen dat te zien.
- Stellingen vlak na de opening (fasewaarde 1) komen in het middenspel terecht; er is geen aparte opening-filter.
- Het eindspel-label wordt niet gecorrigeerd voor `schaal`: Stockfish ziet remise-eindspelen wel, onze evaluatie schaalt ze alleen.
- De opening (per kandidaatzet, met Stockfish) is nog niet gebouwd.


### Ticket 12, uitbreiding: getrainde gewichten bewaren en standaard gebruiken (gebouwd)

**Doel.** Gewichten die je traint blijven bewaard en worden daarna automatisch gebruikt wanneer je de bot start: in En Croissant, in `play_match.py` en in de tests, zonder dat je ze elke keer opnieuw moet doorgeven. Nu is het precies dat doorgeven wat je vergeet.

**Wat er nu gebeurt (uit de code gelezen)**
- `scripts/training/train_middenspel.py` schrijft de gewichten alleen weg met `--export`. Zonder `--export` verschijnen ze alleen op het scherm en gaan ze verloren. `optimaliseer_middenspel.py` bewaart alleen een CSV met resultaten.
- Gewichten worden alleen geladen via `--mg-gewichten` in `play_match.py` of via de omgevingsvariabele `FIVEAICHESS_MG_WEIGHTS`. Anders gelden de beginwaarden (v0) uit `config.py`.
- `fiveaichess.bat` en `engines/example_engine.py` laden niets. Draai je de bot in En Croissant, dan speelt hij dus met v0, ook al staat `fiveaichess/gewichten/mg_weights_v1.json` klaar (tenzij de omgevingsvariabele bij jou in Windows is gezet; dat heb ik niet kunnen zien).
- Er is geen enkele plek waar je kan zien welke gewichten een gestarte bot gebruikt (alleen `play_match.py` zet de naam in de uitvoer en in `results.csv`).
- `play_self.py` en `play_engine.py` heb ik niet nagekeken.

**Wat er gebouwd is (4 december)**
- `config.py`: `weights_file_to_load()` (volgorde: omgevingsvariabele, dan `fiveaichess/gewichten/actief.json`, dan v0; het pad wordt vanaf de projectmap gezocht), `set_active_mg_weights(pad)` schrijft `actief.json`, `load_mg_weights("geen")` zet v0 terug en `MG_DEFAULT` houdt de beginwaarden. Een kapotte wijzer geeft een `ValueError` met het pad; een wijzer naar een ontbrekend gewichtenbestand een `FileNotFoundError` (geen stille terugval op v0).
- `train_middenspel.py`: `--export --actief` zet de nieuwe gewichten als standaard (`--actief` zonder `--export` is een fout); zonder `--export` volgt een melding dat de gewichten verloren gaan (niet bij `--stil`).
- `play_match.py`: `--mg-gewichten geen` geeft v0; zonder de optie geldt `actief.json`. De naam van de gebruikte gewichten komt in de uitvoer en in het label van `results.csv`, ook als ze uit `actief.json` komen.
- `uci_engine.py`: `id name` krijgt de bestandsnaam erbij, bijvoorbeeld `ChessAgent (mg_weights_v1)`.
- `tests/conftest.py` zet `FIVEAICHESS_MG_WEIGHTS=geen`, zodat de tests altijd met v0 rekenen; `tests/modellen/test_gewichten_actief.py` (6 tests). Totaal 333 geslaagd, 1 overgeslagen (torch niet geïnstalleerd in mijn testomgeving: `test_nn_middenspel.py` is daar niet gedraaid).
- Bewust niet gedaan: een apart script `zet_actief.py` (voor een bestaand bestand schrijf je `actief.json` met `{"mg": "mg_weights_v1.json"}` of roep je `set_active_mg_weights` aan) en wijzers voor fase 2.
- `actief.json` staat er nu nog niet: je moet zelf kiezen welke versie actief wordt. `mg_weights_v1.json` is nog niet tegen Stockfish gemeten.

**Stappen (het plan)**
1. **Niets meer kwijtraken bij het trainen.** Aan het einde van `train_middenspel.py` zonder `--export` een duidelijke melding tonen ("gewichten niet vastgezet, gebruik --export"). Eenvoudigste variant; de alternatieven (altijd exporteren, of vragen) komen later als je dat prettiger vindt.
2. **Een wijzer naar de actieve gewichten.** Bestand `fiveaichess/gewichten/actief.json` met `{"mg": "mg_weights_v1.json"}`. `config.py` laadt bij het importeren in deze volgorde: omgevingsvariabele `FIVEAICHESS_MG_WEIGHTS`, dan `actief.json`, dan de beginwaarden. Het pad wordt gezocht vanaf de projectmap (`Path(__file__)`), niet vanaf de huidige map, zodat `fiveaichess.bat` en de tests hetzelfde vinden.
3. **Vastzetten via een optie.** `train_middenspel.py --export --actief` schrijft ook `actief.json`; of een klein script `scripts/zet_actief.py v1`. Het bestand wordt nooit automatisch overschreven door een training.
4. **Beginwaarden kunnen afdwingen.** `--mg-gewichten geen` (en `FIVEAICHESS_MG_WEIGHTS=geen`) betekent: v0, ook als er een `actief.json` is. Zonder dat kan je geen eerlijke vergelijking tegen de oude waarden meer spelen.
5. **Zichtbaar welke gewichten actief zijn.** De UCI-regel `id name` krijgt de naam van het gewichtenbestand erbij (bijvoorbeeld `ChessAgent (mg_weights_v1)`), en `play_match.py` toont het zoals nu. Daarmee zie je in En Croissant welke versie draait.
6. **Een foutief bestand mag niet stil falen.** `load_mg_weights` controleert al of de sleutels kloppen. Voeg toe: een wijzer naar een bestand dat niet bestaat geeft een duidelijke fout (geen stille terugval op v0).

Voor fase 2 (MLP en CNN) kan de wijzer later uitgebreid worden met sleutels zoals `correctie`, met een modelbestand; dat hoort niet bij dit ticket.

**Risico.** Veel bestaande tests rekenen met de beginwaarden. Zodra `actief.json` bij het importeren geladen wordt, zouden ze met v1 gaan lopen en kunnen er tests breken of, erger, slagen om de verkeerde reden. Oplossing: `tests/conftest.py` zet `FIVEAICHESS_MG_WEIGHTS=geen` voordat `fiveaichess` geïmporteerd wordt.

**Tests (eerst schrijven)**
- Zonder omgevingsvariabele en zonder `actief.json`: beginwaarden.
- Met `actief.json`: de gewichten uit het genoemde bestand.
- De omgevingsvariabele wint van `actief.json`; `geen` geeft de beginwaarden.
- Een wijzer naar een niet-bestaand of ongeldig bestand geeft een duidelijke fout.
- De `id name`-regel bevat de bestandsnaam bij actieve gewichten en niets extra bij v0.
- Alle bestaande tests blijven groen (door `conftest.py`).

**Klaar als** je na `train_middenspel.py --export --actief` de bot in En Croissant start en `id name` de nieuwe gewichten toont, `play_match.py` zonder `--mg-gewichten` met die gewichten speelt, `--mg-gewichten geen` de beginwaarden geeft, en deze sectie is aangevuld met wat je gecontroleerd hebt.

---

## Ticket 12b: Middenspel-data klaarmaken voor het netwerk

**Doel.** De CSV's van ticket 12 geschikt maken om de middenspelgewichten te leren: alleen stellingen die de middenspel-evaluatie zelf moet beoordelen, en een eerlijke split per partij in plaats van per stelling.

**Waarom (gemeten op de 20 000 rijen van ticket 12).**
- De kenmerken in de CSV kloppen: voor 1 500 rijen opnieuw berekend met `_mg_vector`, 0 verschillen.
- De split op hash van de FEN lekt: 68 % van de teststellingen lag één zet van een trainstelling. De Lichess-dataset bevat opeenvolgende stellingen uit dezelfde partijen.
- 48 % van de rijen heeft fase 1,0 (vaak nog opening), 3 % ligt in de blendzone met het eindspel, en 25 % is niet rustig (schaak of een winnende slag).
- De huidige gewichten voorspellen de Stockfish-score slecht: op alle rijen is de fout in winstkans groter dan bij "altijd 0"; op de gefilterde rijen iets kleiner.

**Wat er gebouwd is**
- `fiveaichess/trainingsdata/training_data.py`:
  - `reject_reason(row)`: `blendzone` (fase onder `EG_BLEND_FROM`, daar mengt `evaluate_game` het eindspel in), `opening` (fase 1,0 en de opstelling niet klaar: dezelfde voorwaarde als trigger E, zonder de torenverbinding; de Lichess-FEN's hebben geen zetnummer) en `niet_rustig` (schaak, of de speler aan zet kan een duurder of ongedekt stuk slaan, zoals `_tension`).
  - `group_positions`: pseudo-partijen. Stellingen die hooguit 4 velden verschillen (ongeveer twee zetten) komen in dezelfde groep (12 x 64 bits, union-find). Heeft numpy nodig.
  - `split_groups`: hele groepen in willekeurige volgorde (vaste seed) naar train, val en test, 80/10/10.
  - `near_share`: lekcontrole, het aandeel teststellingen met een trainstelling binnen 2 velden.
  - `prepare`: leest `middenspel_train.csv` en `middenspel_test.csv` samen, filtert, groepeert, splitst en schrijft één CSV met `tempo` (+1 wit aan zet, -1 zwart), `groep` en `deel`.
- `scripts/data/bereid_training_voor.py`: de opdrachtregel; toont de tellingen per filter, per deel, de grootste groep en de lekcontrole.

Met `tempo` geldt: som van `MG_WEIGHTS` maal kenmerk, plus `MG_TEMPO` maal `tempo`, is de middenspel-evaluatie vanuit wit. Zo kan het lineaire model in ticket 13 ook het tempo leren.

**Resultaat op de huidige 20 000 rijen.** Weg: blendzone 629, opening 8 389, niet rustig 3 557. Over: 7 425 (train 5 940, val 745, test 740). 2 357 groepen, grootste 167 stellingen (2,2 %). Teststellingen met een trainstelling binnen 2 velden: 0 % (was 68 %). Duur: ongeveer 10 seconden.

**Tests** (`tests/data/test_training_data.py`, 9; totaal 317): de grens van de blendzone, opening weg maar een afgewerkte opstelling blijft, schaak en een winnende slag zijn niet rustig, gedekte slagen wel, stellingen één zet uit elkaar in dezelfde groep, de split houdt groepen heel en volgt 80/10/10 met een vaste seed, en een volledige run van `prepare` met de tellingen, `tempo` en de nareken-test tegen `evaluate_middlegame`.

**Niet gedaan of niet gecontroleerd**
- Nog niet gedraaid op een grotere ruwe dataset. Na de filters blijft ongeveer 37 % over, dus voor ~20 000 rijen is ongeveer 60 000 ruwe middenspelrijen nodig (zie `Commands.md`).
- "Rustig" is een benadering (geen echte SEE, slagen van de tegenstander tellen niet).
- Het groeperen is kwadratisch: ongeveer 10 s voor 7 500 rijen, schatting enkele minuten voor 30 000. Bij veel meer data een index per pionstructuur gebruiken.
- Geen mutatiecontrole gedaan.


---

## Ticket 13, fase 1: middenspelgewichten leren en vastzetten

**Doel.** De gewichten van de middenspel-evaluatie (`MG_WEIGHTS` en `MG_TEMPO`) bijstellen met de Stockfish-labels uit ticket 12b, en ze daarna vastzetten in een bestand waarmee de bot speelt. Opbouw zoals het deep learning-lab (`data.py`, `models.py`, `learners.py`, een trainscript en een zoekscript). Fase 2 (een MLP en een CNN als correctie) volgt later.

**Wat er gebouwd is**
- `fiveaichess/nn/data.py`: `MiddlegameDataset(pad, deel)` leest `middenspel_klaar.csv` (22 kenmerken + `tempo`, label `cp_wit`), zoals `HousesDataset`. `initial_weights()` geeft de gewichten die de bot nu gebruikt.
- `fiveaichess/nn/models.py`: `LinearEvalModel`, dezelfde formule als `evaluate_middlegame` (`w · kenmerken`, vanuit wit). De kenmerken worden gedeeld door hun standaardafwijking, zonder bias (symmetrie). `freeze(namen)` houdt kenmerken vast. `save_weights_json` schrijft `mg_weights_v<n>.json` met het eerstvolgende vrije nummer en overschrijft nooit.
- `fiveaichess/nn/learners.py`: `EvalRegressionLearner`, gebaseerd op `RegressionLearner`. Verlies: MSE tussen `sigmoid(eval / 400)` en `sigmoid(cp_wit / 400)` (winstkans). De leader wordt gekozen op het validatieverlies (in het lab op het trainverlies), met early stopping en een optioneel L2-anker naar de beginwaarden. `test` geeft verlies, RMSE in cp en correlatie.
- `scripts/training/train_middenspel.py`: training met Adam zonder weight decay; toont eerst A0 (de huidige gewichten), dan het resultaat en per kenmerk oud, nieuw en verschil. `--finale-test` meet ook de testset, `--export` zet de gewichten vast in `fiveaichess/gewichten/`.
- `scripts/training/optimaliseer_middenspel.py`: grid search over learning rate, batchgrootte en anker; kiest op het validatieverlies en schrijft `../reports/Hyperparameters/middenspel_hyperparameters_fase1.csv`.
- `config.py`: `MG_WEIGHTS` is nu alleen-lezen (`MappingProxyType`). `load_mg_weights(pad)` zet `MG_WEIGHTS` en `MG_TEMPO` uit een JSON. De omgevingsvariabele `FIVEAICHESS_MG_WEIGHTS` laadt het bestand bij het importeren; zo krijgen ook de workers van `play_match.py` dezelfde gewichten. Zonder bestand gelden de beginwaarden (v0).
- `scripts/match/play_match.py`: `--mg-gewichten <pad>`; de bestandsnaam komt in de uitvoer en in het label van `results.csv`.

**Twee keuzes die anders zijn dan het plan**
- *Materiaal staat vast* (`--vast material`, standaard). Vrij geleerd zakte het gewicht van `material` naar 0,65: met kenmerken die het label maar deels verklaren, krimpt de beste voorspelling naar 0 (op A0: de beste schaalfactor is ongeveer 0,6 bij elke K). Een kleinere schaal zou de middenspel-evaluatie in cp anders maken dan de eindspel-evaluatie waarmee ze in `evaluate_game` geblend wordt, en dan de marges in pionnen (`SAFETY_MARGIN`, `EQUAL_TOLERANCE`). Met materiaal vast blijft een pion 100 cp.
- *Het anker is veel zwakker* (standaard `1e-7` in plaats van `1e-3`). Het verlies in winstkans is klein (ongeveer 0,01), dus de gradiënten ook; met `1e-3` bewoog geen enkel gewicht. Bij `1e-6` bewegen ze nog maar weinig.

**Resultaat (standaardinstellingen: lr 0,01, batch 256, anker 1e-7, 23 174 rijen: train 18 555, val 2 304).**
- Validatie: verlies 0,01178 (A0) naar 0,01067 (-9 %), correlatie met `cp_wit` 0,512 naar 0,553, RMSE 199 naar 190 cp. Ongeveer 120 epochs tot early stopping.
- Grootste verschuivingen: `tempo` 10 naar ~21, `bishop_pair` 30 naar ~45, `king_center` -50 naar ~-23, `bad_rook` -10 naar ~-30, `doubled` -12 naar ~-24, `mob_rook` 2 naar ~10, `isolated_queenside` -12 naar ~-2. Geen gewicht wisselt van teken.

**Tests** (`tests/training/test_nn_middenspel.py` 7, overgeslagen zonder torch; 3 extra in `test_middlegame.py`, 1 in `test_match.py`): de dataset leest alleen zijn deel; het model start exact bij `evaluate_middlegame`; symmetrie; op data met een bekend verband leert het de gewichten (materiaal blijft vast); een sterk anker houdt ze bij de start; export overschrijft niet en de bot laadt het bestand; de bot importeert geen torch; `MG_WEIGHTS` is alleen-lezen; een fout bestand wordt geweigerd; een nieuw proces krijgt de gewichten via de omgevingsvariabele; `play_match.py` met `--mg-gewichten` en `--workers 2`, en de weigering van een onbestaand bestand.

**Niet gedaan of niet gecontroleerd**
- De gewichten zijn nog niet geëxporteerd en niet gemeten tegen Stockfish: dat is de volgende stap (zie `Commands.md`). Een lager validatieverlies bewijst nog niet dat de bot beter speelt.
- De grid search is niet volledig gedraaid (36 runs, met lr 0,001 duurt één run een paar minuten).
- K = 400 is niet gefit. `test_bishop_pair_weight_is_used` gebruikt nu `setattr` in plaats van `setitem`, omdat `MG_WEIGHTS` alleen-lezen is.
- Geen mutatiecontrole gedaan.


---

## Ticket 13, fase 2a: MLP als correctie bovenop de vaste gewichten (gebouwd, niet gedraaid)

**Doel.** Meten wat een verborgen laag oplevert op dezelfde 23 kenmerken als de lineaire evaluatie. De lineaire lijn (de gewichten uit fase 1) staat vast; een klein netwerk leert alleen de correctie. Uitkomst "levert niets op" is ook een resultaat.

**Wat er gebouwd is**
- `fiveaichess/nn/models.py`: `ResidualEvalModel(scale, gewichten_cp, hidden=32)`: `eval = lineair(f) + (mlp(f) - mlp(-f)) / 2`, met `mlp = Linear(23, hidden) -> ReLU -> Linear(hidden, 1)`. De uitgangslaag start op nul, dus bij de start is het model exact fase 1; het verschil `g(f) - g(-f)` houdt de symmetrie (gespiegelde stelling geeft het tegengestelde). `load_weights_json(pad)` leest een `mg_weights_v<n>.json`; `save_correction(model, map, meta)` schrijft `mg_correctie_2a_v<n>.json` (gewone getallen, geen torch nodig om te lezen, + meta) met het eerstvolgende vrije nummer en overschrijft nooit.
- `scripts/training/train_middenspel.py`: `--fase 2a` (AdamW, lr 1e-3, `--weight-decay` 1e-4, `--hidden` 32), `--lineair <pad>` (de vaste lineaire lijn; werkt ook in fase 1 als startpunt, in plaats van de gewichten die de bot nu gebruikt). In 2a is "A0" het model bij de start, dus fase 1 met die gewichten. Met `--export` komt het resultaat in `fiveaichess/gewichten/mg_correctie_2a_v<n>.json`. `--actief` zet bij 2a de correctie in `actief.json` (zie ticket 14, deel 1).
- Tests in `tests/training/test_nn_middenspel.py`: start gelijk aan het lineaire model, symmetrie met een niet-nul correctie, het leert een niet-lineaire term en de lineaire lijn blijft exact gelijk, export overschrijft nooit en laadt terug, het script loopt van begin tot eind met `--fase 2a` en weigert `--actief`.

**Wat nog niet gedaan of gecontroleerd is**
- Deze code en tests zijn niet uitgevoerd (geen torch in mijn testomgeving; alleen de syntax is gecontroleerd). Draai eerst `python -m pytest -q tests\training\test_nn_middenspel.py`.
- Niet getraind op de echte data, dus er zijn nog geen cijfers: de vergelijking fase 1 tegen 2a op de validatieset ontbreekt.
- Het hyperparameterraster voor 2a (`lr`, `weight_decay`, `hidden`, uit het plan) is niet in `optimaliseer_middenspel.py` gezet; dat script doet alleen fase 1.
- Fase 2b (CNN) is niet gebouwd. Het gebruik van de correctie in de bot staat bij ticket 14, deel 1 (hieronder).

## Ticket 14, deel 1: de MLP-correctie van fase 2a in de bot (gebouwd; meten tegen Stockfish nog niet gedaan)

**Doel.** De bot laat de correctie uit `mg_correctie_2a_v<n>.json` meetellen in de middenspel-evaluatie, zodat `play_match` kan meten of het spelen er sterker van wordt (het lagere validatieverlies bewijst dat niet).

**Gebouwd.**
- `fiveaichess/heuristics/middlegame.py`: `evaluate_middlegame` telt `_correction(...)` op als `config.MG_CORRECTION` gezet is. Dezelfde kenmerken als de lineaire som (één keer berekend), `x = (eigen - tegenstander, tempo = +1)`, en `(g(f) - g(-f)) / 2` zoals in `ResidualEvalModel`. De MLP is oneven, dus de waarde klopt voor wit en zwart aan zet. Zonder correctie verandert er niets. Gemeten: ongeveer 14 % extra tijd per evaluatie (500 naar 570 µs, hidden 32).
- `fiveaichess/heuristics/config.py`: `load_mg_correction(pad)` (`"geen"` zet uit), `set_active_mg_correction(pad)`, `correction_file_to_load()`. `actief.json` krijgt een tweede sleutel: `{"mg": "mg_weights_v1.json", "correctie": "mg_correctie_2a_v1.json"}`.
- De correctie is getraind op een bepaalde lineaire lijn. Daarom weigert de bot een correctie waarvan `lineair_cp` meer dan 0,01 afwijkt van de gebruikte gewichten (`ValueError` met de kenmerken), en weigert `set_active_mg_correction` dat al bij het zetten. Wie met eigen gewichten speelt (`--mg-gewichten` of de omgevingsvariabele), krijgt de correctie van `actief.json` niet. Nieuwe lineaire gewichten met `--actief` koppelen de oude correctie los.
- `scripts/match/play_match.py`: `--mg-correctie PAD|geen` (omgevingsvariabele `FIVEAICHESS_MG_CORRECTIE` voor de workers); het logboek en `bot_mode` noemen het bestand.
- `scripts/training/train_middenspel.py`: `--fase 2a --export --actief` zet de correctie actief (de gewichten uit `--lineair` moeten de actieve zijn).
- `fiveaichess/engines/uci_engine.py`: `id name` noemt ook de correctie.
- Tests in `tests/modellen/test_correctie_bot.py` (zonder torch): de bot geeft dezelfde waarde als het model uit de json, voor wit en zwart aan zet; een gespiegelde stelling geeft dezelfde waarde; weigeren bij andere lineaire gewichten; de wijzer.

**Nog niet.**
- Niet gemeten tegen Stockfish. Zie `docs/Commands.md` voor de twee runs.
- De correctie is getraind op middenspelstellingen en wordt nu ook toegepast in de overgang naar het eindspel (de middenspelwaarde zit daarin gemengd); daar is ze niet op gemeten.
- Fase 2b (CNN) niet gebouwd.

## Ticket 13, fase 2b: gelijke basis voor lineair, mlp en cnn (gebouwd; torch-tests, labelen en training nog niet gedraaid)

Plan: `claude/ticket_13_fase2b_plan.md` in het project. Wat er staat:

**1. Eén JSON-formaat** (`fiveaichess/heuristics/gewichten_json.py`, geen torch). Bestanden `fiveaichess/gewichten/mg_lineair_v<n>.json`, `mg_mlp_v<n>.json`, `mg_cnn_v<n>.json` met dezelfde sleutels: `formaat`, `model`, `versie`, `vorige`, `kenmerken`, `scale`, `gewichten` (de lineaire lijn in cp, ook bij mlp en cnn), `lagen` (naam, soort, in, uit, activatie, gewicht, bias; bij een convolutie ook kernel en padding), `uitvoer`, `hyperparameters`, `resultaat`, `meta`. Nooit overschreven. `actief.json` heeft de sleutels `lineair`, `mlp`, `cnn` (de oude `mg` en `correctie` worden nog gelezen). `config.py` weigert een mlp of cnn die op andere lineaire gewichten is getraind dan de actieve, en een mlp of cnn als lineair bestand. `scripts/training/zet_gewichten_om.py` zet de oude bestanden om (ze blijven staan) en past `actief.json` aan.

**2. Trainen** (`scripts/training/train_middenspel.py --model lineair|mlp|cnn`). Startpunt: bestaat er al een `mg_<model>_v<n>.json` met dezelfde vorm (en bij mlp en cnn dezelfde lineaire lijn), dan gaat de run verder met de hoogste versie; anders start het lineaire model op de config (v0) en een mlp of cnn met correctie 0. `--opnieuw` start altijd vanaf de config. Uitvoer: vorige tegen nieuw (verlies, RMSE, correlatie, en bij het cnn de afwijking van de diepte), per kenmerk oud/nieuw/verschil, per laag de norm voor en na en de verandering, en één regel per run in `../reports/Hyperparameters/middenspel_modellen.csv`. Alleen met `--export` bewaard; zonder export begint de volgende run weer bij hetzelfde punt.

**3. Diepte-label.** Gekozen: de kolom `diepte` uit `middenspel_klaar.csv` zelf, begrensd op 50 (cp is `cp_wit`). Beperking: dat is de diepte waarop Stockfish de stelling destijds beoordeelde, niet de diepte waarop zijn oordeel tot rust komt; het cnn leert dus mede hoe de data verzameld is. Alternatief, niet gebruikt omdat het voor 23 000 stellingen ongeveer 54 uur Stockfish kost: `scripts/data/label_diepte.py` (de stabiliteitsdiepte, nooit dieper dan 50, hervatbaar, uitvoer `data/dataset/middenspel_diepte.csv`). Wie dat bestand wil gebruiken, geeft het aan `MiddlegameBoardDataset(..., depth_path=...)`; het trainscript heeft daar nog geen optie voor.

**4. Modellen in de stijl van het labo** (`fiveaichess/nn/models.py`): `LinearEvalModel` (`linear_layer`), `MlpEvalModel` (`layer1`, `activation`, `layer2`; was `ResidualEvalModel`) en `CnnEvalModel` (`conv1` tot `conv4` met BatchNorm, `flatten`, `layer1`, `layer_cp`, `layer_diepte`). Het cnn heeft twee uitvoeren: cp (oneven bij spiegelen) en diepte (even, `50 * sigmoid`, dus altijd 0 tot 50). Het verlies is de MSE in winstkans plus `--depth-lambda` keer een SmoothL1 op de diepte; stellingen zonder label tellen alleen voor de cp.

**5. Freeze en export.** Na de training `model.freeze_all()` (alle lagen vast, evaluatiemodus). Het cnn-bestand heeft BatchNorm verrekend in de convoluties (voor de bot) en daarnaast `trainstaat` (om verder te trainen). `fiveaichess/heuristics/netwerk.py` rekent het cnn met numpy, zonder torch.

**6. Tijdsbeheer met de diepteschatting.** Eén keer per zet schat het cnn de diepte `d` van de wortelstelling: `complexiteit = d / mediaan`, begrensd op `COMPLEXITY_MIN` 0,5 en `COMPLEXITY_MAX` 2,0, vloeiend uitgefaseerd naar het eindspel (daarop is het niet getraind). Het budget uit de klok wordt daarmee vermenigvuldigd en blijft begrensd op 0,9 keer de resterende tijd; een vaste zettijd (`movetime`) blijft ongewijzigd. De zoekdiepte van de bot blijft hoogstens 30. Zonder numpy of zonder cnn speelt de bot gewoon, met factor 1.

**Niet gedaan, of nog niet gemeten.**
- De torch-tests (`tests/training/test_nn_middenspel.py`), het labelen en de trainingen zijn niet gedraaid: in mijn omgeving past torch niet. De nieuwe tests die geen torch nodig hebben (`test_gewichten_json`, `test_label_diepte`, `test_netwerk_bot`) en alle bestaande slagen.
- De grenzen 0,5 en 2,0 en de vraag of een cnn-diepte de bot sterker maakt zijn niet gekalibreerd: dat vraagt een `play_match` met en zonder `--mg-cnn`.
- Het cnn schat de stabiliteitsdiepte van Stockfish (rond 20 tot 30), niet de diepte die de bot zelf haalt (2 tot 3). Alleen de verhouding tot de mediaan wordt gebruikt.
- Alleen voor het middenspel; opening en eindspel niet.

---

## Spec 10, stap 1: goedkope kenmerken en pion-cache

**Wat.** De middenspelheuristiek is opgesplitst in een goedkoop en een duur deel (`fiveaichess/heuristics/middlegame.py`):
- `cheap_features(board, color)` geeft de 15 kenmerken van spec 10 (`cfg.MG_CHEAP_KEYS`): `material`, `bishop_pair`, `pst`, `bad_knight` en `bad_rook` uit één lus over `piece_map()`, de 6 pionkenmerken en `shield`, `shield_missing`, `king_open_file`, `king_center`.
- `_mobility_features` (de vier `mob_*` en `bad_bishop`) en `_king_attack_features` (`king_attack`, `king_defenders`) bevatten de dure code met `attacks_mask` per stuk. Die kenmerken gaan in stap 4 naar de NNUE.
- `features()` geeft nog altijd alle 23 kenmerken (goedkoop + duur). Die blijft nodig om `mg_lineair_v*`, `mg_mlp_v1` en het cnn in stap 3 en 4 op de nieuwe valset te vergelijken, en voor de bestaande dataset.
- `_pawn_features` heeft een cache met sleutel (witte pionnen, zwarte pionnen, kleur), die leeggemaakt wordt boven 200 000 elementen. De pionkenmerken hangen alleen van de pionnen af, dus dat is veilig. `_pawn_features_uncached` is de oude functie.

`evaluate_middlegame` rekent nu met de 15 goedkope kenmerken en hun gewichten uit het actieve bestand (`mg_lineair_v2.json`). Is de mlp-correctie of `FIVEAICHESS_MG_CNN_EVAL` actief, dan gebruikt de functie de volle lijn met 23 kenmerken, want die correcties zijn op die lijn getraind.

**Waarom.** De mobiliteit en de koningsaanval kosten het meeste rekentijd per blad. Spec 10 laat de NNUE dat deel leren, zodat de heuristiek klein en snel blijft. De cache haalt de pionstructuur, die in de zoekboom zelden verandert, uit de herhaalde berekening. Gemeten in een Linux-VM over 1 000 willekeurige middenspelstellingen (beide kleuren): `features` 595 µs, `cheap_features` 143 µs, `evaluate_game` 167 µs. Dat is geen meting op de eigen pc en niet de acceptatiemeting van stap 5.

**Tests.** `tests/heuristieken/test_cheap_features.py`: dezelfde waarden als de oude functies voor 20 vaste stellingen (referentie in `tests/heuristieken/cheap_features_referentie.json`, vastgelegd vóór de opsplitsing), cache gelijk aan zonder cache (ook na het leegmaken) en een oneven kenmerkverschil bij spiegelen. Aangepast omdat de evaluatie nu met 15 kenmerken rekent: `test_middlegame.py` (koningsveiligheid), `test_dataset.py` en `test_training_data.py` (de reproductie van de evaluatie) en `test_netwerk_bot.py` (de lijn onder het cnn).

**Nog niet gedaan.** In het eindspel blijft de term `mobility` voorlopig (via `_mobility_features`): `EG_KEYS` naar 9 kenmerken brengen raakt `dataset.py` en de eindspeltests, dat gebeurt samen met stap 2. Geen match tegen Stockfish gespeeld; de bot speelt nu met de kleinere heuristiek en de oude gewichten, zoals de spec voorschrijft.

---

## Spec 10, stap 2: data voor de NNUE (`nnue_klaar.csv`)

**Wat.** `scripts/data/bereid_nnue_voor.py` (logica in `training_data.prepare_nnue`) maakt `data/dataset/nnue_klaar.csv` uit de vier CSV's in `data/dataset_raw_2m`:
1. Alle vier de bestanden samen; de oude train/test-splitsing wordt niet gebruikt.
2. Per rij opnieuw uit de FEN (`nnue_record`), vanuit de speler aan zet: de 15 middenspelkenmerken (`cheap_features`, kolommen `mg_*`) en de 9 eindspelkenmerken (`_terms`, kolommen `eg_*`) als mijn − zijn, plus `mg_tempo` = `eg_tempo` = 1, `koningsschaal`, `p`, `schaal`, `mopup` (als verschil) en `onvoldoende`. Het label `cp_zet` is `cp_wit` met het teken van de speler aan zet.
3. Weg: schaak of een winnende slag (`niet_rustig`, dezelfde regel als in 12b) en stellingen waarin één kant alleen een koning heeft (`kale_koning`). Er wordt niet gefilterd op opening of overgangszone.
4. Groeperen per pseudo-partij (`--max-verschil 4`) en per groep 80/10/10 splitsen met seed 1.
5. Heeft minder dan 30 % van de trainrijen p > 0,5, dan worden eindspelrijen in train herhaald tot 30 %. Val en test blijven onaangeroerd.

Het script schrijft eerst een tussenbestand en leest het daarna opnieuw. Zo staan alleen de FEN's in het geheugen, niet 2,8 miljoen rijen met 35 kolommen. `_bits` slaat de 768 bits nu op als `uint8` in plaats van `float32`: 2,1 GB in plaats van 8,5 GB voor 2,8 miljoen stellingen, met hetzelfde resultaat.

Daarnaast: `EG_KEYS` heeft nu 9 kenmerken. De term `mobility` en `EG_MOBILITY_FACTOR` zijn weg, net als de import van de dure mobiliteit in het eindspel. Nieuwe hulpfuncties `middlegame.king_scale` en `endgame.blend` (de p van de menging) worden door de bot en de data gedeeld.

**Waarom.** De NNUE moet in elke fase leren, dus elke rij krijgt de kenmerken van beide fases. Door de bot en het script dezelfde functies te laten gebruiken, lopen training en spel niet uit elkaar. De test `test_columns_reproduce_the_heuristic` bewaakt dat: met de koppen op nul geeft de formule uit de spec op elke rij exact `evaluate_game`.

**Tests.** `tests/data/test_nnue_data.py`: geen schaak of winnende slag in de uitvoer, geen groep in twee delen, minstens 30 % eindspel in train, de kolommen reproduceren de heuristiek en het label staat vanuit de speler aan zet. De test van `EG_MOBILITY_FACTOR` in `test_endgame.py` is weg.

**Proefrun** op de eerste 5 000 rijen van elk bestand (20 000 rijen, Linux-VM): 5 266 weg als niet rustig, 493 met een kale koning, 14 241 over. Per deel 11 394 / 1 428 / 1 419, 45,9 % eindspel in train (herhalen was niet nodig), 12 s. Lineair doorgerekend is dat ongeveer een halfuur voor de volle 2,8 miljoen rijen. Let op: de grootste groep had 19 % van de rijen en bestond uit stellingen dicht bij de opening (mediaan 31 stukken). Zonder openingsfilter kleven die via kleine verschillen aan elkaar en komen ze allemaal in één deel terecht.

**Nog niet gedaan.** `nnue_klaar.csv` is niet gemaakt op de volle dataset; dat draai je zelf:
`python scripts\data\bereid_nnue_voor.py --in data\dataset_raw_2m --uit data\dataset\nnue_klaar.csv`


**Correctie na de eerste volle run (reuzengroep).** Met `--max-verschil 4` kwamen 1,18 miljoen van de 2 miljoen unieke stellingen in één groep: openingsstellingen (28 tot 32 stukken) en kleine eindspelen (4 tot 8 stukken) ketenen via stille zetten (elk 2 velden verschil) aan elkaar. Die groep viel helemaal in train, en val bleef leeg. Een kleinere drempel helpt niet (gemeten: 18 % bij 2, 23 % bij 3). Gekozen oplossing: een groep met meer dan `NNUE_MAX_GROUP` (1 %) van de rijen wordt per stelling gesplitst (dezelfde FEN blijft samen), de rest blijft per pseudo-partij. Op de echte data: 57 % van de rijen per stelling gesplitst, daarna 1 594 840 / 199 355 / 199 355. Prijs: in de opening en de kleine eindspelen kan val een stelling hebben die één zet van een trainstelling ligt, dus de val-score is daar iets te optimistisch. Nieuw is ook een controle: blijft train, val of test leeg, dan stopt het script met een foutmelding in plaats van een slecht bestand te schrijven.

---

## Spec 10, stap 3: de lineaire lijnen (`train_nnue.py --stap lineair`)

**Wat.**
- `NnueModel` (`fiveaichess/nn/models.py`) met `linear_mg` (15 kenmerken + tempo) en `linear_eg` (9 + tempo), zonder bias. Voorspelling: (1 − p) · lin_mg + p · ((lin_eg + mopup) · schaal), met EG = 0 bij onvoldoende materiaal. De kenmerken worden gedeeld door hun standaardafwijking, zoals in `LinearEvalModel`. `freeze_linear()` zet beide lagen vast. In stap 4 komen de NNUE-lagen in dezelfde klasse.
- `NnueDataset` (`fiveaichess/nn/data.py`) leest `nnue_klaar.csv` per deel: `data` = (mg, eg, extra = p, schaal, mopup, onvoldoende), `targets` = cp_zet. De koningsschaal wordt bij het laden in de koningskolommen verrekend, zoals in `_weighted`. Getallen komen in `array('f')` (4 bytes per getal), zodat 2,8 miljoen rijen in het geheugen passen.
- `scripts/training/train_nnue.py --stap lineair`: start op de gewichten die de bot nu gebruikt (`MG_WEIGHTS`/`MG_TEMPO` uit `actief.json`, dus `mg_lineair_v2`, en de handmatige `EG_*`), Adam met lr 1e-2, batch 4096, geen weight decay, early stopping (geduld 5, maximaal 100 epochs). Het toont het val-verlies, de RMSE en de correlatie van vorige (= het startmodel) tegen nieuw, en de gewichten per kenmerk. Daarna bevroren en bewaard in `checkpoints/nnue/NnueModel_lineair`: het startpunt van `--stap nnue`.
- `EvalRegressionLearner` kon al met meerdere invoeren werken (tuple), dus daar is niets aan veranderd.

**Waarom.** De spec traint in twee vaste stappen. Eerst wordt de heuristiek zelf bijgesteld en vastgezet. Daarna leert de NNUE alleen wat die heuristiek mist. Zo blijft de heuristiek een stevige basis die het netwerk niet kan wegduwen.

**Tests.** `tests/training/test_nnue_model.py`: het model bij de start geeft exact `evaluate_game` (ook in de mengzone), onvoldoende materiaal geeft EG = 0, na `freeze_linear()` verandert een trainstap niets, de dataset leest alleen zijn deel, en het script draait en bewaart het bevroren model. Hersteld: `test_nn_middenspel.py::test_linear_model_starts_at_the_current_evaluation`. Die test vergeleek het oude model met 23 kenmerken met `evaluate_middlegame`, dat sinds stap 1 met 15 kenmerken rekent; hij vergelijkt nu met de volle lijn.

**Proefrun** op 46 720 stellingen (een deel van de echte testbestanden van `dataset_raw_2m`, 37 376 train): val-verlies 0,01362 → 0,01321 (−3,0 %), RMSE 231 → 229 cp, correlatie 0,612 → 0,622. Opvallend: `mg_chain` wisselt van teken, `mg_king_center` wordt veel strenger (−22 → −48) en `eg_rook_behind` en `eg_rook_seventh` zakken sterk. Op zo weinig data stopte de training niet vroeg (100 epochs): dat is geen eindresultaat.

**Nog niet gedaan.** De run op de volle `nnue_klaar.csv`: `python scripts\training\train_nnue.py --stap lineair`. Er is geen logboek-csv zoals bij `train_middenspel.py`, en de dataset wordt niet gecachet (elke run leest de csv opnieuw).

**Volle run `--stap lineair`** (1 668 100 train, 199 355 val, 44 epochs van 2 s op de GPU): val-verlies 0,01274 → 0,01173 (−7,9 %), RMSE 219 → 213 cp, correlatie 0,563 → 0,595. Opvallend: `mg_material` 1,00 → 0,54 en `eg_material` 1,00 → 1,16 (een middenspelpion is nu ongeveer 54 cp, een eindspelpion ongeveer 116 cp), `eg_rook_behind` wisselt van teken, `eg_king_near_passed` zakt bijna naar 0. Bewuste keuze: niets vastzetten, de gewichten blijven zoals getraind.

---

## Spec 10, stap 4: de NNUE (`train_nnue.py --stap nnue`)

**Wat.**
- `fiveaichess/heuristics/nnue.py`: `indices(board)` geeft de actieve inputs voor de speler aan zet en voor de andere kant. Training en bot (stap 5) gebruiken dezelfde functie. Interpretatie van de spec: elke kant ziet zichzelf als wit. Wit gebruikt de echte velden, zwart het verticaal gespiegelde bord (veld ^ 56), en "tegenstander" is altijd ten opzichte van die kant. Alleen zo klopt de spiegeltest uit de spec (wit aan zet = zwart aan zet in de gespiegelde stelling).
- `NnueModel` heeft er de NNUE bij: `layer_acc` (`EmbeddingBag(769, 64, mode='sum', padding_idx=768)` + `bias_acc`, rij 768 is opvulling tot 32 inputs), samenvoegen tot 128 met clipped ReLU, `layer2` (128 → 32, clipped ReLU) en de koppen `layer_mg` en `layer_eg` (32 → 1, op nul bij de start). `layer_acc` start zoals torch een `Linear(768, 64)` start: een Embedding zou op N(0, 1) starten en dan zit bijna alles meteen tegen de clip. De koppen rekenen met `HEAD_SCALE` = 100 cp per eenheid, zodat Adam met lr 1e-3 snel genoeg tot honderden cp komt; de export verrekent die factor in de gewichten, dus het bestand volgt de formule van de spec. `nnue = False` (stap 1) slaat de koppen over, `freeze()` zet alles vast en zet `eval()`.
- `NnueDataset` geeft nu ook `zet` en `ander` (int16, 32 per stelling) en bewaart alles na de eerste keer in `nnue_klaar.<deel>.pt` naast de csv. Volgende runs laden meteen.
- `train_nnue.py --stap nnue`: laadt de bevroren lijnen uit `checkpoints/nnue/NnueModel_lineair`, Adam lr 1e-3, batch 4096, early stopping (geduld 5, maximaal 60), seed 1, daarna `freeze()`. `--export` schrijft `fiveaichess/gewichten/nnue_v<n>.json` (formaat 2, `"model": "nnue"`, `layer_acc` als 768 rijen van 64). `--finale-test` meet de testset. `gewichten_json.py` kent het model `nnue` (bestandsnaam `nnue_v<n>.json`, eigen lijst verplichte sleutels).
- Vergelijking met `mg_lineair_v2`, `mg_mlp_v1` en `mg_cnn_v2` op de val-stellingen met p = 0 (het terrein van die middenspelmodellen), telkens zonder de stellingen die dat oude model zelf in train of val had. Reden: 53 % van de val-stellingen met p = 0 zit in `middenspel_klaar_2m.csv`, de trainset van `mg_cnn_v2`. Zonder die uitsluiting wint het oude model op stellingen die het al gezien heeft. Het script toont per oud model oud tegenover nieuw op dezelfde stellingen en of het kwaliteitscriterium gehaald is.

**Tests** (`tests/training/test_nnue_model.py`): 32 inputs per kant in de beginstelling, spiegeltest, rokade, en passant en promotie, EmbeddingBag = dichte matrixvermenigvuldiging (1e-6), met de koppen op nul exact de heuristiek (ook met de NNUE aan), na `freeze_linear()` en `freeze()` verandert een trainstap niets wat vast moet zijn, een gespiegelde stelling geeft dezelfde koppen, de cache, en het script door beide stappen met export. De geëxporteerde JSON, met numpy uitgerekend zoals de bot het zal doen, geeft dezelfde koppen als torch (tot 1e-3).

**Proefrun** op 46 720 stellingen (37 376 train): val-verlies 0,01321 → 0,01168 (−11,6 %), correlatie 0,622 → 0,672; op train −36 %, dus op zo weinig data overfit de NNUE duidelijk. Dat zegt nog niets over de volle run.

**Nog niet gedaan.** `python scripts\training\train_nnue.py --stap nnue --export` op de volle data, en daarna één keer `--finale-test`.

**Volle run `--stap nnue --export --finale-test`** (17 epochs van ongeveer 4 s, leader bij epoch 12): val-verlies 0,01173 → 0,00809 (−31 %), RMSE 213 → 180 cp, correlatie 0,595 → 0,734; test 0,737; train 0,806. Vastgezet in `nnue_v1.json`. Vergelijking op de val-stellingen met p = 0: duidelijk beter dan `mg_lineair_v2` en `mg_mlp_v1` (verlies 0,00519 tegen 0,00751 en 0,00666 op 137 194 stellingen), gelijk aan `mg_cnn_v2` op de 56 007 stellingen die die nooit zag (0,00274 tegen 0,00273). Het criterium eist strikt "lager", dus NIET gehaald.

**`--lr-plateau`** (uitbreiding, standaard uit): een `ReduceLROnPlateau` deelt de leersnelheid door 10 na 2 epochs zonder beter val-verlies (minimum 1e-5); early stopping blijft op 5. Reden: het val-verlies hing vanaf epoch 8 rond 0,0081 met een vaste lr van 1e-3; kleinere stappen rond het minimum kunnen nog een paar procent opleveren. `EvalRegressionLearner.train` heeft daarvoor een optionele `scheduler` (zonder scheduler verandert er niets) en toont dan de lr per epoch. De vlag wordt mee bewaard bij de hyperparameters van de export. Test: `test_lr_plateau_lowers_the_learning_rate_when_validation_stalls`.

**`--fractie`** (uitbreiding): train op een vaste willekeurige selectie (seed) van de trainrijen, bijvoorbeeld 0,25 of 0,5; val blijft volledig. Bedoeld voor een leercurve: daalt het val-verlies nog duidelijk van 50 naar 100 %, dan loont meer data. Niet samen met `--export` of `--finale-test`, zodat een model op minder data nooit per ongeluk als nnue_v<n> vastgezet wordt. Test: `test_fraction_trains_on_part_of_train_and_refuses_export`.

**Volle run `--stap nnue --lr-plateau --export`**: lr naar 1e-4 bij epoch 16, leader val-verlies 0,00805 (v1: 0,00809), correlatie 0,736. Vergelijking: verlies 0,00514 tegen 0,00751 (`mg_lineair_v2`) en 0,00666 (`mg_mlp_v1`), 0,00271 tegen 0,00273 (`mg_cnn_v2`, op 56 007 stellingen). Kwaliteitscriterium gehaald. Vastgezet in `nnue_v2.json`.

---

## Spec 10, stap 5: de NNUE in de bot

**Wat.**
- `NnueNet` (`fiveaichess/heuristics/nnue.py`) leest `nnue_v<n>.json` en rekent `heads(board)` = (kop_mg, kop_eg) met numpy: rijen van W1 optellen (één fancy-index voor beide perspectieven), clip, `layer2`, clip, twee koppen. `indices` loopt nu over de bitboards in plaats van `piece_map()` (19 → 6 µs); `heads` kost ongeveer 17 µs.
- `evaluate_game` berekent p en vraagt de koppen één keer op: `evaluate_middlegame(board, kop_mg)` = lin_mg + kop_mg, `evaluate_endgame(board, kop_eg)` = (lin_eg + kop_eg + mop-up) · schaal + herhaling. Onvoldoende materiaal blijft 0. Zonder NNUE zijn de koppen 0 en verandert er niets.
- `config.py`: `load_nnue(path)` controleert dat de kenmerknamen exact die van de spec zijn, zet `MG_NNUE`, de 15 middenspelgewichten + `MG_TEMPO` en `EG_WEIGHTS` + `EG_TEMPO` uit het bestand. Bron: `FIVEAICHESS_NNUE` (`geen` = uit), anders de sleutel `nnue` in `actief.json` (niet bij eigen `FIVEAICHESS_MG_WEIGHTS`). Zonder numpy of zonder bestand: een waarschuwing en spelen met de heuristiek alleen. `actief.json` mag nu ook `{"nnue": ..., "cnn": ...}` zonder `lineair` zijn. Het cnn wordt alleen nog op de lineaire lijn gecontroleerd als het ook als evaluatie dient (`FIVEAICHESS_MG_CNN_EVAL`); voor de diepteschatting maakt die lijn niet uit.
- `_safe_moves` rekent met `self.utility` (de volledige evaluatie) in plaats van `MaterialUtility`. `SAFETY_MARGIN` blijft in pionnen en is te kalibreren via `FIVEAICHESS_SAFETY_MARGIN` of `play_match.py --safety-margin`.
- `play_match.py`: `--nnue PAD|geen`, `--safety-margin`, `--mg-volledig`. `--mg-volledig` (`FIVEAICHESS_MG_VOLLEDIG=1`) zet het middenspel met alle 23 kenmerken terug: de basislijn "huidige bot met pion-cache" uit de spec. Beperking: het eindspel van die basislijn heeft de mobiliteitsterm niet meer (weg sinds stap 2) en `_safe_moves` gebruikt ook daar de volledige evaluatie; voor een exacte bot van vóór spec 10 gebruik je een `git worktree` van een oudere commit.
- `scripts/benchmark/meet_snelheid.py --nnue PAD|geen [--oud]`: `evaluate_game` over 1 000 middenspelstellingen (lege en warme pion-cache) en knopen per seconde bij iterative deepening tot diepte 4 op 8 vaste stellingen.
- `actief.json` is niet aangepast: volgens de spec pas als alle vijf criteria gehaald zijn.

**Tests** (`tests/modellen/test_nnue_bot.py`): numpy = torch voor de koppen (50 stellingen, beide kleuren, tot 1e-4), naamcontrole bij het laden, `evaluate_game` gelijk bij spiegelen, de koppen tellen echt mee, onvoldoende materiaal 0, ongelijke lopers × 0,3, K+D tegen K drijft de koning naar de rand, `_safe_moves` gebruikt de volledige evaluatie en houdt in de 5 openingsprofielen de profielzet (met het echte `nnue_v2.json` als het er is), zonder bestand of zonder numpy speelt de bot verder met een waarschuwing. `test_netwerk_bot.py`: het cnn met een andere lijn wordt alleen nog geweigerd als evaluatie.

**Snelheid** (cloud-omgeving, 500 stellingen, warme pion-cache): vóór spec 10 (`--nnue geen --oud`) 94 µs en 9 902 knopen/s; stap 1 zonder NNUE 47 µs en 14 508 knopen/s; met `nnue_v2` 89 µs en 10 707 knopen/s. Met een lege cache liggen alle evaluaties hoger (130 tot 195 µs). Op de eigen pc nog te meten.

**Nog te doen (zelf).** Snelheid meten op de eigen pc, `SAFETY_MARGIN` kalibreren, 200 partijen per niveau (Skill 1 en 3), nieuw tegen de basislijn. Haalt het model alle vijf criteria: `actief.json` = `{"nnue": "nnue_v2.json", "cnn": "mg_cnn_v2.json"}` en het opruimen uit de sectie "Wat verwijderd wordt" van de spec.

**Meting criterium 5 (200 partijen per niveau, deels tegelijk gedraaid):** basislijn Skill 1 0,37 (0,31 – 0,43), Skill 3 0,11; `nnue_v2` Skill 1 0,17 (0,12 – 0,23), Skill 3 0,05. Niet gehaald: `nnue_v2` speelt duidelijk slechter. Diagnose (`scripts/inspectie/toon_stukwaarden.py`, wit mist één stuk in de beginstelling): basislijn pion 61, paard 284, loper 336, toren 392, dame 838 cp; `nnue_v2` pion 62, paard 174, loper 229, toren 248, dame 592 cp. Een paard is voor de NNUE-bot 2,8 pionnen in plaats van 4,7, dus hij ruilt stukken te makkelijk weg. Oorzaak: het verlies op de winstkans (K = 400) en de labels afgekapt op ±1000 drukken grote voordelen samen; `mg_material` zakte naar 0,54 en de koppen corrigeren dat niet. Snelheid op de eigen pc: evaluatie 217 → 178 µs (drempel 120 niet gehaald), zoeker 3 189 → 4 173 knopen/s.

**Volgende poging:** `train_nnue.py --stap lineair --vast material` houdt `material` in beide lijnen op de beginwaarde (1,0), zoals `--vast material` in `train_middenspel.py`; daarna opnieuw `--stap nnue` en een controle van de stukwaarden voor de partijen.

---

## Spec 11: volledige heuristiek + NNUE als aanvulling (gebouwd)

**Waarom.** Diagnose op Skill 1 (50 partijen elk): basislijn 0,36, stap 1 zonder NNUE 0,26, nnue_v3 zonder koppen 0,22, nnue_v3 volledig 0,19. De grootste val zit bij het weghalen van mobiliteit en koningsaanval; de NNUE haalt die kennis niet terug. Spec 11 zet de volledige heuristiek terug en laat de NNUE alleen aanvullen. Plan: het document "Spec 11" (Claude Docs).

**Wat.**
- Twee kenmerksets in `cfg.NNUE_SETS`: "goedkoop" (spec 10: 15 + tempo, 9 + tempo) en "volledig" (spec 11: 22 + tempo = alle `MG_WEIGHTS`, en 10 + tempo met `mobility`). `load_nnue` herkent de set aan de namen in het bestand en zet `NNUE_SET`; nnue_v1 tot v3 blijven laadbaar.
- Met de volledige set (of `--mg-volledig`) rekent het middenspel met alle 22 kenmerken en krijgt het eindspel weer de term `mobility` (gewicht `EG_MOBILITY_FACTOR` = 0,5). De mobiliteit binnen die term gebruikt de vaste beginwaarden van de config (v0), zodat data en spel gelijk rekenen; vóór spec 10 waren dat de actieve gewichten. Daardoor is ook de basislijn `--mg-volledig` nu vollediger dan in spec 10 (met eindspelmobiliteit).
- `bereid_nnue_voor.py --kenmerken volledig|goedkoop --workers N`: de kenmerken worden over meerdere processen berekend (`spawn`, zoals op Windows); de volgorde en dus de split blijven identiek.
- `NnueDataset` leest de kolommen uit de kop van de csv; `train_nnue.py` neemt breedte en namen uit de data en stopt met een duidelijke melding als de lineaire checkpoint bij een andere set hoort.

**Tests.** Volledige set: kolommen = `evaluate_game` van de basislijn; `workers=2` geeft een identiek bestand als `workers=1`; model bij de start = basislijn; een volledig nnue-bestand met koppen op nul speelt exact de basislijn; verkeerde breedte stopt duidelijk. 547 tests groen (met torch).

**Proef** op 65 000 ruwe rijen (37 000 train): stap lineair val-correlatie 0,640, stap nnue 0,669; stukwaarden paard 262, loper 313, toren 386, dame 855 cp (basislijn 284, 336, 392, 838). De pion op e2 meet hier weinig (22 cp): zonder die pion krijgen loper en dame meer mobiliteit. Snelheid in de cloud-omgeving: 125 µs per evaluatie (basislijn daar 94 µs), 7 998 knopen/s.


## Spec datapipeline 300M: de volledige Lichess-dataset (gebouwd)

**Wat.** Een pipeline in vier stappen met Parquet-shards en een memmap-export, voor tot ~300 miljoen stellingen. De oude CSV-route (`maak_dataset.py` → `bereid_nnue_voor.py` → `NnueDataset`) blijft werken.

**Waarom.** Op 300 M rijen lopen vier dingen vast, niet de CSV zelf: de `seen`-set van `best_per_position` (>30 GB), de 768 bytes per stelling van `group_positions` (~230 GB), het inladen van `NnueDataset` in RAM (>80 GB, uren) en het rekenwerk per rij in Python (2,8 M rijen = 20 min, dus 300 M ≈ 1,5 dag), dat bovendien twee keer gebeurde.

| stap | script | in | uit |
|---|---|---|---|
| 1 | `data_ophalen.py` | Lichess-Parquet (alleen `fen, cp, mate, depth`) | `schoon\bucket=N\*.parquet`: mat en te ondiep weg, de diepste per stelling, geen dubbels |
| 2 | `data_kenmerken.py` | `schoon` | `kenmerken\<set>\bucket=N\*.parquet`: filters, kenmerken, NNUE-indices, Zobrist-hash, `deel` |
| 3 | `data_controle.py` | `kenmerken` | rapport over de split (schrijft niets) |
| 4 | `data_exporteer.py` | `kenmerken` | `training\<set>\<versie>\{train,val,test}\*.npy` + `meta.json` |

**Ontwerp.**
- Code in `fiveaichess/trainingsdata/pipeline.py`; `voortgang.py` (balk + `pipeline_log.csv`), `data_io.py` (`lees_tabel` voor csv, parquet of map).
- Stap 1: DuckDB, geen Python per rij. De bucket is `md5_number_lower(sleutel) % 64`, de sleutel is de FEN zonder zetnummers. Een nieuw bronbestand voegt alleen stellingen toe die er nog niet in zitten (anti-join op de 64-bit hash). *Shortcut:* een diepere evaluatie van een stelling die al bestaat vervangt de oude niet.
- Stap 2: één shard per worker, dus de belasting is altijd gelijk verdeeld. Het uitvoerbestand wordt pas na het schrijven op zijn plaats gezet; bestaat het, dan is de shard klaar. De kenmerken komen uit `nnue_record` (dezelfde functie als de bot en `prepare_nnue`); filters: ongeldig, onbruikbaar, niet rustig, kale koning. `fase`, `opening_bezig` en `p` worden bewaard zodat stap 4 kan filteren.
- Split (a): `deel` volgt uit een hash van de pionnenstructuur en de materiaalsignatuur, per rij en zonder globale toestand: nieuwe data verandert geen bestaande rij. Met hooguit 2 pionnen van hun beginveld (`MAX_VERPLAATST`) is de sleutel de stelling zelf, anders vormt de opening één reuzengroep.
- Split (b): zoekt de Zobrist-hash van elk kind (één zet verder) van een steekproef val/test in train, en omgekeerd. Dit vervangt `near_share` (≤ 2 velden): die vergelijkt paren in een steekproef en vindt op 300 M rijen bijna nooit buren, en alle stellingen met dezelfde sleutel zitten per constructie in hetzelfde deel.
- Stap 4: `float16` voor de kenmerken, `int16` voor indices en cp, koningskolommen al met de koningsschaal vermenigvuldigd (zoals `NnueDataset`). De eindspelrijen krijgen een `gewicht` zodat hun aandeel in train `NNUE_MIN_EG_SHARE` wordt, in plaats van kopieën. Val en test worden afgekapt op `--max-val` en `--max-test` (3 M).
- Inladen: `NnueMemmapDataset` opent de `.npy`'s met `mmap_mode="c"`. `Batches` leest in blokken van 65 536 rijen, 8 tegelijk, schudt binnen die buffer en herhaalt een rij met gewicht gemiddeld `gewicht` keer (afgerond met kans). `train_nnue.py` kiest zelf tussen csv en map (`open_nnue`); tussentijdse metingen en de schaal van het lineaire model gebruiken de eerste 1 M trainrijen.

**Afwijkingen van de spec.** (1) Het gewicht werkt via herhalen in `Batches`, niet via het verlies: dan hoeven learner en `test` niet te veranderen. De getoonde trainverlies wordt daardoor over `len(dataset)` gedeeld terwijl er iets meer rijen zijn gezien (alleen een schaal). (2) Een worker verwerkt een hele shard in plaats van blokken van 50 000 rijen; de balk springt dus per shard. (3) Stap 1 telt bestanden in plaats van rijen, omdat het aantal rijen van een `hf://`-bron niet gratis te weten is.

**Tests.** `tests/data/test_datapipeline.py` (14): filters en diepste per stelling, hervatten, alleen nieuwe stellingen, bucket per sleutel, kenmerken en indices gelijk aan `nnue_record` en `indices`, tellers sluiten, hervatten na een onderbreking, splitsleutel en 80/10/10, opzettelijk lek wordt gevonden, vormen en types in de memmap, eindspelaandeel 30 % (± 1 %), `--filter` en afkappen, csv-omzetting gelijk aan `NnueDataset`, elke rij één keer per epoch en gewicht, voortgangslog.

**Gemeten op de echte data (15 december).** Stap 1: 20 bronbestanden, ~343 M unieke stellingen in `schoon` (74 % van de bronrijen was dubbel). Stap 2: ongeveer 8,7 k rijen/s met 8 workers (~11 uur), 69 % van de rijen blijft over: 238 219 395 rijen (train 190 523 930, val 23 726 278, test 23 969 187; 80,0 / 10,0 / 10,1 %). `data_controle.py`: 0,1 % per stelling gesplitst, grootste splitsleutel 0,083 %; val/test met een trainstelling een zet verder 13,1 % (steekproef 200 858), train met een val/test-stelling een zet verder 3,6 % (steekproef 799 831). Omgerekend zijn dat per richting ongeveer 6–7 M paren, dus het lek in beide richtingen ligt waarschijnlijk rond 20–27 % van val/test (afleiding, niet gemeten). Het zit bij pionzetten en slagen; `MAX_VERPLAATST` verhogen helpt daar niet. Gevolg: val- en testscores zijn wat optimistisch; meet de speelsterkte met wedstrijden. **Nog te meten:** tijd van stap 3 en 4 en de grootte op schijf.
