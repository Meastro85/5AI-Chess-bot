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
| 7 | Wedstrijdscript tegen Stockfish (de meetlat) | klaar |
| 8 | Quiescence-search | klaar |
| 9 | Dataset genereren (stellingen + Stockfish-label) | open |
| 10 | Bord naar 768-codering en klein netwerk trainen | open |
| 11 | `NeuralUtility` in de bot (numpy), vergelijken met materiaal | open |
| 12 | Policy-netwerk voor zetordening | open |
| 13 | RL-bijsturing | open |

---

## Ticket 1: Skelet, 1 zet vooruit kijken

**Doel.** Een werkende `ChessAgent` die elke legale zet probeert, de stelling erna evalueert en de beste zet kiest. Dit is de nulmeting en controleert de aansluiting op `Utility` en op de UCI-engine.

**Waarom eerst dit.** Zonder recursie kan je de zet-lus, de score-richting (wit hoog, zwart laag) en het terugzetten van zetten apart bekijken, voordat de zoekboom erbij komt.

**Wat er veranderd is**
- `fiveaichess/agents/chess_agent.py`: opnieuw geschreven, alleen `calculate_move`.
- `fiveaichess/engines/example_engine.py`: bouwt `ChessAgent(MaterialUtility(), 5.0)`.
- `tests/test_chess_agent.py`: 3 tests.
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
- `tests/test_chess_agent.py`: de tests van ticket 1 draaien op diepte 1, vijf nieuwe tests erbij (8 in totaal).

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
- `tests/test_chess_agent.py`: de teltest van ticket 2 is vervangen door drie tests voor alpha-beta (10 tests in totaal).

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
- `tests/test_chess_agent.py`: vijf nieuwe tests (15 in totaal).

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
- `tests/test_chess_agent.py`: zes nieuwe tests (21 in totaal).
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
- `fiveaichess/agents/chess_agent.py`: herschreven in drie delen: `calculate_move` kiest de modus, `_iterative_deepening` + `_search_root` doen de zoeklus, `_time_budget` rekent de denktijd uit. Nieuwe uitzondering `SearchTimeout`, nieuwe parameter `timed`, nieuwe velden `last_depth` en `_deadline`. `MAX_DEPTH` is 8 (was 5).
- `fiveaichess/engines/example_engine.py`: `ChessAgent(MaterialUtility(), 5.0, depth=8, timed=True)`.
- `README.md`: sectie Minimax-agent bijgewerkt.
- `tests/test_chess_agent.py`: negen nieuwe tests (30 in totaal) en twee tests aangepast aan `MAX_DEPTH`.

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
- Nog geen quiescence-search: aan de horizon kan een ruil verkeerd ingeschat worden.
- De evaluatie telt alleen materiaal. Er zijn geen positionele termen, dus de opening en het eindspel blijven zwak.
- Er is geen transpositietabel, dus dezelfde stelling wordt meermaals doorgerekend.
- De tijdscontrole kijkt elke 64 aanroepen naar de klok. Bij zeer korte `movetime` kan de bot daardoor een paar milliseconden overschrijden.
- De bot geeft geen `info`-regels (diepte, score) door aan de GUI.


---

## Ticket 7: Wedstrijdscript tegen Stockfish (de meetlat)

**Doel.** Meten hoe goed de bot is door hem partijen tegen Stockfish te laten spelen en daar een score met interval van te maken. Elk volgend ticket (quiescence, netwerk, policy, RL) wordt hiermee vergeleken.

**Waarom nu.** Zonder meting weet je niet of een verbetering echt helpt. Een proef van 10 partijen met 9 winst gaf eerder een interval van 71 tot 100%. Daarmee zie je geen verbetering. Dit ticket bouwt het gereedschap, volgens je eigen regels: minstens 20 partijen, met interval, één verandering tegelijk.

**Wat er veranderd is**
- `fiveaichess/match.py` (nieuw): de logica, testbaar zonder Stockfish.
- `scripts/play_match.py` (nieuw): het opdrachtregel-script.
- `tests/test_match.py` en `tests/fake_uci_engine.py` (nieuw): 20 tests en een nep-UCI-engine (50 tests in totaal).
- `README.md`: rij in de scriptstabel en een korte sectie.

**Hoe het werkt**

Partijen (`play_game`, `run_match`)
1. De bot en de tegenstander zijn functies `bord -> zet`. De bot krijgt via `movetime` een vaste denktijd per zet (`--bot-time`).
2. De kleuren wisselen af. Partij 0 heeft de bot als wit, partij 1 als zwart, enzovoort.
3. Elke partij start met een paar willekeurige zetten (`--opening-plies`, standaard 4). Dat is geen openingsboek. Gepaarde openingen: partij 2k en 2k+1 hebben dezelfde opening met omgewisselde kleuren, zodat een gunstige of ongunstige opening de uitslag niet scheeftrekt. Daarom moet `--games` even zijn.
4. Een partij eindigt bij mat, pat, onvoldoende materiaal of een af te dwingen remise (herhaling, 50 zetten). Na `--max-plies` (standaard 200) wordt een partij afgebroken en telt als remise, apart gemeld.
5. Een illegale zet van een van beide spelers geeft een duidelijke `ValueError`.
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
- `reports/match.pgn`: alle partijen (nieuw bestand bij elke run), met de header `SkillLevel` en een opmerking waar de willekeurige opening eindigt. Handig om verliezen na te kijken in En Croissant.
- `reports/results.csv`: één rij per niveau met datum, label, engineversie, instellingen van de bot, seed en uitslag. Dit is je experimentenlogboek; gebruik `--label` om de versie te benoemen.

**Gebruik** (vanuit de map `5AI-Chess-bot-main`, met de `.venv` waarin `python-chess` staat)

```
python scripts\play_match.py --stockfish "C:\Users\vande\OneDrive\Documenten\UA ingenieur\3de jaarsvakken\AI\ChessBot\stockfish-windows-x86-64-universal (1)\stockfish\stockfish-windows-x86-64-universal.exe" --games 20 --skills 0,2,4,6 --label "ticket 6"
```

```
python scripts\play_match.py --stockfish "C:\ChessEngines\stockfish\stockfish-windows-x86-64-universal.exe" -games 20 --skills 0,2,4,6 --label "ticket 8"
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
- `StockfishPlayer` en het hele script werken met een nep-UCI-engine (`tests/fake_uci_engine.py`) die `Skill Level` en een naam kent. Slechte argumenten (oneven aantal partijen, niveau 25) geven een foutmelding.

**Wat niet getest is.** Een run met de echte `stockfish-windows-x86-64-universal.exe`: die kon ik in mijn omgeving niet starten. De Stockfish-aansturing is wel getest met de nep-engine. Het pad staat hierboven (bevestigd in je map). Plak een eventuele foutmelding bij de eerste echte run.

**Bekende beperkingen (bewust nog niet opgelost)**
- Geen Elo-schatting en geen statistische toets tussen twee versies; je vergelijkt de intervallen.
- Geen parallelle partijen. Schatting (niet gemeten): 20 partijen op 0,1 s per zet duren ongeveer 2 minuten per niveau.
- Willekeurige openingen van 4 plies zijn geen gewogen openingsset; gepaarde kleuren compenseren dat grotendeels.
- Stockfish draait met standaardinstellingen (1 thread, 16 MB hash). `UCI_LimitStrength` en `UCI_Elo` worden niet gebruikt.
- `reports/` staat niet in `.gitignore`.
