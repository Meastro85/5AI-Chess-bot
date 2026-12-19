# Commands

Handige opdrachten voor de chess bot. Alles draai je vanuit de projectmap (`5AI-Chess-bot-main`, de map met `fiveaichess`, `scripts` en `tests`) in PowerShell of de terminal van je editor.

Opties tussen `<...>` vul je zelf in. Past een commando niet meer bij de code, pas het dan hier aan.

## Omgeving

Virtuele omgeving activeren (PowerShell):

```
.venv\Scripts\Activate.ps1
```

Zonder activeren kan je ook `.venv\Scripts\python.exe` gebruiken in plaats van `python`.

Pakketten installeren (eenmalig):

```
pip install python-chess pytest
```

Staat `pytest` er niet in, dan geeft `python -m pytest` de fout `No module named pytest`. Installeer het dan met het commando hierboven.

## Tests

Alle tests:

```
python -m pytest -q tests
```

Eén bestand:

```
python -m pytest -q tests\zoeker\test_chess_agent.py
python -m pytest -q tests\match\test_match.py
python -m pytest -q tests\zoeker\test_quiescence.py
python -m pytest -q tests\heuristieken\test_opening.py
```

Eén test, met uitgebreide uitvoer:

```
python -m pytest -v tests\zoeker\test_quiescence.py::test_free_pawn_is_taken
```

Alleen testen waarvan de naam een woord bevat:

```
python -m pytest -q tests -k quiescence
```

Stoppen bij de eerste fout:

```
python -m pytest -x -q tests
```

Controle: het aantal geslaagde tests moet kloppen (nu 308: 31 + 23 + 32 + 134 + 34 + 38 + 16). Staat er `no tests ran`, dan staat het testbestand niet goed.

## Wedstrijd tegen Stockfish (de meetlat)

Stockfish-pad (kopieer dit in de commando's hieronder). Het pad bevat spaties, dus zet het altijd tussen dubbele aanhalingstekens:

```
"C:\Users\vande\OneDrive\Documenten\UA ingenieur\3de jaarsvakken\AI\ChessBot\stockfish-windows-x86-64-universal (1)\stockfish\stockfish-windows-x86-64-universal.exe"
```

Standaardrun, vier niveaus, 20 partijen per niveau:

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 20 --skills 0,2,4,6 --label "<naam van de versie>"
```

Nauwkeurigere meting tegen het zwakste niveau (de bot verliest nog van niveau 2 en hoger):

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --label "<naam van de versie>" --out reports\match_<naam>.pgn
```

Vaste zoekdiepte in plaats van een klok (herhaalbaar):

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 20 --skills 0 --bot-fixed-depth 3 --label "diepte 3"
```

Het pad mag ook in een omgevingsvariabele staan, dan hoef je `--stockfish` niet mee te geven:

```
$env:STOCKFISH_PATH = "<pad naar stockfish.exe>"
```

Dit geldt alleen voor het huidige PowerShell-venster. Controleer met `echo $env:STOCKFISH_PATH`.

Opties van `play_match.py`:

| Optie | Standaard | Betekenis |
|-------|-----------|-----------|
| `--stockfish` | uit `STOCKFISH_PATH` of `UCI_ENGINE_PATH` | pad naar de engine |
| `--skills` | `0,2,4,6` | Skill Levels (0 tot 20), met komma's |
| `--games` | 20 | partijen per niveau, moet even zijn |
| `--bot-time` | 0,1 | denktijd van de bot per zet (seconden) |
| `--bot-depth` | 8 | maximale diepte van de bot |
| `--bot-fixed-depth` | uit | vaste diepte zonder klok |
| `--sf-time` | 0,05 | denktijd van Stockfish per zet |
| `--opening-plies` | 4 | willekeurige openingszetten |
| `--max-plies` | 200 | langer dan dit telt als remise |
| `--seed` | 1 | zaad voor de openingen |
| `--out` | `reports\match.pgn` | PGN-bestand (wordt elke run overschreven) |
| `--csv` | `reports\results.csv` | logboek (rijen worden toegevoegd) |
| `--label` | leeg | naam van de versie in het logboek |

Vergelijken van twee versies: gebruik dezelfde `--seed`, `--games`, `--skills`, `--bot-time` en `--sf-time`, en geef elke run een eigen `--label` en `--out`.

Resultaten bekijken:

```
type reports\results.csv
```

Partijen terugkijken: open `reports\match.pgn` in En Croissant.

## Quiescence meten

Met `--bot-quiescence` speelt de bot met quiescence-search. Doe twee runs met dezelfde instellingen, één zonder en één met:

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --label "ticket 8 zonder q" --out reports\match_zonder_q.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --bot-quiescence --label "ticket 8 met q" --out reports\match_met_q.pgn
```

## Openingsheuristic meten (ticket 9)

Met `--bot-opening` speelt de bot de opening met de Engelse-openingsheuristic. Zelfde instellingen en seed als de run om mee te vergelijken, eigen label en bestand:

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --bot-opening --label "ticket 9 met opening" --out reports\match_opening.pgn
```

Combineren met quiescence kan ook (`--bot-quiescence`), maar verander één ding per run.

Als wit kiest de bot bij zet 1 willekeurig tussen de Engelse (c4) en de Italiaanse opening (e4). Alleen Engels: zet `WHITE_PROFILES = ("english",)` in `fiveaichess/heuristics/config.py`. Als zwart tegen 1.e4 kiest de bot tussen ...e5 (Italiaans), ...c6 (Caro-Kann), ...e6 (Frans) en ...c5 (Siciliaans); beperk dat met `BLACK_VS_E4`.

Schone meting van de heuristic: zonder willekeurige openingszetten, zodat de bot vanaf de beginstelling zelf de opening speelt. Twee runs, alleen `--bot-opening` verschilt:

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --label "ticket 9 zonder opening, 0 plies" --out reports\match_zonder_opening0.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --label "ticket 9 met opening, 0 plies" --out reports\match_opening0.pgn
```

Openingskwaliteit uit de PGN-bestanden (materiaal, ontwikkeling, rokade, 1.c4 en 1.e4):

```
python scripts\match\analyse_opening.py reports\match_zonder_opening0.pgn reports\match_opening0.pgn
```

De opening van de bot bekijken (zet 1 tot 12 voor één partij tegen zichzelf):

```
python -c "import chess; from fiveaichess.agents.chess_agent import ChessAgent; from fiveaichess.utilities.material_utility import MaterialUtility; a = ChessAgent(MaterialUtility(), 5.0, depth=3, seed=1, use_opening=True); b = chess.Board(); [b.push(a.calculate_move(b)) for _ in range(24)]; print(chess.Board().variation_san(b.move_stack))"
```

## Alle openingen meten tegen Stockfish

Zonder willekeurige openingszetten (`--opening-plies 0`) speelt de bot de opening zelf. Met `--white-profile` en `--black-profile` kies je welke openingen aan staan (`--black-profile` geldt alleen als wit 1.e4 speelt):

- als wit: `english`, `italian`
- als zwart tegen 1.e4: `italian`, `caro`, `french`, `sicilian`

Eerst de meetlat zonder openingsheuristic, dan elke opening apart (zelfde `--games`, `--skills` en `--seed`; één ding per run veranderen):

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --label "basis" --out reports\m_basis.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --white-profile english --black-profile caro --label "engels + caro" --out reports\m_en_caro.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --white-profile italian --black-profile french --label "italiaans + frans" --out reports\m_it_fr.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --white-profile english --black-profile sicilian --label "engels + siciliaans" --out reports\m_en_sic.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --label "alle openingen" --out reports\m_alle.pgn
```

Een run meet wit en zwart samen (de bot wisselt van kleur), dus combineer één witte en één zwarte opening per run. Vergelijk de score (met interval) in `reports\results.csv` met de rij "basis". Bekijk de opening zelf:

```
python scripts\match\analyse_opening.py reports\m_basis.pgn reports\m_en_caro.pgn reports\m_it_fr.pgn reports\m_en_sic.pgn reports\m_alle.pgn
```

Let op: de zwarte profielen werken alleen als Stockfish als wit 1.e4 speelt. Speelt hij iets anders, dan nemen de algemene features of het gespiegelde Engelse profiel over. Het aantal partijen waarin dat gebeurt staat niet in de uitvoer: tel het in de PGN, of speel meer partijen.

## Middenspel-evaluatie meten (ticket 10)

Met `--bot-midgame` rekent de zoeker met materiaal, koningsveiligheid, mobiliteit en pionstructuur in plaats van alleen materiaal. Vergelijk met de basisrun (zelfde `--games`, `--skills`, `--seed`, `--opening-plies`):

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-midgame --label "middenspel-evaluatie" --out reports\m_mid.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --bot-midgame --label "openingen + middenspel" --out reports\m_open_mid.pgn
```

De evaluatie is ruim 7 keer trager dan materiaal. Wil je het effect los van de snelheid zien, draai dan beide bots met vaste diepte: voeg `--bot-fixed-depth 3` toe aan een basisrun en aan een `--bot-midgame`-run.

## De bot in En Croissant

`fiveaichess.bat` start de engine:

```
python -m fiveaichess.engines.example_engine
```

Engine toevoegen: bewerk `engines.json` (zie `README.md`, sectie En Croissant):

```
C:\Users\vande\AppData\Roaming\org.encroissant.app\engines\engines.json
```

Stuur de engine met de hand opdrachten om te testen (typ in de terminal na het starten van `fiveaichess.bat`):

```
uci
isready
position startpos
go movetime 300
go depth 3
go wtime 60000 btime 60000
quit
```

Instelling `Depth` (1 tot 8):

```
setoption name Depth value 4
```

## Zelf proberen in Python

Een stelling snel laten doorrekenen:

```
python -c "import chess; from fiveaichess.agents.chess_agent import ChessAgent; from fiveaichess.utilities.material_utility import MaterialUtility; a = ChessAgent(MaterialUtility(), 5.0, depth=3, use_quiescence=True); print(a.calculate_move(chess.Board('4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1')))"
```

Quiescence-waarde van een stelling (vanuit wit, volledig venster):

```
python -c "import chess; from fiveaichess.agents.chess_agent import ChessAgent; from fiveaichess.utilities.material_utility import MaterialUtility; a = ChessAgent(MaterialUtility(), 5.0); print(a.quiescence_search(chess.Board('4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1'), float('-inf'), float('inf'), 8))"
```

## Sjabloonscripts (nog met de voorbeeldagent)

Deze scripts komen uit de opdracht en gebruiken nog `ExampleAgent`, niet `ChessAgent`. Pas de agent in het script eerst aan als je ze wilt gebruiken.

```
python scripts\play_self.py
python scripts\play_engine.py
python scripts\replay_pgn.py
```

## Git (als de map een repository is)

```
git status
git add -A
git commit -m "ticket 8: quiescence"
```

## Meerdere partijen tegelijk (`--workers`)

`--workers N` speelt N partijparen tegelijk, elk in een eigen proces met een eigen Stockfish. De uitslag, de openingen en de volgorde in het PGN hangen niet van N af (elk paar heeft zijn eigen zaad). Houd N onder het aantal vrije CPU-kernen: de bot zoekt met de klok, en bij te veel processen krijgt hij minder rekenkracht en speelt hij zwakker. Met `--bot-fixed-depth` speelt dat probleem niet.

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --bot-midgame --workers 4 --label "openingen + middenspel" --out reports\m_open_mid.pgn
```

## Eindspel-evaluatie meten (ticket 11)

`--bot-endgame` gebruikt de middenspel-evaluatie én de eindspel-evaluatie, ingeblend naar de fase. Het vervangt `--bot-midgame`. Meet eerst op vaste diepte, dan met de klok (zie de tips bij `--workers`):

```
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-fixed-depth 3 --bot-opening --bot-midgame --workers 4 --label "diepte 3, opening + middenspel" --out reports\m_d3_mid.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-fixed-depth 3 --bot-opening --bot-endgame --workers 4 --label "diepte 3, opening + middenspel + eindspel" --out reports\m_d3_end.pgn
python scripts\match\play_match.py --stockfish "<pad naar stockfish.exe>" --games 50 --skills 0 --opening-plies 0 --bot-opening --bot-endgame --workers 4 --label "opening + middenspel + eindspel" --out reports\m_open_end.pgn
```

## De bot in En Croissant

`fiveaichess/engines/example_engine.py` is wat En Croissant start. Daar staan nu aan: de openingsprofielen (`use_opening=True`) en de middenspel- en eindspel-evaluatie (`EndgameUtility`). Quiescence staat ook aan (samen met opening en evaluatie bleek hij nuttig; zet `use_quiescence=False` om hem uit te zetten). Start je de bot in een nieuwe partij, dan speelt hij als wit 1.c4 of 1.e4. Zie je nog willekeurige zetten, dan wijst `engines.json` waarschijnlijk naar een andere map met oude code: controleer het pad naar `fiveaichess.bat` (zie de README).

## Trainingsdata maken uit de Lichess-evaluaties (ticket 12)

Nodig: `pip install datasets` (alleen hiervoor). Er wordt niets gedownload: de dataset wordt gestreamd.

Stap 1: controleer eerst of `cp` vanuit wit of vanuit de speler aan zet is (leest ongeveer 20.000 rijen):

```
python scripts\data\maak_dataset.py --controleer-teken
```

Stap 2: maak de dataset (vul bij `--cp-van` in wat stap 1 meldt, `wit` of `aan-zet`). Standaard 20.000 stellingen per fase, minstens diepte 20:

```
python scripts\data\maak_dataset.py --cp-van wit --aantal 20000
```

De bestanden komen in `data\dataset\` (`middenspel_train.csv`, `middenspel_test.csv`, `eindspel_train.csv`, `eindspel_test.csv`). Het script toont per fase het aantal stellingen, de gemiddelde `cp` en het aandeel met een groot voordeel, en waarom rijen zijn weggelaten. Wil je een kleine proef eerst, gebruik dan `--aantal 500 --max-rijen 50000`.

## Middenspel-data klaarmaken voor het netwerk (ticket 12b)

Nodig: `pip install numpy`.

Stap 1: meer ruwe data (na de filters blijft ongeveer 37 % over). Eerst het teken controleren als dat nog niet gebeurd is, daarna:

```
python scripts\data\maak_dataset.py --cp-van wit --aantal 60000 --max-rijen 20000000 --uit data\dataset_raw
```

Stap 2: filteren, groeperen per pseudo-partij en splitsen in train/val/test:

```
python scripts\data\bereid_training_voor.py --in data\dataset_raw --uit data\dataset\middenspel_klaar.csv
```

Het script toont hoeveel rijen per filter wegvallen, het aantal per deel, de grootste groep (boven ongeveer 5 %: `--max-verschil 3`) en de lekcontrole (moet bijna 0 % zijn).

## Middenspelgewichten leren en vastzetten (ticket 13, fase 1)

Nodig: `pip install torch matplotlib` (alleen voor het trainen; de bot zelf heeft torch niet nodig).

Trainen en vergelijken met de huidige gewichten (A0), op de validatieset:

```
python scripts\training\train_middenspel.py
python scripts\training\train_middenspel.py --plot
```

Hyperparameters zoeken (36 runs; de snelste combinaties eerst bekijken in `reports\middenspel_hyperparameters_fase1.csv`):

```
python scripts\training\optimaliseer_middenspel.py
```

Finale run met de gekozen waarden: testset meten en de gewichten vastzetten (`fiveaichess\gewichten\mg_weights_v1.json`, nooit overschreven):

```
python scripts\training\train_middenspel.py --lr 0.01 --batch-size 256 --anker 1e-7 --finale-test --export
```

De bot met oude (v0) en nieuwe (v1) gewichten tegen Stockfish, alles verder gelijk:

```
python scripts\match\play_match.py --stockfish "<pad>" --bot-quiescence --bot-opening --bot-endgame --skills 0,2,4,6 --games 40 --seed 1 --label mg_v0 --out reports\mg_v0.pgn
python scripts\match\play_match.py --stockfish "<pad>" --bot-quiescence --bot-opening --bot-endgame --mg-gewichten fiveaichess\gewichten\mg_weights_v1.json --skills 0,2,4,6 --games 40 --seed 1 --label mg_v1 --out reports\mg_v1.pgn

# Gewichten standaard laten gebruiken (ook in En Croissant): bij het trainen, of met `{"mg": "mg_weights_v1.json"}` in fiveaichess\gewichten\actief.json
python scripts\training\train_middenspel.py --finale-test --export --actief
# Fase 2a: MLP als correctie bovenop vaste gewichten (eerst zonder --export proberen)
python scripts\training\train_middenspel.py --fase 2a --lineair fiveaichess\gewichten\mg_weights_v1.json
python scripts\training\train_middenspel.py --fase 2a --lineair fiveaichess\gewichten\mg_weights_v1.json --finale-test --export
# Vergelijken met de beginwaarden (v0), ook als actief.json bestaat
python scripts\match\play_match.py ... --mg-gewichten geen
```

Ticket 14, deel 1: de correctie van fase 2a in de bot. `actief.json` moet dan `{"mg": "mg_weights_v1.json", "correctie": "mg_correctie_2a_v1.json"}` bevatten; dat doet fase 2a met `--export --actief` (de gewichten uit `--lineair` moeten de actieve zijn). Meten, alles gelijk behalve de correctie:

```
python scripts\match\play_match.py --stockfish "<pad>" --bot-quiescence --bot-opening --bot-endgame --mg-gewichten fiveaichess\gewichten\mg_weights_v1.json --mg-correctie geen --skills 0,2,4,6 --games 40 --seed 1 --label v1_zonder --out reports\v1_zonder.pgn
python scripts\match\play_match.py --stockfish "<pad>" --bot-quiescence --bot-opening --bot-endgame --mg-gewichten fiveaichess\gewichten\mg_weights_v1.json --mg-correctie fiveaichess\gewichten\mg_correctie_2a_v1.json --skills 0,2,4,6 --games 40 --seed 1 --label v1_met --out reports\v1_met.pgn
```

## Ticket 13 fase 2b: lineair, mlp en cnn op dezelfde manier

```
# Eenmalig: oude bestanden (mg_weights_v<n>, mg_correctie_2a_v<n>) omzetten naar mg_lineair/mg_mlp en actief.json aanpassen
python scripts\training\zet_gewichten_om.py

# Trainen: elke run gaat verder op de vorige versie van dat model; --opnieuw start vanaf de config
python scripts\training\train_middenspel.py --model lineair --export --actief
python scripts\training\train_middenspel.py --model mlp --export --actief
python scripts\training\train_middenspel.py --model cnn --finale-test --export --actief

# Optioneel, niet nodig: het cnn gebruikt standaard de kolom diepte uit het csv-bestand. Eigen diepte-labels (duurt uren):
python scripts\data\label_diepte.py --stockfish "<pad>" --limit 200
python scripts\data\label_diepte.py --stockfish "<pad>" --workers 4

# Meten: dezelfde bot met en zonder cnn (numpy nodig: pip install numpy)
python scripts\match\play_match.py ... --mg-cnn geen --label zonder_cnn --out reports\zonder_cnn.pgn
python scripts\match\play_match.py ... --mg-cnn fiveaichess\gewichten\mg_cnn_v1.json --label met_cnn --out reports\met_cnn.pgn
```

Het logboek van alle trainingen staat in `reports\middenspel_modellen.csv`.


## Datapipeline voor de volledige dataset (spec_datapipeline_300m)

Nodig: `pip install pyarrow duckdb tqdm huggingface_hub`. De data staat buiten OneDrive in `C:\chessdata` (of `--data-root` / `%CHESSDATA%`). Elke stap kan onderbroken en opnieuw gestart worden: wat klaar is, wordt overgeslagen. Elke stap toont een balk met aantal, tijd, tempo en resterende tijd; elke minuut komt er ook een regel in `C:\chessdata\logs\pipeline_log.csv`.

Eerst een proefrun op een klein deel, om het tempo te meten voor je de volle run start:

```
python scripts\data\data_ophalen.py --data-root C:\chessdata --max-bestanden 2
python scripts\data\data_kenmerken.py --data-root C:\chessdata --kenmerken volledig --cp-van wit --workers 11 --max-shards 5
```

Daarna de volledige run, en de controle van de split:

```
python scripts\data\data_ophalen.py --data-root C:\chessdata
python scripts\data\data_kenmerken.py --data-root C:\chessdata --kenmerken volledig --cp-van wit --workers 11
python scripts\data\data_controle.py --data-root C:\chessdata --kenmerken volledig
python scripts\data\data_exporteer.py --data-root C:\chessdata --kenmerken volledig --versie v1
```

Trainen op het resultaat (laadt in minder dan een seconde; `--fractie` werkt voor een leercurve):

```
python scripts\training\train_nnue.py --stap lineair --data C:\chessdata\training\volledig\v1
python scripts\training\train_nnue.py --stap nnue --data C:\chessdata\training\volledig\v1 --lr-plateau --K 800 --export
```

Een oude `nnue_klaar*.csv` omzetten en op dezelfde manier gebruiken (zelfde split als toen):

```
python scripts\data\zet_csv_om.py --in data\dataset\nnue_klaar_volledig.csv --uit C:\chessdata\kenmerken\volledig_oud
python scripts\data\data_exporteer.py --bron C:\chessdata\kenmerken\volledig_oud --kenmerken volledig --versie oud
```

`--filter middenspel` bij het exporteren geeft alleen de rijen voor de middenspelnetwerken van ticket 13. `train_nnue.py --data` neemt ook nog steeds een `.csv`.
