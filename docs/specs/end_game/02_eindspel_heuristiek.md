# Spec: Eindspel-heuristiek (zonder tablebases of bibliotheken)

Hoort bij `fase_overgangen_plan.md` (stap 4), `01_eindspel_evaluatie_en_overgang.md` en `../middle/03_tactische_heuristieken.md`. Uitgangspunt: alle eindspelkennis zit in eigen code. Geen Syzygy, geen externe tablebase. Stockfish blijft alleen een bron voor labels en tests.

Alle gewichten staan in `config.py` en zijn beginwaarden in centipawns (cp). De SafetyFilter draait altijd eerst. De evaluatie wordt gemengd met het middenspel in de overgangszone: `eval = (1-p) * eval_middenspel + p * eval_eindspel`, met p = 1 - `phase_value`.

Structuur: één module `endgame_knowledge.py` met herkenners. Een herkenner kijkt naar het materiaal en geeft een score-override, een schaalfactor of niets terug. Daarnaast een algemene eindspelevaluatie voor de rest.

## 1. Herkenners voor bekende eindspelen

Elke herkenner krijgt de stelling en geeft `(score, schaal)` of `None`. Score is een vaste waarde (bv. winst met een mattoeslag) en schaal 0 tot 1 (1 = normaal, 0 = remise).

### 1.1 Remise door te weinig materiaal
- K tegen K, K+L tegen K, K+N tegen K: remise (schaal 0).
- K+N+N tegen K: theoretisch remise (schaal 0) tenzij de tegenstander een pion heeft.
- Eigen functie `insufficient_material(board)`, niet uit een bibliotheek.

### 1.2 Mattoeslagen (mop-up)
Als één kant alleen een koning heeft en de ander een mattoeslag-materiaal:
- Dame + K tegen K, Toren + K tegen K, twee lopers + K tegen K, loper + paard + K tegen K.
- Bonus voor de winnende kant: `10 * afstand(verliezer-koning, centrum) + 4 * (14 - afstand(koningen))`. De verliezer wordt naar de rand en in de hoek gedwongen, de eigen koning komt dichterbij.
- Loper + paard: duw de verliezer naar de hoek van de **kleur van de loper** (twee van de vier hoeken zijn juist). Gebruik de afstand tot de juiste hoek in plaats van het dichtstbijzijnde hoekveld.
- Twee lopers: duw naar een willekeurige hoek.
- Houd rekening met pat: de zoeker moet pat uitsluiten (score 0 bij pat).

### 1.3 Koning + pion tegen koning (KPK)
- Herken de win met regels: sleutelvelden (key squares), oppositie en de regel van het vierkant.
- Randpion (a of h): alleen winst als de verdedigende koning de promotiehoek niet kan bereiken (remise zodra hij daar komt).
- Eigen mini-tabel genereren: bereken KPK met retrograde analyse in eigen code (circa 24 pionvelden x 64 x 64 x 2 zijden) en sla het resultaat op. Dit is geen bibliotheek maar een zelfgebouwde tabel; gebruik die als bron van waarheid voor de herkenner en als test.

### 1.4 Dame tegen pion op de 7e rij
- Randpion of loperpion op de 7e rij met de verdedigende koning dichtbij: vaak remise (schaal 0,2); met een centrale pion (b, d, e, g of c): winst.
- Detectie: pion op rang 7 (voor de verdediger rang 2), koning ernaast of op de promotieveld, aanvaller heeft een dame en een koning die ver weg staat.

### 1.5 Toren + pion tegen toren (KRPKR)
- Lucena (winst): pion op de 7e rij, eigen koning voor de pion op de promotierij, verdedigende koning afgesneden; uitkomst: brug bouwen. Herken de structuur, geef een positieve score.
- Philidor (remise): verdedigende toren op de 3e/6e rij (de rij waar de pion nog niet bij is), verdedigende koning voor de pion. Herken de structuur, schaal 0,3.
- Vancura: verdediging met de toren naast de a-pion; herken als een verdedigingsbonus.
- Algemene regel: een actieve toren is meer waard dan een extra pion; geef activiteit +30 cp.

### 1.6 Lopers van ongelijke kleur
- Alleen lopers van ongelijke kleur met pionnen: schaal 0,2 tot 0,5 (sterke remisetendens); schaal 0,5 bij twee of meer pionnen verschil.
- Verkeerde loper + randpion: remise (schaal 0) als de verdedigende koning de promotiehoek kan bereiken.
- Eén loper + pionnen aan één vleugel: let op het remisegevaar; verklein de schaal.

### 1.7 Paard-eindspelen en loper tegen paard
- Paard met pionnen aan beide vleugels: iets lager dan een loper; open stellingen geven de loper meer waarde.
- Loper tegen paard met pionnen op beide vleugels: loper +30 cp.
- Een paard in de hoek aan de rand heeft weinig waarde; mobiliteitsbonus zoals in het middenspel.

### 1.8 Pioneneindspelen
- Regel van het vierkant: een vrijpion binnen het vierkant van de vijandelijke koning = promotie niet te stoppen (grote bonus). Buiten het vierkant: stopt de koning de pion niet.
- Oppositie (direct, op afstand, diagonaal) en sleutelvelden: bonus voor de koning die ze bezet; -10 cp voor de speler die in zugzwang kan komen.
- Verre vrijpion (outside passed pawn): +40 cp; trekt de vijandelijke koning weg.
- Beschermde vrijpion: +30 cp; gedekte vrijpion op rang 6: +90 cp.
- Pionmeerderheid op één vleugel: +20 cp.
- Doorbraak (breakthrough): detecteer als de zoeker dit vindt; statisch alleen markeren.

## 2. Algemene eindspelevaluatie

Naast de herkenners, voor stellingen waar geen herkenner past:

- Materiaal: dezelfde stukwaarden als het middenspel, maar pionnen krijgen meer gewicht (pion 120 cp bij weinig stukken).
- Koning centraliseren: bonus naar de afstand tot het centrum (+10 cp per stap dichterbij), omgekeerd aan het middenspel.
- Vrijpionnen: bonus naar rang (rang 4: +25, 5: +45, 6: +80, 7: +140); +50% als beschermd; +25% als de vijandelijke koning ver van de promotiehoek staat.
- Toren achter de vrijpion (Tarrasch): +30; toren op de 7e rij: +30.
- Slechte pionstructuur zwaarder: geïsoleerd -20, dubbel -15, achtergebleven -15.
- Koning dicht bij de eigen vrijpion: +10 per stap dichterbij; dicht bij de zwakke pionnen van de tegenstander: +8.
- Mobiliteit van stukken lager gewogen dan in het middenspel (factor 0,5).
- Tempo: +10 voor de speler aan zet.

## 3. Schaalfactoren en remisedetectie

- Elke herkenner mag een schaal teruggeven. De uiteindelijke score is `score_eindspel * schaal`.
- Remise door 50-zetten en herhaling: tel de halve-zettenteller. Bij een gewonnen stelling: straf herhaling (-30 cp per herhaling) en geef een kleine bonus (+10 cp) voor een pionzet of een slag. Bij een verloren stelling: juist wel herhaling zoeken (bonus +20 cp).
- Pat: nooit een zet kiezen die tot pat leidt als je wint; zoek pat bewust als je verliest. De zoeker retourneert 0 bij pat.

## 4. Aanpassingen aan de zoeker voor het eindspel

- Zet null-move pruning uit in pioneneindspelen en andere zugzwang-stellingen (anders mist de zoeker de zugzwang en de oppositie).
- Verleng de zoekdiepte bij vrijpionnen en bij promotie (1 ply extra); neem onderpromotie op in de wortel.
- Zoek dieper in het eindspel (minder zetten per stelling): zet de tijd om in diepte via iteratieve verdieping.
- Quiescence: voeg in het eindspel schaakzetten toe, maar begrens het aantal.

## 5. Testen (eerst schrijven)

- Mattoeslagen: de bot moet K+D tegen K en K+T tegen K winnen binnen de 50-zettenregel tegen een willekeurige verdediger. Daarna K+L+N tegen K (moeilijk) en K+L+L tegen K.
- KPK: vergelijk de herkenner met je eigen KPK-tabel op alle stellingen (volledige test, snel te draaien).
- Remise: K+N tegen K en K+L tegen K geven altijd schaal 0; ongelijke lopers geven een lage score.
- Pioneneindspel: stellingen met bekende oppositie en regel van het vierkant; controleer de verwachte uitkomst eerst met Stockfish (geen stellingen uit het hoofd).
- Torenstellingen: Lucena en Philidor herkennen; controleer de score met Stockfish.
- Symmetrie: spiegelen en kleur wisselen geeft de omgekeerde score.
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 die in een eindspel starten; W/D/L met interval. Meet apart de gewonnen stellingen die niet worden gewonnen ("wint niet af").

## 6. Bouwvolgorde

1. Insufficient material, pat en remise door herhaling of 50 zetten.
2. Mattoeslagen K+D, K+T (mop-up), daarna K+L+N en K+L+L.
3. Algemene eindspelevaluatie (koning centraliseren, vrijpionnen, toren achter vrijpion).
4. Schaalfactoren: ongelijke lopers, verkeerde loper, dame tegen pion.
5. KPK met eigen retrograde tabel en regel van het vierkant.
6. Toreneindspelen (Lucena, Philidor, Vancura).
7. Zoekaanpassingen (null-move uit, promotie-extensies).

## 7. Valkuilen

- Bibliotheekafhankelijkheid sluipt binnen via `is_insufficient_material` of een tablebase-aanroep. Schrijf eigen functies en test ze tegen de bibliotheek alleen in de testset, niet in de bot.
- Een override die niet klopt is erger dan geen override: laat de zoeker de herkenner controleren (bijvoorbeeld door het resultaat te vergelijken met de zoekwaarde in de wortel) tot je zeker bent.
- Houd een experimentenlogboek bij: welke herkenner, welke schaal, welke winst.
