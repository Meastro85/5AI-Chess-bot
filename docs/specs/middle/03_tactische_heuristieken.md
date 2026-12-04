# Spec: Tactische heuristieken (alle fases)

Uitgangspunt van dit project: geen externe schaakbibliotheken voor kennis of analyse (geen openingsboek, geen tablebases, geen engine in de bot). Alle tactiek moet dus in eigen code zitten. Stockfish blijft alleen een bron voor labels en tests, niet voor het spelen.

Aanname over "geen libraries": de bordrepresentatie en zettengeneratie (nu `python-chess`) blijven bestaan, tenzij je die ook zelf schrijft. Alles hieronder is geschreven als gebruik van drie eigen bordprimitieven, zodat het ook werkt zonder bibliotheek: `attacks_from(vierkant)`, `attackers_to(vierkant, kleur)` en `ray(van, richting)` (de lijn van een glijdend stuk tot het eerste stuk of de rand). SEE bestaat al in `see.py`.

Eerlijke kanttekening: statische heuristieken vervangen de zoeker niet. Tactiek zit in drie lagen die samenwerken: (A) zetordening en kandidaten, (B) zoekverlengingen en quiescence, (C) statische evaluatietermen. Een detector zegt "hier is een tactiek mogelijk"; de zoeker of SEE bevestigt dat. Een niet-bevestigde detectie krijgt weinig gewicht, zodat valse alarmen niet tot blunders leiden.

## 1. Detectorinterface

Elke detector geeft een lijst `Tactic(kind, move, target, gain_cp, certainty)` terug:
- `kind`: naam van het motief.
- `gain_cp`: geschatte winst in centipawns (bv. stukwaarde min offer).
- `certainty`: 0 tot 1. 1 = bevestigd door SEE of een zoekdiepte van 2; 0,5 = patroon herkend maar niet bevestigd.

Gebruik van de uitvoer:
- Laag A (zetordening): `gain_cp * certainty` wordt bij de zetscore opgeteld.
- Laag B (zoeker): zetten met een bevestigde tactiek krijgen een verlenging (1 ply extra).
- Laag C (evaluatie): dreigingen tellen als kleine statische termen (zie punt 3).

Alle detectoren draaien eerst voor de speler aan zet (kansen) en dan voor de tegenstander (dreigingen); de SafetyFilter gebruikt dezelfde uitvoer om blunders te vermijden.

## 2. Motieven en hoe je ze detecteert

### 2.1 Hangend of onvoldoende gedekt stuk
- Definitie: een stuk waarvan `SEE(aanval) > 0` voor de aanvaller.
- Kans: val een onvoldoende gedekt stuk aan met een lagere stukwaarde. Dreiging: zet je eigen stuk in veiligheid of dek het.
- Gewicht: gain = stukwaarde van het doel minus het offer; certainty 1.

### 2.2 Pen (pin) en spies (skewer)
- Detectie: scan `ray` vanuit een loper, toren of dame. Eerste stuk op de lijn is een vijandelijk stuk X; tweede stuk achter X is Y.
  - Pen: Y is de vijandelijke koning (absoluut) of een stuk met hogere waarde dan X (relatief). X kan niet of niet zonder verlies bewegen.
  - Spies: X is waardevoller dan Y; X moet wegstappen en Y wordt gewonnen.
- Evaluatie: een gepend stuk krijgt -30 cp (relatief) of -50 cp (absoluut); extra -20 cp als een pion of een lager stuk het aanvalt. Het gepende stuk telt niet mee in de mobiliteit.
- Zetordening: zetten die een pen of spies leggen krijgen +30 cp; zetten die een eigen pen opheffen of doorbreken tellen ook.

### 2.3 Vork (fork)
- Detectie: voor elke legale zet (of: voor elk vakje waar een stuk naartoe kan) tel de aangevallen doelen die (a) meer waard zijn dan het stuk of (b) onvoldoende gedekt zijn. Minstens twee doelen = vork.
- Varianten: paardvork (de vaakste), pionvork, damevork, koningsvork (vork met schaak, "royal fork").
- Certainty: 1 als de zet zelf veilig is (SEE >= 0 op het veld) en de tegenstander niet beide doelen tegelijk kan redden; anders 0,5.
- Gewicht: gain = de waarde van het minst waardevolle doel dat niet gered kan worden.

### 2.4 Aftrekaanval en aftrekschaak (discovered)
- Detectie: een eigen glijdend stuk S achter een eigen stuk M op een lijn naar een vijandelijk doel (koning of waardevol stuk). M beweegt weg en maakt de lijn vrij.
- Beter: M beweegt met tempo (schaak of een aanval op een groot stuk): dubbele dreiging.
- Dubbel schaak: M geeft zelf ook schaak; de koning moet bewegen.
- Gewicht: +60 cp bij aftrek op een doel; +150 cp bij een aftrekschaak waarbij M tegelijk een aanval maakt.

### 2.5 Overbelasting (overloading)
- Detectie: een verdedigend stuk D dekt twee of meer vakjes die elk onder druk staan. Als D één van beide moet verlaten of D een zet moet doen, valt het andere weg.
- Hoe: tel per verdediger het aantal taken (gedekte stukken en vakjes waar mat dreigt). Een verdediger met twee of meer taken is "overbelast".
- Aanvallen: val de eerste taak aan zodat D moet reageren. Verdedigen: voorkom dubbele taken.
- Certainty 0,5 tot bevestiging door SEE na het wegnemen van D.

### 2.6 Afleiding (deflection) en wegruimen van de verdediger
- Detectie: een vijandelijk stuk V verdedigt een doel T. Kan een stuk V slaan of dwingen weg te gaan (met schaak of een slag) en daarna T winnen? Test: `SEE(T)` na het wegnemen van V uit de verdedigers.
- Gewicht: gain = waarde van T minus het offer om V te verwijderen; certainty 1 als SEE het bevestigt.

### 2.7 Lokken (decoy) en offers op een veld
- Detectie via de zoeker: een offer dat een vijandelijk stuk naar een veld dwingt waar het een tweede tactiek mogelijk maakt. Dit is te moeilijk om statisch te vinden. Los het op met zoekdiepte en de kandidatenlijst van bevestigde tactieken (checks, captures, threats).
- Stel een compacte "forcerende zetten"-lijst op: schaak, slaan, dreiging van mat in 1. Zoek die één ply dieper.

### 2.8 Tussenzet (zwischenzug) en recapture-fouten
- In quiescence: probeer naast de hervatting ook schaakzetten en slagen van een ander stuk. Zonder dit mist de zoeker de tussenzet.
- Regel: in quiescence neem je een beperkte set (schaak, slag met SEE >= 0, promotie) en nooit alle zetten.

### 2.9 Achterste-rij-mat (back rank)
- Detectie van een dreiging: eigen of vijandelijke koning op de achterste rij, geen vluchtveld (pionnen f/g/h niet bewogen en niet door eigen stukken vrijgemaakt) en een vijandelijke toren of dame die de rij kan bereiken.
- Gewicht: -80 cp als de eigen koning zo staat en de tegenstander zwaar stuk toegang heeft; +60 cp als de tegenstander zo staat en jij een zware toegang hebt.
- Verdediging: een "luftje" maken (h3/h6, g3/g6) krijgt een kleine bonus (+10 cp) als de dreiging bestaat.

### 2.10 Stilmat (smothered mate) en andere matpatronen
- Stilmat: de vijandelijke koning staat in een hoek, omringd door eigen stukken; een paard kan schaak geven. Detecteer: koning op a1/h1/a8/h8, alle aangrenzende vakjes bezet door zijn eigen stukken, en jouw paard kan één zet schaak geven. Mat in 1.
- Overige patronen om als "mat in 1" en "mat in 2" detectoren te coderen: Boden, Arabisch, Anastasia, Lolli, Opera. Doe dit niet uit het hoofd: genereer posities met Stockfish en controleer de detector erop (zie punt 5).
- Gebruik altijd mat-in-1 en mat-in-2 detectoren vóór de zoeker (snelle controle op de eigen zetten en de dreigingen van de tegenstander).

### 2.11 Griekse gift (Bxh7+) en pionstormen
- Detectie op patroonniveau: een loper op de diagonaal naar h7, een paard dat g5 kan bereiken, een dame die h5 kan bereiken, en de vijandelijke koning gerokeerd met een intact schild. Statisch alleen als dreiging markeren; de zoeker bevestigt.
- Pionstorm bij tegengestelde rokade: bonus voor pionnen die richting de vijandelijke koning oprukken (zie `02_middenspel_heuristiek.md`).

### 2.12 Gevangen stuk (trapped piece)
- Detectie: een stuk dat wordt aangevallen en geen veilig veld heeft (alle bereikbare velden worden gedekt door de tegenstander of leiden tot verlies).
- Evaluatie: -50% van de stukwaarde voor het gevangen stuk; +25% voor het aanvallen ervan.
- Let op: een vals alarm als het stuk kan worden verdedigd of een tegenaanval heeft; certainty 0,5 tot SEE het bevestigt.

### 2.13 Promotie en vrijpionnen
- Detectie: een pion op rang 6 of 7 met een vrije weg of een vrij vakje; promotie met schaak; onderpromotie (paard voor een schaak of ter vermijding van pat).
- Laat de zoeker bij promotie altijd de vier stukken proberen in de wortel en in de eerste ply; in quiescence alleen de dame (en het paard als dat schaak geeft).
- Gewicht: pion op rang 6: +60, rang 7: +120 (aanvullend op de vrijpionbonus in de evaluatie).

### 2.14 Dreigingen tegen jezelf (null-move dreiging)
- Doe een "nulzet" (geef de beurt door) en zoek 2 ply: wat zou de tegenstander dan winnen? Dat is de dreiging. Los die op in je eigen zet. Dit voorkomt blunders van het soort 8.Nxd5, 9.Qxd5, 10.Ng5.

## 3. Statische evaluatietermen voor dreigingen (laag C)

Voeg deze termen toe aan `evaluate_middlegame` (cp, beginwaarden):
- Gepend stuk: -30 (relatief), -50 (absoluut).
- Hangend stuk dat de speler aan zet kan slaan met winst: +25% van de stukwaarde.
- Eigen stuk dat de tegenstander met winst kan slaan: -50% van de stukwaarde.
- Gevangen stuk: -50% van de stukwaarde.
- Back-rank dreiging: -80 / +60.
- Overbelaste verdediger: -20 per overbelaste verdediger.
- Dubbele dreiging (vork) die niet afgeweerd kan worden: wordt door de zoeker gevonden, niet statisch.

Houd deze termen klein; de zoeker verwerkt de grote winsten en verliezen. Ze helpen vooral bij de eerste pliesen en bij de zetordening.

## 4. Bouwvolgorde (meetbaar per stap)

1. Bordprimitieven: `attackers_to`, `attacks_from`, `ray`, SEE (bestaat). Test met bekende aanvalsstellingen.
2. Hangende stukken en gevangen stukken (2.1 en 2.12) + null-move dreiging (2.14). Grootste winst tegen blunders.
3. Mat-in-1 en mat-in-2 detectoren, achterste-rij-mat, stilmat (2.9 en 2.10).
4. Pen, spies, vork (2.2 en 2.3).
5. Aftrekaanval, overbelasting, wegruimen van de verdediger (2.4 tot en met 2.6).
6. Tussenzet in quiescence en promotie met onderpromotie (2.8 en 2.13).
7. Griekse gift en lokken: laatste, want vooral door de zoeker te vinden (2.7 en 2.11).

## 5. Testen zonder varianten te verzinnen

- Maak je eigen puzzelset met Stockfish: neem stellingen uit zelfspel, laat Stockfish de beste zet kiezen met een voordeel van minstens +300 cp over de tweede zet (duidelijke winst), en classificeer de stelling met je eigen detectoren per motief.
- Meet per motief het oplospercentage van de bot (de bot vindt de beste zet) en het aantal valse alarmen (detector zegt "kans" terwijl de zoeker verlies vindt). Doel: eerst oplospercentage omhoog, daarna valse alarmen omlaag.
- Regressie op de verloren partij: de zetten 8.Nxd5, 9.Qxd5 en 10.Ng5 worden niet gekozen.
- Controleer mat-detectoren op stellingen die Stockfish als mat in 1 of mat in 2 aanmerkt, niet op stellingen uit het hoofd.
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3, W/D/L met interval, met en zonder de tactische laag (ablatie per motief).

## 6. Valkuilen

- Zoeker en detector overlappen: tel een tactiek niet dubbel (bijvoorbeeld in de evaluatie en in de zoekwinst).
- Snelheid: elke detector kost tijd; meet diepte per seconde en hou de zetordeningsdetectoren goedkoop (alleen op de legale zetten van de wortel en de eerste twee plies).
- Valse zekerheid: een detector die "mat" meldt zonder bevestiging door de zoeker leidt tot blunders. Gebruik `certainty`.
- Houd een experimentenlogboek bij: welke detector, welk gewicht, welke winst of verlies.
