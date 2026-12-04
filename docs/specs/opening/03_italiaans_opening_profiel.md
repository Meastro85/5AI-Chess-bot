# Spec 3: Italiaanse opening als OpeningProfile

Zelfde ontwerp als `01_engelse_opening_profiel.md` (OpeningProfile met doelen, straffen en einde-triggers). Alle gewichten staan in `config.py` en zijn beginwaarden (prior). De SafetyFilter draait altijd eerst: geen bonus voor een zet die een stuk weggeeft. Geen openingsboek: alleen doelen op het bord.

Idee van de opening: klassieke ontwikkeling in een open spel (1.e4 e5). De loper op c4 wijst naar f7, het centrum wordt opgebouwd met c3 en d3 (rustige lijn, "Giuoco Pianissimo"), snel rokeren, daarna een plan met d4 of een vleugelplan. Voor de bot is dit de "zuivere principes"-opening: centrum, ontwikkeling, rokade, geen vroege dame.

## 1. Wanneer is het profiel actief?

Alles uit het bord, zonder zettenlijst:
- Wit: actief als wit een pion op e4 heeft, zwart een pion op e5 (open spel) en wit naar Nf3 en Bc4 ontwikkelt of nog kan ontwikkelen. Is de bot wit en de eerste zet nog niet gespeeld: kies e4 (hoogste bonus).
- Zwart (spiegel): actief als wit e4 speelde en de bot antwoordt met ...e5; doelen ...Nc6, ...Bc5, ...Nf6, ...d6, rokade.
- Speelt de tegenstander geen e5 (bv. Siciliaans, Frans, Caro-Kann) of wijkt wit af naar d4/c4: het profiel is niet actief en de algemene features nemen het over.

## 2. Doelen voor wit (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op e4: +3,0
2. Paard op f3: +2,0
3. Loper op c4 op de diagonaal a2-g8: +2,0
4. Pion op c3 en pion op d3 (rustige opstelling): +1,0 elk
5. Gerokeerd (korte rokade) vóór ply 14: +0,5 (de rest zit in `rokadevoortgang`)
6. Paard op d2 (Nbd2) of toren op e1 (Re1): +1,0 (één van de twee)
7. Verbonden torens en beide lichte stukken ontwikkeld: via bestaande feature `torenverbinding`, niet dubbel tellen.

Straffen:
- Paard naar g5 (Ng5) vóór de rest ontwikkeld is, of zonder dat de f7-aanval veilig is: -1,5. De SafetyFilter en de zoeker bepalen of het echt werkt; dit is een prior tegen de klassieke beginnersfout.
- Vroege dame (Qh5, Qf3, Qe2 vroeg zonder dreiging): bestaande feature `vroege dame`, niet dubbel tellen.
- d4 spelen zonder c3 en zonder dat de ontwikkeling klaar is (stuk blijft hangen of pion wordt gratis geruild): -1,0.
- Een loper twee keer verplaatsen vóór de andere stukken zijn ontwikkeld (behalve een terugtocht naar b3 na ...a6): -0,5, via `herhaald stuk` waar mogelijk.
- Vroege vleugelpionzetten (h3/a4 enzo) vóór de basis klaar is: -0,5 (h3 en a4 zijn pas goed als er tijd voor is; zie de zoeker).

Zwart: spiegel met ...e5, ...Nc6, ...Bc5, ...Nf6, ...d6, rokade, ...a6 en ...Ba7 als terugtocht.

## 3. Reactie op de tegenstander (afwijkingen)

Alle toestanden worden uit het bord afgeleid. Ze wijzigen de *weging* van features, niet de zetten zelf:
- `opp_symmetric`: zwart speelde ...Nc6 en ...Bc5 (Giuoco Piano). Spel de rustige opstelling (c3, d3, O-O).
- `opp_two_knights`: zwart speelde ...Nf6 en valt e4 aan. Zorg dat e4 verdedigd blijft (d3, Nc3 of Qe2). Ng5 alleen als de SafetyFilter en een zoeker het aandurven.
- `opp_d5_break`: zwart speelt ...d5. Het centrum opent; pak terug met een ontwikkelend stuk, niet met de dame, en let op de loper op c4.
- `opp_bishop_attack`: zwart speelt ...a6/...b5 en jaagt de loper weg. Terugtocht naar b3 of a2, niet laten pakken.
- `opp_early_queen`: zwart speelt ...Qe7 of ...Qf6 vroeg. Ontwikkel verder, jaag de dame niet nodeloos weg.
- `opp_gambit`: de tegenstander biedt een pion aan (bv. ...d5 gambit of ...Nxe4). De SafetyFilter beslist; neem alleen als er geen achterstand of tactische dreiging ontstaat.
- `opp_other`: antwoord is geen ...e5 (halfopen opening): profiel uit.

## 4. Wanneer schakelt het profiel af?

- De structuur wijkt te ver af: de e-pion is geruild (exd5, ...exd4) en de open stelling is veranderd.
- De opstelling is gehaald (doelen 1 tot en met 4 behaald) en er is gerokeerd.
- De tegenstander speelde geen ...e5 (zie opp_other).

## 5. Einde van de openingsfase (specifiek voor Italiaans)

Algemene triggers uit `02_einde_opening_tests_kalibratie.md` gelden altijd: A (ply 24), B (materiaal <= 90%), C (damesruil), D (tactische spanning), E (doelen bereikt).

Extra voor Italiaans:
- F. Het centrum opent: de pionruil op d4 of d5 (bv. d3-d4 en exd4 cxd4 of exd5) heeft plaatsgevonden. Het plan van de opening is klaar.
- G. De e-pion is geruild en er is een open e-lijn: het open spel begint.
- H. Rustige stelling: doelen 1 tot en met 6 zijn behaald, maar er is nog niet geruild: de overgang volgt pas na 2 extra zetten, zodat de zoeker niet te vroeg start.

Open spelen worden sneller tactisch dan gesloten: overweeg `max_ply` iets lager (bv. 22) voor dit profiel en kalibreer het met `calibrate_phase.py`.

## 6. Tests (eerst schrijven)

- 1.e4 e5 2.Nf3 Nc6 3.Bc4 in meerdere volgordes (bv. Bc4 vóór Nf3): de profielscore is gelijk (transpositie).
- Ng5 vóór de ontwikkeling klaar is: straf geldt; Ng5 met een veilige, door de zoeker bevestigde dreiging: geen straf.
- e4 blijft verdedigd na ...Nf6 (regressie: de bot laat e4 niet hangen).
- Veiligheid: geen bonus voor een zet die een stuk weggeeft; de loper op c4 wordt niet gratis gepakt door ...d5 of ...b5.
- Fase: de opening eindigt bij een pionruil op d4 of d5, bij materiaal <= 90% en bij ply 22 tot 24.
- Concrete varianten die je als test gebruikt: controleer ze eerst met Stockfish (geen varianten uit het hoofd).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 met dit profiel (wit en zwart), W/D/L met interval.

## 7. Kalibratie en ablatie

- Meet winstkans-regret per ply-bucket met en zonder `opening_profile_score` voor dit profiel.
- Controleer of de gewichten na supervised training wegzakken naar bijna 0. Zo ja: de opstelling is een prior zonder echte winst.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 8. Waarom dit profiel

- Leert de klassieke principes (centrum, ontwikkeling, rokade, geen vroege dame) in open stellingen, waar het Engels (gesloten, flankgericht) dat niet doet.
- Geeft snelle tactiek, dus een nuttige test voor de SafetyFilter en de zoeker.
- Valt vaak in transpositie met het Spaans (Bb5 in plaats van Bc4), maar de rustige lijn vraagt veel minder theorie.
