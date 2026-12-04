# Spec 6: Siciliaans (Sicilian Defence) als OpeningProfile (zwart)

Zelfde ontwerp als `01_engelse_opening_profiel.md`, `03_italiaans_opening_profiel.md`, `04_caro_kann_profiel.md` en `05_frans_profiel.md` (OpeningProfile met doelen, straffen en einde-triggers). Alle gewichten staan in `config.py` en zijn beginwaarden (prior). De SafetyFilter draait altijd eerst: geen bonus voor een zet die een stuk weggeeft. Geen openingsboek: alleen doelen op het bord.

Idee van de opening: zwart speelt ...c5 en ruilt later de c-pion voor wits d-pion. Daardoor ontstaat een asymmetrische structuur: zwart heeft een halfopen c-lijn en vaak een meerderheid op de damevleugel, wit heeft meer centrum en vaak aanvalskansen op de koning. Rokeren aan tegengestelde kanten komt vaak voor, dus snelheid en koningsveiligheid tellen zwaar. Voor de bot is dit de moeilijkste zwarte opening: de tactiek is scherp en de theorie is zwaar. De profielregels sturen alleen de structuur en de principes, niet de varianten.

## 1. Wanneer is het profiel actief?

Alles uit het bord, zonder zettenlijst:
- Zwart: actief als de bot zwart heeft, wit een pion op e4 heeft en zwart een pion op c5 heeft of nog kan spelen. Is de bot zwart en wit speelde 1.e4: kies c5 (hoogste bonus).
- Speelt wit geen e4 (bv. 1.d4 of 1.c4): profiel niet actief; een ander profiel of de algemene features nemen over.
- Een witte versie bestaat niet voor dit profiel (Siciliaans is een zwarte opening).

## 2. Doelen voor zwart (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op c5 (of de c-pion geruild tegen wits d-pion na ...cxd4): +3,0
2. Paard op f6 (valt e4 aan): +2,0
3. Pion op d6 of e6 (steun voor het centrum): +2,0 (één van de twee)
4. Paard op c6 of d7 (of loper op g7 na ...g6): +2,0
5. Loper actief (e7, g7 of e6 naar buiten): +1,0
6. Gerokeerd (korte rokade) vóór ply 16: +1,0 (extra gewicht, omdat het Siciliaans snel tactisch wordt; de rest zit in `rokadevoortgang`)
7. Tegenspel op de c-lijn of damevleugel (toren op c8, ...b5 of ...a6 met plan): +0,5

Straffen:
- Een vroege dame (Qxb2 of andere pionroof, Qa5 zonder dreiging): bestaande feature `vroege dame`, niet dubbel tellen. Een pionroof met de dame krijgt extra -1,0 als er een ontwikkelingsachterstand bestaat; de SafetyFilter beslist.
- ...d5 vóór de ontwikkeling klaar is en zonder voorbereiding: -0,5 (opent het centrum voor wit).
- ...e5 zonder voorbereiding (zwak veld op d5): -0,5. Een geplande ...e5 (bv. Sveshnikov of na ...Nc6/...d6) wordt niet gestraft.
- Koning blijft in het centrum na ply 16 terwijl het centrum open is: -1,5 (bestaande feature `koningsrisico in het centrum` kan hier gewicht krijgen).
- Te veel pionzetten aan de koningsvleugel vóór de rokade (...h6, ...g5 vroeg): -0,5.

## 3. Reactie op de tegenstander (afwijkingen)

Alles uit het bord afgeleid. Ze wijzigen de *weging* van features, niet de zetten zelf:
- `opp_open`: wit speelt Nf3 en d4 en ruilt op d4 (Open Siciliaans). Zwart speelt ...Nf6, ...d6/...e6, ...Nc6 en later de c-lijn. Weging: ontwikkeling en tegenspel zwaarder.
- `opp_alapin`: wit speelt c3 (Alapin). Zwart speelt ...Nf6 of ...d5 en ontwikkelt rustig. Weging: centrum en ontwikkeling.
- `opp_closed`: wit speelt Nc3 en g3 (Gesloten). Rustig; zwart heeft ruimte voor ...g6/...Bg7 en ...Nc6. Weging: structuur en pionbreuken.
- `opp_grand_prix`: wit speelt f4 en Nf3 (Grand Prix). Let op een snelle koningsaanval; weging: koningsveiligheid zwaarder.
- `opp_rossolimo`: wit speelt Bb5 tegen ...Nc6 of ...d6. Zwart ontwikkelt, ruilt de loper eventueel. Weging: ontwikkeling.
- `opp_attack`: wit zet de aanvalsstelling op (Be3, f3, Qd2, g4 of een snelle Nxe6 offerlijn). Beide kanten rokeren tegengesteld. Weging: koningsveiligheid en tegenspel op de c-lijn zwaarder; de SafetyFilter bepaalt bij offers.
- `opp_gambit`: wit biedt een pion aan (bv. Morra met c3 en d4). Neem alleen als de ontwikkeling niet achterblijft; de SafetyFilter beslist.
- `opp_other`: profiel niet actief (zie punt 1).

## 4. Wanneer schakelt het profiel af?

- De structuur wijkt te ver af: de c-pion is niet geruild en staat vast (bv. gesloten stellingen waar zwart andere plannen volgt).
- De opstelling is gehaald (doelen 1 tot en met 5 behaald) en er is gerokeerd.
- Wit speelt geen e4 (zie punt 1).

## 5. Einde van de openingsfase (specifiek voor Siciliaans)

Algemene triggers uit `02_einde_opening_tests_kalibratie.md` gelden altijd: A (ply 24), B (materiaal <= 90%), C (damesruil), D (tactische spanning), E (doelen bereikt).

Extra voor Siciliaans:
- F. De c-pion is geruild tegen wits d-pion (...cxd4 en terugpakken). Het structuurplan is klaar en de asymmetrie bestaat.
- G. Een centrumbreuk is uitgevoerd en geruild (...d5 of ...e5, of wit e5). Het centrum opent.
- H. Tegengestelde rokade: beide koningen aan verschillende kanten gerokeerd. De pionstorm begint en de stelling is tactisch: overgang direct.
- I. Rustige stelling zonder ruil: doelen 1 tot en met 6 zijn behaald maar nog niets geruild: de overgang volgt pas na 2 extra zetten.

Het Siciliaans wordt snel scherp. Overweeg `max_ply` iets lager (bv. 22) voor dit profiel en kalibreer het met `calibrate_phase.py`.

## 6. Tests (eerst schrijven)

- ...c5 en ...Nf6/...d6 in meerdere volgordes: de profielscore is gelijk (transpositie).
- De vroege dame op b2 (...Qxb2) in een stelling met ontwikkelingsachterstand: straf geldt; zonder achterstand en na SafetyFilter: geen straf.
- Koning blijft in het centrum na ply 16 in een open stelling: straf geldt.
- Veiligheid: geen bonus voor een zet die een stuk weggeeft; de SafetyFilter vangt witte offers (bv. op e6 of d5).
- Fase: de opening eindigt bij cxd4 plus terugpakken, bij tegengestelde rokade, bij materiaal <= 90% en bij ply 22 tot 24.
- Concrete varianten die je als test gebruikt: controleer ze eerst met Stockfish (geen varianten uit het hoofd).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 met dit profiel als zwart, W/D/L met interval.

## 7. Kalibratie en ablatie

- Meet winstkans-regret per ply-bucket met en zonder `opening_profile_score` voor dit profiel.
- Controleer of de gewichten na supervised training wegzakken naar bijna 0. Zo ja: de opstelling is een prior zonder echte winst.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 8. Waarom dit profiel (en waarom niet eerst)

- Leert de bot een asymmetrische structuur en tegenspel op de c-lijn, iets wat Engels, Italiaans, Caro-Kann en Frans niet geven.
- Geeft de bot een test voor koningsveiligheid en tegenaanval, en dus voor de SafetyFilter en de zoeker.
- Nadeel: het is de scherpste en theoretisch zwaarste opening van de set. Zonder boek en met een lineaire policy is het risico op materiaalfouten het grootst. Bouw dit profiel pas na Caro-Kann en Frans, en pas als de zoeker en de SafetyFilter goed werken.
