# Spec 14: Londen-systeem als OpeningProfile (wit)

Zelfde ontwerp als `01_engelse_opening_profiel.md` en `03_italiaans_opening_profiel.md` (OpeningProfile met doelen, straffen en einde-triggers). Alle gewichten staan in `config.py` en zijn beginwaarden (prior). De SafetyFilter draait altijd eerst: geen bonus voor een zet die een stuk weggeeft. Geen openingsboek: alleen doelen op het bord.

Idee van de opening: wit bouwt met d4, Nf3, Bf4, e3, c3, Bd3 en Nbd2 een vaste opstelling die bijna los staat van wat zwart doet. De donkerveldige loper komt naar buiten vóór e3 (anders sluit e3 hem op), de pionnen op c3-d4-e3 vormen een stevige driehoek, en na de rokade kiest wit een plan: Ne5 met eventueel f4 (koningsvleugel), of de centrumbreuk e4. Voor de bot is dit de "systeem-opening": weinig theorie, weinig vroege tactiek, en een duidelijke test of de OpeningProfile-structuur generaliseert naar een tweede witte opening (zie suggesties in spec 2).

## 1. Wanneer is het profiel actief?

Alles uit het bord, zonder zettenlijst:
- Wit: actief als de bot wit heeft, wit een pion op d4 heeft, geen witte pion op c4 of e4 staat, en de loper van c1 nog naar f4 kan (of er al staat).
- Staat er een witte pion op c4 (Damegambiet- of Catalaans-structuur) of op e4: profiel niet actief; Catalaans (spec 18) of de algemene features nemen over.
- Een zwarte versie is niet voorzien (het zwarte equivalent met ...d5, ...Bf5, ...e6 valt grotendeels onder Caro-Kann/Slavisch, spec 4).

Profielkeuze voor de eerste zet: de code heeft dit al. `WHITE_PROFILES` in `config.py` (nu `("english", "italian", "london")`) en de agent kiest bij zet 1 willekeurig één profiel met zijn seed. Het gekozen profiel bepaalt de eerste zet; daarna volgt de detectie hierboven.

## 2. Doelen voor wit (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op d4: +3,0
2. Loper op f4, gespeeld vóór de pion op e3 kwam (of de loper staat al buiten de keten c3-d4-e3): +2,0
3. Paard op f3: +2,0
4. Pion op e3 (nadat de loper is uitgekomen): +1,0
5. Pion op c3 (steunt d4 en geeft de dame een weg naar b3): +1,0
6. Loper op d3 op de diagonaal b1-h7 (of e2 als d3 bezet is): +1,0
7. Paard op d2 (Nbd2, ondersteunt e4 en f3): +1,0
8. Gerokeerd (korte rokade) vóór ply 16: +0,5 (de rest zit in `rokadevoortgang`)
9. Retraiteveld voor de loper op f4: pion op h3 (veld h2 vrij) of het veld g3 beschikbaar: +0,5, alleen nadat doelen 1 tot en met 4 behaald zijn.

Straffen:
- Pion op e3 terwijl de loper nog op c1 staat (opgesloten loper): -1,0. Analoog aan de Caro-Kann-straf voor ...e6 vóór de loper uit is.
- Paard op c3 vóór c3 gespeeld is (blokkeert de c-pion en de c3-d4-e3-driehoek): -0,5. Geen straf als zwart al ...c5 speelde en d4 geruild is.
- Pion op b2 hangt: aangevallen door een zwarte dame (typisch ...Qb6 nadat de loper naar f4 ging) en niet gedekt: -0,5 als prior. De SafetyFilter beslist of de pion echt verloren gaat.
- Vroege dame: bestaande feature `vroege dame`, niet dubbel tellen. Uitzondering: Qb3 als antwoord op een zwarte dame op b6 (dekt b2 en biedt ruil) is geen vroege dame.
- Vroege vleugelpionzetten (a4, g4, h4) vóór de basis klaar is: -0,5. h3 als retraite valt hier niet onder (zie doel 9).

## 3. Reactie op de tegenstander (afwijkingen)

Alles uit het bord afgeleid. Ze wijzigen de *weging* van features, niet de zetten zelf:
- `opp_qgd`: zwart speelt ...d5 en ...e6 (klassiek). Standaardplan: opstelling afmaken, daarna Ne5 of e4 voorbereiden. Weging: opstellingsscore normaal.
- `opp_kid`: zwart speelt ...g6, ...Bg7, ...d6 (Koningsindische opstelling). Zwart wil ...e5 met tempo op de loper f4. Weging: retraite voor de loper (doel 9) x2, centrumcontrole op e5 zwaarder.
- `opp_c5_qb6`: zwart speelt ...c5 en een dame op b6 (druk op b2 en d4). Weging: dekking van b2 en d4 zwaarder (Qb3 na c3, Qc1 of b3 voor b2); de b2-straf telt volledig.
- `opp_nh5`: een zwart paard op h5 valt de loper op f4 aan. Weging: retraite (Bg3/Bg5/Be5) of ruil. Een ruil op g3 die de h-lijn voor wit opent (hxg3) wordt niet gestraft.
- `opp_e5_break`: zwart speelt ...e5 (pion op e5 of de breuk is klaar). Weging: centrumcontrole en ontwikkelingsvoorsprong x1,5; de opstellingsscore telt minder.
- `opp_dutch`: zwart speelt ...f5 (Hollands). Weging: e4-breuk later, Bd3 en Nbd2 iets zwaarder (druk op e4).
- `opp_gambit`: zwart biedt een pion aan (bv. ...e5 als gambit, ...c5 en ...cxd4 zonder terugpakken). Neem alleen als de ontwikkeling niet achterblijft; de SafetyFilter beslist.
- `opp_other`: geen herkenbare structuur; algemene features plus de opstellingsscore.

## 4. Wanneer schakelt het profiel af?

- De structuur wijkt te ver af: de d-pion is geruild en niet vervangen, of wit kreeg een pion op c4 of e4 die blijft staan (dan is het geen Londen meer).
- De opstelling is gehaald (doelen 1 tot en met 7 behaald) en er is gerokeerd.
- De loper van f4 is geruild en de driehoek c3-d4-e3 is verbroken.

## 5. Einde van de openingsfase (specifiek voor Londen)

Algemene triggers uit `02_einde_opening_tests_kalibratie.md` gelden altijd: A (ply), B (materiaal <= 90%), C (damesruil), D (tactische spanning), E (doelen bereikt).

Extra voor Londen:
- F. Centrumbreuk uitgevoerd en geruild: e4 door wit of ...e5 door zwart, met een pionruil op e4, e5 of d4. Het centrum opent en het plan is klaar.
- G. Plan gekozen: een wit paard staat op e5 en gedekt (pion op d4 of f4), of de f-pion is naar f4 gespeeld. Het middenspelplan begint.
- H. De c-lijn gaat open: ...cxd4 is beantwoord met exd4 of cxd4.
- I. Rustige stelling zonder ruil: doelen 1 tot en met 8 zijn behaald maar nog niets geruild: de overgang volgt pas na 2 extra zetten.

Londen is een gesloten opening: start met `max_ply` 26 voor dit profiel (spec 2, punt 5) en kalibreer met `calibrate_phase.py`.

## 6. Tests (eerst schrijven)

- d4, Nf3, Bf4, e3, c3, Bd3, Nbd2 in meerdere volgordes: de profielscore is gelijk (transpositie), zolang de loper vóór e3 uitkwam.
- e3 vóór Bf4: straf geldt; dezelfde stelling met de loper al op f4: geen straf.
- Dame op b6, b2 ongedekt: straf -0,5; na Qb3 of Qc1: straf weg, en Qb3 telt niet als vroege dame.
- `opp_kid`: weging van de retraite verdubbelt; zonder ...g6/...d6: normale weging.
- Veiligheid: geen bonus voor een zet die een stuk weggeeft (bv. de loper op f4 laten staan als ...e5 hem wint; de SafetyFilter vangt dit).
- Profielkeuze: met een vaste seed kiest de agent steeds hetzelfde profiel; met c4 of e4 op het bord is het Londen-profiel niet actief.
- Fase: de opening eindigt bij een pionruil op e4/e5/d4, bij een paard op e5 plus f4, bij materiaal <= 90% en bij ply 26.
- Concrete varianten die je als test gebruikt: controleer ze eerst met Stockfish (geen varianten uit het hoofd).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 met dit profiel als wit, W/D/L met interval.

## 7. Kalibratie en ablatie

- Meet winstkans-regret per ply-bucket met en zonder `opening_profile_score` voor dit profiel.
- Vergelijk Londen met Engels als wit (zelfde aantal partijen, zelfde skills): dit is de test uit spec 2 of de profielstructuur generaliseert.
- Controleer of de gewichten na supervised training wegzakken naar bijna 0. Zo ja: de opstelling is een prior zonder echte winst.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 8. Waarom dit profiel (en hergebruik)

- Dekt wit na 1.d4 tegen bijna elk antwoord; nu speelt wit alleen 1.c4 of 1.e4 met een profiel.
- Hergebruik: de check "loper uit vóór de pion die hem opsluit" (Caro-Kann, straf 1), de rokade-regel, de straf voor vroege vleugelpionzetten, en de `opp_gambit`-regel. Nieuw is alleen de b2-straf en de retraite-check.
- Laag risico: weinig scherpe lijnen, dus een goede eerste test voor de ablatie uit spec 2.
- Nadeel: de opstelling is passief als zwart actief speelt (...c5, ...Qb6, ...e5). Daarom wegen de reacties in punt 3 centrum en dekking zwaarder dan de opstelling.
