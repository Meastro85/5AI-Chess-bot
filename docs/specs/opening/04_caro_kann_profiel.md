# Spec 4: Caro-Kann als OpeningProfile (zwart)

Zelfde ontwerp als `01_engelse_opening_profiel.md` en `03_italiaans_opening_profiel.md` (OpeningProfile met doelen, straffen en einde-triggers). Alle gewichten staan in `config.py` en zijn beginwaarden (prior). De SafetyFilter draait altijd eerst: geen bonus voor een zet die een stuk weggeeft. Geen openingsboek: alleen doelen op het bord.

Idee van de opening: zwart bouwt een solide pionstructuur met c6 en d5, brengt de lichtveldige loper naar buiten vóór ...e6 en ontwikkelt rustig. Het is een halfopen opening tegen 1.e4. Voor de bot is dit de veilige zwarte opening: weinig zwakke velden, weinig vroege tactische risico's, en de structuur (c6 + d5) is ook bruikbaar tegen 1.d4 (Slavisch).

## 1. Wanneer is het profiel actief?

Alles uit het bord, zonder zettenlijst:
- Zwart: actief als de bot zwart heeft, wit een pion op e4 heeft en zwart een pion op c6 heeft of nog kan spelen. Is de bot zwart en wit speelde 1.e4: kies c6 (hoogste bonus).
- Uitbreiding Slavisch (tegen 1.d4): actief als zwart pionnen op c6 en d5 heeft en nog geen ...e6 speelde. Dezelfde doelen (zie punt 2), alleen witte afwijkingen verschillen (c4, Nf3).
- Speelt wit geen e4 en geen d4 (bv. 1.c4 of 1.Nf3): profiel niet actief; de algemene features of het Engels/Koningsindisch profiel nemen het over.
- Wit-versie bestaat niet voor dit profiel (Caro-Kann is een zwarte opening).

## 2. Doelen voor zwart (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op c6: +3,0
2. Pion op d5: +3,0
3. Lichtveldige loper actief (op f5 of g4) vóór ...e6 is gespeeld: +2,0
4. Pion op e6 (nadat de loper is uitgekomen): +1,5
5. Paard op f6 (of d7): +2,0
6. Tweede paard op d7 of de loper op d6/e7: +1,0
7. Gerokeerd (korte rokade) vóór ply 16: +0,5 (de rest zit in `rokadevoortgang`)
8. Verbonden torens: via bestaande feature `torenverbinding`, niet dubbel tellen.

Straffen:
- ...e6 spelen vóór de lichtveldige loper uit is (sluit de loper op c8 op): -1,0, tenzij de pion in de Advance-structuur al op een andere manier is bepaald.
- Een vroege dame (Qb6, Qc7 enzo zonder dreiging): bestaande feature `vroege dame`, niet dubbel tellen.
- Onnodige vleugelpionzetten (...h6, ...a6, ...g6) vóór de basis klaar is: -0,5.
- Een stuk dat zijn diagonaal of retraite verliest: bv. de loper op f5 zonder terugtrekveld (g6/g4/d7) bij een witte aanval op h4/g4: -1,0. De SafetyFilter beslist, dit is een prior.
- ...f6 of ...b5 zonder tactische reden: -0,5.

## 3. Reactie op de tegenstander (afwijkingen)

Alles uit het bord afgeleid. Ze wijzigen de *weging* van features, niet de zetten zelf:
- `opp_advance`: wit speelt e5 (Advance). De zwarte loper moet eerst naar f5 (vóór ...e6). Spelplan: ...c5 als pionbreuk, ...e6 na de loper. Weging: ontwikkeling en pionstructuur zwaarder.
- `opp_classical`: wit speelt Nc3 en neemt op e4 (Classical). Zwart ontwikkelt de loper naar f5 of g4, ...Nd7/...Nf6 en ...e6. Weging: ontwikkelingsvoorsprong.
- `opp_exchange`: wit speelt exd5 en zwart neemt cxd5 (Exchange). Symmetrische structuur; zwart moet de koning veilig zetten en de witte actie volgen. Let op de witte lopers en de minderheidsaanval.
- `opp_panov`: wit speelt c4 (Panov). Hangende of geïsoleerde pion op d5/d4: let op open lijnen en activiteit.
- `opp_two_knights`: wit speelt Nf3 en Nc3/d3 (Twee paarden). Rustig ontwikkelen; ...dxe4 is optioneel, controleer met de zoeker.
- `opp_fantasy`: wit speelt f3 (Fantasie). Houd het centrum vast, ontwikkel snel, let op e5-breuk en de koning.
- `opp_bishop_harass`: wit valt de loper op f5 aan (g4, Nh4, Ne5). De SafetyFilter beslist; de loper moet veilig blijven en een terugtrekveld hebben.
- `opp_gambit`: wit biedt een pion aan. Neem alleen als de ontwikkeling niet achterblijft; de SafetyFilter beslist.
- `opp_other`: profiel niet actief (zie punt 1).

Voor Slavisch (1.d4 d5 2.c4 c6): zelfde doelen; afwijkingen zijn `opp_slav_main` (c4 en Nf3) en `opp_london` (Bf4 vóór Nf3). Dezelfde regel: loper naar buiten vóór ...e6.

## 4. Wanneer schakelt het profiel af?

- De structuur wijkt te ver af: de c6- of d5-pion is geruild en niet meer terug te zetten in dezelfde vorm (bv. na ...dxe4 en ...c5 zonder terugpakken).
- De opstelling is gehaald (doelen 1 tot en met 5 behaald) en er is gerokeerd.
- Wit speelt geen e4 of d4 (zie punt 1).

## 5. Einde van de openingsfase (specifiek voor Caro-Kann)

Algemene triggers uit `02_einde_opening_tests_kalibratie.md` gelden altijd: A (ply 24), B (materiaal <= 90%), C (damesruil), D (tactische spanning), E (doelen bereikt).

Extra voor Caro-Kann:
- F. Pionspanning opgelost: de pionnen op d5, e4 of c5 zijn geruild (bv. exd5 cxd5, of ...c5 gespeeld en geruild). Het structuurplan is klaar.
- G. De ...c5-breuk is uitgevoerd en geruild: het middenspel begint.
- H. Rustige stelling zonder ruil: doelen 1 tot en met 6 zijn behaald maar nog niets geruild: de overgang volgt pas na 2 extra zetten.

Caro-Kann is solide en gesloten: overweeg `max_ply` iets hoger (bv. 26) voor dit profiel en kalibreer het met `calibrate_phase.py`.

## 6. Tests (eerst schrijven)

- ...c6 en ...d5 in beide volgordes: de profielscore is gelijk (transpositie).
- ...e6 vóór de loper uit is: straf geldt; ...Bf5 vóór ...e6: geen straf.
- De loper op f5 blijft veilig tegen g4/Nh4 (regressie met de SafetyFilter): hij heeft een terugtrekveld of valt niet gratis.
- Veiligheid: geen bonus voor een zet die een stuk weggeeft.
- Fase: de opening eindigt bij een pionruil op d5/e4/c5, bij materiaal <= 90% en bij ply 24 tot 26.
- Concrete varianten die je als test gebruikt: controleer ze eerst met Stockfish (geen varianten uit het hoofd).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 met dit profiel als zwart, W/D/L met interval.

## 7. Kalibratie en ablatie

- Meet winstkans-regret per ply-bucket met en zonder `opening_profile_score` voor dit profiel.
- Controleer of de gewichten na supervised training wegzakken naar bijna 0. Zo ja: de opstelling is een prior zonder echte winst.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 8. Waarom dit profiel

- Eenvoudig te coderen: vaste pionstructuur (c6 + d5), duidelijke regel voor de loper (naar buiten vóór ...e6).
- Veilig voor een bot: weinig vroege tactiek en weinig zwakke velden, dus weinig materiaalfouten in de eerste 12 zetten.
- Hetzelfde idee bruikbaar tegen 1.d4 (Slavisch), dus één profiel dekt twee eerste zetten.
