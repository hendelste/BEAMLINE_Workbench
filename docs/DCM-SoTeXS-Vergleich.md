# DCM-Vergleich mit RayUI und SoTeXS-Bragg-Spur

## Bedienung

Beim Laden einer DCM in der Workbench startet die adaptive interne Rechnung mit mindestens 262.144 Strahlen pro Energie. Der allgemeine Startwert von 300.000 bleibt erhalten. Größere Einstellungen bleiben ebenfalls erhalten. Das sind Vorgaben, die sich manuell ändern lassen. Beim Verlassen des DCM-Modus gelten wieder die vorherigen Einstellungen.

Für interne Energiekurven mit Multilayer-Vorspiegel und Multilayer-Gitter ist „Trace On Bragg“ die Hauptaktion. „Run curve · Fixed c“ verwendet einen konstanten Wert. Bei SoTeXS 2400 ergibt sich für H7 bei 3000 eV ein c von 2,833727 und bei 3002 eV ein c von 2,835944. Das gilt für die getestete Multilayer-Konfiguration, nicht pauschal für jedes Gitter.

## Vergleich bei 3000 eV

Die Tabelle zeigt den Photonenfluss an der Experimentebene in ph/s und die Transmission bezogen auf den jeweiligen Quellfluss. Der direkte Vergleich verwendet pro Zeile eine feste, gleiche Strahlzahl für Internal (spectral, accurate) und RayUI (RML optics). Die Differenz bezieht sich auf den RayUI-Experimentfluss.

| RML | Strahlen | Intern | RayUI | Differenz | T intern | T RayUI |
|---|---:|---:|---:|---:|---:|---:|
| U17-DCM-CAT, H3 | 300.000 | 8,134 × 10¹² | 7,522 × 10¹² | +8,1 % | 1,642 % | 2,919 % |
| U17-DCM-SISSY-I, H3 | 300.000 | 7,993 × 10¹² | 7,075 × 10¹² | +13,0 % | 1,613 % | 2,745 % |
| U17-DCM-SISSY-II, H3 | 300.000 | 7,984 × 10¹² | 7,298 × 10¹² | +9,4 % | 1,612 % | 2,832 % |

## Ursachenanalyse für U17-DCM-CAT bei 3000 eV

Für den separaten Kontrolllauf wurden jeweils 1.200.000 Strahlen mit 0,1 % voller Bandbreite und H3 auf Achsenresonanz verwendet. Die Tabelle gibt den Fluss in 10¹² ph/s hinter jeder Station an. Die H3-Spalte ist eine Teilmenge der internen Rechnung. Die letzte Spalte verwendet die interne Optik mit einer nach den RML-Werten erzeugten Gaußquelle.

| Station | Intern gesamt | davon H3 | RayUI | Intern mit Gaußquelle |
|---|---:|---:|---:|---:|
| Quelle | 507,10 | 242,85 | 257,73 | 257,73 |
| Slit 1 | 308,90 | 242,19 | 256,25 | 256,27 |
| Toroid | 242,00 | 197,90 | 208,70 | 208,59 |
| Folie vor DCM | 218,49 | 178,66 | 188,35 | 188,32 |
| Kristall 1 | 25,12 | 20,62 | 21,15 | 21,56 |
| Kristall 2 | 11,46 | 9,43 | 9,54 | 9,84 |
| Experiment | 8,52 | 7,12 | 7,38 | 7,58 |

Der interne spektrale Tracer ordnet jedes Paket nach der nächstliegenden Harmonischen für seinen Emissionswinkel und seine Elektronenenergie ein. Auch bei einer Abstimmung auf H3 können höhere Harmonische außerhalb der Achse in dasselbe Energieband fallen. Die Zuordnung ist eine Näherung für die endliche Linienbreite. Am Experiment verbleiben 1,40 × 10¹² ph/s aus diesen Beiträgen, entsprechend 16,4 % des Gesamtflusses. Allein der H3-Anteil liegt 3,6 % unter RayUI. Die Gesamttransmission ab Quelle hängt deshalb stark von der verwendeten Quellflussdefinition ab.

Die Kristallpaar-Transmission bezogen auf den Fluss hinter der Folie beträgt intern 5,24 %, für H3 allein 5,28 % und in RayUI 5,07 %. Die zusätzliche interne Gaußrechnung ergibt 5,22 %. Sie reproduziert den Fluss vor dem DCM auf 0,02 % und am Experiment auf 2,7 %. Die verbleibende Differenz entsteht überwiegend im Bereich der Kristalle. Ihre Ursache ist offen.

Für den Gaußtest wurden 1.048.576 Sobol-Punkte mit Seed 713 verwendet, mit unabhängigen Gaußverteilungen für Ort und Richtung, horizontaler Polarisation und gleichförmiger Energieverteilung von 2998,5 bis 3001,5 eV. Die Standardabweichungen betragen 182,686 und 13,2739 µm sowie 97,7464 und 15,4498 µrad. Die beiden Tracer verwenden unterschiedliche Einzelstrahlen. Der Test untersucht einen Arbeitspunkt und erlaubt keine allgemeine Aussage über die SISSY-Zweige.

Der separate adaptive CAT-Lauf mit 300.000, 600.000 und 1.200.000 Strahlen ergab 8,347 × 10¹² ph/s bei geschätzt 2,40 % statistischem Flussfehler. Dieser Wert beschreibt die Stichprobe und erfasst keine systematischen Modellunterschiede.

## Welche Harmonischen erreichen das CAT-Experiment?

Bei 3000 eV und H3 auf Achsenresonanz wurden acht unabhängig randomisierte Sobol-Läufe mit je 1.200.000 Strahlen gerechnet. Die RML war U17-DCM-CAT aus Section 12. Die Tabelle zeigt mittlere Flüsse in 10¹² ph/s. Die Anteile sind aus den summierten Flüssen berechnet. „Nach DCM“ bezeichnet den Ausgang des zweiten Kristalls.

| Zuordnung | Quelle | Nach Slit 1 | Vor DCM | Nach DCM | Experiment | Anteil am Experiment |
|---|---:|---:|---:|---:|---:|---:|
| H3 | 242,70 | 242,04 | 178,55 | 9,376 | 7,079 | 83,58 % |
| H4 | 145,18 | 59,67 | 36,52 | 1,968 | 1,226 | 14,48 % |
| H5 | 77,11 | 11,44 | 5,90 | 0,265 | 0,151 | 1,78 % |
| H6 | 29,73 | 1,25 | 0,515 | 0,0249 | 0,0124 | 0,15 % |
| H7 und höher | 15,77 | 0,088 | 0,037 | 0,0019 | 0,0007 | ca. 0,01 % |
| Gesamt | 510,50 | 314,49 | 221,52 | 11,635 | 8,469 | 100 % |

Die erste Blende liegt 10 m hinter der Quelle. Ihre Öffnung von 5,5 × 1,6 mm entspricht für einen Start im Zentrum ±275 µrad horizontal und ±80 µrad vertikal. Die Simulation berücksichtigt den tatsächlichen Startort. Alle am Experiment registrierten Strahl-IDs wurden in der Menge der durchgelassenen Strahlen gefunden. Die Beträge der Koordinaten an der Blende lagen innerhalb von 2,75 und 0,80 mm.

Die folgende Tabelle bezieht sich nur auf Strahlen, die am Experiment ankommen. Angegeben sind Mittelwerte der je Lauf mit dem Fluss am Experiment gewichteten Mediane. Die Winkel sind in µrad angegeben. Der radiale Winkel gilt relativ zur jeweiligen Elektronenrichtung, die Komponenten relativ zur nominalen Strahlachse bei der Emission.

| Zuordnung | Radial zum Elektron | Betrag horizontal | Betrag vertikal |
|---|---:|---:|---:|
| H3 | 14,2 | 62,7 | 10,7 |
| H4 | 220,6 | 150,1 | 41,5 |
| H5 | 311,9 | 169,7 | 39,5 |
| H6 | 381,9 | 169,2 | 48,6 |

Die Komponenten sind getrennte Mediane. Die Elektronendivergenz beträgt laut RML horizontal etwa 97 µrad und vertikal 10 µrad RMS. Selbst ein großer Emissionswinkel relativ zum Elektron kann so mit einem kleinen Laborwinkel zusammenfallen. H4 passiert die erste Blende mit 41,1 % seines Quellflusses, H5 mit 14,8 % und H6 mit 4,2 %. Die Zuordnung der höheren Harmonischen betrifft dasselbe Photonenenergieband von 2998,5 bis 3001,5 eV.

Die acht Anteile oberhalb H3 betrugen 16,44, 18,05, 14,04, 15,70, 18,25, 15,69, 12,00 und 20,63 %. Ihre Standardabweichung beträgt 2,67 Prozentpunkte. Der zusammengefasste Anteil von 16,4 % ist eine Modellschätzung. Kleine Einzelbeiträge ab H5 streuen besonders stark. Eine experimentelle Bestätigung steht aus.

## Broadband mit getrennter Darstellung der Harmonischen

Für den CAT-Vergleich die Quelle bei 3000 eV auf H3 abstimmen und den DCM nachführen. Nach „Calculate broadband“ unter „Element“ die letzte ImagePlane wählen. Unter „Undulator harmonic“ summiert „All“ die Beiträge. „By harmonic“ trennt sie im Spektrum und zeigt den gesamten Footprint. Eine einzelne Auswahl wie H4 filtert auch den Footprint. Die Gitterordnung ist ein unabhängiger Filter. „Below H1“ umfasst Pakete, deren Phasenfortschritt pro Periode unter einer halben Schwingung liegt.

Für den Vergleich mit der Schmalbandrechnung unter „Plot settings“ die Größe „Photon flux“ und „Spectrum zoom → Passband ±0.05%“ wählen. Die Legende gibt Anteile im sichtbaren Energieintervall an. Sie verwendet die ungemittelten Summen und zeigt bis zu sieben der stärksten Beiträge. Die Kopfzeile und der Footprint beziehen sich auf das volle transportierte Spektrum. Bei „Power“ werden die Anteile mit der Leistung gewichtet. Alte Ergebnisdateien ohne Kennzeichnung der Harmonischen benötigen für die Aufteilung eine neue Rechnung.

Die folgende Tabelle bezieht sich auf die Experimentebene im Band von 2998,5 bis 3001,5 eV. Die Läufe verwenden wachsende Sobol-Stichproben. Sie sind keine unabhängigen Wiederholungen.

| Startstrahlen | Fluss gesamt [10¹² ph/s] | H4 [10¹² ph/s] | H4-Anteil | Effektive H4-Strahlen |
|---:|---:|---:|---:|---:|
| 131.072 | 8,422 | 0,950 | 11,28 % | 14 |
| 524.288 | 7,927 | 1,124 | 14,18 % | 63 |
| 2.097.152 | 8,248 | 1,138 | 13,80 % | 280 |
| 4.194.304 | 8,287 | 1,194 | 14,41 % | 591 |

Der frühere Breitbandlauf mit 2.097.152 Startstrahlen ergab 11,6 % bei rund 25 effektiven H4-Strahlen. Die neue DCM-Stichprobe reserviert 30 % des auf den Durchlassbereich konzentrierten Anteils für die ersten drei außeraxialen Resonanzringe oberhalb der eingestellten Harmonischen. Die Gewichte berücksichtigen die gesamte geänderte Wahrscheinlichkeitsdichte. Eine neue Normierung auf ein vorgegebenes Ergebnis findet nicht statt.

„Low N“ kennzeichnet weniger als 100 effektive Pakete im Fenster, berechnet aus dem Quadrat der Gewichtssumme geteilt durch die Summe der Gewichtsquadrate. Das ist ein Hinweis auf geringe Statistik und keine Fehlergrenze. Auch im größten Lauf bleiben H5 und H6 mit etwa 68 und 11 effektiven Paketen schwach belegt. Mit „Refine“ lässt sich die Strahlzahl erhöhen.

## Grenzen des Vergleichs bei SoTeXS

Der frühere RayUI-Flussvergleich für SoTeXS 2400 ML ist zurückgezogen. Die Kontrolle des eingestellten c-Werts prüft nur die Gitterstellung. Für einen Vergleich der RCWA-Multilayereffizienz mit raypng oder graxpy müssen Schichtfolge, Gitterprofil, Energie, Winkel, Polarisation und Beugungsordnung übereinstimmen. Eine solche Referenzrechnung liegt noch aus.

## Nachprüfung für 0.902

Die oben dokumentierten Einzelpunktwerte stammen aus der früheren Abtastung. Ab 0.902 werden bei internen DCM-Einzelpunkten 30 % der Stichprobe gezielt auf die nächsten drei außeraxialen Resonanzringe verteilt. Die Gewichtung berücksichtigt die vollständige Mischverteilung.

Für U17-DCM-CAT bei 3000 eV, H3 auf Achsenresonanz und 0,1 % Bandbreite ergaben sechs Läufe je Verfahren und Strahlzahl folgende Werte am Experiment. Der Fluss ist der Mittelwert in 10¹² Ph/s. Die H4-Anteile beziehen sich auf den summierten Fluss aller sechs Läufe.

| Startstrahlen | Fluss bisher | Fluss 0.902 | H4 bisher | H4 0.902 |
|---:|---:|---:|---:|---:|
| 131.072 | 8,387 | 8,424 | 13,80 % | 13,17 % |
| 262.144 | 8,304 | 8,426 | 12,03 % | 13,21 % |
| 524.288 | 8,554 | 8,423 | 15,16 % | 13,46 % |
| 1.048.576 | 8,477 | 8,435 | 14,61 % | 13,60 % |

Bei 262.144 Strahlen sank die relative Standardabweichung des Flusses von 2,66 % auf 0,89 %. Vier abwechselnde Zeitmessungen je Verfahren ohne Cache auf dem Entwicklungsrechner ergaben im Median 5,00 s bzw. 3,51 s pro Punkt. Die Laufzeit hängt von Rechner und Beamline ab.

Für den parallelen Si(111)-Doppelkristall betrug die Halbwertsbreite der kombinierten σ-Reflexion 89,5 µrad, mit xrt 88,9 µrad. Eine separate Modellrechnung mit vereinfachten Spiegeln und xrt lieferte rund 14 % H4 am Experiment. Die Zuordnung zur nächsten Resonanz ist eine Modellschätzung. Sie gilt für die untersuchten Öffnungen und den gewählten Energiebereich.
