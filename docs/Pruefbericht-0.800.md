# BEAMLINE Workbench 0.800 · Vergleich mit 0.704

Lokale Prüfung auf Windows mit Python 3.14.7. Referenz ist der lokal gesicherte Arbeitsstand 0.704 inklusive seiner damaligen Änderungen. Die Tests verwenden isolierte Ergebnisverzeichnisse.

## Ergebnis für die interne Strahlverfolgung

UE48-PGM-CAT, horizontal polarisiert, 300 mA, H3, Achsenresonanz, c = 2,25, Austrittsspalt 100 µm. Pro Punkt wurden 16.384 Rays mit fester Statistik berechnet. Die Zahlen sind ein Versionsvergleich und keine experimentelle Kalibrierung.

| Energie | AU1 in mm | Accurate 0.704 und 0.800 in ph/s | Fast 0.704 und 0.800 in ph/s |
|---|---|---:|---:|
| 650 eV | 2 × 1 | 3,62449828 × 10¹² | 4,89484825 × 10¹³ |
| 650 eV | 6,5 × 4,3 | 6,17597568 × 10¹² | 8,34259261 × 10¹³ |
| 750 eV | 2 × 1 | 3,43213147 × 10¹² | 4,40362541 × 10¹³ |
| 750 eV | 6,5 × 4,3 | 5,37099083 × 10¹² | 6,89323084 × 10¹³ |

Über alle acht Fälle stimmen 2.204 Feldvergleiche einschließlich der ausgegebenen Metriken für Elemente und Strahlstufen exakt überein. Fast und Accurate liefern bereits in 0.704 deutlich unterschiedliche Absolutflüsse. In dieser PGM-Geometrie setzt Fast die Spiegelreflektivität und die Effizienz der gewählten Gitterordnung auf 100 %. Geometrische Abschattung, Blenden und Spalte bleiben wirksam. Accurate berücksichtigt die optische Antwort. Für quantitative Modellvergleiche wurde Accurate verwendet. Die Gleichheit über Versionen belegt für sich keine physikalische Richtigkeit des jeweiligen Modells.

Ein zweiter Durchlauf erfasste eine Energiekurve und eine Map mit 650, 700 und 750 eV und c = 2,25 bzw. 2,50, die Misalignment-Referenz mit 8.192 Samples sowie Heatload und Broadband bei 650 eV in Quick. 8.963 von 8.964 verglichenen numerischen Feldern und Arrays waren gleich. Die einzige Differenz war die gemessene Laufzeit von Heatload in Sekunden. Referenzwerte und Toleranzen blieben unverändert.

## Externer Tracer und Streuung

Vier Läufe je Energie und Version mit 100.000 gestarteten Rays je Lauf, AU1 2 × 1 mm, Accurate, gleicher Soll-Arbeitspunkt. Die Spalten zeigen Mittelwert und empirische Standardabweichung der RayUI-Läufe. Der erste Lauf pro Version war der direkte Versionsvergleich, anschließend folgten drei Wiederholungen. Die Zufallsstichproben des externen Tracers waren nicht gekoppelt.

| Energie | Version | RayUI-Fluss in 10¹² ph/s | FWHM X in µm | FWHM Y in µm |
|---|---|---:|---:|---:|
| 650 eV | 0.704 | 3,881 ± 0,076 | 141,3 ± 13,4 | 38,14 ± 0,22 |
| 650 eV | 0.800 | 3,942 ± 0,071 | 131,2 ± 11,8 | 37,31 ± 0,57 |
| 750 eV | 0.704 | 3,825 ± 0,096 | 129,1 ± 11,9 | 37,97 ± 0,72 |
| 750 eV | 0.800 | 3,749 ± 0,132 | 134,4 ± 7,4 | 37,83 ± 0,57 |

Die RayUI-Flussmittelwerte unterscheiden sich um +1,58 % und −1,99 %. X ist besonders empfindlich gegenüber der Stichprobe. Aus vier Läufen folgt kein Äquivalenznachweis. Die Unterschiede zwischen internem und externem Modell bleiben bestehen.

Bei den direkten Vergleichsläufen waren die internen Werte identisch. Bei 650 eV ergaben sich 3,61969 × 10¹² ph/s und 149,72 × 36,49 µm, bei 750 eV 3,46129 × 10¹² ph/s und 154,44 × 37,53 µm. Für 100.000 Samples wies SciPy bei beiden Versionen auf die fehlende Zweierpotenz für die Sobol-Sequenz hin.

## Weitere Prüfungen

- 184 Tests bestanden. Das separate Referenzmanifest mit 169 Tests überlappt diese Suite. Alle neun numerischen Referenzgruppen bestanden.
- Sechs gespeicherte UE48-Akzeptanzreferenzen für SRW und BRILL bestanden. Maximaler Betrag der Flussabweichung 2,50 % gegen SRW und 1,65 % gegen BRILL. Die externen Referenzprogramme wurden dafür nicht neu ausgeführt.
- AXUV und GaAsP stimmen an allen 5.798 bzw. 726 Stützstellen mit den ursprünglichen Tabellen überein. Geprüft wurden auch die Interpolation, die Bereichsgrenzen und individuelle Ersatzdateien.
- Eine von 0.704 geschriebene Map ließ sich mit unveränderten Ergebnisfeldern in 0.800 öffnen. Die Arbeitskopie des RML und die gespeicherten Resultate blieben getrennt.
- Geprüft wurden der Arbeitsablauf mit 650 eV und H3, eine geänderte und wiederhergestellte AU1, der Wechsel zu einer Datei mit identischem Inhalt und der Wechsel zu U17-DCM. Dialoge wurden bei 96, 144 und 192 dpi geprüft.
- Der Arbeitspunkt kopiert Eingaben auf Wunsch. Der Energiescan behält Raster und Kandidatenliste. Der RML-Strom ist die gemeinsame Referenz. Der Vorschau-Standard bleibt die gaußäquivalente FWHM. Die alternative Histogramm-FWHM benutzt dieselbe Routine wie der interne Punkttrace.
- Die Prüfung ist repräsentativ. Sie umfasst keine vollständige Kombination aller Beamlines, Energie- und Geometrieraster, FEM-Randbedingungen oder externen Backends.

## Paketprüfung

Aus dem Quellarchiv 0.800 wurde ein Wheel gebaut und in einem separaten Testverzeichnis installiert. Die Testprozesse nutzten die vorhandenen Python-Abhängigkeiten. Aus einem Verzeichnis außerhalb des Checkouts wurden beide Startwege, die Versionsausgabe, Beispiel-RMLs, Scanplanung, ein echter Quellprozess, dessen Abbruch, die numerischen Referenzen sowie der Aufbau der Oberfläche einschließlich MonoDesign und Beamline-Wechsel geprüft. Das Windows-Portable-Paket wurde nicht gebaut.

## Nachprüfung der Navigation und der Photonenbilanz

Nach dem Umbau bestanden 187 Tests, der Desktop-Smoke-Test und alle neun numerischen Referenzgruppen. Das zuvor gebaute Wheel enthält diesen Nachtrag noch nicht. Die lokale Python-Version enthält die Änderungen.

Die sechs Hauptgruppen wurden mit 1024 × 680, 1240 × 710 und 1480 × 840 Fenstergröße ausprobiert. Die Prüfung der Dialoge umfasste 14 Parameterfenster, die Photonenbilanz und die neuen Einstiege bei 96, 144 und 192 dpi. Der Aufruf eines Footprints aus der Bilanz verwendet die ausgewählte Station und den gespeicherten Strahlanteil.

UE48 H3 bei 650 eV, AU1 2 × 1 mm, c = 2,25, Accurate. Der ältere Punkt und die neue Rechnung lieferten 3,6244983 × 10¹² ph/s am Experiment bei 6,4038682 × 10¹⁴ ph/s am Start. Die Bilanz schließt über zehn Stationen auf 0,03 ph/s genau. Die Differenz ist numerische Rundung und keine Aussage über die statistische Genauigkeit. Für alle 24 verfügbaren Footprint-Ansichten war der Start einer weiteren Rechnung im Test gesperrt.

Am Gitter ergeben sich 21,48 % in der ausgewählten Ordnung, 40,88 % Absorption und 37,64 % Restanteil. Die Bilanz ermittelt den Rest durch Differenz. Die einzelnen übrigen Ordnungen sind im Punkt-Trace nicht getrennt gespeichert. Fast kann für saubere Spiegel und Gitter die optischen Verluste überspringen. Ein fehlender Absorptionswert bleibt leer. Die aus Energie und absorbiertem Photonenfluss geschätzte Leistung bezieht sich ausschließlich auf das simulierte Energiefenster.

## Sankey und Vergleich gespeicherter Ergebnisse

Für die neuen Ansichten wurden der Rechenstart der Oberfläche, der interne Transport und der Scan-Aufruf im Test gesperrt. Die Dateiprüfsummen der vier verwendeten UE48-Rechnungen sowie das aktive Ergebnis blieben im Vergleich unverändert. Die vollständige Testsuite umfasst jetzt 196 bestandene Tests. Der GUI-Smoke-Test und alle neun numerischen Referenzgruppen bestanden ebenfalls.

- Zwei UE48-Punkte bei 100 eV, H1, c = 2,25, AU1 2 × 1 mm. Die ältere Datei speichert eine Beobachtung pro Element, die neuere mehrere Strahlanteile. Beim Vergleich der jeweils gleichen Beobachtung stimmen die Flüsse an allen zehn Stationen innerhalb der relativen Toleranz von 10⁻¹² überein. Das Sankey für die ältere Datei weist ungeklärte Verluste als solche aus.
- UE48 bei 650 eV, H3. Das Sankey wurde auch mit der zuvor gesicherten Punktdatei sowie mit dem Gitter als Startstation geprüft. Die Prozente bleiben auf die Quelle bezogen.
- Die beiden gespeicherten Scans vom 17.12.2026 um 08:31 und 06:51 mit AU1 2 × 1 und 2 × 2 mm enthalten 23 gemeinsam auswertbare Energien unter 281 Energien mit mindestens einem gültigen Zielfluss. Die Differenzen bei 100 eV und 500 eV betragen +54,67 % und +6,29 %. Die Raster und Einstellungen sind in der Exportdatei dokumentiert.
- Geprüft wurden auch der Vergleich von c-Schnitten einer gespeicherten Map, die Vertauschung der Referenz, eine fehlende Datei, Source-, Heatload- und Cooling-Archive, die Skalierung der A/B-Bedienelemente bei 96, 144 und 192 dpi sowie die Exporte als CSV, SVG, PNG und PDF.
