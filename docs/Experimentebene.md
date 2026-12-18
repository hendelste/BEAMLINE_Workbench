# Experimentebene und statistische Prüfung

## Auswahl der Ebene

Ein abschließendes Element mit dem Namen `Sample` oder `Experiment` hat Vorrang, wenn es als Aperture, Slit oder Plane Mirror modelliert ist. Die Workbench wertet an einer Öffnung die durchgelassenen Strahlen aus und an einer Spiegelprobe die auftreffenden Strahlen innerhalb der realen Spiegelfläche. Die lokale Oberfläche des Spiegels liegt in X/Z. Heatload behält zusätzlich die absorbierte und reflektierte Leistung.

Sonst gilt die letzte ImagePlane, das letzte ImagePlaneBundle, der letzte Screen oder Detector in Strahlrichtung. Bei einer Ebenenschar gilt ihre gespeicherte Weltposition. Die Workbench mittelt nicht über den Längsscan. Explizit gewählte Beobachtungsebenen bleiben für Einzelfootprints und Justagetests verfügbar. Alte gespeicherte Ergebnisse behalten ihre ursprüngliche Bedeutung. Für einen Vergleich die Rechnung neu starten.

Alle 17 Projektdateien im Format 1.16 wurden mit dem internen Tracer in Fast geprüft. Bei 8.192 Strahlen, Quellenergie und gegebenenfalls c = 2,25 stimmen Scan und Sideview beim Fluss überein. 62 Scanpunkte decken je zwei Energien im Abstand von 2 eV und bei den zweidimensionalen Scans zwei c-Werte ab. Bei 15 Dateien änderte sich der Fluss an keinem dieser Punkte.

| Datei bei 100 eV und c = 2,25 | Bisher | Jetzt |
| --- | --- | --- |
| UE48-PGM-STXM | ImagePlane 2 · 100 % | ImagePlaneBundle · 3,04 % |
| UE112PGM2_TZ | ImagePlane · 26,05 % | Sample · 12,36 % |

Diese Zahlen prüfen die Zielwahl. In Fast werden gewöhnliche Spiegel und die nominelle Gitterordnung idealisiert. Sie sind keine Vorhersage des absoluten Wirkungsgrads.

## U17-DCM bei 3.000 eV

Interne Achsenresonanz H3, Fast mit Kristallantwort, 0,1 % Quellbandbreite. Pro Zweig und Strahlzahl wurden vier separat randomisierte Sobol-Rechnungen mit den gleichen vier Startindizes 0 bis 3 ausgeführt. Die Tabelle zeigt die Stichprobenstandardabweichung des Flusses geteilt durch den Mittelwert. Die Zweige sind untereinander korreliert.

| Strahlen je Lauf | CAT | SISSY-I | SISSY-II |
| ---: | ---: | ---: | ---: |
| 8.192 | 54,96 % | 54,76 % | 54,76 % |
| 65.536 | 7,76 % | 7,78 % | 7,77 % |
| 262.144 | 2,92 % | 2,98 % | 2,98 % |

Die effektive Strahlzahl am Ziel sank im ungünstigsten kleinen Lauf auf rund fünf. In 16 CAT-Läufen mit je 262.144 Strahlen betrug der Mittelwert 1,290 × 10¹³ ph/s bei 3,18 % relativer Streuung. Vier gleich große Gruppenmittel dieser Läufe streuten um 1,24 %. Für quantitative Vergleiche bei dieser Energie mindestens 262.144 Strahlen als Ausgangspunkt verwenden und die Streuung mit mehreren unabhängigen Läufen prüfen. Das ist keine Fehlerschranke für andere Energien, Spotbreiten oder Auflösungen.

## SoTeXS mit 2.400 Linien/mm

Interner Tracer, Accurate, H7, 3.000 eV, Gitterordnung +2, 65.536 Strahlen und identische Quellstichprobe. Die beiden Multilayer haben je 4,8 nm Periode. Die berechnete gemeinsame Bragg-Einstellung liegt bei c = 2,833727.

| c | Fluss am DetectorAtFocus [ph/s] |
| ---: | ---: |
| 2,25 | 1,899 × 10⁷ |
| 2,80 | 5,594 × 10¹¹ |
| 2,833727 | 6,081 × 10¹¹ |
| 2,86 | 5,819 × 10¹¹ |

Bei der Bragg-Einstellung steigt die M2-Reflektivität von 0,0731 % auf 56,45 %. Die Effizienz des Gitters in der gewählten Ordnung steigt von 0,375 % auf 16,30 %, jeweils bezogen auf den einfallenden Fluss an der Optik. Für Energiescans die energieabhängige Bragg-Spur verwenden. Vier Punkte belegen kein globales Optimum.

Die Auswertung prüft die interne Konsistenz. Ein externer RayUI-Lauf und eine Validierung mit Messdaten stehen aus.
