# BEAMLINE Workbench 0.600

Desktop-Anwendung zur Analyse von Synchrotron-Beamlines aus RML-Dateien. Die Workbench berechnet die Strahlführung, spektrale Transmission und Auflösung sowie die thermische Belastung optischer Elemente. **Internal** ist der Standardtracer. **RAY-UI** kann separat installiert und als Tracer ausgewählt werden.

## Funktionen

- **Side view** zeigt die RML-Geometrie, getracete Strahlen mit RMS-Divergenz oder eine Präsentationsgrafik mit schematischer Strahlhülle und Weglängenskala. Die Präsentationsansicht lässt sich im Format 16:9 als PNG, PDF oder SVG exportieren.
- **Source**, **Energy curves** und **Energy/c maps** zeigen Quellenstrahlung, Transmission, Fluss am Experiment, Auflösung und Spotgröße.
- **Heatload** berechnet absorbierte Leistung und Leistungsdichte. **Cooling & deformation** berechnet Temperatur und thermoelastische Verformung per FEM. **Beam comparison** vergleicht bei einem Betriebspunkt Fokus, Spotposition, Photonenspektrum und Auflösung mit und ohne Verformung. Beide Traces verwenden dieselben Startsamples aus dem Breitbandspektrum.
- **Broadband** zeigt Spektren und Footprints entlang der Beamline.

## Installation und Start

Vorausgesetzt wird Python ab Version 3.10 mit Tkinter. Führe die Befehle im Projektordner aus. Der Zusatz `[cooling]` installiert `scikit-fem` für die FEM-Kühlungsrechnung und den Vergleich mit Verformung. Für die übrigen Funktionen genügt `pip install -e .` im gewählten Python-Environment.

**Windows mit PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[cooling]"
.\.venv\Scripts\python.exe beamline_workbench_v0600.py --rml files/ENERGIZE_SH.rml
```

**Ubuntu oder Debian**

Installiere bei Bedarf `python3-venv` und `python3-tk` über die Paketverwaltung.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[cooling]'
.venv/bin/python beamline_workbench_v0600.py --rml files/ENERGIZE_SH.rml
```

### RAY-UI einrichten

Installiere RAY-UI separat, wenn du den externen Tracer verwenden möchtest. Wähle unter **Settings → Files** den Launcher oder übergib ihn beim Start mit `--ray`. Unter Windows ist das `rayui-background.exe`, unter Linux `rayui-background` oder der mitgelieferte Wrapper `rayui.sh`. Bei einer Linux-Installation mit Wrapper stellt dieser die mitgelieferten Bibliotheken bereit.

### Beispiel mit ENERGIZE

Öffne **Side view**, wähle **Internal** und rechne mit **Trace beam** bei **800 eV** und **c = 1,5**. Die Ansicht wechselt zu **Traced rays**. Für eine Foliengrafik wähle unter **Beam display** die Ansicht **Schematic** und klicke auf **Export figure**. **Tab help · F1** zeigt die Kurzhilfe zum aktiven Reiter.

## Ergebnisse und Tests

Den Ausgabeordner stellst du unter **Settings → Files** oder per `--output` ein. Standardmäßig liegt er unter `results/`. Git ignoriert `results/` und `beamline_results/`. Mit **Open saved result…** kannst du lokale Ergebnisdateien erneut öffnen.

Die automatisierten Tests startest du mit dem Python-Interpreter aus dem Workbench-Environment.

```bash
python -m unittest discover -s tests -v
```

Für die Integration mit RAY-UI gibt es zusätzlich [validate_workbench_v0600.py](validate_workbench_v0600.py) und einen [Docker-Test für Ubuntu 24.04](tests/ubuntu/Dockerfile). Hinweise zur Herkunft der eingebetteten optischen Materialdaten stehen im [Quelltext](beamline_workbench_v0600.py).
