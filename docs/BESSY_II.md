# BESSY II hall navigator

Open the tile on Home or choose **Design → BESSY II**. Select a numbered section on the supplied plan or use the section list. **Find** searches all sections by display name, branch or RML filename. **Clear** returns to the complete list.

* Expand a beamline and select a branch, or select a beamline without branches. **Assign RML…** validates the selected file and stores the path. Double-click the name or filename to open the assigned RML in the Beamline editor. **Use beamline** and Enter do the same. Existing Workbench edits apply as usual.
* **missing rml** means an assignment is needed or the saved file is unavailable. Reassign moved files. **Unlink** leaves the file intact.
* Select any beamline or branch and use **Rename…** or F2. Only the local display name changes. The path, branches and section stay linked.
* Choose a section to add a beamline, then select a beamline to add a branch. **Move…** moves the entire beamline and its branches. **Delete** removes only user-created entries and their local links.
* The local library is stored in `bessy_ii.json` beside the Workbench settings. The map and catalogue work offline. The 11 EMIL branches, ENERGIZE and ELISA LB have default RMLs under `files/rml/Section_01` through `Section_16`. A source checkout uses its project files. Installed versions use the writable examples directory.
* **Manual** assignments take priority even when a file is missing. **Use default** restores the shipped assignment. **Unlink** on a default leaves the branch unassigned until you restore it or choose another file.

## Catalogue and evidence

This is a starting list for RML navigation. It includes some experimental stations as separate assignment targets. Commissioning status and available operating modes must be checked with the facility.

Section numbers follow the storage ring. The [HZB straight-section overview](https://proceedings.jacow.org/ipac2019/talks/thyyplm2_talk.pdf#page=17) and [labelled hall plan](https://proceedings.jacow.org/icalepcs2023/talks/mo2ao04_talk.pdf#page=10) give the spatial reference. The [HZB directory](https://helmholtz-berlin.de/user/infrastructure-at-hzb/bessy-ii/beamlines---stations/beamlines--devices_en.html) provides names and source devices. The location column gives pillars and was excluded from section matching.

| Section | Beamlines or groups and source references |
|---|---|
| 1 | [KMC-1](https://helmholtz-berlin.de/pubbin/igama_output?gid=1604&modus=einzel&sprache=en&typoid=79865), [Optics Beamline](https://helmholtz-berlin.de/pubbin/igama_output?gid=1926&modus=einzel&sprache=en&typoid=79865), [IRIS](https://helmholtz-berlin.de/pubbin/igama_output?gid=1605&modus=einzel&sprache=en&typoid=79865) and [IRIS 2](https://helmholtz-berlin.de/pubbin/igama_output?gid=2444&modus=einzel&sprache=en&typoid=79865) |
| 2 | BAMline, mySpot, [HE-SGM](https://helmholtz-berlin.de/pubbin/igama_output?gid=1606&modus=einzel&sprache=en&typoid=79865) |
| 3 | U125-2, [ELISA at dipole 3](https://www.tandfonline.com/doi/full/10.1080/08940886.2022.2082213) with [two branches](https://www.helmholtz-berlin.de/pubbin/oai_publication?ID=115785&VT=1) and [ELIXIR on the low-energy branch](https://www.helmholtz-berlin.de/pubbin/igama_output?gid=2685&modus=einzel&sprache=en&typoid=79869) |
| 4 | SoTeXS (local model using a modified U17 placeholder because the beamline and its source are unavailable in RayUI), [ISISS](https://helmholtz-berlin.de/pubbin/igama_output?gid=1607&modus=einzel&sprache=en&typoid=79865), [BElChem-DCM](https://helmholtz-berlin.de/pubbin/igama_output?gid=2370&modus=einzel&sprache=en&typoid=79865) |
| 5 | [PM2-VEKMAG](https://helmholtz-berlin.de/pubbin/igama_output?gid=1937&modus=einzel&sprache=en&typoid=79865), BElChem-PGM (provisional) |
| 6 | U41, including PEAXIS, TXM and METRIXS |
| 7 | PTB (provisional grouping around U49-1, including [SX700 and FCM](https://www.ptb.de/cms/fileadmin/internet/fachabteilungen/abteilung_7/7.1_radiometrie/PTB-Mitt_2015_Reflektometrie_ENG.pdf)) |
| 8 | UE49-PGM, [PM4](https://helmholtz-berlin.de/pubbin/igama_output?gid=1614&modus=einzel&sprache=en&typoid=79865) |
| 9 | UE52-PGM, UE52-SGM, [KMC-2](https://helmholtz-berlin.de/pubbin/igama_output?gid=1615&modus=einzel&sprache=en&typoid=79865) |
| 10 | UE46 |
| 11 | UE56-1, [PM3](https://helmholtz-berlin.de/pubbin/igama_output?gid=1616&modus=einzel&sprache=en&typoid=79865), [THz-Beamline](https://helmholtz-berlin.de/pubbin/igama_output?gid=1617&modus=einzel&sprache=en&typoid=79865) |
| 12 | EMIL with [CPMU17_EMIL](https://helmholtz-berlin.de/pubbin/igama_output?gid=1977&modus=einzel&sprache=en&typoid=79865) and [UE48_EMIL](https://helmholtz-berlin.de/pubbin/igama_output?gid=1976&modus=einzel&sprache=en&typoid=79865). Assignment targets distinguish optical paths and stations used by the local examples. |
| 13 | UE112, [KMC-3 XPP](https://helmholtz-berlin.de/pubbin/igama_output?gid=1847&modus=einzel&sprache=en&typoid=79865) |
| 14 | MX 14.1, 14.2 and 14.3 |
| 15 | UE51 (provisional), [ENERGIZE at D151](https://helmholtz-berlin.de/pubbin/igama_output?gid=2153&modus=einzel&sprache=en&typoid=79865) |
| 16 | [GELEM Dipole](https://helmholtz-berlin.de/pubbin/igama_output?gid=1623&modus=einzel&sprache=en&typoid=79865) |

Older diagrams and device listings differ for UE56-2, U49-2 and UE51. Confirm BElChem-PGM and UE51 locally. PTB is a convenience group for several instruments whose exact sources may differ. The navigator marks these groups as provisional until moved locally.
