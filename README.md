# BEAMLINE Workbench 0.91

Desktop application for analysing synchrotron beamlines from RML files. The Workbench calculates ray paths, spectral transmission, resolving power, and the thermal load on optical elements. **Internal** is the default tracer. You can install **RAY-UI** separately and select it as an alternative.

## Updates in 0.91

Open **Analysis…** next to Working point. Run an internal Trace point, then choose **Use current as A**. Open a second result as B to compare. Previously saved results can lack diagnostics. Recalculate a point to populate them.

- **Profiles** shows the projected photon distribution, the 80% interval and a heuristic shape classification. The smoothed display and the FWHM estimator use different binning. **Enclosed flux** reports the shortest X and Y intervals for 50, 80, 90 and 95% independently. These intervals do not define a 2D encircled fraction.
- **Convergence** shows successive estimates. Check the sampling status. Reaching a pass or ray limit does not certify convergence. Width errors use a delete-one-group jackknife over four Sobol scrambles. The estimates describe sampling variation, exclude systematic uncertainties and can be unstable for multiple peaks. Flux stays on the central 0.1% full bandwidth. Only E/ΔE can use additional wings.
- **Footprint** synchronizes axes and cursors. Drag a rectangle with pan and zoom off to integrate the visible binned density. **Difference** shows B minus A in local experiment coordinates. It uses area overlaps on the union of the image extents and zero outside each saved image. Compare matching physical planes and origins. **Scan difference** compares only common energy, c and harmonic coordinates. A zero denominator leaves relative change blank.
- **Measurement** accepts numeric two-column text with whitespace or comma separators. Use µm and intensity for X or Y, or eV and the selected quantity in the displayed units for E. Profile measurements are peak-normalized. Figure export uses a white background. CSV exports the plotted data.
- **Harmonics** reports source emission orders for A. Components individually below 0.1% at every stage are grouped in the plot and retained in CSV. This does not classify photons by grating order. **Polarization** uses a projected horizontal reference and normalized Stokes parameters. Stage values refer to outgoing packets upstream and incident packets at the experiment. **Coherence model** treats a footprint as an incoherent secondary emitter and plots its normalized Fourier modulus in the far field. It does not model actual storage-ring mutual coherence.
- **Energy map** plots calculated samples only. Select Other source harmonics to see the percentage outside the nominal harmonic at the experiment. **Pareto** maximizes flux and resolving power while minimizing the product of X and Y FWHM. Check statistical quality before choosing a point. **Timing** sums worker times, excluding restored points. Parallel sums can exceed wall time. On-axis scans reuse source samples at the same energy, harmonic, scramble and size in one worker. Adjacent c values can therefore be statistically correlated.
- **Sessions & queue** saves named input snapshots and plot choices as JSON. RML files remain external. Select one or more jobs and click Run selected. Restore, undo and redo affect the main inputs. Results are saved in the usual local results folder. The queue uses the internal tracer. Local executable, diode and output paths stay local.
- **Resolution & tolerances** compares fresh fixed-sample traces of point A. Single electron, ideal slopes and half slit height are separate sensitivity tests. A case may be unchanged when the corresponding physical element is absent. Contributions are not additive. Normal random rotations and shifts use local axes and independent draws per optic. Use realistic tolerances and enough draws. No changes are written to the RML. A saved point requires the original RML with matching checksum.

## Updates in 0.908

**Internal spectral scans and Trace point** can now extend the energy window for experimental resolving power. The source setting, harmonic and optics remain fixed. Flux, transmission, diode currents and spot profiles still use only the central 0.1% full bandwidth. If the peak lacks two well-contained half-height crossings, separate traces add disjoint pairs of sidebands up to 0.2%, 0.4% and 0.8% full width. Their weights integrate only those additional intervals.

The dashboard, reports and scan tables record the full resolution window and extra ray count. Each extension adds up to 262,144 samples per original pass, in addition to the flux sample budget. A central estimate below 80 effective hits requires more flux samples first. The adaptive time limit is checked between window expansions. If the peak remains truncated, E/ΔE is unavailable. Sample convergence and sufficient spectral coverage are separate checks.

Fixed optics, matched RayUI comparisons, intermediate optical footprints, Misalignment and thermal analyses retain their respective spectral definitions. Recalculate saved points to use the new method.

## Updates in 0.907

Internal point traces measure the connected main peak of a photon-weighted histogram with 512 bins and Gaussian smoothing. The smoothing bandwidth decreases with effective sample count and is limited by the interquartile range and local peak density. Very distant tails can trigger finer binning around the core. Spatial footprints include empty exterior bins for hard aperture edges. Energy widths require both half-height crossings within the sampled window. An unresolved energy width leaves resolving power unavailable. The 80 effective sample minimum and convergence tolerances are unchanged.

Recalculate older results for comparisons. Narrow cores with extended tails can yield substantially smaller widths. For structured peaks, check the profile and repeat at higher statistics. A stable flux alone does not establish a stable FWHM.

## Updates in 0.906

- **Trace point** starts with **Adaptive + widths**. This checks flux precision and changes in available spot widths and resolving power across passes. **Adaptive flux** checks flux alone. **Fixed samples** uses one batch. The selection is separate from energy scans. Compare uses matched fixed budgets.
- Experiment footprint plots flag unavailable, unchecked or unstable FWHM values. Changes between passes describe numerical stability. They do not measure systematic error or confidence intervals.
- In the working-point dashboard, use **Refine best points** on a completed Internal scan. The two highest-ranked eligible settings and axial half-steps inside the scan bounds are traced again. The initial sample count is at least twice the scan setting. Increase the per-point cap if needed. Review convergence and constraints before applying a result. Export the comparison before restoring the original scan with **Current result**.
- **Misalignment** supports DCM beamlines. Prepare the RML reference, edit an optic and use **Precise calc** to recompute dynamical diffraction with matched source samples. The response at the selected plane includes downstream acceptance up to that plane. No quadratic approximation is used for crystals.

## Updates in 0.905

- Open **Dashboard** from Working point or the Performance scan toolbar. Select a directly traced result A. **Pin A as B** keeps that row available when selecting another point or opening a second NPZ file. Differences are B minus A, relative to A when nonzero. Opening a file here leaves the active beamline unchanged.
- Choose maximum experiment flux or resolving power, or minimum horizontal or vertical FWHM. Enter optional energy bounds, minimum resolving power, maximum widths or maximum estimated relative flux error in percent. **Optimize** ranks eligible positive-flux traces. Missing values cannot satisfy bounds. **Require recorded target met** excludes fixed traces and failed adaptive targets. The first result is the best observed grid point within the chosen limits. Check adjacent points and repeat with more samples before adopting a setting.
- **Apply A** transfers energy, the applicable c and harmonic to the matching RML revision using Working point. **Trace A adaptively** also sets the sampling mode and target for subsequent runs. Review apertures, tuning, pilot, budget and time limit under Tracer and sampling. **Check widths & E/ΔE** enables the performance criterion with the configured tolerance. Fixed optics omit the resolving power criterion for internal traces.
- **Convergence of A** displays recorded passes and estimated flux errors. New traces record spot widths and resolving power where available. Internal batches accumulate, so cumulative changes differ from the batch comparison used to check stability. Sampling errors exclude optical-model and calibration uncertainties. Earlier files may have fewer metrics. **Report** exports a self-contained HTML page suitable for printing. **CSV** exports unrounded numerical comparisons.

## Updates in 0.904

- Short fully traced single-harmonic PGM scans with two to four c settings and at least three energies show separate curves in the overview. Sparse grids identify sampled points. Flux error bars use matching recorded estimates where available. Padded spot ranges keep small changes in perspective.
- The multilayer response marks the sampled peak and the nearest half-height crossings of the mean reflectivity. Widths require both crossings. The PINK overview uses the single mirror response as a reference, separate from end-to-end flux.
- In Broadband, split the outgoing spectrum by undulator harmonic, stack intensities or show each harmonic’s share of the selected flux per energy bin. Empty bins have no contribution. The full spectrum gives context for the narrow energy window. Per-bin shares differ from integrated shares in the legend. ASCII exports preserve individual layers.
- Figure exports use 300 dpi by default for raster output, editable SVG text and embedded TrueType fonts in PDF. Footprints preserve physical aspect ratio.

## Updates in 0.903

- **Fixed optics** follow the RML geometry. Run an energy scan or trace a point without a grating or crystal. PINK retains the multilayer cylinder at its stored incidence. **More → ML mirror response** displays the isolated coating response versus energy and grazing angle. This diagnostic leaves the beamline geometry unchanged. A narrow input window cannot determine the intrinsic bandpass, so fixed optics omit resolving power.
- Intermediate image planes record hits without moving the physical start of the next drift. Adding a screen preserves the random samples for slope errors and slit diffraction. Recalculate affected scans and power maps. Old saved results remain historical.
- The internal mirror model estimates loss of specular intensity from the outer surface RMS for bare two-film and multilayer coatings. It uses the factor exp[−(4πσ sin θ / λ)²] with grazing angle θ. This approximation keeps the smooth-stack absorption and accounts separately for scattering. It does not model roughness correlations, interdiffusion or the angular distribution of diffuse scattering.
- Detailed source radiation is cached independently of downstream optics. Gap tuning, aperture acceptance and harmonic contributions remain beamline-specific. Broadband and Heatload can reuse the same completed data in memory.
- Misalignment reloads the active beamline and starts from the source reference energy and harmonic. Logarithmic 3D surfaces retain physical tick labels. Thermal views label any enlargement of short axes.

## Updates in 0.902

- Double-click a linked BESSY II branch to activate its RML. The header shows the active file.
- The [experiment plane](docs/Experimentebene.md) now has a consistent meaning across calculations. MonoDesign cross sections include refined data.
- **Source → Detailed (LW) → Angular harmonics** shows individual harmonic contributions at the current K. Compare the reference electron with the real electron beam, overlay the entrance opening or compare tuning at the same photon energy.
- **Broadband → Undulator harmonic → By harmonic** separates the estimated contributions in the selected energy window. At the same energy, the source order cannot be inferred from a detector spectrum alone.
- Internal DCM point calculations now sample off-axis resonances and accelerate mirror intersections. Previous point caches will be recomputed. SoTeXS uses energy-dependent Bragg tracking. See the [DCM and SoTeXS checks](docs/DCM-SoTeXS-Vergleich.md).

## Updates in 0.901

- BESSY II now includes default RMLs for all 11 EMIL branches, ENERGIZE and ELISA LB. Manual assignments take priority. **Use default** restores the original link.
- Assigning an RML preserves the selected branch, expanded groups and scroll position.
- RML examples are grouped by section under `files/rml`. SoTeXS belongs to Section 04 and uses a modified U17 placeholder source.
- EMIL examples use Gaussian undulators. The U17 reference starts at 3000 eV on H3 and the UE48 reference at 100 eV on H1. Check the working point for your branch before tracing.
- Fixed the colormap for Bragg single-point absorbed-power footprints.

## Updates in 0.900

Choose one of 16 sections directly on Home or open **Design → BESSY II**. Search across the hall or click the plan. Use **Rename…** or F2 to change local names without losing RML links. Expand a beamline and select a branch. **Assign RML** saves the local path. **Use beamline** loads it through the usual Beamline editor. See [catalogue sources and local changes](docs/BESSY_II.md).

- **Colormap** controls quantitative maps across open views for the current session. Each session starts with **Inferno**. Choose **Magma**, **Coolwarm** or **Classic** (the original MonoDesign scale) without retracing. High values appear light yellow or, for Coolwarm, red. In MonoDesign, open **Views & tools → Plot controls**.
- Quantitative maps show the visible bounds on their coordinate axes and colour bars. Zooming updates these labels. Ticks close to the boundaries may be omitted to keep the labels legible.
- **MonoDesign → Mechanical settings** saves valid manual overrides and Auto modes locally for each original RML path. **Reset mechanical settings** restores the RML dimensions and model defaults for that beamline. The original file is unchanged. Opening a saved design leaves these preferences intact until you edit a mechanical field.
- **MonoDesign → Incident beam → RML profile** uses a broadband trace for dipoles. **Run Design** samples the selected energy range through the upstream optics to a fixed plane before M2. Each band needs at least 16,384 effective rays and a maximum estimated cumulative fraction standard error of 0.25 percentage points across four randomized Sobol replicates. The run reports insufficient statistics if it reaches the limit of 1,048,576 launched rays per band. The map uses normalized vertical profiles interpolated between band centres, with the nearest band at either endpoint. The integrated image is for inspection. The incident spectrum is not multiplied into the efficiency map.
- Changes to c or mechanical limits reuse a matching dipole trace. Changing the energy range, RML, entrance opening or sampling invalidates it. Saved maps include the profiles. The disposable cache also stores individual rays. **View incident beam** shows the profile and supports tabular export. **Beam height** selects a uniform beam explicitly.
- **MonoDesign → Inspector → Scan grid** shares energy and c start, stop and step with **Performance → Energy maps**. The grid summary shows the actual sampled range and point count. Use **Run Design** to apply edits. Angle limits, clearance and the median Touchdiff angle refer to the displayed calculation. Hatching marks the region below the required clearance.
- **Light / Dark** beside the current beamline and under **Tools → Settings** switches the open views and figure exports without retracing. Each session starts in **Light** with cobalt accents and white figure backgrounds. Choose **Dark** for graphite and amber.

## Updates in 0.800

- Use **Start** for Home, installed examples and new projects based on existing RayUI files. **Design** groups BESSY II, Beamline, Source, MonoDesign and Side view. **Performance** covers curves, maps, footprints and the photon balance. **Engineering** groups Heatload, Broadband and Misalignment. **Results** opens History, comparison tools and Statistics. **Tools** holds Settings, Resources, Run log and AI tools.
- **Performance → Photon balance** reads an existing Internal **Trace point** with per-element footprints. Select an element for its loss breakdown, then select a recorded stage or double-click the row for its footprint. **Export CSV** writes rates in ph/s and local widths in µm. Source means the photons launched in this trace. The remaining grating loss includes unwanted orders. Absorbed power uses the nominal photon energy in the traced band. Use Heatload for broadband power. A curve or map without element streams cannot supply a full balance.
- **Photon balance → Sankey diagram…** follows the transmitted beam down the page. Select a downstream station under **Start at** to enlarge the remaining beam. All widths in the view use one scale. Percentages always refer to the full launch. Hover over a station for its loss rates. For old footprints with only one observation per element, grey branches show the unresolved change between observations. The loss column includes the path to the element. The balance table lists that part separately under **Before**.
- **Compare with B…** in the Sankey uses the displayed trace as A. Alternatively, open two saved **Trace point** files with element footprints under **Results → Comparison** and select **Sankey A / B…**. Both ribbons use the same absolute scale. **Δ flux** is 100 × (B − A) / A at the indicated common plane (in or out). **Δ path** compares the fraction reaching the entrance from the previous station. **Δ local** compares the outgoing fraction of the incoming photons at that element. Both transmission changes are B minus A in percentage points. Gold marks the largest visible local change at display precision. Changes in illumination can affect transmission even if an optic is unchanged. Check **Settings** for differences between the runs. Dashes indicate missing or undefined comparisons, including a zero denominator. Older files may only support comparisons between recorded planes.
- **Click any station in the A/B Sankey** to see its two saved footprints and the signed change **B − A**. In the single Sankey, click a station and choose B. Use **Station** to move along the beamline. **Stage** lists observations recorded in both files. A and B share axes and a colour scale. **Log A / B** shows five decades down from the shared peak. The difference stays linear around zero. With **Coolwarm**, red indicates higher density in B and blue indicates lower density. Scroll to zoom all three plots together and use **Fit view** to reset. The signed difference uses absolute ph/s/mm² in local coordinates. Whole-plane rates above the plots are in ph/s. Different bin edges and sampling noise can create fine structure. No retracing or centring is performed.
- **Results → History** supports Ctrl-clicking two NPZ files and selecting **Compare A / B**. The upper row starts as A. Alternatively, use **Results → Comparison… → Compare saved results…** and choose the two files. Both workflows leave the active beamline and scan unchanged. Compare single-tracer points, energy curves, c sections of maps, or two files of the same kind for detailed Source, Heatload or Cooling metrics. Use the existing thermal and tracer comparison tools for combined results.
- In the A/B window **Settings** highlights changes. **Swap A / B** reverses the reference. **Δ %** shows 100 × (B − A) / A. No relative values are shown for zero A or temperatures in °C. Select **Pairs only** for shared energies in the table. The chart keeps both original curves. No interpolation or tracing is used. Asterisks mark estimated scan cells. Inspect the selected c values and the harmonic labels before interpreting a change. Point traces with element footprints also offer **Along beamline**. This view matches station number, name, type and observation stage. An incident footprint cannot be paired with an outgoing one.
- **Working point** beside the six navigation groups copies a single energy, harmonic and applicable c to the point tools. It also sets the Source and Heatload current from the RML and selects energy tuning for Heatload. The existing global gap setting stays in effect, with on-axis resonance as the default. Local edits remain possible. Single traces at the copied energy use that harmonic until you select **Keep local inputs**, change beamline or restart. Energy scans keep their own grid and automatic harmonic selection. Create and change optical layouts in RayUI.
- **Performance** distinguishes saved, partial and changed results. **Details** shows settings and differences. **Recalculate** reruns a changed point, curve or map on the same beamline. When switching beamlines, review the retained energy range and harmonics before starting a scan.
- **Performance → More → Diode calculator** converts between monochromatic photon flux, AXUV and GaAsP current. Scans store currents in A. The calculator displays µA. The original energy grids and conversion factors are embedded as float64 arrays in `assets/diodes.npz`. No calibration directory is needed. Optional AXUV.txt, GaAsP.txt and AuPlate.txt overrides use energy in keV and ph/s per nA. Out-of-range values are unavailable. Previously saved results are unchanged.
- **Misalignment** defaults to Gaussian-equivalent FWHM as before. Select **Histogram FWHM** to compare connected-peak widths with internal point traces. This uses the same weighted histogram routine and minimum effective sample count (80). Results from different planes, optical models or ray sets can still differ.

## Updates in 0.700

- **MonoDesign → PGM** uses the Workbench status bar, run log and results folder. Choose **Quick**, **Standard**, **Fine** or **Custom** for the shared E/c grid. **Run Design** calculates geometric throughput and mechanical limits, premirror reflectivity, selected-order grating efficiency and their combined throughput. **Refine map** adds E/c samples and optical evaluations near steep changes. Both actions retain the map coverage and run without raytracing. The shared worker setting controls parallel optical calculations. **Export data** writes the text table on demand.
- **Precise** in MonoDesign evaluates both optical components at every point across the shared E/c range, using at most 10 eV and 0.01 c between points. The existing optical cache can supply exact results. Full multilayer ranges can take hours. The Energy Maps sampling preset remains independent of this direct optics mode.
- **PGM mechanics and incident beam.** Dimensions start from the active RML wherever available. Model defaults supply dimensions and limits absent from the RML. Edits apply to MonoDesign and its Side view. Raytracing continues to use the RML. For undulators, set the reference energy and c under **RML profile settings**. **Trace RML profile** calculates one photon-weighted profile before the premirror with the configured gap preset (default on-axis resonance) and applies it to the whole map. For undulators **Run Design** falls back to **Beam height** if no matching profile is available.
- **Check Map** compares the displayed grating efficiency and M2 reflectivity against direct optical calculations at up to 60 E/c points. Zoom into a map to check just the visible region. **Refine map** uses the latest flagged locations or the visible region to add optical samples in both E and c. Repeating the refinement adds points between the existing optical samples in that region. The original map stays available.
- **ML-PGM Energy Maps.** Enable **Use MonoDesign guide** in an Internal **Survey** to reuse a compatible MonoDesign optical map covering the scan range. Its component efficiencies guide the choice of trace points around the Bragg band, its flanks and secondary peaks. The display retains the full requested domain. The beamline response is fitted to genuine traces and checked with held-out points. Without a compatible guide, the Workbench uses the usual RCWA-based survey.
- **Coating data.** The Workbench derives the complex refractive index from bundled atomic scattering factors and the RML material and density. Layer thicknesses come from the RML. [CXRO optical constants](https://henke.lbl.gov/optical_constants/)
- **Experimental coating tables.** Set `BEAMLINE_OPTICAL_DATA_DIR` before starting the Workbench to use the [PTB `Au_nk.txt`](https://www.ocdb.ptb.de/fileadmin/documents/ocdb/data/Au_nk.txt) and [CXRO `pt.nff`](https://henke.lbl.gov/optical_constants/sf/pt.nff) in that folder. The internal tracer uses the experimental Au and Pt energy ranges and connects them to the bundled tables. Performance records the dataset and uses a separate cache for it.
- **Energy map refinement.** Choose **Refine map…** on a completed Internal PGM performance map. Quick, Standard and Fine subdivide selected energy and c intervals, including on an already fine map, and use up to 40, 120 or 300 additional traced or cached positions. A local correction keeps the full map and preserves the original exact raster values. The saved refinement reports the error before and after at held-out points and appears separately in History.

## Updates in v0.600-r3

- **Beamline library.** Save individual RML files or group several variants of one beamline. Switch variants from Home or from **Beamline → Schematic**. Select an optic in the schematic to inspect its parameters. Grating density, exit slit and aperture settings are shared where the controls apply.
- **Heatload comparisons.** Compare up to ten energies in one run, with automatic harmonic selection, live results and a running time estimate. Full scans show live beam metrics against photon energy. Plot captions and History record aperture and exit slit settings. Views identify metrics that have too few samples to report.
- **Optic geometry in History.** Compatible RML variants share saved FEM profiles. **Cooling & deformation** and **Beam comparison** link directly to the geometry editor when an optic falls back to RML dimensions. Saved results record which geometry each optic used. Select a result and open **FEM geometry…** for details.
- **Display and source diagnostics.** The Home tab highlights the active beamline and its available workflows. On Windows, the interface and embedded plots adapt to the monitor's scaling. The Source view reports horizontal and vertical 6σ angular widths for the odd harmonics.
- **Portable Windows build.** GitHub Actions builds and verifies the x64 executable and attaches it to the release. Both the source archive and the executable exclude local calculation results.

## Earlier updates in 0.600

- **Performance.** The **Energy curves** and **Energy maps** views share one set of scan controls for the tracer, energy and c grids, optics model, and **Standard** (300,000) or **Fine** (1.2 million) samples per point. **Precision** traces the reachable grid. **Survey** uses a budget for new traces, reuses compatible cached points and refines the grid adaptively. Detailed settings and custom grids are under **Advanced…**, with tooltips.
- **Multilayer PGM diagnostics.** **Trace On Bragg** finds an RCWA-based setting c(E) and traces it to the sample. **Energy maps** sample the Bragg band and its flanks. Choose **Transmission vs c** for a cross-section at a selected energy and its half-power crossings where resolved. Separate RCWA maps show M2 reflectivity and selected-order grating efficiency.
- **Transient Heatload.** Run a forward-and-reverse hysteresis scan or a one-way full scan with harmonic-dependent undulator tuning and configurable holds. Live and saved plots show absorbed power, moving footprints, temperature, hotspot position and beam performance. Blockwise Heatload sampling reduces worker memory use, and compatible operating-point loads can be reused when scan rate or hold time changes.
- **Cooling and deformation.** Set an optic's cuboid or inverted T-profile and reuse it for the same RML. The model uses temperature-dependent material data and reports the footprint peak and the upstream and downstream PT100 temperatures. **Export surface** saves the calculated surface profile for RAY-UI.
- **History.** Browse saved calculations by beamline, reopen them with the matching RML when available, and see how much disk space their run folders use. Select several runs to delete together with a single confirmation and an estimate of the space recovered.
- **Data exports.** Tab-separated ASCII files include the selected plot, units and the active undulator harmonic. Comparison exports identify the individual traces and include the spectrum when the single-point result contains one. Windows uses native file and folder dialogs for opening and saving.

## Features

**Misalignment** opens after Broadband. Select an optic to edit its sagittal and meridional pole radii, RMS slope errors, translations and rotations. The fields start with the RML values. Blank optic fields mean zero. A blank or zero radius gives zero curvature, equivalent to an infinite radius. **Reset optic** restores the RML values. The **Observation plane** menu lists the image planes, apertures and slits from the active RML. Beam size, resolving power, flux and footprints refer to the selected plane. At apertures and slits, the plots use the rays passing through the opening. Use **Prepare preview** after changing the energy, c or harmonic. Optic edits update the local optical model and plots. **Precise calc** compares the RML reference and the edited settings with matched Internal point traces and reports absolute flux at the selected plane. Spot and energy widths use Gaussian-equivalent FWHM in both calculations. The preview models aperture and slit losses with fixed optical transmission and is intended for small changes. Local pose edits are increments from the stored RML world pose. The RML file is kept as the reference for the session.

**Quadratic all optics** is enabled by default. The preview reuses the reference beam up to the first changed station and applies each downstream response in beamline order. Clear the checkbox to use the previous model, which applies a quadratic correction when the last reflector is a toroid. The current point-trace comparison is retained when switching modes.

Use **Source rays** to choose 32,768 to 1,048,576 samples for both methods. Changing this value prepares a new preview and clears the previous precise comparison. The default is 131,072. The displayed hit counts refer to the selected plane. Both methods normalize the density to their own RML reference, so similar shapes can have different absolute flux.

Select **Preview footprint** to see the sample beam shape before and after the edits in one figure. **Precise footprint** uses the matching point traces after **Precise calc**. Both panels use the same sample coordinates, bins and flux-density scale. The reference includes the values stored in the RML.

- **Side view** shows the RML geometry, traced rays with RMS divergence, or top and side schematics with a beam envelope, deflection angles, distances between elements, and a cumulative path-length scale. Export the schematic as a 16:9 PNG, PDF, or SVG.
- **Source** and **Performance** show source radiation, transmission, flux at the sample, resolving power, and spot size.
- **Heatload** calculates absorbed power and power density. **Cooling & deformation** uses finite element analysis to calculate temperature and thermoelastic deformation. **Beam comparison** compares the focus, spot position, photon spectrum, and resolving power at one operating point with and without deformation. Both traces use the same initial broadband ray samples.
- **Broadband** shows spectra and footprints along the beamline.

### Thermal substrate materials

In **Heatload → Cooling & deformation**, choose an element and set its **FEM material**. Select **Material properties** to see linear thermal expansion, thermal conductivity, Young’s modulus and specific heat on Kelvin axes. The Young’s modulus and specific heat panels show published curves or reference points and label the constants used by the solvers. **Beam comparison → Optics & materials…** uses the same assignment for each optic in the current session. Heat absorption and reflectivity use the optical properties and coatings in the RML. Leave **k override** blank to use each material’s conductivity model.

- **Si** is the default and uses high-purity silicon data. The conductivity curve includes the 125 K value of 600 W/(m·K). [NIST expansion fit](https://trc.nist.gov/cryogenics/materials/Silicon/Silicon.htm), [TPRC conductivity table I-10](https://ntrs.nasa.gov/citations/19660014513), [Glassbrenner and Slack, Table I](https://doi.org/10.1103/PhysRev.134.A1058).
- **Zerodur** uses approximate curves digitized from SCHOTT’s typical data, with conductivity anchored to the tabulated value at 20 °C. [SCHOTT catalog, Fig. 2.1](https://www.schott.com/en-au/products/zerodur/-/media/project/onex/products/z/zerodur/downloads/schott_zerodur_katalog_july_2011_en06.pdf#page=10), [SCHOTT TIE-43](https://media.schott.com/api/public/content/e540adfb2c56438f99a741a1deb5719f?download=true&v=b0f8a34a).
- **ULE** and **Cordierite** use expansion fits for a ULE mirror pair and a NEXCERA cordierite sample over 10–34 °C. Conductivity is approximated as constant at the room-temperature value for each. [Wagner et al., Tables 1–2](https://arxiv.org/html/2603.24247v1).
- **Al** uses 6061-T6 data, with NASA expansion data and TPRC conductivity estimates above 300 K. **Cu** uses OFHC copper with RRR 50, with SRM 736 expansion and TPRC high-purity copper conductivity data above 300 K. [NIST Al](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm), [NASA Al measurements](https://ntrs.nasa.gov/citations/20230018422), [NIST Cu](https://trc.nist.gov/cryogenics/materials/OFHC%20Copper/OFHC_Copper_rev1.htm), [SRM 736](https://tsapps.nist.gov/srmext/certificates/archives/736.pdf), [TPRC tables I-4 and I-15](https://ntrs.nasa.gov/citations/19660014513).

The thermoelastic FEM evaluates Young’s modulus at the local temperature wherever a curve is available. It uses the tabulated endpoints outside the curve range and a constant modulus for ULE and NEXCERA. Poisson’s ratio is constant per substrate. Steady conduction is independent of specific heat. The transient Si solver integrates local enthalpy from the specific heat curve. The previous 754 J/(kg·K) value is shown for reference. Literature sources include [Varshni’s Si stiffness fit](https://doi.org/10.1103/PhysRevB.2.3952), [Desai’s Si heat capacity](https://srd.nist.gov/JPCRD/jpcrd298.pdf#page=10), [SCHOTT TIE-43](https://mss-p-009-delivery.stylelabs.cloud/api/public/content/d46fdbce1a35483b8db4622bdd78e043?download=true&v=fca382d5#page=2), [Corning ULE 7972](https://www.corning.com/media/worldwide/csm/documents/ULE_7972.pdf#page=3), [NEXCERA N113](https://www.nipponsteel.com/en/tech/report/nsc/pdf/8402.pdf#page=5), the NIST Al and Cu material fits above, and [NIST Monograph 177 for Cu stiffness](https://doi.org/10.6028/NIST.MONO.177).

In **Cooling & deformation**, select an optic and open **Optic geometry…** to set a centred cuboid or an inverted T-profile. The RML active area is on top of the narrow web, with both flange wings underneath. Set the web width **b** to cover the RML optical aperture and the overall flange width **B** wider than **b**. Previously saved T dimensions are checked against the web width. Workbench saves dimensions by RML path and optic UUID in `optic_profiles.json` next to its user settings. With **RML default**, the body is a cuboid with height equal to the optical width.

The thermal calculation conserves absorbed watts when mapping the optical footprint to the substrate mesh. The mechanical section and thickness enter both the heat and elasticity meshes. Ideal cooling is applied on the two long sides of the cuboid or the two exposed longitudinal web faces of the inverted T. The lower flange wings and remaining faces are adiabatic apart from the illuminated area. The thermoelastic model uses an isotropic elastic law and constrains rigid-body motion.

Outside a material’s data range, the calculation holds α and k at their nearest endpoint values. A manual k override applies throughout. Cooling and Beam comparison mark results that use extrapolated properties. The **Material properties** plot shows the extrapolated sections as dashed continuations.

### Transient Heatload scans

In **Heatload → Beam comparison**, enter up to ten energies in **Energies [eV]**, separated by commas or semicolons. Use a decimal point for fractional energies. **Steady comparison** selects the strongest reachable configured undulator harmonic at each energy, calculates steady deformation for the selected optics and compares the beam with and without heatload. The **Energy comparison** view shows each energy when its two traces have finished. The first completed energy supplies an estimate for the remaining points. **Detail at** opens the footprint and spectrum of one operating point. The entrance aperture width and height are shared with **Power maps** and **Cooling & deformation**.

Open either transient scan from **Heatload → Beam comparison** with an undulator PGM beamline. In SOTEXS, both scan dialogs let you select M1, M2 and the grating individually or together. The undulator K follows the active harmonic and nominal energy.

- **Transient hysteresis** ramps up, holds, ramps down and holds again on one harmonic. The SOTEXS presets are 425–1200 eV, H1, c = 2.25, 100 eV/s, 2 s holds and a 25 eV maximum step. **Hysteresis difference** shows reverse minus forward at matching energies.
- **Transient full scan** starts from the Energy curves energy limits and the configured undulator harmonics, within the RML source tuning range. These inputs are editable. A single up-scan follows the strongest reachable harmonic estimated by the internal source model at each grid point. A change occurs at the first new-harmonic grid point or the end of the tuning overlap, whichever comes first. The thermal state carries over to the new harmonic at the same energy, where the hold is applied.

Both transient scans offer a **Shutter-closed pre-hold** of 30 s by default. The optic starts at coolant temperature, heats after the shutter opens and then follows the scan. Use 0 s for a start in thermal equilibrium at the first operating point. Scan history shows the pre-hold and the start of illumination.

The calculation traces the broadband source through the nominal optics and conserves absorbed watts on a separate mesh for each selected optic. It integrates the moving heat load independently on each mesh and includes all selected deformations together in the focus trace. Both thermal variants use silicon with ideal side cooling and constant conductivity evaluated at the coolant temperature or set by **k override**. The transient integration uses local specific heat and constant density. The thermoelastic calculation uses the silicon expansion and Young’s modulus curves. Density comes from the [APS silicon data](https://www.aps.anl.gov/files/APS-sync/technical_bulletins/files/APS_1422140.pdf#page=4).

Both scans compare the undeformed, steady and time-dependent focus traces with matched broadband rays. The **View** menu offers **Power & footprints**, **Temperature & hotspot**, and individual plots for these quantities. **Full scan comparison** also offers each panel as a separate view. The tab-separated text file saved with the finished NPZ includes holds, active harmonic, source K, spot metrics, absolute energy centroids and passband hit counts.

Full-scan live plots use the nominal photon energy on the horizontal axis. During a harmonic hold, samples share the same energy. **Scan history** shows the time spent in the holds and the shutter-closed pre-hold. Beam comparison plots and **History → Settings** report the entrance aperture and exit slit used for the calculation.

**Temperature field** in **Cooling & deformation** marks the steady surface maximum and the two PT100 temperatures on the colour scale. The probes sample the centre of each mechanical end face. **PT100 US** is upstream and **PT100 DS** is downstream along the incident beam projected onto the optic length. Transient scans identify both ends at the first scan point and keep them fixed for the scan. Results with no known longitudinal beam direction label the ends by their local coordinates. The temperature views and data exports include the steady and time-dependent readings in °C.

**Export exact ASCII** in the energy views saves calculated grid points, statistics and a width status. **More → Export plot data** includes displayed interpolation. The plot export saves the currently displayed plot in a tab-separated `.txt` file with variable names and units in the first row. An undulator scan starts with the numeric harmonic, including scans of a single harmonic. Dipole plots omit this column. At a shared harmonic boundary, the two branch values retain their own harmonic numbers. Curves on the same grid share coordinate columns. Energy/c maps start with harmonic, energy and c, followed by the plotted quantity. Missing values are left blank. Choose the decimal comma or decimal point to match your import settings.

For a supported multilayer premirror and grating pair, **Beam comparison** and both transient scans use **Bragg auto**. The heat load and optical traces share one PGM pose per energy, including during a harmonic change at fixed photon energy. Where the half-power bands do not overlap, the scan uses the setting with the highest combined M2 reflectivity and grating efficiency. **Bragg · transmission** shows the traced transmission to the sample. **Bragg · power & footprints** shows effective c, absorbed broadband power on M2 and the grating, and the interval containing the central 90% of absorbed power along each optic. The saved run table also records the three grazing angles and the footprint coordinates.

The heat maps and paired ray traces run in parallel by energy using the configured worker limit. The temperature history is integrated in scan order. **Sampling** sets the broadband packet count for both the heat maps and the paired traces. **Optics** controls the target traces. Fast uses unit mirror reflectivity and selected-order grating efficiency for the standard SOTEXS optics. Accurate weights those rays with the RML optical response. Both settings calculate absorbed power with the physical RML response.

In Bragg mode, Fast uses the full multilayer mirror response and the grating efficiency at the nominal energy and angle. Accurate evaluates the grating response at each ray's energy and local angle. Both integrate all propagating grating orders for the heat balance.

## Installation and launch

**Portable Windows x64**

Download the `BEAMLINE-Workbench-…-win-x64.exe` asset from [GitHub Releases](https://github.com/hendelste/BEAMLINE_Workbench/releases) and double-click it. The executable includes Python, Tk, the internal tracer, the FEM libraries, example RMLs and diode calibrations. It stores settings and new results in `BEAMLINE_Workbench_data` beside the executable. If that location is read-only, Workbench reuses the most recent version's data directory under `%LOCALAPPDATA%/BEAMLINE_Workbench_Portable` or creates a shared `data` directory there for future releases. The executable is unsigned.

Publishing a GitHub release from a tag that contains the [portable Windows workflow](.github/workflows/portable-windows.yml) builds and tests the executable from that release commit, then attaches it to the release. The build checks that `results` and `beamline_results` are absent from the bundled files. Publish releases with asset uploads enabled. To check a build without publishing a release, run the workflow manually and download the **portable-windows-x64** artifact from the completed run.

### Run from source

The Workbench requires Python 3.10 or later with Tkinter. Run the commands from the project directory. The `[cooling]` extra installs `scikit-fem` for finite element calculations and beam comparisons with deformation. For the other features, `pip install -e .` is sufficient in your chosen Python environment.

**Windows with PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[cooling]"
.\.venv\Scripts\python.exe beamline_workbench.py --rml files/rml/Section_15/ENERGIZE_SH.rml
```

In Spyder, open and run `beamline_workbench.py` in the Workbench Python environment.

**Ubuntu or Debian**

Install `python3-venv` and `python3-tk` through your package manager if needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[cooling]'
.venv/bin/python beamline_workbench.py --rml files/rml/Section_15/ENERGIZE_SH.rml
```

### Set up RAY-UI

Install RAY-UI separately to use the external tracer. Select its launcher under **Settings → Advanced → Workers and recovery**, or pass it at startup with `--ray`. Choose **RayUI (RML optics)** in the **Scan tracer** dropdown in **Performance**. Use `rayui-background.exe` on Windows. On Linux, use `rayui-background` or the supplied `rayui.sh` wrapper, which configures the bundled libraries.

### Try ENERGIZE

Open **Side view**, select **Internal**, and click **Trace beam** at **800 eV** and **c = 1.5**. The display switches to **Traced rays**. To create a figure for a slide, select **Schematic** under **Beam display** and click **Export figure**. Press **F1** to see help for the active tab.

### Set the undulator operating point

Open **Gap** in the status bar or choose **Gap tuning** in **Source**. Set the monochromator energy and harmonic, then choose **Harmonic peak**, **On-axis resonance**, **Blue flank · 50%**, or **Custom**. The spectrum shows the markers at the selected undulator strength K. Positive Custom offsets place the monochromator on the higher-energy side of the harmonic peak. The preset applies to internal calculations that tune the undulator by energy. A fixed K in Heatload and Broadband takes precedence. **On-axis resonance** is the default. Existing configurations retain explicit overrides. Both **Compare tracers** and the **Compare** source model require on-axis resonance for undulators. Before tracing, Workbench reads back the energy, harmonic, K, ring current and 0.1% source band from RayUI. A mismatch stops the comparison.

**Automatic harmonic selection** uses the same reference as **Source → Flux vs energy**. At each requested energy, Workbench ranks the configured, reachable harmonics by the Liénard–Wiechert flux inside the circular central cone up to its first minimum at on-axis resonance. Apertures and slits have no influence on this ranking. RayUI also checks its native tuning limits. An explicit single harmonic remains fixed.

**LW central-cone reference** shows this selection criterion. **Trace source flux** reports the full photon flux launched by the selected tracer before the first aperture. The two values can differ even at identical energy, harmonic, current and gap. Transmission is 100 × sample flux / launched flux in percent. Both fluxes refer to 0.1% bandwidth for new undulator scans. Workbench sets this full relative width in the temporary RayUI input, leaving the original RML untouched. A fixed width of 0.1 eV in an older RayUI calculation corresponds to 0.1% only at 100 eV. Recalculate those scans before comparing transmission and spectral performance. Saved results retain their original values.

**Source → Detailed (LW) → Harmonic contributions** groups the internal photon weights through the first entrance aperture by nearest interference order at one K and photon energy. It estimates the split of the finite-period pattern, including even orders. The full source sum covers the sampled launch angles. The **Entrance aperture** dialog shares the opening with Performance, Heatload and Broadband. Recalculate the source after changing the aperture. The contributions view requires a rectangular or elliptical opening directly after the source. It uses the aperture position stored in the RML.

The independent UE48 benchmark runs with `python benchmarks/validate_ue48.py`. It reads stored SRW and BRILL reference values. Neither program is required by Workbench.

When an exit slit is available, the red marker comes from a background monochromator scan at fixed K. It uses the c value from the RML, the current entrance-aperture and exit-slit openings, and accurate optics in the 0.1% source band. Edit the apertures in **Performance**. The 50% marker refers to the source spectrum in the plot.

### Resolve narrow absorption features

In **Performance → Energy curves**, run or open an **Internal (spectral)** energy curve. Below **Compare tracers**, choose a material and click **Refine near absorption edges**. The panel shows how many energy points are added across the material's edges in the curve. You can then refine another material on the updated curve. The calculation uses the saved setup and accurate optics and reuses compatible trace points. Use **Absorption edges** above the plot to show or hide the edge labels.

With the Internal tracer, click **Trace point** to record footprints throughout the RML at one operating point. Select **View → Footprint** and choose **Element** and **Stage** to inspect saved results without retracing. At a slit or aperture, the orange outline shows the physical opening. **Blocked** shows intercepted rays. At an optic, **Absorbed** is available when the model calculates absorption. For a grating, **Outgoing** follows the selected order, so other reflected orders also contribute to the difference between incoming and outgoing flux.

Switch between **2D heatmap**, **3D footprint** and **3D surface**. **Equal scales** preserves physical proportions. **Full opening** includes the entire aperture, which can make a very long slit look thin. **Hold colour scale** keeps the same photon density range when switching stages. Older results only offer the data originally recorded. Run **Trace point** again to capture additional stages.

Use **Clear cache** beside a calculation's result controls to run the next calculation with fresh inputs to its solver. The current result, saved runs and exports remain available. A fresh Energy scan skips both the point cache and archived points. In Cooling & deformation, the next FEM run also recalculates its absorbed-power map.

## Results and tests

Set the output directory under **Settings → Files** or with `--output`. The default directory is `results/` under the per-user application data directory. Git ignores both `results/` and `beamline_results/`. Open a saved calculation from **History**, or use the open button in the relevant calculation tab. [Example SOTEXS plots](docs/figures/sotexs) are included separately.

Run the automated tests with the Python interpreter from the Workbench environment.

```bash
python -m unittest discover -s tests -v
```

The desktop classes live in `workbench_gui.py` and `mono_design_gui.py` under `src/beamline_core/`. The corresponding `*_engine.py` modules provide the calculations and worker entry points and can be imported without Tk. The source launchers keep their existing command-line options.

To build the portable Windows executable locally, use 64-bit CPython 3.14.7 with Tcl/Tk, install the pinned build dependencies in a virtual environment and run the builder from the repository root.

```powershell
python -m pip install -r tools/windows/requirements.txt
python tools/windows/build_portable.py
```

The builder packages the checked-out Git commit. It writes the verified executable to `dist/portable/`.

To check the RAY-UI integration, use [validation utility](tools/validation/validate_workbench.py) or the [Docker test for Ubuntu 24.04](tests/ubuntu/Dockerfile). The [scattering tables module](src/beamline_core/atomic_scattering.py) documents the provenance of the embedded optical material data.

## Python package and backend API

The package supports Python 3.10 or later on macOS, Windows, and Linux. For a
source checkout, use `python -m pip install -e ".[dev,cooling]"`; omit the extras
for the standard application. For an existing wheel, use
`python -m pip install /path/to/beamline_workbench-0.900-py3-none-any.whl`.
Launch with `beamline-workbench` or `python -m beamline_workbench`.
The root `beamline_workbench.py` remains a source/Spyder launcher.

Tk is supplied by Python or the operating system, not pip. On macOS use a Python
installation with Tk support (Homebrew Python may require its matching
`python-tk` formula). On Windows enable Tcl/Tk in the Python installer. On
Debian/Ubuntu install `python3-tk`. A graphical desktop is required to open the
interface; the calculation API and inspection commands work without Tk.
RAY-UI is installed separately for calculations that use its tracer.

```python
from beamline_workbench.api import default_config, inspect_rml, plan_scan

config = default_config()
config["rml_path"] = "/absolute/path/to/beamline.rml"
config["output_dir"] = "/absolute/path/to/results"
document = inspect_rml(config["rml_path"])
workload = plan_scan(config, engine="internal")
```

The API also exposes `load_config`, `save_config`, `validate_config`,
`load_result`, `save_result`, and `run_scan`. `run_scan` retains the existing
RAY-UI scan workflow and its event, preview, and cancellation callbacks; it does
not select the internal tracer. Concurrent scans require separate processes.
The existing configuration dictionaries and result bundles are preserved.

Installed examples are copied on desktop launch into the per-user application
data directory without replacing edited files. Results default to a subfolder
of that directory. Standard locations are `~/Library/Application Support/BEAMLINE_Workbench`
on macOS, `%LOCALAPPDATA%/BEAMLINE_Workbench` on Windows, and
`${XDG_DATA_HOME:-~/.local/share}/BEAMLINE_Workbench` on Linux. Configuration and
independent caches use the corresponding platform configuration/cache folders.
Existing legacy settings and explicit saved paths remain valid. The
`BEAMLINE_WORKBENCH_SETTINGS`, `BEAMLINE_OPTICAL_DATA_DIR`, and
`BEAMLINE_MONODESIGN_CACHE` overrides remain supported. Portable Windows builds
retain their existing data directory behavior.

See [backend development plan](BACKEND_PLAN.md) and
[validation instructions](docs/VALIDATION.md) for numerical regression checks.


## Repository layout

- `src/`: installable application, calculation modules, and bundled runtime resources.
- `files/`: source example beamlines and calibration tables used by tests and portable builds.
  Packaged copies live under `src/beamline_workbench/resources/files/`; a packaging test
  checks that the two sets match.
- `tests/`: regression tests and the Linux/RAY-UI validation container.
- `benchmarks/`: frozen numerical references and reproducible validation runners.
- `tools/validation/`: optional full Workbench/RAY-UI validation utility.
- `tools/windows/`: Windows portable build and smoke checks.
- `docs/`: validation documentation and reference screenshots under `docs/figures/`.
- `examples/results/`: preserved sample heatload and SOTEXS result data.
- `.venv/`: local development environment; not part of the repository.

`beamline_workbench.py` remains the compatibility launcher. The overall development
plan remains in `BACKEND_PLAN.md`. Generated bytecode, package metadata, build output,
and local simulation results are ignored by Git. Recreate distribution artifacts
when needed with `python -m build`; remove them with `python tools/clean.py`.
