import contextlib
import csv
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from beamline_core import workbench_gui as desktop
from beamline_core import workbench_engine as workbench
from beamline_core.cooling import (_prepare_thermoelasticity, _surface_triangles, _temperature_from_potential,
                                  create_cooling_figure)
from beamline_core.csv_export import csv_table
from beamline_core.csv_plot import export_plot_csv
from beamline_core.rcwa_cache import RCWANodeCache
from beamline_core.results import _export_scan_csv
from beamline_core import source_physics
from beamline_core.thermal_comparison import comparison_figure
from beamline_core.thermal_conduction import _cuboid_heat_potential, _remap_power
from beamline_core.thermal_materials import MaterialReference, THERMAL_MATERIALS, ThermalMaterial
from beamline_core.thermal_profile import mechanical_profile
from beamline_core.thermal_scan import (CuboidThermalHistory, POWER_FOOTPRINTS_VIEW, SCAN_DEFAULTS, ScanSnapshot,
                                       TEMPERATURE_HOTSPOT_VIEW, TRANSIENT_METRICS,
                                       create_transient_figure, create_transient_preview_figure, full_scan_points,
                                       full_scan_snapshots, scan_grid, transient_preview_views, transient_views,
                                       TProfileThermalHistory, VariableHeatCapacityHistory)


ROOT = Path(__file__).resolve().parents[1]
RML = ROOT / 'files' / 'rml/Section_03/ELISA_LB_SH.rml'


class WorkbenchTests(unittest.TestCase):
    def test_broadband_refine_uses_saved_operating_point_and_increases_sampling(self):
        rml = ROOT/'files/rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml'
        document = workbench.inspect_rml(rml)
        options = dict(energy_eV='425',c_factor='2.25',current_mA='300',sampling='Standard',
                       source_setting='Tune at E / harmonic',harmonic='1',front_width_mm='5',
                       front_height_mm='5',exit_slit_height_mm='0.05')
        saved = dict(rml_sha256=document['rml_sha256'],sampling='Standard',broadband=[{}],
                     source={'sample_count':131072})
        saved['cache_key'] = workbench._heat_cache_key(document,workbench._heat_configuration(document,options))
        with tempfile.TemporaryDirectory() as output:
            run = Path(output)/'heatload_test'
            run.mkdir()
            (run/'request.json').write_text(json.dumps(dict(cache_key=saved['cache_key'],options=options)),encoding='utf-8')
            app = SimpleNamespace(_heat_document=document,_heat_result=saved,
                                  _heat_result_path=Path(output)/'heatload_cache'/'standard.npz',
                                  _raw_config=lambda:dict(rml_path=str(rml),output_dir=output))
            app._broadband_saved_options = lambda result:desktop.BeamlineWorkbench._broadband_saved_options(app,result)
            request,_,stamp = desktop.BeamlineWorkbench._heatload_request(app,refine=True)
            self.assertEqual(request['options'],dict(options,sampling='Fine'))
            self.assertNotEqual(stamp,saved['cache_key'])
            saved['transport_options'] = dict(options,exit_slit_height_mm='0.1')
            with self.assertRaisesRegex(ValueError,'Restore the original transport inputs'):
                desktop.BeamlineWorkbench._heatload_request(app,refine=True)
        self.assertIsNone(workbench._broadband_refinement_level(dict(saved,partial=True)))
        self.assertIsNone(workbench._broadband_refinement_level(dict(saved,sampling='Fine ×16',
                                                                    source={'sample_count':8388608})))

    def test_plot_annotations_fit_and_recover_after_resizing(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from beamline_core.plot_layout import fit_figure_annotations

        figure = Figure(figsize=(5,4),dpi=100,layout='constrained')
        canvas = FigureCanvasAgg(figure)
        provenance = 'Energy scan with several harmonics and exact operating points at the sample.'
        title = figure.suptitle(provenance,fontsize=12)
        footer = figure.text(.07,.025,provenance,fontsize=12)
        fit_figure_annotations(figure,canvas.get_renderer())
        canvas.draw()
        self.assertIn('\n', title.get_text())
        self.assertEqual(' '.join(title.get_text().split()), provenance)
        self.assertEqual(title.get_fontsize(),12)
        self.assertLess(footer.get_fontsize(),12)
        self.assertLess(footer.get_window_extent().x1,figure.bbox.x1)
        figure.set_size_inches(14,7)
        fit_figure_annotations(figure,canvas.get_renderer())
        self.assertEqual(title.get_text(),provenance)
        self.assertEqual(footer.get_fontsize(),12)

    def test_absorption_edges_use_the_recorded_layer_stack_and_expand_compounds(self):
        document = workbench.inspect_rml(RML)
        bundle = dict(energies=[180.,700.],metadata={'beamline':document})
        edges = {edge.key:edge for edge in workbench.scan_absorption_edges(bundle)}
        self.assertEqual(edges['C','K'].label,'C 1s')
        self.assertEqual(edges['C','K'].energy_ev,284.2)
        self.assertIn('B4C',edges['C','K'].materials)
        self.assertEqual(edges['B','K'].energy_ev,188.)
        self.assertNotIn(('Si','K'),edges)
        inactive = dict(type='Plane Mirror',parameters=[dict(id='materialSubstrate',text='Si'),
            dict(id='surfaceCoating',text='0'),dict(id='materialCoating1',text='C')])
        inactive_rml = dict(components=[inactive],rml_sha256='second-revision')
        self.assertEqual(workbench.scan_absorption_edges(bundle,inactive_rml),tuple(edges.values()))
        archived = dict(energies=bundle['energies'],metadata={'rml_sha256':'second-revision'})
        self.assertEqual(workbench.scan_absorption_edges(archived,document),())
        self.assertEqual(workbench.scan_absorption_edges(archived,inactive_rml),())
        inactive['parameters'][1]['text'] = '1'
        self.assertEqual(workbench.scan_absorption_edges(archived,inactive_rml)[0].label,'C 1s')

    def test_absorption_guides_keep_energy_limits_and_are_excluded_from_data_export(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from beamline_core.absorption_edges import AbsorptionEdge, show_edge_guides

        figure = Figure(figsize=(7,4))
        canvas = FigureCanvasAgg(figure)
        energy, c_section = figure.subplots(1,2)
        energy.set_gid('energy_beamline_flux')
        c_section.set_gid('transmission_c_section')
        energy.set_xscale('log')
        energy.plot([200.,300.,400.],[1e9,2e9,1e9],label='Flux')
        legend = energy.legend(loc='upper center')
        limits = energy.get_xlim()
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'plot.csv'
            export_plot_csv(figure,path)
            before = path.read_bytes()
            edge = AbsorptionEdge('C','K',284.2,('B4C',))
            show_edge_guides(figure,(edge,))
            canvas.draw()
            self.assertEqual(energy.get_xlim(),limits)
            self.assertEqual(len(energy.artists),1)
            self.assertFalse(c_section.artists)
            np.testing.assert_allclose(energy.artists[0].guides.get_segments()[0][:,0],[284.2,284.2])
            renderer = canvas.get_renderer()
            self.assertLess(energy.artists[0].text.get_window_extent(renderer).y1,legend.get_window_extent(renderer).y0)
            export_plot_csv(figure,path)
            self.assertEqual(path.read_bytes(),before)
            show_edge_guides(figure,())
            self.assertFalse(energy.artists)

    def test_csv_profiles_preserve_numbers_blanks_and_unicode(self):
        labels=('power_W','transmission_percent','empty','zero','optic')
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'export.csv'
            for profile,separator,decimal in (('excel',';',','),('origin',',','.')):
                with csv_table(path,labels,profile=profile) as write_row:
                    write_row((np.float64(-123.125),.0000000125,np.inf,0.,'Gitter „PG“, 2. Ordnung'))
                    write_row((None,np.nan,None,0,'=text'))
                self.assertTrue(path.read_bytes().startswith(b'\xef\xbb\xbf'))
                with path.open(encoding='utf-8-sig',newline='') as handle:
                    header,first,second=list(csv.reader(handle,delimiter=separator))
                self.assertEqual(tuple(header),labels)
                self.assertEqual(first,['-123.125'.replace('.',decimal),
                                        '1.25e-08'.replace('.',decimal),'',
                                        '0.0'.replace('.',decimal),'Gitter „PG“, 2. Ordnung'])
                self.assertEqual(second,['','','','0',"'=text" if profile=='excel' else '=text'])

    def test_tab_separated_profiles_write_ascii_units_and_numeric_values(self):
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'plot.txt'
            for profile,number in (('ascii-excel','1,25'),('ascii-origin','1.25')):
                with csv_table(path,('Temperature [°C]','Power [W/mm²]','Optic'),profile=profile) as write_row:
                    write_row((1.25,np.nan,'Müller\tM2'))
                self.assertEqual(path.read_bytes().decode('ascii').splitlines(),
                                 ['Temperature [degC]\tPower [W/mm^2]\tOptic',f'{number}\t\tM\\xfcller\\tM2'])

    def test_current_plot_csv_includes_mesh_and_exact_markers_with_their_units(self):
        from matplotlib.figure import Figure

        figure=Figure()
        axis=figure.add_subplot()
        axis.set(xlabel='Photon energy [eV]',ylabel='c')
        mesh=axis.pcolormesh([3950.,4000.,4050.],[4.2,4.4],np.array([[.01,.0475]]))
        figure.colorbar(mesh,ax=axis,label='Transmission [%]')
        axis.scatter([4000.],[4.32],label='Exact trace')
        axis.axhline(4.3,ls='--')
        with tempfile.TemporaryDirectory() as output:
            for profile,separator,decimal in (('excel',';',','),('origin',',','.')):
                path=Path(export_plot_csv(figure,Path(output)/'export.csv',profile=profile))
                with path.open(encoding='utf-8-sig',newline='') as handle:
                    rows=list(csv.DictReader(handle,delimiter=separator))
                self.assertEqual(len(rows),2)
                self.assertEqual(tuple(rows[0]),('Photon energy [eV]','c','Transmission [%]',
                                                'Photon energy [eV] · Exact trace','c · Exact trace'))
                self.assertEqual(rows[1]['Photon energy [eV]'],'4025.0'.replace('.',decimal))
                self.assertEqual(rows[1]['Transmission [%]'],'0.0475'.replace('.',decimal))
                self.assertEqual(rows[0]['c · Exact trace'],'4.32'.replace('.',decimal))
                self.assertEqual(rows[1]['c · Exact trace'],'')

    def test_flux_csv_starts_with_harmonic_for_undulators_and_energy_for_dipoles(self):
        from matplotlib.figure import Figure

        energies=np.array([600.,625.,650.,675.,700.])
        flux=np.array([5.4157e12,5745195515903.747,np.nan,6.105e12,6.21e12])
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'flux.csv'
            for harmonics in ([1,1,3,3,1],[5]*5,[-1]*5):
                figure=Figure()
                axis=figure.add_subplot()
                section=dict(energies=energies,harmonic=np.asarray(harmonics),c_value=2.25,
                             exact_mask=np.ones(energies.size,dtype=bool),fields={'beamline_flux':flux})
                workbench._curve_panel(axis,{'metadata':{}},section,'beamline_flux','linear')
                export_plot_csv(figure,path,profile='excel')
                with path.open(encoding='utf-8-sig',newline='') as handle:
                    reader=csv.DictReader(handle,delimiter=';')
                    columns = ['Harmonic','Energy [eV]','Flux [ph/s]'] if harmonics[0]>0 else ['Energy [eV]','Flux [ph/s]']
                    self.assertEqual(reader.fieldnames,columns)
                    rows=list(reader)
                if harmonics[0]>0:
                    self.assertEqual([int(row['Harmonic']) for row in rows],harmonics)
                self.assertEqual([float(row['Energy [eV]'].replace(',','.')) for row in rows],energies.tolist())
                self.assertEqual(rows[2]['Flux [ph/s]'],'')
                self.assertEqual(rows[1]['Flux [ph/s]'],'5745195515903,75')

    def test_plot_csv_accepts_legacy_context_without_adding_columns(self):
        from matplotlib.figure import Figure

        figure=Figure()
        axis=figure.add_subplot()
        axis.set(xlabel='Energy [eV]',ylabel='Flux [ph/s]')
        axis.plot([600.,625.],[5.e12,6.e12])
        axis._workbench_csv_harmonic = 3
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'plot.csv'
            export_plot_csv(figure,path,context={'c':2.25,'harmonic':7})
            with path.open(encoding='utf-8-sig',newline='') as handle:
                header,*rows=csv.reader(handle)
        self.assertEqual(header,['Harmonic','Energy [eV]','Flux [ph/s]'])
        self.assertEqual([row[0] for row in rows],['3','3'])

    def test_legacy_harmonic_curves_export_as_one_ascii_table(self):
        from matplotlib.figure import Figure

        figure=Figure()
        axis=figure.add_subplot()
        axis.set(xlabel='Photon energy [eV]',ylabel='ph/s',title='Photon flux at sample')
        axis.set_gid('energy_beamline_flux')
        axis.plot([450.,475.],[4.e12,4.3e12],label='H01')
        axis.plot([450.],[4.e12],'.',label='_nolegend_')
        axis.plot([1275.,1300.],[6.2e12,6.e12],label='H03')
        axis.plot([1275.,1300.],[6.2e12,6.e12],'.',label='_nolegend_')
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'flux.txt'
            export_plot_csv(figure,path,profile='ascii-origin',context={'c':2.25})
            with path.open(encoding='ascii',newline='') as handle:
                header,*rows=csv.reader(handle,delimiter='\t')
        self.assertEqual(header,['Harmonic','Energy [eV]','Flux [ph/s]'])
        self.assertEqual([(int(h),float(e),float(f)) for h,e,f in rows],
                         [(1,450.,4.e12),(1,475.,4.3e12),(3,1275.,6.2e12),(3,1300.,6.e12)])

    def test_broadband_footprint_hover_matches_exported_density(self):
        stream = dict(x_edges=np.array([0.,2.,3.]), y_edges=np.array([0.,2.]),
                      area=np.array([[4.,2.]]), core=(0.,3.,0.,2.), grating=0, orders=[1,2],
                      nominal_order=1, map_ph=np.array([[[0.,40.]],[[12.,0.]]]),
                      map_W=np.array([[[0.,.004]],[[.001,0.]]]),
                      photon2=np.array([80.,24.]), full_ph=np.array([[40.],[12.]]))
        stage = dict(name='PG',kind='grating',streams={'Outgoing':stream})
        result = dict(broadband=[stage],spectrum_edges_eV={'full':[100.,200.]},energy_eV=150.)
        figure = workbench.create_broadband_figure(result,0,order=2,raw_cells=True)
        coordinate = figure.axes[0].format_coord
        self.assertIn('Z = 3 ph/s/mm²',coordinate(1.,1.))
        self.assertIn('Z = 0 ph/s/mm²',coordinate(2.5,1.))
        self.assertNotIn('Z = ',coordinate(3.1,1.))
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'broadband.txt'
            export_plot_csv(figure,path,profile='ascii-origin')
            with path.open(newline='') as handle:
                rows = list(csv.DictReader(handle,delimiter='\t'))
            self.assertEqual(float(rows[0]['Footprint intensity [ph/s/mm^2]']),3.)
            self.assertEqual(float(rows[0]['Photon energy [eV]']),150.)
            self.assertGreater(float(rows[0]['ph/s/0.1% BW']),0.)

    def test_map_csv_keeps_both_values_at_a_shared_harmonic_boundary(self):
        energies=np.array([600.,625.,650.,675.])
        c_grid=np.array([1.5,2.0])
        flux=np.tile([10.,10.,30.,30.],(2,1))
        bundle=dict(energies=energies,c_values=c_grid,harmonic=np.array([1,1,3,3]),
                    fields={'beamline_flux':flux},metadata={})
        figure=workbench.create_plot_figure(bundle,kind='map',metric='beamline_flux',
                                            show_trace_points=False,y_scale='linear')
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'map.csv'
            export_plot_csv(figure,path)
            with path.open(encoding='utf-8-sig',newline='') as handle:
                reader=csv.DictReader(handle)
                self.assertEqual(reader.fieldnames[:4],['Harmonic','Energy [eV]','c','Photon flux at sample [ph/s]'])
                boundary={int(row['Harmonic']):float(row['Photon flux at sample [ph/s]'])
                          for row in reader if float(row['Energy [eV]'])==637.5 and float(row['c'])==1.5}
        self.assertEqual(boundary,{1:10.,3:30.})

    def test_full_scan_exposes_each_comparison_panel_as_an_individual_view(self):
        metrics={key:100. for key,_,_ in TRANSIENT_METRICS}
        cases = dict.fromkeys(('Without Heatload','Steady','Transient'),metrics)
        settings = dict(mode='full',harmonic=1,cff=2.25,temperature=20.,rate_eV_s=10.,hold_s=0.)
        rows = [dict(energy_eV=e,time_s=i,harmonic=1,leg='Forward',metrics=cases,
                     steady_surface_c=21.,transient_surface_c=20.5) for i,e in enumerate((100.,125.))]
        result = dict(settings=settings,rows=rows,mirror='M2',conductivity_W_mK=150.)
        self.assertTrue(all(label in transient_views(result) for _,label,_ in TRANSIENT_METRICS))
        for key,label,units in TRANSIENT_METRICS:
            figure=create_transient_figure(result,label)
            self.assertEqual(len(figure.axes),1)
            self.assertEqual(figure.axes[0].get_ylabel(), 'M2 peak [°C]' if key=='temperature' else units)
            self.assertEqual([line.get_label() for line in figure.axes[0].lines],list(cases))

    def test_saved_power_footprints_preserves_both_harmonics_at_changeover(self):
        rows = [dict(energy_eV=energy,harmonic=harmonic,leg=leg) for energy,harmonic,leg in
                ((450.,1,'Forward'),(1275.,1,'Forward'),(1275.,3,'Harmonic change'),
                 (1275.,3,'Harmonic hold'),(1300.,3,'Forward'))]
        history = [dict(absorbed_W=p,footprint_y_mm=10.,footprint_length_mm=20.,footprint_width_mm=2.,
                        footprint_y_low_mm=0.,footprint_y_high_mm=20.)
                   for p in (12.,3.,15.,15.,14.)]
        grating = [dict(absorbed_W=p) for p in (1.,.2,2.,1.8)]
        result = dict(settings=dict(mode='full'),rows=rows,mirror='M2',
                      optics=[dict(index=3,name='M2',rows=history)],
                      bragg_optics=[dict(index=4,name='PG',rows=grating,series_indices=[0,1,2,2,3])])
        self.assertIn(POWER_FOOTPRINTS_VIEW,transient_views(result))
        figure = create_transient_figure(result,POWER_FOOTPRINTS_VIEW)
        self.assertEqual(len(figure.axes),4)
        main,extra = figure.axes[0].lines
        np.testing.assert_array_equal(main.get_xdata(),[450.,1275.,1275.,1300.])
        np.testing.assert_array_equal(main.get_ydata(),[12.,3.,15.,14.])
        np.testing.assert_array_equal(extra.get_ydata(),[1.,.2,2.,1.8])
        individual = ('Absorbed power','Footprint centroid','Footprint length','Footprint width')
        with tempfile.TemporaryDirectory() as output:
            combined = Path(output)/'power_and_footprints.txt'
            export_plot_csv(figure,combined)
            with combined.open(encoding='ascii',newline='') as handle:
                self.assertEqual(next(csv.reader(handle,delimiter='\t'))[:2],['Harmonic','Photon energy [eV]'])
            path = Path(output)/'plot.csv'
            for view,panel in zip(individual,figure.axes):
                self.assertIn(view,transient_views(result))
                single = create_transient_figure(result,view)
                self.assertEqual(len(single.axes),1)
                export_plot_csv(single,path,profile='excel')
                with path.open(encoding='utf-8-sig',newline='') as handle:
                    exported = list(csv.DictReader(handle,delimiter=';'))
                columns = list(exported[0])
                self.assertIn(f'{panel.get_ylabel()} · M2',columns)
                self.assertIn(f'{panel.get_ylabel()} · PG',columns)
                self.assertEqual(columns[0],'Harmonic')
                self.assertEqual([row['Harmonic'] for row in exported[:4]],['1','1','3','3'])
                self.assertEqual(sum(bool(row[f'{panel.get_ylabel()} · M2']) for row in exported),4)
                self.assertEqual(any('central 90%' in column for column in columns),view=='Footprint centroid')

    def test_saved_temperature_and_hotspot_export_only_the_selected_series(self):
        rows = [dict(time_s=t,steady_surface_c=steady,transient_surface_c=transient,hotspot_y_mm=y)
                for t,steady,transient,y in ((0.,20.,20.,-2.),(2.,24.,22.,3.),(6.,24.,23.,4.))]
        for mode in ('full','hysteresis'):
            result = dict(settings=dict(mode=mode),rows=rows,mirror='M2')
            self.assertTrue({TEMPERATURE_HOTSPOT_VIEW,'Temperature','Hotspot location'} <= set(transient_views(result)))
            overview = create_transient_figure(result,TEMPERATURE_HOTSPOT_VIEW)
            self.assertEqual(len(overview.axes),3)
            with tempfile.TemporaryDirectory() as output:
                path = Path(output)/'plot.csv'
                for view,label,series in (
                        ('Temperature','Peak surface temperature [°C]',
                         {'M2 · Steady':[20.,24.,24.],'M2 · Transient':[20.,22.,23.]}),
                        ('Hotspot location','Hotspot along optic [mm]',{'M2':[-2.,3.,4.]})):
                    figure = create_transient_figure(result,view)
                    self.assertEqual(len(figure.axes),1)
                    export_plot_csv(figure,path,profile='excel')
                    with path.open(encoding='utf-8-sig',newline='') as handle:
                        exported = list(csv.DictReader(handle,delimiter=';'))
                    x_label=figure.axes[0].get_xlabel()
                    value_columns=[f'{label} · {name}' if len(series)>1 else label for name in series]
                    self.assertEqual(list(exported[0]),[x_label,*value_columns])
                    self.assertEqual([float(row[x_label].replace(',','.')) for row in exported],[0.,2.,6.])
                    for column,expected in zip(value_columns,series.values()):
                        self.assertEqual([float(row[column].replace(',','.')) for row in exported],expected)

    def test_comparison_spectra_share_the_energy_bin_centers_in_ascii_export(self):
        from matplotlib.figure import Figure

        figure=Figure()
        axis=figure.add_subplot()
        axis.set(xlabel='Photon energy [eV]',ylabel='Photon flux [ph/s/eV]')
        axis._workbench_csv_harmonic = 3
        axis.stairs([18.,21.],[400.,404.,410.],label='Without Heatload')
        axis.stairs([15.,17.],[400.,404.,410.],label='With Heatload')
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'spectrum.txt'
            export_plot_csv(figure,path)
            with path.open(encoding='ascii',newline='') as handle:
                header,*rows=csv.reader(handle,delimiter='\t')
        self.assertEqual(header[:2],['Harmonic','Photon energy [eV]'])
        self.assertTrue(header[2].endswith('Without Heatload'))
        self.assertTrue(header[3].endswith('With Heatload'))
        self.assertEqual([[float(value) for value in row] for row in rows],
                         [[3.,402.,18.,15.],[3.,407.,21.,17.]])

    def test_export_button_uses_the_selected_c_cross_section(self):
        gui = object.__new__(desktop.BeamlineWorkbench)
        gui.result = {'metadata':{}}
        gui._energy_result_view = SimpleNamespace(get=lambda:'map')
        gui.scan_views = {'map':SimpleNamespace(get=lambda:workbench._TRANSMISSION_C_VIEW)}
        gui.map_section_energy = SimpleNamespace(get=lambda:'4000 eV')
        gui.map_section_keys = {'4000 eV':(4000.,7)}
        calls = []
        gui._export_current_plot_data = lambda *args: calls.append(args)
        gui.export_data()
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0],'map')
        self.assertEqual(calls[0][1],'transmission_vs_c_4000eV_H7.txt')

    def test_ascii_export_dialog_uses_txt_and_returns_the_selected_decimal_format(self):
        gui = object.__new__(desktop.BeamlineWorkbench)
        gui.root = None

        def string_var(*, master, value):
            variable = SimpleNamespace(value=value)
            variable.get = lambda:variable.value
            variable.set = lambda label:setattr(variable,'value',label)
            return variable

        def choose_file(**options):
            self.assertEqual(options['initialfile'],'photon_flux_at_sample.txt')
            self.assertEqual(options['defaultextension'],'.txt')
            self.assertEqual([pattern for _,pattern in options['filetypes']],['*.txt','*.txt'])
            self.assertTrue(options['strict_filetypes'])
            options['typevariable'].set(options['filetypes'][1][0])
            return 'photon_flux_at_sample.txt'

        with (patch.object(desktop,'tk',SimpleNamespace(StringVar=string_var),create=True),
              patch.object(desktop,'ask_save_file',side_effect=choose_file)):
            path,profile = gui._ask_ascii_export('Export current plot','photon_flux_at_sample.csv')
        self.assertEqual((path,profile),('photon_flux_at_sample.txt','ascii-origin'))

    def test_stage_remaining_uses_cumulative_progress_through_a_worker_burst(self):
        gui = object.__new__(desktop.BeamlineWorkbench)
        gui._reset_stage_eta()
        shown = []
        gui.remaining = SimpleNamespace(set=shown.append)
        event = dict(type='stage',stage='Paired internal traces')
        gui._update_stage_remaining(dict(event,percent=0.),now=0.)
        gui._update_stage_remaining(dict(event,percent=10.),now=600.)
        self.assertEqual(shown[-1],'Stage remaining ≈ 1:30:00')
        gui._update_stage_remaining(dict(event,percent=10.5),now=600.3)
        self.assertEqual(shown[-1],'Stage remaining ≈ 1:25:16')
        gui._update_stage_remaining(dict(event,percent=11.),now=600.6)
        self.assertEqual(shown[-1],'Stage remaining ≈ 1:20:59')
        gui._update_stage_remaining(dict(event,percent=0.),now=601.)
        self.assertEqual(shown[-1],'Stage remaining — estimating…')
        gui._update_stage_remaining(dict(event,percent=100.),now=602.)
        self.assertEqual(shown[-1],'Stage remaining  0:00:00')

    def test_point_comparison_eta_survives_status_messages_and_counts_down(self):
        gui = object.__new__(desktop.BeamlineWorkbench)
        gui._reset_stage_eta()
        shown = []
        gui.remaining = SimpleNamespace(set=shown.append)
        status = dict(type='stage',stage=workbench._THERMAL_BATCH_STAGE)
        gui._update_stage_remaining(dict(status,eta_seconds=90.,eta_label='RCWA grid remaining'),now=10.)
        self.assertEqual(shown[-1],'RCWA grid remaining ≈ 0:01:30')
        gui._update_stage_remaining(dict(status,eta_reset=True),now=100.)
        self.assertEqual(shown[-1],'Stage remaining — estimating…')
        gui._update_stage_remaining(dict(status,eta_seconds=120.,eta_label='Remaining'),now=130.)
        gui._update_stage_remaining(status,now=135.)
        gui._display_point_eta(145.)
        self.assertEqual(shown[-1],'Remaining ≈ 0:01:45')
        gui._display_point_eta(251.)
        self.assertEqual(shown[-1],'Remaining — updating…')
        gui._update_stage_remaining(dict(status,stage='Finalize / save'),now=260.)
        self.assertIsNone(gui._point_eta_deadline)

    def test_point_comparison_publishes_only_completed_points(self):
        energies = np.array([400.,800.,1200.])
        request = dict(engine=workbench._SCAN_INTERNAL,point=dict(cff=2.25),
                       thermal_effects=dict(sampling='Quick'))
        bundle = dict(energies=energies,harmonic=np.zeros(3,dtype=int),c_values=np.array([2.25]),metadata={},
                      fields={key:np.full((1,3),np.nan) for key in workbench.RESULT_FIELDS},
                      exact_mask=np.zeros((1,3),bool),allowed_mask=np.zeros((1,3),bool),exact_values=[])
        def operating_point(_request,_cfg,_document,_experiment,_target,energy,harmonic,_notify):
            return dict(energy=energy,cff=2.25,harmonic=harmonic,band='Broadband',
                        metrics={'With Heatload':dict.fromkeys(workbench.RESULT_FIELDS,energy)})
        snapshots = []
        with patch.object(workbench,'_thermal_operating_point',side_effect=operating_point):
            result = workbench._thermal_comparison(request,{}, {},bundle,0,'Sample',
                [(j,energy,2*j+1) for j,energy in enumerate(energies)],lambda _:None,snapshots.append)
        first, second = snapshots
        self.assertTrue(first['metadata']['partial'])
        self.assertEqual([point['energy'] for point in first['metadata']['thermal_points']],[400.])
        np.testing.assert_array_equal(first['exact_mask'],[[True,False,False]])
        np.testing.assert_array_equal(first['fields']['beamline_flux'],[[400.,np.nan,np.nan]])
        self.assertEqual(second['metadata']['completed_points'],2)
        self.assertEqual(result['metadata']['completed_points'],3)
        self.assertNotIn('partial',result['metadata'])

    def test_comparison_explains_unresolved_width_with_weighted_sample_count(self):
        from matplotlib.figure import Figure

        weights = np.r_[1000.,np.ones(99)]
        energies = np.linspace(499.5,500.5,len(weights))
        samples = np.column_stack((energies,energies,energies,weights))
        diodes = dict.fromkeys(('AXUV','GaAsP','AuPlate'))
        with patch.object(workbench,'_RUN_DIODE_DATA',diodes):
            metric,_ = workbench._heatload_point_metrics(samples,2000.,500.)
        self.assertEqual(metric['passband_hits'],100)
        self.assertLess(metric['passband_effective_samples'],80)
        self.assertTrue(np.isnan(metric['resolving_power']))
        point = dict(energy=500.,harmonic=1,metrics={'Without Heatload':metric,'With Heatload':metric})
        figure = comparison_figure([point],'Resolving power',figure=Figure(),extent=(500.,600.))
        self.assertIn('Too few effective samples',figure.axes[0].texts[0].get_text())
        self.assertIn('higher Sampling',figure.axes[0].texts[0].get_text())
        figure = comparison_figure([point],'Energy offset',figure=figure,extent=(500.,600.))
        self.assertFalse(figure.axes[0].texts)

    def test_source_odd_angular_widths_use_the_selected_gap(self):
        selected = dict(rms=[.0001,.0002],flux=20.)
        params = dict(fundamental_ev=100.,harmonic=9,k=2.3,energy_spread=.001,periods=60)
        with patch.object(source_physics,'_sr_angular_rms',return_value=selected) as integrate:
            widths = source_physics._sr_odd_harmonic_moments(
                params,.001,80,[(0.,1.)],selected,lambda:None,lambda *_:None)
        self.assertEqual([item['harmonic'] for item in widths],[1,3,5,7,9])
        self.assertEqual([item['energy_ev'] for item in widths],[100.,300.,500.,700.,900.])
        self.assertEqual(integrate.call_count,4)
        for call in integrate.call_args_list:
            branch,half_angle,*_ = call.args
            self.assertEqual(branch['k'],params['k'])
            self.assertEqual(half_angle,.001)

    def test_source_kim_reference_preserves_lw_and_separates_exports(self):
        parameters = dict(kind='undulator', ratio=0., kmax=3.325, current_A=.1,
                          periods=29, zero_field_fundamental_ev=584.271)
        curves = [dict(harmonic=h, energy_ev=[100.*h, 200.*h], flux=[1.e14, 8.e13]) for h in (1, 2, 3)]
        result = dict(x=np.zeros(1), y=np.zeros(1), density=np.ones((1, 1)), metadata=dict(
            parameters=parameters, coordinate_unit='mm', density_unit='ph/s/mm²/0.1% BW',
            energy_ev=100., harmonic=1, angular_view=False, distance_m=10.,
            source_name='Test planar source', tuning_curves=curves))

        original = workbench.create_source_figure(result, view='Flux vs energy')
        overlay = workbench.create_source_figure(result, view='Flux vs energy', show_kim=True)
        lines = overlay.axes[0].lines
        detailed = [line for line in lines if line._workbench_csv_series == 'Detailed (LW)']
        reference = [line for line in lines if line._workbench_csv_series == 'Kim reference']
        self.assertEqual([line._workbench_csv_harmonic for line in reference], [1, 3])
        for before, after in zip(original.axes[0].lines, detailed, strict=True):
            np.testing.assert_array_equal(before.get_xdata(), after.get_xdata())
            np.testing.assert_array_equal(before.get_ydata(), after.get_ydata())
        self.assertAlmostEqual(reference[0].get_ydata()[0] / 1.e14, 3.918, places=2)
        self.assertEqual(reference[0].get_color(), detailed[0].get_color())
        self.assertEqual(reference[0].get_linestyle(), '--')

        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / 'source.csv'
            export_plot_csv(overlay, path)
            data = path.read_text(encoding='utf-8-sig')
            self.assertIn('Detailed (LW)', data)
            self.assertIn('Kim reference', data)

        parameters['ratio'] = .8
        unsupported = workbench.create_source_figure(result, view='Flux vs energy', show_kim=True)
        self.assertEqual(len(unsupported.axes[0].lines), len(curves))

    def test_broadband_rcwa_cache_migrates_all_orders_and_appends_nodes(self):
        first,second = '1000.00000000/2.00000000/1/16','1000.00000000/3.00000000/1/16'
        values = np.array([[.02,.08,.2],[.02,.06,.22]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'rcwa_legacy.json'
            original = json.dumps({first:values.tolist()})
            path.write_text(original,encoding='utf-8')
            with contextlib.closing(RCWANodeCache(path,lambda:None)) as reader:
                np.testing.assert_array_equal(reader.get(first,3),values)
                self.assertIsNone(reader.get(first,5))
                with contextlib.closing(RCWANodeCache(path,lambda:None)) as writer:
                    writer.add(second,values/2)
                    writer.flush()
                np.testing.assert_array_equal(reader.get(second,3),values/2)
            self.assertEqual(path.read_text(encoding='utf-8'),original)

    def test_broadband_rcwa_cache_adds_late_legacy_nodes_to_an_existing_index(self):
        stored,late='1000.00000000/2.00000000/1/16','1000.00000000/3.00000000/1/16'
        values = np.array([[.02,.08,.2],[.02,.06,.22]],dtype='<f8')
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'rcwa_legacy.json'
            path.write_text(json.dumps({stored:(values/2).tolist(),late:values.tolist()}),encoding='utf-8')
            with contextlib.closing(sqlite3.connect(path.with_suffix('.sqlite3'))) as database, database:
                database.execute('CREATE TABLE nodes (key TEXT PRIMARY KEY, power BLOB NOT NULL) WITHOUT ROWID')
                database.execute('INSERT INTO nodes VALUES (?,?)',(stored,values.tobytes()))
                database.execute('PRAGMA user_version=1')
            with contextlib.closing(RCWANodeCache(path,lambda:None)) as reader:
                np.testing.assert_array_equal(reader.get(stored,3),values)
                np.testing.assert_array_equal(reader.get(late,3),values)

    def test_thermal_grating_blocks_share_one_rcwa_table_and_close_the_power_budget(self):
        element = dict(name='PG',kind='grating',order=1,density=2400.,parameters={},
                       dimensions=dict(width_mm=20.,length_mm=80.))
        energy = np.array([750.,810.,970.,1250.,1450.])
        angle = np.array([2.,2.2,2.4,2.7,3.])
        watts = np.array([1.,2.,3.,1.,.5])
        x,y = np.linspace(-.2,.2,5),np.linspace(-2.,2.,5)
        replicate = np.array([0,1,2,3,0])
        table = np.broadcast_to([.2,.3],(2,2,2,2))
        rcwa = (np.array([0,1]),np.array([700.,1500.]),np.array([2.,3.]),table,
                np.ones(5,dtype=bool),{})
        budget = dict(incident_W=float(watts.sum()))
        with tempfile.TemporaryFile() as hits, tempfile.TemporaryFile() as spectrum:
            np.column_stack((energy,angle,watts)).tofile(spectrum)
            np.column_stack((x,y,replicate,watts,energy,angle,np.zeros((5,2)),np.full(5,.5))).tofile(hits)
            hits.seek(0)
            with patch.object(workbench,'_HEAT_SOURCE_BLOCK',2), \
                    patch.object(workbench,'_heat_rcwa_table',return_value=rcwa) as solve:
                blocks = workbench._thermal_grating_footprint(element,hits,spectrum,{'sampling':'Fine ×8'},
                                                              None,budget,lambda:None,lambda *_:None)
                result = workbench._heat_map_blocks(element,(x,y),blocks,('incident','absorbed','diffracted'))
        solve.assert_called_once()
        np.testing.assert_array_equal(solve.call_args.args[1],energy)
        np.testing.assert_array_equal(solve.call_args.args[3],watts)
        self.assertTrue(solve.call_args.kwargs['full_band'])
        np.testing.assert_allclose(result['watts']['absorbed'],.5*result['watts']['incident'])
        np.testing.assert_allclose(result['watts']['diffracted'],.5*result['watts']['incident'])
        self.assertAlmostEqual(budget['selected_order_W'],.3*watts.sum())
        self.assertAlmostEqual(budget['continued_W'],.5*watts.sum())
        self.assertEqual(budget['unresolved_W'],0.)
        self.assertEqual(result['stats']['absorbed']['hits'],5)

    def test_worker_accepts_heatload_jobs_submitted_by_an_older_transient_scan(self):
        cfg={'output_dir':'.'}
        job=(0,'Heatload',1375.,2.25,3,'Quick',{3},None)
        with patch.object(workbench,'calculate_heatload',return_value={3:{}}) as heatload:
            self.assertEqual(workbench._transient_energy_job(job,{},cfg,9,lambda:None),{3:{}})
        self.assertIsNone(heatload.call_args.kwargs['_ml_tuning'])
        self.assertEqual(heatload.call_args.kwargs['c_factor'],2.25)
        old_trace=({},{},{0.:{}})
        self.assertEqual(workbench._transient_job_payload(old_trace),(None,old_trace))

    def test_paired_trace_cache_restores_the_rcwa_state_for_transient_rays(self):
        key = ('profile',1,1375.,'Quick',True,True,12,16)
        grid = (np.array([-1,0,1]),np.array([1300.,1400.]),np.array([2.,3.]))
        table = np.full((2,2,2,3),.25)
        warmed = (*grid,table,16,dict(fourier=12))
        metrics = dict.fromkeys((*workbench.RESULT_FIELDS,'energy_centroid_eV','energy_fwhm_eV',
                                 'centroid_x_um','centroid_y_um','focus_hits','passband_hits'),1.)
        mesh={3:tuple(np.linspace(-1.,1.,3) for _ in range(2))}
        faces={3:np.zeros((1,3,3,3))}
        job=(0,'Paired internal traces',1375.,2.25,3,'Quick',{3},(None,(mesh,faces,{1.:faces})))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pair.npz'
            cfg = dict(output_dir=tmp,_paired_rcwa_reuse=True,_paired_trace_cache=True)
            call_modes = []

            def transport(*args, thermal, rcwa_tables):
                call_modes.append(len(rcwa_tables))
                if not rcwa_tables:
                    rcwa_tables[key] = warmed
                else:
                    np.testing.assert_array_equal(rcwa_tables[key][3],table)
                return None,0.

            geometry = {3:dict(kind='grating')}
            with patch.object(workbench,'_paired_trace_cache_path',return_value=path), \
                    patch.object(workbench,'_internal_launch',return_value=(geometry,None,None)), \
                    patch.object(workbench,'_thermal_surface',return_value=('plane',)), \
                    patch.object(workbench,'_heatload_point_metrics',return_value=(metrics,None)), \
                    patch.object(workbench,'_internal_transport',side_effect=transport):
                cold = workbench._transient_energy_job(job,{},cfg,9,lambda:None)
                self.assertEqual(call_modes,[0,1,1])
                self.assertFalse(cold[3])
                call_modes.clear()
                warm = workbench._transient_energy_job(job,{},cfg,9,lambda:None)
                self.assertEqual(call_modes,[1])
                self.assertEqual(cold[:3],warm[:3])
                self.assertTrue(warm[3])

    def test_transient_live_power_plot_leaves_unfinished_points_blank(self):
        load=dict(absorbed_W=2.,footprint_y_mm=10.,footprint_length_mm=20.,footprint_width_mm=2.,
                  footprint_y_low_mm=0.,footprint_y_high_mm=20.)
        frame=dict(phase='Heatload',completed=2,total=3,settings=dict(mode='full'),
                   energies=[1000.,1025.,1050.],harmonics=[1,1,1],undulator_k=[.6,.55,.5],
                   bragg_settings=[],loads=[dict(name='M2',rows=[load,None,load])],temperatures=[],traces=[])
        view,=transient_preview_views(frame)
        plot=create_transient_preview_figure(frame,view,figure=workbench.Figure(layout='constrained'))
        self.assertIsNone(plot.get_layout_engine())
        power=plot.axes[0].lines[0].get_ydata()
        np.testing.assert_array_equal(power,[2.,np.nan,2.])

    def test_full_scan_live_comparisons_use_energy_through_harmonic_holds(self):
        energies = np.array([425.,500.,500.,600.])
        harmonics = np.array([1,1,3,3])
        settings = dict(mode='full',rate_eV_s=10.,hold_s=30.,prehold_s=30.)
        snapshots = full_scan_snapshots(energies,harmonics,settings,response_time_s=2.)
        times = [snapshot.time_s for snapshot in snapshots]
        photon_energies = [energies[snapshot.index] for snapshot in snapshots]
        branches = [harmonics[snapshot.index] for snapshot in snapshots]
        thermal_rows = [dict(steady_surface_c=50.,transient_surface_c=20.+i,hotspot_y_mm=10.)
                        for i,_ in enumerate(snapshots)]
        traces = [
            dict(time_s=snapshot.time_s,energy_eV=energy,harmonic=harmonic,leg=snapshot.leg,
                 metrics={'Transient':{'energy_centroid_eV':energy-.01}} if energy<600. else {})
            for snapshot,energy,harmonic in zip(snapshots,photon_energies,branches)
        ]
        frame = dict(phase='Paired internal traces',settings=settings,completed=3,total=4,
                     energies=energies,harmonics=harmonics,bragg_settings=[],loads=[],traces=traces,
                     temperatures=[dict(name='M2',rows=thermal_rows,time_s=times,harmonics=branches)])
        beam_view, thermal_view = transient_preview_views(frame)
        openings = 'AU1 3.9 × 1.7 mm · Exit slit 50 µm'
        beam = create_transient_preview_figure(frame,beam_view,openings=openings)
        offset = beam.axes[1].lines[2]
        np.testing.assert_array_equal(offset.get_xdata(),photon_energies[2:])
        np.testing.assert_array_equal(offset._workbench_csv_harmonic,branches[2:])
        np.testing.assert_allclose(offset.get_ydata(),[-10.]*(len(traces)-3)+[np.nan])
        self.assertEqual(beam.axes[-1].get_xlabel(),'Photon energy [eV]')
        self.assertTrue(any(openings in text.get_text() for text in beam.texts))
        self.assertFalse(beam.axes[1].texts)
        missing = dict(traces[2],metrics={'Transient':dict(energy_centroid_eV=None,resolving_power=None,
                                                           focus_hits=200,passband_hits=0)})
        gaps = create_transient_preview_figure(dict(frame,traces=[*traces[:2],missing,*traces[3:]]),beam_view)
        self.assertIn('1 missing · No samples in ±2% energy band',gaps.axes[1].texts[0].get_text())
        self.assertIn('Try higher Sampling',gaps.axes[2].texts[0].get_text())

        for item in (frame,dict(frame,thermal_energy_eV=[None,None,*photon_energies[2:]])):
            thermal = create_transient_preview_figure(item,thermal_view)
            temperature = thermal.axes[1].lines[0]
            np.testing.assert_array_equal(temperature.get_xdata(),photon_energies[2:])
            np.testing.assert_array_equal(temperature.get_ydata(),[row['transient_surface_c'] for row in thermal_rows[2:]])
            self.assertEqual(thermal.axes[-1].get_xlabel(),'Photon energy [eV]')

        hysteresis = create_transient_preview_figure(dict(frame,settings=dict(settings,mode='hysteresis')),beam_view)
        np.testing.assert_array_equal(hysteresis.axes[1].lines[2].get_xdata(),times)
        self.assertEqual(hysteresis.axes[-1].get_xlabel(),'Time [s]')

    def test_end_face_readings_survive_transient_plots_and_csv(self):
        load=dict(optic_bounds_mm=((-10.,10.),(-20.,20.)),x_edges=np.array([-2.,2.]),
                  y_edges=np.array([9.,15.]),watts={'absorbed':np.array([[12.]])},meridional_sign=-1)
        properties=THERMAL_MATERIALS['Si']
        model=VariableHeatCapacityHistory([load],153.,2330.,properties.specific_heat_reference,20.,grid=(9,13,7))
        snapshots=[ScanSnapshot(time,0,leg) for time,leg in ((0.,'Pre-hold'),(30.,'Pre-hold'),
                                                           (30.,'Forward'),(33.,'Upper hold'))]
        with patch.object(workbench,'_prepare_thermoelasticity',return_value=(
                lambda field:np.zeros((*field.shape,3)),None,None)):
            history,*_=workbench._transient_optic_history(model,[load],snapshots,20.,properties,cancel=lambda:None)
        rows=[dict(row,time_s=snapshot.time_s,leg=snapshot.leg,energy_eV=425.,undulator_k=1.,metrics={'Steady':{}})
              for row,snapshot in zip(history['rows'],snapshots)]
        self.assertEqual(history['end_face_probes_mm'],{'pt100_us_c':(0.,20.,0.),'pt100_ds_c':(0.,-20.,0.)})
        self.assertEqual(rows[1]['steady_pt100_us_c'],20.)
        self.assertEqual(rows[2]['transient_pt100_us_c'],20.)
        self.assertLess(rows[-1]['steady_pt100_ds_c'],rows[-1]['steady_pt100_us_c'])
        self.assertLess(20.,rows[-1]['transient_pt100_us_c'])
        self.assertLess(rows[-1]['transient_pt100_us_c'],rows[-1]['steady_pt100_us_c'])
        result=dict(rows=rows,mirror='M2',settings=dict(mode='full',cff=2.25))
        saved=create_transient_figure(result,TEMPERATURE_HOTSPOT_VIEW)
        frame=dict(phase='Transient conduction',completed=1,total=1,settings=result['settings'],
                   energies=[425.],harmonics=[1],bragg_settings=[],loads=[],traces=[],
                   temperatures=[dict(name='M2',rows=rows,time_s=[snapshot.time_s for snapshot in snapshots])])
        live=create_transient_preview_figure(frame,transient_preview_views(frame)[0])
        for figure in (saved,live):
            upstream=next(line for line in figure.axes[1].lines if 'PT100 US' in line.get_label())
            np.testing.assert_array_equal(upstream.get_ydata(),[row['transient_pt100_us_c'] for row in rows])
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'temperatures.csv'
            _export_scan_csv({'metadata':{'transient_scan':result}},path)
            with path.open(newline='') as handle:
                exported=list(csv.DictReader(handle))
            self.assertEqual(float(exported[-1]['steady_pt100_us_c']),rows[-1]['steady_pt100_us_c'])
            self.assertEqual(float(exported[-1]['transient_pt100_ds_c']),rows[-1]['transient_pt100_ds_c'])
            heatload_path=Path(output)/'load.npz'
            workbench._save_transient_heatload(heatload_path,{2:dict(load,budget={'absorbed_W':12.})})
            self.assertEqual(workbench._load_transient_heatload(heatload_path,{2})[2]['meridional_sign'],-1)

    def test_bragg_thermal_paths_reuse_the_same_pgm_geometry(self):
        document=workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        pair=workbench._heat_ml_pair(document)
        self.assertIsNotNone(pair)
        controls=workbench._heat_controls(document,{})
        tuning=dict(energy_eV=3000.,c_factor=2.8337272076775744,mirror_period_nm=4.8,grating_period_nm=4.8,
                    grating_order=2,theta_deg=2.6089784362728277,alpha_deg=1.360400756626815,
                    beta_deg=3.857556115918841,mirror_relative_response=.86,grating_relative_response=.92,
                    throughput_unpolarized=.09)
        with patch.object(workbench,'_heat_ml_operating_point',side_effect=AssertionError('The PGM was tuned twice')):
            load,reference=workbench._heat_geometry(document,controls,3000.,None,True,[],ml_tuning=tuning)
            trace,_=workbench._heat_geometry(document,controls,3000.,2.25,True,[],scan_ml=True,ml_tuning=tuning)
        self.assertEqual(reference['ml_tuning'],tuning)
        for index in pair:
            np.testing.assert_array_equal(load[index]['origin'],trace[index]['origin'])
            np.testing.assert_array_equal(load[index]['basis'],trace[index]['basis'])
        energies,_=scan_grid(dict(SCAN_DEFAULTS,start_eV=3000.,stop_eV=3100.,harmonic=3,bragg=True,cff=None))
        self.assertEqual((energies[0],energies[-1]),(3000.,3100.))

    def test_on_bragg_scan_traces_a_variable_c_and_preserves_gaps_in_exports(self):
        import csv

        rml = ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml'
        tunings = {4050.: dict(c_factor=4.44, half_power_overlap=True),
                   4150.: dict(c_factor=4.65, half_power_overlap=False)}

        def bragg_setting(document, cfg, energy, cancel, notify):
            notify('Check RCWA alignment',1.)
            if energy not in tunings:
                raise ValueError('No common physical setting.')
            return tunings[energy]

        def trace(job, *_args):
            metrics = {key: .5 for key in workbench.RESULT_FIELDS}
            return {workbench._SCAN_INTERNAL: metrics}, None, 1., 2., 1, {}

        with tempfile.TemporaryDirectory() as output:
            cfg = workbench.validate_config(dict(rml_path=str(rml),
                diode_dir=str(ROOT/'files'), output_dir=output, energy_min_ev=4050.,
                energy_max_ev=4150., energy_step_ev=50., max_ray_processes=1, mode='SURVEY',
                adaptive_rays=False), require_files=False)
            events = []
            with (patch.object(workbench,'_apply_config'),
                  patch.object(workbench,'energy_grid',return_value=np.array([4050.,4100.,4150.])),
                  patch.object(workbench,'_internal_source_profile_jobs',return_value=(
                      [workbench.ScanJob(5,energy) for energy in (4050.,4100.,4150.)], {})),
                  patch.object(workbench,'_thermal_bragg_setting',side_effect=bragg_setting),
                  patch.object(workbench,'_trace_operating_point',side_effect=trace) as traced):
                bundle = workbench._engine_scan_points(
                    {'engine':workbench._SCAN_INTERNAL,'on_bragg':True}, cfg,
                    events.append, lambda _:None, cache=None)
            self.assertEqual([call.args[0][3] for call in traced.call_args_list], [4.44, 4.65])
            self.assertEqual(bundle['metadata']['mode'], 'PRECISION')
            self.assertEqual(bundle['metadata']['bragg_curve']['half_power_overlap'], [True,None,False])
            self.assertEqual(bundle['exact_mask'].tolist(), [[True,False,True]])
            self.assertIn('Bragg alignment', bundle['metadata']['scan_stages']['steps'])
            self.assertNotIn('RCWA component maps', bundle['metadata']['scan_stages']['steps'])

            path = Path(workbench.save_result(bundle, output))
            reopened = workbench.load_result(path)
            curve = workbench.create_plot_figure(reopened, kind='bragg')
            np.testing.assert_equal(curve.axes[0].lines[0].get_ydata(), [4.44,np.nan,4.65])
            self.assertEqual(curve.axes[0].lines[1].get_marker(), 'D')
            performance = workbench.create_plot_figure(reopened, kind='curve', metric='beamline_flux')
            trace_points = [line for line in performance.axes[0].lines if line.get_marker()=='.']
            np.testing.assert_array_equal(trace_points[0].get_xdata(), [4050.,4150.])
            self.assertFalse(any(line.get_marker()=='D' for line in performance.axes[0].lines))
            self.assertEqual(performance._supxlabel.get_text(), 'Unavailable energies left blank · 1')
            exported = Path(workbench.export_result_csv(reopened,Path(output)/'export.csv'))
            for file,delimiter in ((path.with_suffix('.txt'),'\t'),(exported,';')):
                with file.open(encoding='utf-8-sig',newline='') as handle:
                    reader = csv.DictReader(handle, delimiter=delimiter)
                    self.assertEqual(reader.fieldnames[:3],['harmonic','energy_eV','c'])
                    rows = list(reader)
                self.assertEqual([row['c'] for row in rows], ['4.44','','4.65'])
                self.assertEqual([row['bragg_half_power_overlap'] for row in rows], ['True','','False'])
                self.assertEqual(rows[1]['bragg_unavailable_reason'], 'No common physical setting.')

    def test_pgm_component_raster_uses_rml_coatings_and_ignores_source_harmonics(self):
        from matplotlib.collections import QuadMesh

        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml')
        controls = workbench._heat_controls(document,{})
        models = workbench._pgm_component_models(document,controls)
        self.assertEqual(len(models['grating'].layers),1)
        self.assertIsNotNone(models['mirror'])
        grating = next(item for item in document['components'] if item['name']==models['grating_name'])
        params = workbench._layout_parameters(grating)
        for key,value in dict(surfaceCoating='3',numberLayer='2',materialCoating2='Cr',
                densityCoating2='7.18',thicknessCoating2='2',materialTopLayer='C',
                densityTopLayer='2.26',thicknessTopLayer='4').items():
            params.setdefault(key,dict(id=key,attributes={'unit':'nm'} if key.startswith('thickness') else {}))
            params[key]['text'] = value
        grating['parameters'] = list(params.values())
        models = workbench._pgm_component_models(document,controls)
        self.assertEqual([material.name for material,_ in models['grating'].layers],['Pt','Cr','C'])
        energies, cs = np.array([425.,450.]),np.array([2.25,2.5])
        efficiency, reflectivity = workbench._pgm_component_maps(models,energies,cs,lambda:None)
        self.assertTrue(np.all((efficiency>0.) & (efficiency<100.)))
        self.assertTrue(np.all((reflectivity>0.) & (reflectivity<100.)))

        shape = efficiency.shape
        bundle = dict(energies=energies,c_values=cs,harmonic=np.array([1,3]),fields={},
                      metadata=dict(config={},mode='SURVEY',engine=workbench._SCAN_INTERNAL),
                      allowed_mask=np.zeros(shape,dtype=bool),exact_mask=np.zeros(shape,dtype=bool))
        workbench._store_pgm_component_maps(bundle,models,efficiency,reflectivity)
        for field in workbench.DERIVED_MAP_FIELDS:
            figure = workbench.create_plot_figure(bundle,kind='map',metric=field)
            axis = figure.axes[0]
            self.assertEqual(sum(isinstance(a,QuadMesh) for a in axis.collections),1)
            self.assertIn('direct optic calculation',axis.format_coord(425.,2.25))
            self.assertNotIn('H1',axis.format_coord(425.,2.25))

    def test_ml_survey_traces_a_base_raster_before_refining_the_band(self):
        energies = np.arange(3700.,3900.,25.)
        factors = np.array([2.9,3.1,3.3,3.5,3.7])
        budget = 29

        def centre(energy):
            return 3.15+(energy-energies[0])*.0005

        def solve_guide(_document, _cfg, requested, *_args):
            return dict(model='test guide',energy_eV=requested,c=[centre(e) for e in requested],
                        half_power_overlap=[True]*len(requested),failures=[])

        def metrics(energy, c):
            signal = float(np.exp(-((c-centre(energy))/.08)**2))
            return {key:signal for key in workbench.RESULT_FIELDS}

        def trace(job, *_args):
            return {workbench._SCAN_INTERNAL:metrics(*job[2:4])}, None, 1., 2., 1, {}

        def components(_doc,_cfg,_models,grid_energies,grid_factors,*_args,**_kwargs):
            shape = (len(grid_factors),len(grid_energies))
            return np.full(shape,20.),np.full(shape,30.)

        def refined(_doc,_cfg,_models,grid_energies,grid_factors,_base,_guide,*_args):
            cs = np.sort(np.r_[grid_factors,grid_factors[:-1] + .1])
            shape = (len(cs),len(grid_energies))
            return cs,np.full(shape,20.),np.full(shape,30.),dict(step_c=.05,grating_points=72,mirror_points=72)

        def cache_get(key, _cfg, _energy, want_footprint):
            _, energy, c, _ = json.loads(key)
            if not want_footprint and energy==energies[0] and c in (centre(energy),factors[-1]):
                return {workbench._SCAN_INTERNAL:metrics(energy,c)},None,{}
            return None

        cache = SimpleNamespace(db=contextlib.nullcontext(),get=cache_get,
                                import_results=lambda *_:None,put=lambda *_:None)
        profile = [workbench.ScanJob(7,float(e),1.)
                   for e in np.r_[energies,(energies[:-1]+energies[1:])/2.]]
        rml = ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml'
        with tempfile.TemporaryDirectory() as output:
            cfg = workbench.validate_config(dict(rml_path=str(rml),output_dir=output,
                mode='SURVEY',max_ray_processes=1,adaptive_rays=False,
                survey_max_ray_points=budget,survey_validation_points=3),require_files=False)
            previews = []
            events = []
            with (patch.object(workbench,'_apply_config'),
                  patch.object(workbench,'SURVEY_MAX_RAY_POINTS',budget),
                  patch.object(workbench,'SURVEY_VALIDATION_POINTS',3),
                  patch.object(workbench,'energy_grid',return_value=energies),
                  patch.object(workbench,'cff_grid',return_value=factors),
                  patch.object(workbench,'_internal_source_profile_jobs',return_value=(profile,{})),
                  patch.object(workbench,'_parallel_ml_rcwa_guide',side_effect=solve_guide),
                  patch.object(workbench,'_parallel_pgm_component_maps',side_effect=components),
                  patch.object(workbench,'_adaptive_pgm_component_maps',side_effect=refined),
                  patch.object(workbench,'_trace_operating_point',side_effect=trace) as traced):
                result = workbench._engine_scan_points({'engine':workbench._SCAN_INTERNAL},
                    cfg,events.append,previews.append,cache)
            self.assertLessEqual(traced.call_count,budget)
            result = workbench.load_result(workbench.save_result(result,output))
        meta = result['metadata']
        base = meta['ml_survey_focus']['base_energy_columns']
        self.assertEqual((base[0],base[-1]),(energies[0],energies[-1]))
        self.assertLess(len(base),len(energies))
        traced_steps = [event.get('message') for event in events if event.get('type')=='stage']
        self.assertLess(traced_steps.index('Trace ML SURVEY base raster'),
                        traced_steps.index('SURVEY initial spectral support'))
        self.assertEqual(meta['internal_cache_hits'],2)
        self.assertGreater(int(result['allowed_mask'].sum()),budget)
        self.assertTrue(result['exact_mask'][-1,0])
        self.assertEqual(meta['ml_rcwa_curve_check']['missing_exact_points'],[])
        self.assertGreater(result['validation']['count'],0)
        untraced = result['allowed_mask'] & ~result['exact_mask']
        self.assertTrue(np.all(np.isfinite(result['fields']['transmission_percent'][untraced])))
        np.testing.assert_allclose(result['fields']['grating_efficiency_percent'][untraced],20.)
        self.assertEqual(meta['rcwa_component_maps']['raster_points']['grating_efficiency_percent'],
                         len(energies)*len(factors))
        adaptive = workbench.create_plot_figure(result,kind='map',metric='grating_efficiency_percent')
        self.assertIn('Δc down to 0.05',adaptive._supxlabel.get_text())
        self.assertIn('adaptive optic grid',adaptive.axes[0].format_coord(3700.,3.))
        figure = workbench.create_plot_figure(result,kind='map',metric='transmission_percent')
        self.assertGreater(len(figure.axes),1)
        self.assertIn('traced base energy columns',figure._supxlabel.get_text())
        self.assertIn('display interp.',figure.axes[0].format_coord(3762.5,3.6))
        first = previews[0]
        self.assertEqual(first['metadata']['source_profile']['selected_flux'],[1.]*len(energies))
        self.assertTrue(np.all(np.isfinite(first['fields']['source_flux'][first['allowed_mask']])))

    def test_adaptive_c_recovers_peak_between_base_rows_and_preserves_full_domain(self):
        c_base = np.array([1.1,1.3,1.5,1.7,1.9,2.1])
        c_fine = workbench._adaptive_pgm_map_axis(c_base,.01,1)

        def peak(c):
            return 25. * np.exp(-((c-1.36)/.018)**2) + .1

        def optics(models,_energy,c_values,_cancel,**_kwargs):
            a = np.full((len(c_values),1),np.nan)
            b = np.full_like(a,np.nan)
            if models['grating']:
                a[:,0] = peak(c_values)
            if models['mirror']:
                b[:,0] = peak(c_values)
            return a,b

        job = (0,'RCWA component maps',950.,1.36,c_base,c_fine,dict(grating=True,mirror=True),
               peak(c_base),.22,.01)
        with patch.object(workbench,'_pgm_component_maps',side_effect=optics):
            grating,mirror,count,base = workbench._evaluate_adaptive_pgm_column(job,{},dict(output_dir='.'),lambda:None)
        self.assertEqual(base,len(c_base))
        self.assertGreater(count,base)
        self.assertLess(count,len(c_fine))
        self.assertTrue(np.isfinite(grating).all())
        np.testing.assert_array_equal(grating[np.searchsorted(c_fine,c_base)],peak(c_base))
        self.assertAlmostEqual(c_fine[np.argmax(grating)],1.36)
        self.assertAlmostEqual(grating.max(),25.1)
        np.testing.assert_array_equal(mirror,peak(c_fine))

    def test_monodesign_samples_grating_peak_when_nominal_bragg_is_outside_map(self):
        c_base = np.arange(1.5, 5.1, .5)
        c_fine = workbench._adaptive_pgm_map_axis(c_base, .01, 1)

        def grating_peak(c):
            return 25. * np.exp(-((c - 2.55) / .12)**2) + .1

        def optics(models, _energy, c_values, _cancel, **_kwargs):
            grating = grating_peak(c_values) if models['grating'] else np.full(len(c_values), np.nan)
            mirror = np.ones(len(c_values))
            return grating[:, None], mirror[:, None]

        job = (0, 'RCWA component maps', 4750., 12., c_base, c_fine, dict(grating=True, mirror=True),
               grating_peak(c_base), .6, .01, True)
        with patch.object(workbench, '_pgm_component_maps', side_effect=optics):
            grating, _, count, base = workbench._evaluate_adaptive_pgm_column(
                job, {}, dict(output_dir='.'), lambda: None)

        self.assertEqual(base, len(c_base))
        self.assertGreater(count, base)
        self.assertLess(count, len(c_fine))
        self.assertAlmostEqual(c_fine[np.argmax(grating)], 2.55)
        self.assertAlmostEqual(grating.max(), 25.1)
        np.testing.assert_array_equal(grating[np.searchsorted(c_fine, c_base)], grating_peak(c_base))

    def test_ml_base_raster_keeps_both_halves_of_each_harmonic(self):
        energies = np.array([100.,110.,120.,160.,170.,180.])
        harmonics = np.array([1,1,1,3,3,3])
        allowed = np.ones((2,6),bool)
        branches, selected = workbench._ml_survey_base_columns(
            energies,harmonics,np.array([0,1,2,6,7,8]),allowed,np.full(6,2),8,2)
        np.testing.assert_array_equal(selected,[0,2,3,5])
        jobs = [workbench.ScanJob(int(h),float(e)) for h,e in zip(harmonics,energies)]
        factors = [1.5,1.7]
        values = {}
        for i in selected:
            for c in factors:
                point = workbench.GridPoint(c,jobs[i])
                fields = dict.fromkeys(workbench.SURROGATE_FIELDS,1. if i<3 else 10.)
                values[workbench.point_key(point)] = workbench.GridValue(
                    point,workbench.ScanResult(jobs[i].harmonic,jobs[i].energy_eV,runtime_s=0.,
                        source_flux=1.,axuv_current_A=0.,gaasp_current_A=0.,auplate_current_A=0.,**fields))
        model = workbench._MLSurveyRaster(jobs,factors,allowed,branches,selected,values)
        np.testing.assert_allclose(model.fields['transmission_percent'][0],[1.,1.,1.,10.,10.,10.])
        with self.assertRaisesRegex(ValueError,'at least 8'):
            workbench._ml_survey_base_columns(energies,harmonics,np.arange(6),allowed,np.full(6,2),7,2)

    def test_ml_map_support_traces_both_flanks_and_respects_harmonic_boundaries(self):
        energies=np.array([3900.,3950.,4000.,4050.])
        selected=[workbench.ScanJob(h,e) for h,e in zip((5,5,7,7),energies)]
        mids=[workbench.ScanJob(h,e) for h,e in ((5,3925.),(5,3975.),(7,4025.))]
        track=dict(energy_eV=energies,c=[4.1,4.2,4.3,None])
        _,centres,midpoints,standard,extra=workbench._ml_map_support(
            energies,selected,mids,track,np.array([3.,6.]),lambda *_:True)
        self.assertEqual([point.job.energy_eV for point in centres], [3900.,3950.,4000.])
        self.assertEqual([point.job.energy_eV for point in midpoints], [3925.])
        self.assertEqual(len(standard),6)
        self.assertEqual(len(extra),183)
        self.assertEqual([point.job.energy_eV for point in extra[0]],[4000.,4000.])
        np.testing.assert_allclose([point.cff for point in extra[0]], [4.29,4.31])
        self.assertTrue(any(np.isclose(point.cff,4.9) for pair in extra for point in pair))
        track['c'][1] = 4.65
        solve = unittest.mock.Mock(return_value={3925.:4.15})
        _,_,midpoints,_,_ = workbench._ml_map_support(
            energies,selected,mids,track,np.array([3.,6.]),lambda *_:True,solve_midpoints=solve)
        solve.assert_called_once_with([3925.])
        self.assertAlmostEqual(midpoints[0].cff,4.15)

    def test_pgm_survey_map_uses_stored_raster_and_marks_harmonic_boundary(self):
        energies = np.array([100., 125., 150., 175., 200., 225.])
        cs = np.array([1.5, 2.25, 4., 7.])
        harmonic = np.array([3, 3, 3, 3, 5, 5])
        field = 'transmission_percent'
        matrix = np.array([[.08, .08, .08, .08, .04, .04],
                           [.05, .05, .05, .05, .02, .02],
                           [.025, .025, .025, .025, .01, .01],
                           [.015, .015, .015, .015, .008, .008]])
        exact = np.zeros_like(matrix, dtype=bool)
        exact[[0, 3], 1:3] = True
        bundle = dict(energies=energies, c_values=cs, harmonic=harmonic, fields={field: matrix},
                      exact_mask=exact, exact_values=[
                          dict(energy_eV=energies[j], cff=cs[i], harmonic=harmonic[j],
                               transmission_percent=matrix[i,j], role='adaptive-1')
                          for i,j in zip(*np.where(exact))
                      ], metadata=dict(engine=workbench._SCAN_INTERNAL, mode='SURVEY'))

        figure = workbench.create_plot_figure(bundle, kind='map', metric=field, y_scale='linear')
        axis = figure.axes[0]
        self.assertIn('H3 → H5', [label.get_text() for label in axis.texts])
        self.assertEqual(len(axis.lines), 1)
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), [187.5, 187.5])
        # Hover through the same formatter used by the GUI. A modeled native
        # value and its adjacent displayed values should agree inside H3.
        for energy in (124., 125., 126., 151.):
            self.assertIn('z=0.05 % [H3', axis.format_coord(energy, 2.25))
        self.assertIn('z=0.05 % [H3', axis.format_coord(187.49, 2.25))
        self.assertIn('z=0.02 % [H5', axis.format_coord(187.51, 2.25))

    def test_ml_map_display_follows_the_bragg_band_with_separate_harmonics(self):
        energies=np.array([3900.,4000.,4100.,4200.])
        cs=np.array([3.,4.,5.,6.])
        harmonic=np.array([5,5,7,7])
        centres=[4.25,4.44,4.75,4.9]
        matrix=np.full((4,4),.01)
        rows=[]
        for energy,c,h,peak in zip(energies,centres,harmonic,(1.,1.,.4,.4)):
            for offset,scale in ((-.10,.15),(-.05,.65),(0.,1.),(.05,.65),(.10,.15)):
                rows.append(dict(energy_eV=energy,cff=c+offset,harmonic=h,transmission_percent=peak*scale,
                                 role='ML RCWA peak guide' if not offset else 'ML Bragg band sample'))
        bundle=dict(energies=energies,c_values=cs,fields={'transmission_percent':matrix},
                    harmonic=harmonic,exact_mask=np.ones((4,4),bool),
                    exact_values=rows,metadata=dict(ml_survey_focus={'bragg_offsets_c':[.05,.20]},
                        ml_rcwa_guide_track=dict(energy_eV=energies,c=centres)))
        pieces=workbench._map_display_pieces(energies,cs,matrix,harmonic)
        first,second=workbench._refine_map_pieces_with_exact_support(
            bundle,'transmission_percent',pieces,energies,cs,'linear')
        self.assertEqual(first[0][-1],second[0][0])
        self.assertEqual(first[0][-1],4050.)
        mid=np.argmin(abs(first[0]-3950.))
        centre=np.argmin(abs(first[1]-4.345))
        self.assertGreater(first[2][centre,mid],.7)
        self.assertAlmostEqual(np.nanmax(first[2][:,-1]),1.)
        self.assertAlmostEqual(np.nanmax(second[2][:,0]),.4)

    def test_live_ml_overview_scales_the_guide_before_raster_traces_arrive(self):
        from matplotlib.collections import LineCollection

        energies = np.array([3000.,3025.,3050.])
        centres = [2.8,2.85,2.9]
        peak_values = [.15,.1,.05]
        rows = [dict(energy_eV=e,cff=c,harmonic=7,transmission_percent=value,
                     spot_hor_um=25.,spot_ver_um=16.,role='ML RCWA peak guide',cache_hit=True)
                for e,c,value in zip(energies,centres,peak_values)]
        bundle = dict(energies=energies,c_values=np.array([1.5,4.]),harmonic=np.full(3,7),
            fields={},allowed_mask=np.ones((2,3),bool),exact_mask=np.zeros((2,3),bool),
            exact_values=rows,metadata=dict(engine=workbench._SCAN_INTERNAL,mode='SURVEY',
                partial=True,source_profile=dict(selected_flux=[1.e15,2.e15,3.e15]),
                ml_survey_focus=dict(bragg_offsets_c=[.1],exact_band_width_points=6)))
        figure = workbench.create_dashboard_figure(bundle,scale='power',y_scale='linear',live_scale_state={},
                                                  shared_spots=True)
        axes = {ax.get_gid():ax for ax in figure.axes}
        source = axes['dashboard_source_flux']
        np.testing.assert_array_equal(source.lines[0].get_ydata(),[1.e15,2.e15,3.e15])
        transmission = axes['dashboard_transmission_percent']
        guide = next(item for item in transmission.collections
                     if isinstance(item,LineCollection) and item.get_array() is not None)
        bar = axes['colorbar_transmission_percent']
        self.assertTrue(bar.axison)
        self.assertIs(guide.norm,bar._colorbar.norm)
        self.assertGreaterEqual(guide.norm.vmax,max(peak_values))
        self.assertEqual(axes['colorbar_spot_hor_um']._colorbar.norm.vmax,25.)
        from matplotlib.colors import LogNorm
        log_overview = workbench.create_dashboard_figure(bundle,scale='log',y_scale='linear',live_scale_state={})
        log_axes = {ax.get_gid():ax for ax in log_overview.axes}
        self.assertIsInstance(log_axes['colorbar_transmission_percent']._colorbar.norm,LogNorm)
        self.assertEqual(log_axes['dashboard_source_flux'].get_ylim(),source.get_ylim())
        self.assertEqual(log_axes['dashboard_source_flux'].get_yscale(),'linear')
        self.assertEqual(log_axes['dashboard_transmission_percent'].get_yscale(),transmission.get_yscale())
        y_log_overview = workbench.create_dashboard_figure(bundle,scale='power',y_scale='log',live_scale_state={})
        y_log_axes = {ax.get_gid():ax for ax in y_log_overview.axes}
        source_log = y_log_axes['dashboard_source_flux']
        self.assertEqual(source_log.get_yscale(),'log')
        np.testing.assert_array_equal(source_log.lines[0].get_ydata(),source.lines[0].get_ydata())
        self.assertEqual(y_log_axes['dashboard_transmission_percent'].get_yscale(),'log')
        self.assertIsInstance(y_log_axes['colorbar_transmission_percent']._colorbar.norm,type(guide.norm))

    def test_live_scan_overviews_show_only_the_six_performance_panels(self):
        energies = np.array([400.,425.,450.])
        cs = np.array([1.5,2.25])
        shape = (len(cs),len(energies))
        bundle = dict(energies=energies,c_values=cs,harmonic=np.ones(len(energies),dtype=int),
                      fields={field:np.ones(shape) for field in workbench.RESULT_FIELDS},
                      allowed_mask=np.ones(shape,dtype=bool),exact_mask=np.ones(shape,dtype=bool),
                      metadata=dict(engine=workbench._SCAN_INTERNAL,mode='PRECISION',partial=True))
        for kind,prefix in (('2d','energy_'),('dashboard','dashboard_')):
            with self.subTest(kind=kind):
                fig = workbench.create_plot_figure(bundle,kind=kind,live_scale_state={})
                actual = [ax.get_gid()[len(prefix):] for ax in fig.axes
                          if (ax.get_gid() or '').startswith(prefix)]
                self.assertEqual(tuple(actual), workbench.SCAN_OVERVIEW_FIELDS)

        bundle['metadata']['partial'] = False
        fig = workbench.create_plot_figure(bundle,kind='2d')
        self.assertEqual(len(fig.axes),9)
        self.assertIn('energy_axuv_current_A',[ax.get_gid() for ax in fig.axes])

    def test_ml_map_keeps_sparse_c_gaps_blank_even_with_a_bright_raster_row(self):
        energies = np.array([2500.,2550.,2600.])
        cs = np.array([1.2,2.5,4.,6.1])
        harmonic = np.full(3,5)
        centres = [2.4,2.45,2.5]
        raster = np.full((len(cs),len(energies)),.01)
        raster[1] = .8
        rows = [dict(energy_eV=e,cff=c+d,harmonic=h,transmission_percent=z,
                     role='ML RCWA peak guide' if d==0. else 'ML Bragg band sample')
                for e,c,h in zip(energies,centres,harmonic)
                for d,z in ((-.10,.1),(0.,1.),(.10,.3))]
        bundle = dict(energies=energies,c_values=cs,fields={'transmission_percent':raster},
                      harmonic=harmonic,exact_mask=np.ones_like(raster,dtype=bool),exact_values=rows,
                      metadata={'ml_survey_focus':{'bragg_offsets_c':[.05,.2]}})
        for scale in ('linear','Power (0.5)','log'):
            with self.subTest(scale=scale):
                basic = workbench._map_display_pieces(energies,cs,raster,harmonic,scale)
                ((energy,c,surface),) = workbench._refine_map_pieces_with_exact_support(
                    bundle,'transmission_percent',basic,energies,cs,scale)
                self.assertTrue(np.isnan(surface[(c>2.65)&(c<3.99)]).all())
                self.assertTrue(np.isnan(surface[(c>4.01)&(c<6.09)]).all())
                for e,centre in zip(energies,centres):
                    j = np.searchsorted(energy,e)
                    for offset,expected in ((-.10,.1),(0.,1.),(.10,.3)):
                        self.assertAlmostEqual(surface[np.searchsorted(c,centre+offset),j],expected)
                self.assertGreater(workbench._sample_display_grid(energy,c,surface,2525.,2.425,scale),.65)

    def test_bragg_width_uses_both_bracketed_flanks_without_bridging_to_distant_rows(self):
        samples = [(1.2,.95,'initial'),(1.9,.10,'initial'),(2.0,.60,'ML Bragg band sample'),
                   (2.1,1.,'ML RCWA peak guide'),(2.2,.70,'ML Bragg band sample'),
                   (2.3,.20,'ML Bragg band sample'),(4.,.30,'initial')]
        rows = [dict(energy_eV=3000.,harmonic=7,cff=c,transmission_percent=value,role=role)
                for c,value,role in samples]
        bundle = dict(energies=[3000.],harmonic=[7],c_values=[1.2,1.9,4.],exact_values=rows)
        [(energy,harmonic,c_peak,peak,left,right)] = workbench._bragg_band_widths(bundle)
        self.assertEqual((energy,harmonic,c_peak,peak),(3000.,7,2.1,1.))
        np.testing.assert_allclose([left,right,right-left],[1.98,2.24,.26])
        del rows[-2]
        _,_,_,_,left,right = workbench._bragg_band_widths(bundle)[0]
        self.assertAlmostEqual(left,1.98)
        self.assertTrue(np.isnan(right))
        outer,inner = workbench._bragg_flank_refinement_points(bundle,bundle['c_values'],lambda *_:True)
        np.testing.assert_allclose([p.cff for p in outer],[2.3])
        np.testing.assert_allclose([p.cff for p in inner],[1.95])

    def test_bragg_flanks_remain_visible_between_narrower_midpoint_profiles(self):
        energies = np.array([3900.,4000.])
        cs = np.array([3.,6.])
        harmonic = np.array([7,7])
        matrix = np.zeros((2,2))
        rows = []
        for energy,centre,profile in (
                (3900.,4.2,[(0.,1.),(.1,.8),(.2,.2)]),
                (3950.,4.25,[(0.,.65),(.1,.5)]),
                (4000.,4.3,[(0.,1.),(.1,.8),(.2,.2)])):
            for offset,value in profile:
                for c in sorted({centre-offset,centre+offset}):
                    rows.append(dict(energy_eV=energy,harmonic=7,cff=c,transmission_percent=value,
                                     role='ML Bragg band sample' if offset else 'ML RCWA peak guide'))
        bundle = dict(energies=energies,harmonic=harmonic,c_values=cs,
                      exact_mask=np.ones_like(matrix,dtype=bool),exact_values=rows,
                      fields={'transmission_percent':matrix},
                      metadata={'ml_survey_focus':{'bragg_offsets_c':[.1,.2]}})
        basic = workbench._map_display_pieces(energies,cs,matrix,harmonic)
        ((e,c,surface),) = workbench._refine_map_pieces_with_exact_support(
            bundle,'transmission_percent',basic,energies,cs,'linear')
        self.assertAlmostEqual(workbench._sample_display_grid(e,c,surface,3950.,4.25,'linear'),.65)
        self.assertAlmostEqual(workbench._sample_display_grid(e,c,surface,3950.,4.40,'linear'),.50)
        self.assertTrue(np.isnan(workbench._sample_display_grid(e,c,surface,3950.,4.8,'linear')))

    def test_bragg_wing_grid_continues_after_both_half_maximum_crossings(self):
        samples = [(2.,.10,'ML Bragg band sample'),(2.1,1.,'ML RCWA peak guide'),
                   (2.2,.10,'ML Bragg band sample')]
        rows = [dict(energy_eV=3000.,harmonic=7,cff=c,transmission_percent=value,role=role)
                for c,value,role in samples]
        bundle = dict(energies=[3000.],harmonic=[7],c_values=[1.8,2.65],exact_values=rows)
        offsets = workbench._bragg_wing_offsets(.6,.05)
        self.assertEqual(len(offsets),12)
        self.assertAlmostEqual(offsets[-1],.6)
        half_outer,half_inner = workbench._bragg_flank_refinement_points(
            bundle,bundle['c_values'],lambda *_:True)
        self.assertEqual(half_outer,[])
        wings,gaps = workbench._bragg_wing_refinement_points(
            bundle,bundle['c_values'],lambda *_:True,offsets)
        np.testing.assert_allclose([p.cff for p in wings],[1.9,2.3])
        np.testing.assert_allclose([p.cff for p in gaps],[2.05,2.15])

    def test_transmission_vs_c_uses_exact_samples_and_displays_both_half_maxima(self):
        energies=np.array([2500.,3000.])
        cs=np.array([1.2,2.,2.25,4.])
        rows=[dict(energy_eV=2500.,harmonic=5,cff=c,transmission_percent=value,role=role)
              for c,value,role in ((2.,.2,'ML Bragg band sample'),(2.1,1.,'ML RCWA peak guide'),
                                   (2.2,.2,'ML Bragg band sample'),(2.3,.04,'ML Bragg band sample'),
                                   (2.4,.09,'ML Bragg band sample'))]
        bundle=dict(energies=energies,harmonic=[5,7],c_values=cs,
                    exact_mask=np.array([[False,True],[True,True],[False,False],[True,False]]),
                    fields={'transmission_percent':np.array([[.15,.1],[.2,.3],[25.,20.],[0.,0.]])},
                    metadata={'ml_survey_focus':{'bragg_offsets_c':[.05,.1]},'config':{}},
                    exact_values=rows)
        sections=workbench._traced_transmission_sections(bundle)
        self.assertEqual(list(sections),[(2500.,5),(3000.,7)])
        np.testing.assert_array_equal(sections[(2500.,5)][0],[2.,2.1,2.2,2.3,2.4,4.])
        self.assertNotIn(2.25,sections[(2500.,5)][0])
        fig=workbench.create_plot_figure(bundle,kind='c_section',c_section=(2500.,5),scale='log')
        crossings=[float(line.get_xdata()[0]) for line in fig.axes[0].lines if line.get_linestyle()=='--']
        np.testing.assert_allclose(crossings,[2.0375,2.1625])
        self.assertEqual(fig.axes[0].get_yscale(),'log')

    def test_transient_heatload_cache_reuses_loads_after_timing_changes(self):
        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml')
        with tempfile.TemporaryDirectory() as output:
            cfg = dict(output_dir=output,current_mA=300.,front_width_mm=5.,front_height_mm=5.)
            job = (0,'Heatload',1300.,2.25,1,'Fine ×8',{3},(None,None))
            edges = np.array([-1.,0.,1.])
            load = np.array([[.25,.25],[.5,1.]])
            profile = {3:dict(optic_bounds_mm=[[-1.,1.],[-1.,1.]],budget={'absorbed_W':2.},
                              x_edges=edges,y_edges=edges,watts={'absorbed':load})}
            phases = unittest.mock.Mock(return_value=[(0,profile)])
            for rate,hold in ((10.,30.),(25.,5.)):
                scan = dict(cfg,rate_eV_s=rate,hold_s=hold)
                [(index,maps)] = list(workbench._transient_heatload_results(
                    document,scan,[job],phases,unittest.mock.Mock(),lambda *_:None,lambda:None))
                self.assertEqual(index,0)
                np.testing.assert_array_equal(maps[3]['watts']['absorbed'],load)
            phases.assert_called_once_with('Heatload',[job])
            path = workbench._transient_heatload_cache_path(document,cfg,job)
            for setting,value in (('current_mA',250.),('front_width_mm',4.)):
                self.assertNotEqual(path,workbench._transient_heatload_cache_path(document,dict(cfg,**{setting:value}),job))
            for position,value in ((2,1325.),(3,2.5),(4,3),(5,'Fine'),(6,{2,3})):
                changed = list(job)
                changed[position] = value
                self.assertNotEqual(path,workbench._transient_heatload_cache_path(document,cfg,changed))
            path.write_bytes(b'incomplete archive')
            self.assertIsNone(workbench._load_transient_heatload(path,{3}))
            list(workbench._transient_heatload_results(
                document,cfg,[job],phases,unittest.mock.Mock(),lambda *_:None,lambda:None))
            self.assertEqual(phases.call_count,2)
            np.testing.assert_array_equal(workbench._load_transient_heatload(path,{3})[3]['watts']['absorbed'],load)

    def test_bragg_combined_efficiency_refines_across_multiple_maxima(self):
        # A broad apparent winner on the sampled grid can hide a higher, narrower peak.
        def merit(angle):
            return np.exp(-((angle-.25)/.15)**2) + 1.1*np.exp(-((angle-.73)/.02)**2)

        knots = np.sort(np.r_[np.linspace(0.,1.,21),.719])
        self.assertAlmostEqual(knots[np.argmax([merit(angle) for angle in knots])], .25)
        angle = workbench._heat_ml_joint_maximum(knots, merit)
        self.assertAlmostEqual(angle, .73, places=5)
        self.assertGreater(merit(angle), merit(.25))

    def test_thermal_bragg_reuses_legacy_overlap_and_caches_marked_settings(self):
        document=workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        with tempfile.TemporaryDirectory() as output:
            cfg={'output_dir':output}
            tuning={'energy_eV':4000.,'c_factor':4.3}
            with patch.object(workbench,'_heat_geometry',return_value=([],{'ml_tuning':tuning})) as geometry:
                workbench._thermal_bragg_setting(document,cfg,4000.,lambda:None,lambda *_:None)
                self.assertTrue(geometry.call_args.kwargs['allow_outside_half_power'])
            with patch.object(workbench,'_heat_geometry',side_effect=AssertionError('The PGM was tuned twice')):
                legacy=workbench._thermal_bragg_setting(document,cfg,4000.,lambda:None,lambda *_:None)
            self.assertTrue(legacy['half_power_overlap'])

            tuning={'energy_eV':4200.,'c_factor':4.7,'half_power_overlap':False,'overlap_theta_deg':None}
            with patch.object(workbench,'_heat_geometry',return_value=([],{'ml_tuning':tuning})):
                workbench._thermal_bragg_setting(document,cfg,4200.,lambda:None,lambda *_:None)
            saved=workbench._thermal_bragg_setting(document,cfg,4200.,lambda:None,lambda *_:None)
            self.assertEqual(saved,tuning)

    def test_fast_trace_and_component_map_share_the_same_chief_rcwa_cache(self):
        document=workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        controls=workbench._heat_controls(document,{})
        geometry,_=workbench._heat_geometry(document,controls,3000.,2.8,True,[],scan_ml=True)
        grating=geometry[workbench._heat_ml_pair(document)[1]]
        profile=workbench._heat_grating(grating)
        with tempfile.TemporaryDirectory() as output:
            cachedir=Path(output)
            with patch.object(workbench,'_ml_scan_solve_chief',return_value=np.array([.12,.14])):
                workbench._ml_scan_chief_efficiency(profile,3000.,grating['scan_incidence_deg'],
                                                    grating['order'],cachedir)
            workbench._ml_scan_chief_efficiency.cache_clear()
            with patch.object(workbench,'_ml_scan_solve_chief',side_effect=AssertionError('Repeated RCWA solve')):
                models=workbench._pgm_component_models(document,controls)
                transmission,_=workbench._pgm_component_maps(
                    models,[3000.],[2.8],lambda:None,cachedir=cachedir)
            self.assertAlmostEqual(transmission[0,0],13.)

    def test_accurate_trace_reuses_only_covered_validated_rcwa_tables(self):
        document=workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        controls=workbench._heat_controls(document,{})
        geometry,_=workbench._heat_geometry(document,controls,3000.,2.8,True,[],scan_ml=True)
        grating=geometry[workbench._heat_ml_pair(document)[1]]
        energy=np.linspace(2999.,3001.,41)
        angle=np.linspace(1.05,1.10,len(energy))
        shared={}
        selected=.125

        def response(profile,mesh,*args,**kwargs):
            result=np.zeros((2,len(mesh['orders'])))
            result[:,mesh['orders']==grating['order']]=selected
            return result

        def solve(angles):
            return workbench._heat_rcwa_table(grating,energy,angles,np.ones_like(angles),'Standard',
                      None,lambda *_:None,lambda:None,full_band=True,shared=shared)

        with patch.object(workbench,'_heat_rcwa_point',side_effect=response):
            original=solve(angle)
            reused=solve(angle+.001)
            self.assertTrue(reused[-1]['shared_table_reused'])
            np.testing.assert_array_equal(original[3],reused[3])
            selected=.13
            inaccurate=solve(angle+.001)
            self.assertFalse(inaccurate[-1].get('shared_table_reused',False))
            outside=solve(angle+.1)
            self.assertFalse(outside[-1].get('shared_table_reused',False))
            self.assertTrue(outside[4].all())

    def test_heatload_dialog_stays_on_the_buttons_monitor(self):
        bounds=(-1600,-180,0,720)
        anchor=(-460,660,-340,695)
        x,y=desktop._workbench_dialog_position(anchor,350,260,bounds)
        self.assertEqual((x,y),(-460,392))
        self.assertEqual(desktop._workbench_dialog_position((-200,40,-80,70),350,260,bounds),
                         (-358,78))
        button=SimpleNamespace(winfo_rootx=lambda:-460,winfo_rooty=lambda:660,winfo_fpixels=lambda unit:96,
                               winfo_width=lambda:120,winfo_height=lambda:35)
        popup=SimpleNamespace(update_idletasks=lambda:None,winfo_reqwidth=lambda:338,winfo_reqheight=lambda:220,
                              deiconify=lambda:None,grab_set=lambda:None,focus_set=lambda:None,
                              maxsize=lambda width,height:None)
        with patch.object(desktop,'_workbench_tooltip_bounds',return_value=bounds) as monitor, \
                patch.object(desktop,'_set_workbench_window_position') as place:
            desktop._show_workbench_anchored_dialog(popup,button)
        monitor.assert_called_once_with(button,(-400,677))
        place.assert_called_once_with(popup,-460,392)

    def test_transient_energy_grid_pairs_the_ramps_and_holds(self):
        energies,snapshots=scan_grid(dict(SCAN_DEFAULTS,rate_eV_s=100.,hold_s=2.,step_eV=26.,prehold_s=0.))
        self.assertEqual((energies[0],energies[-1]),(425.,1200.))
        self.assertLessEqual(np.diff(energies).max(),26.)
        forward=[s for s in snapshots if s.leg=='Forward']
        reverse=[s for s in snapshots if s.leg=='Reverse']
        self.assertEqual([s.index for s in forward],[s.index for s in reverse[::-1]])
        self.assertEqual(forward[-1].time_s,7.75)
        self.assertEqual(reverse[0].time_s,9.75)
        self.assertEqual(snapshots[-1].time_s,19.5)
        self.assertTrue(all(b.time_s>=a.time_s for a,b in zip(snapshots,snapshots[1:])))
        _, long_hold = scan_grid(dict(SCAN_DEFAULTS,hold_s=30.,prehold_s=0.),response_time_s=.5)
        upper_hold=[s.time_s for s in long_hold if s.leg=='Upper hold']
        self.assertEqual((upper_hold[0],upper_hold[-1]),(8.,37.75))

    def test_transient_heat_modes_keep_memory_and_integrate_a_linear_ramp(self):
        item=dict(optic_bounds_mm=((-10.,10.),(-30.,30.)),
                  x_edges=np.array([-1.,1.]),y_edges=np.array([-1.,1.]))
        maps=[dict(item,watts={'absorbed':np.array([[power]])}) for power in (0.,1.,2.)]
        model=CuboidThermalHistory(maps,153.,2330.*754.,grid=(13,17,9))
        start=model.steady(0)
        np.testing.assert_array_equal(model.advance(start,0,0,1.),start)
        end=model.advance(start,0,2,.5)
        midpoint=model.advance(start,0,1,.25)
        np.testing.assert_allclose(model.advance(midpoint,1,2,.25),end,rtol=1.e-10,atol=1.e-15)
        self.assertGreater(model.surface(end).max(),0.)
        self.assertLess(model.surface(end).max(),model.surface(model.steady(2)).max())
        np.testing.assert_allclose(model.advance(end,2,2,60.),model.steady(2),rtol=1.e-10,atol=1.e-15)
        np.testing.assert_array_equal(model.surface(end)[:,[0,-1]],0.)

    def test_local_heat_capacity_reproduces_constant_modes_and_changes_transient_rates(self):
        patch = dict(optic_bounds_mm=((-10.,10.),(-30.,30.)),
                     x_edges=np.array([-1.,1.]),y_edges=np.array([-2.,2.]))
        maps = [dict(patch,watts={'absorbed':np.array([[power]])}) for power in (0.,100.)]
        grid = (9,13,7)
        fixed = CuboidThermalHistory(maps,1434.75,2330.*754.,grid=grid)
        reference = MaterialReference('Constant heat capacity',(-200.,100.),
                                      lambda t: np.full_like(t,754.))
        constant = VariableHeatCapacityHistory(maps,1434.75,2330.,reference,-195.,
                                               grid=grid,tolerance_c=.00015)
        silicon = VariableHeatCapacityHistory(maps,1434.75,2330.,
            THERMAL_MATERIALS['Si'].specific_heat_reference,-195.,grid=grid,tolerance_c=.00015)
        for start,end in ((0,1),(1,0)):
            old = fixed.surface(fixed.advance(fixed.steady(start),end,end,.018))
            new = constant.surface(constant.advance(constant.steady(start),end,end,.018))
            np.testing.assert_allclose(new,old,atol=.0015,rtol=0.)
            cold_cp = silicon.surface(silicon.advance(silicon.steady(start),end,end,.018))
            self.assertGreater((cold_cp.max()-new.max())*(1 if end else -1),.01)
        np.testing.assert_allclose(silicon.surface(silicon.steady(1)),fixed.surface(fixed.steady(1)))

    def test_both_transient_grids_include_a_shutter_closed_prehold(self):
        settings=dict(SCAN_DEFAULTS,start_eV=425.,stop_eV=475.)
        energies,round_trip=scan_grid(settings)
        full=full_scan_snapshots(energies,np.ones(len(energies),dtype=int),settings)
        for snapshots in (round_trip,full):
            self.assertEqual([(point.time_s,point.leg) for point in snapshots[:3]],
                             [(0.,'Pre-hold'),(30.,'Pre-hold'),(30.,'Forward')])
        with self.assertRaisesRegex(ValueError,'pre-hold'):
            scan_grid(dict(settings,prehold_s=-1.))

    def test_optic_geometry_settings_follow_the_rml_path_and_optic_uuid(self):
        wb = desktop.BeamlineWorkbench
        document = dict(summary={'path':str(RML)},rml_sha256='revision-one',
                        components=[dict(type='Plane Mirror',name='M2',attributes={'uuid':'m2'})])
        profile = dict(kind='cuboid',width_mm=40.,length_mm=100.,height_mm=25.)
        path,optic = wb._optic_profile_key(document,0)
        with tempfile.TemporaryDirectory() as directory:
            owner = object.__new__(wb)
            owner._settings_file = Path(directory)/'settings.json'
            store,_ = owner._optic_profile_store()
            workbench._atomic_json(store,{path:{optic:profile}})
            updated = dict(document,rml_sha256='revision-two')
            self.assertEqual(wb._optic_profiles(owner,updated,[0]),{'0':profile})
            copied = dict(document,summary={'path':str(RML.with_name('another.rml'))})
            self.assertEqual(wb._optic_profiles(owner,copied,[0]),{})

    def test_grouped_optics_reuse_and_share_geometry_by_uuid(self):
        wb = desktop.BeamlineWorkbench
        files = ROOT/'files'
        pgm = workbench.inspect_rml(files/'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml')
        ml = workbench.inspect_rml(files/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        dcm = workbench.inspect_rml(files/'rml/Section_12'/'U17-DCM-CAT.rml')
        cat = workbench.inspect_rml(files/'rml/Section_12'/'U17-PGM-CAT.rml')
        with tempfile.TemporaryDirectory() as directory:
            owner = object.__new__(wb)
            owner._settings_file = Path(directory)/'settings.json'
            owner._beamline_library = {
                'SOTEXS':{'Pt':pgm['summary']['path'],'ML':ml['summary']['path']},
                'EMIL':{'DCM':dcm['summary']['path'],'PGM':cat['summary']['path']},
            }
            path,optic = owner._optic_profile_key(pgm,3)
            profile = dict(kind='tee',width_mm=70.,length_mm=650.,height_mm=60.,
                           web_width_mm=50.,flange_thickness_mm=12.)
            store,_ = owner._optic_profile_store()
            workbench._atomic_json(store,{path:{optic:profile}})
            self.assertEqual(owner._optic_profiles(ml,[3,4]),{'3':profile})
            report = owner._optic_geometry_profile_report(ml,{3,4})
            warning,links = owner._optic_geometry_warning_content(ml,{3,4},report)
            self.assertIn('RML-based cuboid approximation',warning)
            self.assertEqual(links,((4,'PG'),))
            self.assertEqual(owner._optic_geometry_warning_content(ml,{3},report),('',()))
            self.assertEqual(owner._optic_geometry_warning_content(ml,set(),report),('',()))
            targets = owner._optic_profile_targets(owner._optic_profile_documents(ml),3)
            self.assertEqual(len(targets),2)

            _,saved = owner._optic_profile_store()
            invalid = workbench.OpticProfile(**dict(profile,web_width_mm=20.))
            with self.assertRaisesRegex(ValueError,'web must be at least'):
                owner._save_optic_profile(store,saved,targets,invalid,share=True)
            self.assertEqual(owner._optic_profile_store()[1],{path:{optic:profile}})

            changed = dict(profile,height_mm=62.,length_mm=700.)
            owner._save_optic_profile(store,saved,targets,workbench.OpticProfile(**changed),share=True)
            self.assertEqual(owner._optic_profiles(pgm,[3]),{'3':changed})
            self.assertEqual(owner._optic_profiles(ml,[3]),{'3':changed})
            _,saved = owner._optic_profile_store()
            owner._save_optic_profile(store,saved,targets,None,share=False)
            self.assertEqual(owner._optic_profiles(ml,[3]),{})
            self.assertEqual(owner._optic_profiles(pgm,[3]),{'3':changed})
            report = owner._optic_geometry_profile_report(ml,{3})
            self.assertEqual(owner._optic_geometry_warning_content(ml,{3},report)[1],((3,'Premirror M2'),))

            # EMIL uses generic component names across different optical branches.
            emil = owner._optic_profile_targets(owner._optic_profile_documents(cat),2)
            self.assertEqual(len(emil),1)

    @unittest.skipUnless(importlib.util.find_spec('skfem'), 'Cooling requires scikit-fem')
    def test_t_profile_controls_thermal_and_elastic_domains(self):
        optical = ((-10.,10.),(-20.,20.))
        settings = dict(kind='tee',width_mm=32.,length_mm=46.,height_mm=15.,
                        web_width_mm=20.,flange_thickness_mm=4.)
        with self.assertRaisesRegex(ValueError,'cover the optical'):
            mechanical_profile(dict(settings,web_width_mm=19.),optical)
        profile,_ = mechanical_profile(settings,optical)
        outline = np.asarray(profile.section_outline_mm())
        np.testing.assert_array_equal(outline[outline[:,1]==7.5],[[-10.,7.5],[10.,7.5]])
        np.testing.assert_array_equal(outline[outline[:,1]==-7.5],[[16.,-7.5],[-16.,-7.5]])
        self.assertFalse(profile.contains_section(12.,7.4))
        self.assertTrue(profile.contains_section(12.,-7.4))
        item = dict(element={'kind':'mirror','name':'T mirror'},optic_bounds_mm=optical,
                    x_edges=np.array([-10.,10.]),y_edges=np.array([-5.,5.]),
                    watts={'absorbed':np.array([[12.]])},mechanical_profile=settings,meridional_sign=1)
        properties = THERMAL_MATERIALS['Si']
        model = TProfileThermalHistory([item],1434.75,2330.,properties.specific_heat_reference,
                                       -195.,profile=profile,grid=(13,19,11))
        steady = model.steady(0)
        self.assertAlmostEqual(model.loads[0][1].sum(),12.)
        self.assertGreater(model.surface(steady).max(),0.)
        web_edges = np.abs(model.x)==10.
        cooled_levels = model.z>=profile.shoulder_mm
        np.testing.assert_array_equal(steady[cooled_levels][:,:,web_edges],0.)
        np.testing.assert_array_equal(steady[-1,:,[0,-1]],0.)
        self.assertGreater(steady[0,:,[0,-1]].max(),0.)
        self.assertGreater(steady[0,:,web_edges].max(),0.)
        heated = model.advance(np.zeros_like(steady),0,0,.01)
        self.assertLess(model.surface(heated).max(),model.surface(steady).max())
        self.assertGreater(model.surface(heated).max(),0.)
        result = workbench._cooling_fem(item,-195.)
        self.assertEqual(result['absorbed_W'],12.)
        self.assertEqual(result['profile_kind'],'tee')
        self.assertAlmostEqual(np.ptp(result['grid_z_mm']),15.)
        self.assertGreater(len(result['boundary_faces']),0)
        self.assertGreater(result['peak_temperature_c'],-195.)
        self.assertGreater(result['temperature_c'][0,:,[0,-1]].max(),-195.)
        self.assertGreater(result['max_displacement_um'],0.)
        x,y,height = workbench._thermal_face_height(result,('plane',))
        np.testing.assert_allclose(x[[0,-1]],[-10.,10.])
        self.assertEqual(height.shape,(len(x),len(y)))
        with patch.object(workbench,'_prepare_thermoelasticity',return_value=(
                lambda field:np.zeros((*field.shape,3)),None,None)):
            _,meshes,steady_faces,transient_faces=workbench._transient_optic_history(
                model,[item],[ScanSnapshot(0.,0,'Forward'),ScanSnapshot(.01,0,'Upper hold')],-195.,properties)
        np.testing.assert_allclose(meshes[0][[0,-1]],[-10.,10.])
        shape = (1,len(meshes[1]),len(meshes[0]),3)
        self.assertEqual(steady_faces[0].shape,shape)
        self.assertEqual(transient_faces[0][.01].shape,shape)
        self.assertEqual(result['end_face_probes_mm'],{'pt100_us_c':(0.,-23.,0.),'pt100_ds_c':(0.,23.,0.)})
        self.assertAlmostEqual(result['pt100_us_c'],result['pt100_ds_c'])
        self.assertGreater(result['pt100_us_c'],-195.)
        plotted=create_cooling_figure(dict(result,pt100_ds_c=result['pt100_us_c']),'Temperature field')
        scale=plotted.axes[1]
        marks=[line for line in scale.lines if line.get_marker() in ('o','s','^')]
        self.assertEqual(len(marks),3)
        self.assertEqual(marks[0].get_ydata()[0],marks[1].get_ydata()[0])
        self.assertNotEqual(marks[0].get_xdata()[0],marks[1].get_xdata()[0])
        self.assertNotEqual(scale.texts[0].xy[1],scale.texts[1].xy[1])
        self.assertEqual(marks[-1].get_ydata()[0],1.)
        with tempfile.TemporaryDirectory() as output:
            path=Path(output)/'temperature_field.csv'
            export_plot_csv(plotted,path)
            with path.open(encoding='utf-8-sig',newline='') as handle:
                exported=list(csv.DictReader(handle))
        units='Temperature [°C]'
        self.assertGreater(len(exported),1)
        self.assertEqual(list(exported[0])[:4],['Width [mm]','Length [mm]','Height [mm]',units])
        self.assertEqual([float(exported[0][f'{key} · {units}']) for key in ('PT100 US','PT100 DS','Surface peak')],
                         [result['pt100_us_c'],result['pt100_us_c'],result['peak_temperature_c']])
        self.assertEqual(exported[1][f'PT100 US · {units}'],'')

    @unittest.skipUnless(importlib.util.find_spec('skfem'), 'Cooling requires scikit-fem')
    def test_thermoelasticity_applies_the_local_young_modulus(self):
        nodes = np.linspace(0.,.04,5)
        z,y,x = np.meshgrid(nodes,nodes,nodes,indexing='ij')
        temperature = 40.*(x/.04)**2*(y/.04)*(1.+z/.04)
        material = ThermalMaterial('Test substrate',(0.,100.),lambda t: np.full_like(t,2.e-6),
                                   lambda t: np.full_like(t,100.),130.,.28,'')
        constant = MaterialReference('Uniform stiffness',(0.,100.),lambda t:np.full_like(t,200.))
        graded = MaterialReference('Stiffness gradient',(0.,100.),lambda t:100.+2.*t)
        def solve(properties):
            solver,*_ = _prepare_thermoelasticity(nodes,nodes,nodes,properties,0.)
            return solver(temperature)
        baseline = solve(material)
        np.testing.assert_allclose(solve(replace(material,young_modulus_reference=constant)),
                                   baseline,atol=1.e-12)
        self.assertGreater(np.max(np.abs(solve(replace(material,young_modulus_reference=graded))-baseline)),
                           1.e-8)

    def test_full_scan_carries_both_harmonics_at_one_energy_and_holds_on_the_new_one(self):
        ranges={1:(425.,1300.),3:(1275.,3900.)}
        energies,harmonics=full_scan_points([1200.,1400.],[1,3],ranges)
        np.testing.assert_array_equal(energies,[1200.,1300.,1300.,1400.])
        np.testing.assert_array_equal(harmonics,[1,1,3,3])
        snapshots=full_scan_snapshots(energies,harmonics,dict(SCAN_DEFAULTS,hold_s=2.,prehold_s=0.))
        self.assertEqual([(s.index,s.leg,s.time_s) for s in snapshots[:3]],
                         [(0,'Forward',0.),(1,'Forward',1.),(2,'Harmonic change',1.)])
        self.assertTrue(all(s.index==2 and s.leg=='Harmonic hold' for s in snapshots[3:-1]))
        self.assertEqual(snapshots[-2].time_s,3.)
        self.assertEqual(snapshots[-1].time_s,4.)
        with self.assertRaisesRegex(ValueError,'no common tuning energy'):
            full_scan_points([1200.,1400.],[1,3],{1:(425.,1250.),3:(1275.,3900.)})

    def test_dipole_sideview_shows_source_divergence_to_first_aperture(self):
        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_15/ENERGIZE_SH.rml')
        layout = workbench.build_beamline_layout(document)
        guide = layout['beam_guide']
        self.assertTrue(guide['available'])
        self.assertFalse(guide['complete'])
        self.assertEqual(guide['source']['energy_ev'], 800.)
        np.testing.assert_allclose(guide['source']['angle_sigma_rad'],
                                   [1.8e-3/np.sqrt(12.), 2.8127e-4], rtol=2.e-4)
        segment, *downstream = layout['segments']
        self.assertEqual((segment['from'], segment['to']), ('Dipole', 'Aperture'))
        self.assertFalse(any('beam_guide' in item for item in downstream))
        for axis in (0, 1):
            profile = workbench._layout_guide_profile(segment, axis, [0., 13000.])
            self.assertEqual(profile['state'], 'diverging')
            self.assertGreater(profile['sigma_mm'][1], profile['sigma_mm'][0])

    def test_schematic_keeps_rml_optics_and_physical_path_lengths(self):
        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_15/ENERGIZE_SH.rml')
        layout = workbench.build_beamline_layout(document,schematic=True)
        figure = desktop.build_schematic_figure(layout)
        self.assertEqual(len(figure.axes),3)
        for projection in figure.axes[:2]:
            symbols = [line.get_gid() for line in projection.lines if (line.get_gid() or '').startswith('schematic-symbol-')]
            self.assertEqual(len(symbols),len(layout['components']))
            self.assertIn('schematic-symbol-grating',symbols)
            self.assertIn('schematic-symbol-detector',symbols)
            self.assertEqual(sum(item.get_gid()=='schematic-envelope' for item in projection.collections),
                             len(layout['segments']))
        segments = {segment['from']:segment for segment in layout['segments']}
        for name,state in (('Dipole','diverging'), ('Toroid','parallel'),
                           ('Cylinder','converging then diverging')):
            segment = segments[name]
            distances = [0., segment['beam_guide']['length_mm']]
            self.assertEqual(workbench._layout_guide_profile(segment,1,distances)['state'],state)
        ruler = figure.axes[-1]
        gaps = [text for text in ruler.texts if text.get_gid()=='schematic-gap-distance']
        path = [text for text in ruler.texts if text.get_gid()=='schematic-path-distance']
        self.assertEqual([text.get_text() for text in gaps],
                         ['13','0.623','2.5','0.413','0.088','2','8','0.1','1.5','1.5'])
        self.assertEqual(path[0].get_text(),'0')
        self.assertEqual(path[-1].get_text(),'29.724')
        self.assertTrue(all(text.get_position()[1]>.5 for text in gaps))
        self.assertTrue(all(text.get_position()[1]<.5 for text in path))
        for projection, offset in zip(figure.axes[:2],('ΔX 2.553 m','ΔY 12 mm')):
            source_axis, = [line for line in projection.lines if line.get_gid()=='schematic-source-axis']
            np.testing.assert_allclose(source_axis.get_xdata(),[0.,1.])
            self.assertEqual([text.get_text() for text in projection.texts
                              if text.get_gid()=='schematic-end-offset'],[offset])
        detail = desktop.build_schematic_figure(layout,longitudinal_range=layout['range_hints_m']['pgm'])
        detail_names = [text.get_text() for text in detail.axes[0].texts]
        self.assertIn('Plane Mirror',detail_names)
        self.assertIn('Plane Grating',detail_names)
        self.assertNotIn('Dipole',detail_names)
        self.assertFalse(any(text.get_gid()=='schematic-end-offset' for ax in detail.axes[:2] for text in ax.texts))

    def test_home_schematic_reuses_side_projection_with_selectable_elements(self):
        for filename in ('rml/Section_04/sotexs_2400_MLtest_SH.rml', 'rml/Section_08/NAP-LEEM_SH_gaussU.rml'):
            with self.subTest(filename=filename):
                document = workbench.inspect_rml(ROOT/'files'/filename)
                layout = workbench.build_beamline_layout(document, schematic=True)
                compact, = desktop.build_schematic_figure(layout, compact=True).axes
                side = desktop.build_schematic_figure(layout).axes[1]
                labels = [label for label in compact.texts if label.pickable()]
                icons = [line for line in compact.lines if line.pickable()]
                indices = [str(component['index']) for component in layout['components']]
                self.assertEqual([label.get_label() for label in labels], indices)
                self.assertEqual([icon.get_label() for icon in icons], indices)
                self.assertEqual([label.get_text().replace('\n', ' ') for label in labels],
                                 [component['name'].replace('_', ' ') for component in layout['components']])
                compact_path, side_path = ([line.get_xydata() for line in axis.lines
                                            if line.get_gid() in ('schematic-beam', 'schematic-reference')]
                                           for axis in (compact, side))
                np.testing.assert_allclose(compact_path, side_path)

    def test_schematic_preserves_straight_runs_and_projection_occlusion(self):
        layout = workbench.build_beamline_layout(workbench.inspect_rml(ROOT/'files'/'rml/Section_15/ENERGIZE_SH.rml'),
                                                schematic=True)
        components = {component['name']:i for i,component in enumerate(layout['components'])}
        diode = layout['components'][components['Diode']]
        np.testing.assert_array_equal(diode['incident_direction'],diode['exit_direction'])

        def lines(axis, gid):
            return [line for line in axis.lines if (line.get_gid() or '').startswith(gid)]

        top, side, _ = desktop.build_schematic_figure(layout).axes
        names_by_id = {str(component['index']):component['name'] for component in layout['components']}
        def angle_labels(axis):
            return {names_by_id[label.get_gid().removeprefix('schematic-angle-')]:label.get_text()
                    for label in axis.texts if (label.get_gid() or '').startswith('schematic-angle-')}

        self.assertEqual(angle_labels(top),{'Toroid':'174°','Cylinder':'176°','Toroid 1':'176°'})
        self.assertEqual(angle_labels(side),{})
        top_beam = lines(top,'schematic-beam')
        slopes = [np.diff(line.get_ydata())[0]/np.diff(line.get_xdata())[0] for line in top_beam]
        np.testing.assert_allclose(slopes[components['Cylinder']:components['Toroid 1']],
                                   slopes[components['Cylinder']],atol=1.e-12)
        self.assertNotAlmostEqual(slopes[components['Cylinder']-1],slopes[components['Cylinder']])
        top_symbols = lines(top,'schematic-symbol-')
        top_depth = top_beam[0].get_zorder()
        def display_offset(axis, symbol):
            point = symbol.get_xydata()[0]
            return symbol.get_transform().transform(point) - axis.transData.transform(point)

        for name in ('Plane Mirror','Plane Grating'):
            self.assertLess(top_symbols[components[name]].get_zorder(),top_depth)
            np.testing.assert_array_equal(display_offset(top,top_symbols[components[name]]),[0.,0.])
        self.assertGreater(top_symbols[components['Cylinder']].get_zorder(),top_depth)
        self.assertGreater(display_offset(top,top_symbols[components['Toroid']])[1],0.)
        np.testing.assert_array_equal(display_offset(top,top_symbols[components['Diode']]),[0.,0.])
        side_symbols = lines(side,'schematic-symbol-')
        self.assertLess(side_symbols[components['Cylinder']].get_zorder(),
                        lines(side,'schematic-beam')[0].get_zorder())
        self.assertLess(display_offset(side,side_symbols[components['Plane Mirror']])[1],0.)
        self.assertGreater(display_offset(side,side_symbols[components['Plane Grating']])[1],0.)

        # Reverse horizontal steering while preserving the vertical projection.
        for component in layout['components']:
            for key in ('incident_direction','exit_direction','hit_mm','position_mm'):
                if component.get(key) is not None:
                    component[key][0] *= -1
        opposite_top, opposite, _ = desktop.build_schematic_figure(layout).axes
        self.assertGreater(lines(opposite,'schematic-symbol-')[components['Cylinder']].get_zorder(),
                           lines(opposite,'schematic-beam')[0].get_zorder())
        self.assertLess(display_offset(opposite_top,lines(opposite_top,'schematic-symbol-')[components['Toroid']])[1],0.)

    def test_pgm_detail_envelopes_stay_on_reflecting_side(self):
        from beamline_core.schematic import _schematic_stations

        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        layout = workbench.build_beamline_layout(document,schematic=True)
        bounds = layout['range_hints_m']['pgm']
        stations = _schematic_stations(layout,bounds)
        axis = desktop.build_schematic_figure(layout,longitudinal_range=bounds).axes[1]
        symbols = [line for line in axis.lines if (line.get_gid() or '').startswith('schematic-symbol-')]
        beams = [line for line in axis.lines if line.get_gid()=='schematic-beam']
        bands = [band for band in axis.collections if band.get_gid()=='schematic-envelope']
        self.assertEqual(len(bands),len(beams))
        checked = []
        for i, station in enumerate(stations[1:-1],1):
            name = station['component']['name']
            if name not in ('Premirror M2','PG'):
                continue
            hit = symbols[i].get_xydata()[0]
            np.testing.assert_allclose(beams[i-1].get_xydata()[-1],hit)
            np.testing.assert_allclose(beams[i].get_xydata()[0],hit)
            marker = symbols[i]._marker
            edge = marker.get_transform().transform(marker.get_path().vertices[:2])
            scaled = axis.transData.inverted().transform(edge)
            dx,dy = scaled[1]-scaled[0]
            side = np.copysign(1., beams[i-1].get_ydata()[0]-hit[1]
                                 -dy/dx*(beams[i-1].get_xdata()[0]-hit[0]))
            for band in bands[i-1:i+1]:
                vertices = band.get_paths()[0].vertices
                distances = side * (vertices[:,1]-hit[1] - dy/dx*(vertices[:,0]-hit[0]))
                self.assertGreaterEqual(float(distances.min()),-1.e-10,name)
                self.assertLess(float(np.abs(distances).min()),1.e-10,name)
            checked.append(name)
        self.assertEqual(checked,['Premirror M2','PG'])

    def test_internal_sideview_uses_weighted_rays_and_needs_no_rayui(self):
        rml = ROOT/'files'/'rml/Section_15/ENERGIZE_SH.rml'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cfg = dict(rml_path=str(rml), ray_executable=str(path/'missing-rayui'),
                       output_dir=directory, optics_mode='fast')
            trace = workbench.capture_internal_sideview(cfg,800.,1.5,8192,path/'trace.json')
        self.assertEqual(trace['engine'],'internal')
        self.assertEqual(len(trace['segments']),10)
        source, *_, end = trace['segments']
        self.assertEqual(end['to'],'Detector')
        np.testing.assert_allclose(list(source['divergence_rms_rad'].values()),
                                   [5.196e-4,2.813e-4],rtol=.015)
        np.testing.assert_allclose(end['centers_mm'][-1][:2],[-2552.549,12.],atol=.01)
        density = source['density']
        self.assertEqual(density['unit'],'ph/s/mm')
        for axis in ('x','y'):
            integrated = np.asarray(density[axis]['values'])*np.diff(density[axis]['bin_edges_mm'],axis=1)
            np.testing.assert_allclose(integrated.sum(axis=1),trace['source_flux'],rtol=2.e-8)
        layout = trace['layout']
        plain = workbench.build_sideview_figure(layout, traced_data=trace)
        self.assertEqual(plain.axes[0]._layout_trace_width_gain, 1.)
        self.assertEqual(plain.axes[1]._layout_trace_width_gain, 1.)
        enlarged = workbench.build_sideview_figure(layout, traced_data=trace, magnify_widths=True,
                                                   show_faint_tails=True)
        self.assertGreater(max(axis._layout_trace_width_gain for axis in enlarged.axes[:2]), 1.)
        regular_mesh, tails_mesh = (next(mesh for mesh in plot.axes[0].collections
                                       if mesh.get_gid() == 'traced-intensity-0')
                                   for plot in (plain, enlarged))
        under_range = regular_mesh.norm.vmin / 2.
        self.assertEqual(regular_mesh.get_cmap()(regular_mesh.norm(under_range))[3], 0.)
        self.assertEqual(tails_mesh.get_cmap()(tails_mesh.norm(under_range))[3], 1.)
        np.testing.assert_array_equal(regular_mesh.get_array(), tails_mesh.get_array())
        aperture = next(item for item in layout['components'] if item['name'] == source['to'])
        detail = workbench.build_sideview_figure(layout, traced_data=trace, detail_element=aperture,
            longitudinal_range=workbench._layout_element_scope(aperture), magnify_widths=True)
        self.assertEqual(detail.axes[1]._layout_trace_width_gain, 1.)
        self.assertTrue(any(line.get_gid() == 'projected-opening-edges' for line in detail.axes[1].lines))
        transmitted = workbench._layout_opening_transmission(trace, aperture['name'])
        self.assertGreater(transmitted, 0.)
        self.assertLessEqual(transmitted, 100.)
        self.assertIn(f'{transmitted:.1f}%', ' '.join(text.get_text() for text in detail.axes[3].texts))

    def test_slit_limited_focus_width_uses_empty_edge_bins(self):
        y = np.linspace(-9.e-3, 9.e-3, 18001)
        weights = np.ones_like(y)
        self.assertTrue(np.isnan(workbench._point_width(y, weights)))
        self.assertAlmostEqual(workbench._point_width(y, weights, pad_empty_edges=True), .018, places=5)

    def test_elisa_capped_coating_sequence_and_reflectivity(self):
        document = workbench.inspect_rml(RML)
        mirrors = [component for component in document['components']
                   if component['name'] in ('M1', 'Premirror M2')]
        self.assertEqual(len(mirrors), 2)
        for component in mirrors:
            with self.subTest(mirror=component['name']):
                params = workbench._layout_parameters(component)
                element = dict(name=component['name'], parameters=params)
                substrate, layers = workbench._heat_layers(element)
                self.assertEqual(substrate.name, 'Si')
                self.assertEqual([material.name for material, _ in layers], ['Ir','Cr','B4C'])
                np.testing.assert_allclose([thickness for _, thickness in layers], [30.,6.,4.])
                self.assertAlmostEqual(layers[-1][0].density, 2.25)
                energy = np.array([1000., 3000., 4500.])
                sine = np.full_like(energy, np.sin(np.deg2rad(1.)))
                capped = workbench._heat_stack_amplitudes(energy, sine, substrate, layers, {})[0]
                uncapped = workbench._heat_stack_amplitudes(energy, sine, substrate, layers[:-1], {})[0]
                self.assertGreater(np.max(np.abs(abs(capped)**2-abs(uncapped)**2)), 1.e-3)
                incomplete = {key:value for key,value in params.items() if key != 'thicknessTopLayer'}
                with self.assertRaisesRegex(ValueError, 'thicknessTopLayer'):
                    workbench._heat_layers(dict(element,parameters=incomplete))
        self.assertIsNone(workbench._heat_ml_pair(document))

    def test_capped_repeated_bilayers_are_used_for_ml_pgm(self):
        document = workbench.inspect_rml(ROOT/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml')
        pair = workbench._heat_ml_pair(document)
        self.assertIsNotNone(pair)
        for index in pair:
            component = document['components'][index]
            cap = {'surfaceCoating':'3', 'materialTopLayer':'B4C',
                   'densityTopLayer':'2.25', 'thicknessTopLayer':'4'}
            params = [p for p in component['parameters'] if p['id'] not in cap]
            params.extend(dict(id=key,text=value,attributes={'unit':'nm'} if key=='thicknessTopLayer' else {})
                          for key,value in cap.items())
            component['parameters'] = params
        self.assertEqual(workbench._heat_ml_pair(document), pair)
        grating = document['components'][pair[1]]
        params = workbench._layout_parameters(grating)
        model = workbench._heat_grating(dict(name=grating['name'],type=grating['type'],
            parameters=params,density=workbench._layout_scalar(params,'lineDensity')))
        self.assertEqual(model.layers[-1][0].name, 'B4C')
        self.assertAlmostEqual(model.layers[-1][1], 4.)

    def test_selected_cooling_optics_follow_beamline(self):
        examples = (
            ('rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml', ['mirror','mirror','grating']),
            ('rml/Section_12/U17-DCM-CAT.rml', ['mirror','crystal','crystal']),
        )
        for path, kinds in examples:
            with self.subTest(path=path):
                document = workbench.inspect_rml(ROOT/'files'/path)
                selected = workbench._cooling_optics(workbench.heatload_elements(document))
                self.assertEqual([item['kind'] for item in selected], kinds)

    def test_thermal_surface_intersection_and_normal(self):
        x,z = np.linspace(-1.,1.,7),np.linspace(-2.,2.,9)
        vector = np.zeros((2,len(z),len(x),3))
        fem = dict(grid_x_mm=x,grid_y_mm=z,displacement_m=vector)
        nominal = ('radii',5.,20.)
        self.assertIs(workbench._thermal_surface(fem,nominal),nominal)
        vector[-1,:,:,2] = (0.03+0.02*x[None,:]+0.01*z[:,None])/1000.
        surface = workbench._thermal_surface(fem,nominal)
        xq,zq = np.array([-.65,.4]),np.array([.25,-.6])
        baseline = workbench._heat_sag(nominal,xq,zq)
        sag,dx,dz = workbench._heat_sag(surface,xq,zq)
        np.testing.assert_allclose(sag,baseline[0]+.03+.02*xq+.01*zq)
        np.testing.assert_allclose(dx,baseline[1]+.02)
        np.testing.assert_allclose(dz,baseline[2]+.01)
        optic=dict(origin=np.zeros(3),basis=np.eye(3),kind='mirror',name='Test mirror',
                   shape=surface,parameters={},dimensions=dict(width_mm=2.,length_mm=4.))
        ids,world,normal,*_ = workbench._heat_intersections(optic,
            np.column_stack((xq,np.full(2,2.),zq)),np.tile([0.,-1.,0.],(2,1)))
        np.testing.assert_array_equal(ids,[0,1])
        np.testing.assert_allclose(world[:,1],sag,atol=1.e-10)
        np.testing.assert_allclose(normal,workbench._heat_rows_unit(
            np.column_stack((-dx,np.ones(2),-dz))))

    def test_rayui_surface_export_resamples_the_optical_face_in_zx_order(self):
        x = np.array([-12.5,-4.,0.,3.,12.5])
        z = np.array([-325.,-90.,10.,60.,325.])
        displacement = np.zeros((2,len(z),len(x),3))
        displacement[0,:,:,2] = .01
        displacement[-1,:,:,0] = .0002
        displacement[-1,:,:,2] = (120. + 80.*x[None,:] + 30.*z[:,None])*1.e-9
        fem = dict(grid_x_mm=x,grid_y_mm=z,displacement_m=displacement)
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'mirror.txt_rayansys_zx'
            desktop.export_rayui_surface(path,*workbench._thermal_face_height(fem,('plane',)))
            data = path.read_bytes()
            self.assertEqual(data.count(b'\r\n'),1+150*150)
            self.assertEqual(len(data.splitlines()[0]),48)
            self.assertTrue(all(len(line)==16 for line in data.splitlines()[1:]))
            nx,nz,dx,dz = map(float,data.splitlines()[0].split())
            self.assertEqual((nx,nz),(150,150))
            np.testing.assert_allclose([dx,dz],[25./149,650./149],rtol=1.e-7)
            heights = np.loadtxt(path,skiprows=1).reshape(150,150)
            expected = (120. + 80.*np.linspace(x[-1],x[0],150)[:,None]
                        + 30.*np.linspace(z[0],z[-1],150))
            np.testing.assert_allclose(heights,expected,rtol=1.e-7,atol=1.e-5)

    @unittest.skipUnless(importlib.util.find_spec('skfem'), 'Cooling requires scikit-fem')
    def test_cooling_geometry_and_equal_axis_scales(self):
        x = np.linspace(20.,50.,5)
        y = np.linspace(100.,300.,7)
        item = dict(element={'kind':'mirror','name':'Offset mirror'}, x_edges=x, y_edges=y,
                    optic_bounds_mm=((20.,50.),(100.,300.)), watts={'absorbed':np.full((6,4),.2)})
        result = workbench._cooling_fem(item,20.)
        np.testing.assert_allclose(result['temperature_c'][...,[0,-1]],20.,atol=1.e-10)
        zz,yy,xx = np.meshgrid(*(result[f'grid_{label}_mm'] for label in ('z','y','x')),indexing='ij')
        vertices, values = _surface_triangles(np.stack((xx,yy,zz),axis=-1),result['temperature_c'])
        self.assertEqual(len(vertices),len(values))
        flat = vertices.reshape(-1,3)
        np.testing.assert_allclose(flat.min(axis=0),[20,100,-15])
        np.testing.assert_allclose(flat.max(axis=0),[50,300,15])
        face_vertices = ((flat==flat.min(axis=0)) | (flat==flat.max(axis=0))).any(axis=1)
        self.assertTrue(face_vertices.all())
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        figure = create_cooling_figure(result)
        FigureCanvasAgg(figure).draw()
        a,b = [axes for axes in figure.axes if axes.name=='3d']
        self.assertEqual(a.get_xlim(),b.get_xlim())
        self.assertEqual(a.get_ylim(),b.get_ylim())
        self.assertEqual(a.get_zlim(),b.get_zlim())
        np.testing.assert_array_equal(a.get_box_aspect(),b.get_box_aspect())
        self.assertEqual(len(a.collections),1)
        self.assertEqual(len(b.collections),1)

    def test_temperature_dependent_conduction_inverts_integrated_conductivity(self):
        linear = ThermalMaterial('Test material', (0., 100.), np.zeros_like,
                                 lambda t: 10. + t, 100., .25, '')
        coolant = 20.
        temperatures = np.array([20., 25., 35., 60.])
        delta = temperatures - coolant
        potential = (10. + coolant)*delta + .5*delta**2
        np.testing.assert_allclose(_temperature_from_potential(potential, coolant, linear, None), temperatures)
        override = _temperature_from_potential(potential, coolant, linear, 30.)
        np.testing.assert_allclose(override, coolant + potential/30.)
        outside = _temperature_from_potential(np.array([7000., -500.]), coolant, linear, None)
        np.testing.assert_allclose(outside, [100. + 1400./110., -10.])
        self.assertAlmostEqual(_temperature_from_potential(np.array([110.]), 150., linear, None)[0], 151.)

    def test_silicon_conductivity_and_kelvin_material_plot(self):
        properties = THERMAL_MATERIALS['Si']
        temperatures_k = np.array([78.15, 100., 112.5, 125., 137.5, 150., 300.])
        np.testing.assert_allclose(properties.conductivity(temperatures_k-273.15),
                                   [1434.75, 930., 765., 600., 520., 440., 148.])

        result = dict(material='Si', cte_range_c=(-205., -140.),
                      extrapolated_intervals_c=[(-205., -203.15)])
        figure = create_cooling_figure(result, 'Material properties')
        for axis in figure.axes:
            self.assertEqual(axis.get_xlabel(), 'Temperature [K]')
            np.testing.assert_allclose(axis.get_xlim(), [68.15, 600.])
        for axis in figure.axes[:2]:
            self.assertIn('FEM range 68.15 to 133.15 K', axis.get_legend_handles_labels()[1])
        conductivity, extension = figure.axes[1].lines
        np.testing.assert_allclose(conductivity.get_ydata(),
                                   properties.conductivity(conductivity.get_xdata()-273.15))
        np.testing.assert_allclose(extension.get_xdata(), [68.15, 70.])
        np.testing.assert_allclose(extension.get_ydata(), [1720., 1720.])
        young_reference, = figure.axes[2].lines
        cp_reference, cp_model = figure.axes[3].lines
        self.assertAlmostEqual(young_reference.get_xdata()[0], 78.)
        self.assertGreater(young_reference.get_ydata()[0], young_reference.get_ydata()[-1])
        self.assertAlmostEqual(properties.specific_heat_reference.evaluate(125.-273.15), 9.721/.0280855)
        self.assertLess(cp_reference.get_ydata()[0], cp_reference.get_ydata()[-1])
        np.testing.assert_allclose(cp_model.get_ydata(), [754., 754.])
        self.assertIn('Previous',cp_model.get_label())

    def test_heat_remapping_conserves_power_at_raster_edges(self):
        old = np.array([-1., 0., 2., 3.])
        new = np.array([-2., -1., -.25, 1., 1.5, 2., 4.])
        weights = _remap_power(old, new).toarray()
        np.testing.assert_array_equal(weights, [
            [0., 0., 0.], [.75, 0., 0.], [.25, .5, 0.],
            [0., .25, 0.], [0., .25, 0.], [0., 0., 1.],
        ])
        np.testing.assert_array_equal(weights.sum(axis=0), [1., 1., 1.])

    def test_cuboid_conduction_matches_separable_heat_flux(self):
        width, length, height = .025, .65, .025
        x_edges = np.linspace(0.,width,513)
        y_edges = np.linspace(0.,length,9)
        x = width*np.array([0.,.2,.37,.5,.75,1.])
        y = np.linspace(0.,length,5)
        z = height*np.array([0.,.37,.91,1.])
        wave_number = np.pi/width
        intensity = 1.e5
        watts = intensity*np.diff(y_edges)[:,None]*(-np.diff(np.cos(wave_number*x_edges)))/wave_number
        potential, peak = _cuboid_heat_potential(watts,x_edges,y_edges,x,y,z)
        expected_peak = intensity/(wave_number*np.tanh(height*wave_number))
        shape_z = np.cosh(z*wave_number)/np.cosh(height*wave_number)
        expected = expected_peak*shape_z[:,None,None]*np.sin(x*wave_number)
        np.testing.assert_allclose(potential,np.broadcast_to(expected,potential.shape),rtol=2.e-5,atol=1.e-10)
        self.assertAlmostEqual(peak/expected_peak,1.,places=5)

    @unittest.skipUnless(importlib.util.find_spec('skfem'), 'Cooling requires scikit-fem')
    def test_substrate_properties_drive_the_fem_and_plots(self):
        item = dict(element={'kind':'mirror','name':'Test mirror'}, x_edges=[-1., 1.],
                    y_edges=[-1., 1.], optic_bounds_mm=((-10.,10.),(-20.,20.)),
                    watts={'absorbed':np.array([[.04]])})
        results = {}
        for material, properties in THERMAL_MATERIALS.items():
            with self.subTest(material=material):
                result = results[material] = workbench._cooling_fem(item, 20., material=material)
                self.assertEqual(result['absorbed_W'], .04)
                self.assertEqual(result['material'], material)
                reference = properties.young_modulus_reference
                expected_young = (reference.evaluate(np.clip(20.,*reference.temperature_range_c))
                                  if reference is not None else properties.young_modulus_GPa)
                self.assertAlmostEqual(result['young_modulus_GPa'], expected_young)
                self.assertGreater(result['peak_temperature_c'], 20.)
                self.assertGreater(result['max_displacement_um'], 0.)
                self.assertAlmostEqual(result['conductivity_W_mK'], float(properties.conductivity(20.)))
                plot = create_cooling_figure(result, 'Material properties')
                self.assertEqual(len(plot.axes), 4)
                self.assertEqual(plot._suptitle.get_text(), properties.label)
                self.assertEqual(plot.axes[1].lines[0].get_linestyle(),
                                 '--' if properties.constant_conductivity else '-')
        self.assertGreater(results['ULE']['peak_temperature_c'], results['Cordierite']['peak_temperature_c'])
        self.assertGreater(results['Si']['peak_temperature_c'], results['Cu']['peak_temperature_c'])
        extrapolated = workbench._cooling_fem(item, 40., material='Cordierite')
        self.assertGreater(extrapolated['peak_temperature_c'],40.)
        self.assertEqual(extrapolated['extrapolated_intervals_c'],[(40.,extrapolated['peak_temperature_c'])])
        plot = create_cooling_figure(extrapolated,'Material properties')
        self.assertTrue(all('Extrapolated' in axis.get_legend_handles_labels()[1] for axis in plot.axes[:2]))
        self.assertTrue(all('Extrapolated' not in axis.get_legend_handles_labels()[1] for axis in plot.axes[2:]))

    def test_rml_document_hash(self):
        samples = sorted((ROOT / 'files').rglob('*.rml'))
        self.assertTrue(samples)
        for path in samples:
            with self.subTest(path=path.name):
                document = workbench.inspect_rml(path)
                self.assertEqual(document['rml_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertTrue(document['components'])

    def test_saved_result_rml_prefers_original_revision_over_edited_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root/'beamline.rml'
            original.write_bytes(b'current revision')
            archived = root/'run'/'beamline.rml'
            archived.parent.mkdir()
            archived.write_bytes(b'saved revision')
            result_path = archived.with_suffix('.npz')
            metadata = dict(
                config={'rml_path':str(original)},
                beamline={'summary':{'filename':original.name},
                          'rml_sha256':hashlib.sha256(archived.read_bytes()).hexdigest()},
            )
            workbench_app = object.__new__(desktop.BeamlineWorkbench)
            workbench_app.variables = {
                'rml_path':unittest.mock.Mock(),
                'diode_dir':unittest.mock.Mock(),
            }
            variable = workbench_app.variables['rml_path']
            variable.get.return_value = str(original)
            workbench_app.variables['diode_dir'].get.return_value = ''
            workbench_app.root = unittest.mock.Mock()
            workbench_app._settings_file = root/'settings.json'
            workbench_app._event_log = unittest.mock.Mock()
            workbench_app._rml_job = 'pending'
            workbench_app._load_rml = unittest.mock.Mock()
            workbench_app._input_rml_document = {'summary':{'path':str(archived.resolve())}}

            self.assertTrue(workbench_app._restore_saved_result_rml(metadata,result_path))
            variable.set.assert_called_once_with(str(archived.resolve()))
            workbench_app.root.after_cancel.assert_called_once_with('pending')
            workbench_app._load_rml.assert_called_once_with()

            archived.unlink()
            variable.set.reset_mock()
            workbench_app._load_rml.reset_mock()
            self.assertFalse(workbench_app._restore_saved_result_rml(metadata,result_path))
            variable.set.assert_not_called()
            workbench_app._load_rml.assert_not_called()

            workbench.attach_result_rml(metadata, original, b'saved revision')
            restored = desktop.find_result_rml(metadata,result_path,original,root/'examples',
                                                  snapshot_directory=root/'rml_revisions')
            self.assertEqual(restored.read_bytes(), b'saved revision')
            self.assertEqual(restored.name, original.name)
            self.assertEqual(original.read_bytes(), b'current revision')

    def test_configuration_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'settings.json'
            desktop.save_config(file, {'rml_path': RML, 'harmonics': '7,3,3'})
            self.assertEqual(desktop.load_config(file)['harmonics'], [3, 7])
            self.assertEqual(json.loads(file.read_text())['application'], workbench.SCRIPT_VERSION)
            file.write_text('[]')
            with self.assertRaisesRegex(ValueError, 'JSON object'):
                desktop.load_config(file)

    def test_c_range_uses_decimal_steps_and_saves_as_an_ordinary_list(self):
        values = desktop.c_factors_from_range('1,1','6.5','0.2',energy_points=183)
        self.assertEqual((len(values),values[0],values[-1]),(28,1.1,6.5))
        self.assertEqual(desktop.c_factors_from_range('1.1','1.75','0.2'),[1.1,1.3,1.5,1.7])
        self.assertEqual(desktop.c_factors_from_range('1.1','1,75','0.2',include_stop=True),
                         [1.1,1.3,1.5,1.7,1.75])
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)/'settings.json'
            desktop.save_config(path,{'rml_path':RML,'c_values':values})
            self.assertEqual(desktop.load_config(path)['c_values'],values)
        for invalid in [('1','2','.2'),('2','1.5','.2'),('1.1','2','0'),('nan','2','.2')]:
            with self.assertRaises(ValueError):
                desktop.c_factors_from_range(*invalid)
        with self.assertRaisesRegex(ValueError,'two million'):
            desktop.c_factors_from_range('1.1','10','0.000001',energy_points=183)

    def test_result_round_trip_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = dict(energies=[2000., 3000.], c_values=[1.5, 2.5], harmonic=[3, 5],
                exact_mask=np.array([[True, False], [True, False]]),
                validation_mask=np.zeros((2,2), bool), allowed_mask=np.ones((2,2), bool),
                uncertainty=np.full((2,2), np.nan),
                fields={key:np.ones((2,2)) for key in workbench.RESULT_FIELDS},
                metadata={'config':{'rml_path':str(RML)},'mode':'SURVEY','optics_mode':'fast'},
                exact_values=[], validation=None)
            path = workbench.save_result(bundle, tmp)
            result = workbench.load_result(path)
            self.assertTrue(Path(path).with_suffix('.txt').is_file())
            np.testing.assert_array_equal(result['harmonic'], [3, 5])
            figure = workbench.create_plot_figure(result, kind='map', metric='beamline_flux')
            coordinate = figure.axes[0].format_coord
            self.assertIn('H3 · exact RAY', coordinate(2000., 1.5))
            self.assertIn('H5 · SURVEY estimate', coordinate(3000., 1.5))
            self.assertIn('H5 · SURVEY display interp.', coordinate(2500., 2.))

    def test_internal_source_selection_continues_when_the_cache_cannot_be_saved(self):
        source = dict(name='Undulator', zero_field_fundamental_ev=1500., kmax=4.)
        events = []
        with tempfile.TemporaryDirectory() as output:
            cfg = dict(rml_path=str(RML), output_dir=output, rays_per_point=128)
            with (patch.object(workbench,'source_radiation_parameters',return_value=source),
                  patch.object(workbench,'_evaluate_internal_source_profile',
                               side_effect=lambda job, *_: float(job[4])),
                  patch('beamline_core.json_io.os.replace',side_effect=PermissionError('Cache file locked'))):
                jobs, profile = workbench._internal_source_profile_jobs(
                    {}, cfg, [1200.,1250.], [1,3], events.append, cancel=lambda:None)
            self.assertEqual(list(Path(output).iterdir()), [])
        self.assertEqual([(job.energy_eV,job.harmonic,job.source_flux) for job in jobs],
                         [(1200.,3,3.), (1250.,3,3.)])
        self.assertEqual(profile['newly_sampled'], 4)
        self.assertTrue(any('Continuing with the computed spectrum' in event.get('message','')
                            for event in events))

    def test_nap_source_profile_resolves_harmonic_handoff_and_rejects_spurious_switch(self):
        rml = ROOT/'files/rml/Section_08/NAP-LEEM_SH_gaussU.rml'
        document = workbench.inspect_rml(rml)
        with tempfile.TemporaryDirectory() as output:
            cfg = dict(rml_path=str(rml),output_dir=output,rays_per_point=8192,undulator_sync=workbench.ON_AXIS)
            jobs,profile = workbench._internal_source_profile_jobs(
                document,cfg,[270.,280.,530.],[1,3,5],lambda _:None,cancel=lambda:None)
            self.assertEqual(profile['model'],workbench._INTERNAL_SOURCE_PROFILE_MODEL)
            self.assertEqual([job.harmonic for job in jobs],[1,3,5])
            self.assertTrue(any(curve['harmonic']==1 and 280. in curve['energies']
                                for curve in profile['harmonic_overlap_curves']))
            from matplotlib.figure import Figure
            axis = Figure().add_subplot()
            flux = np.array([job.source_flux for job in jobs])
            profile['selected_flux'] = flux.tolist()
            section = dict(energies=np.array([270.,280.,530.]),harmonic=np.array([1,3,5]),c_value=2.25,
                           fields={'source_flux':flux},exact_mask=np.zeros(3,dtype=bool))
            workbench._curve_panel(axis,{'metadata':{'source_profile':profile,
                'source_flux_model':'Internal detailed radiation packets'}},section,'source_flux','linear',
                show_trace_points=False)
            self.assertTrue(any(line.get_linestyle()=='--' and 280. in line.get_xdata()
                                for line in axis.lines))
            # Independent 524,288-packet angular estimate at 530 eV, H5.
            self.assertAlmostEqual(jobs[-1].source_flux/2.44607e15,1.,delta=.06)
            cached,_ = workbench._internal_source_profile_jobs(
                document,cfg,[530.],[1,3,5],lambda _:None,cancel=lambda:None)
            self.assertEqual(cached,jobs[-1:])

    def test_ue48_scan_selects_harmonics_from_central_cone(self):
        rml = ROOT/'files/rml/Section_12/UE48-PGM-CAT.rml'
        document = workbench.inspect_rml(rml)
        with tempfile.TemporaryDirectory() as output:
            cfg = dict(rml_path=str(rml),output_dir=output,rays_per_point=2048,
                       harmonics=[1,3,5,7],undulator_sync=workbench.ON_AXIS)
            jobs,profile = workbench._internal_source_profile_jobs(
                document,cfg,[280.,480.,680.,880.],cfg['harmonics'],lambda _:None,
                cancel=lambda:None,central_cone=True)
            self.assertEqual([job.harmonic for job in jobs],[1,3,3,5])
            self.assertEqual(profile['model'],workbench._CENTRAL_CONE_SOURCE_PROFILE_MODEL)
            self.assertTrue(all(job.source_flux > flux for job,flux in zip(jobs,profile['selected_flux'])))
            cached,cached_profile = workbench._internal_source_profile_jobs(
                document,cfg,[280.,480.,680.,880.],cfg['harmonics'],lambda _:None,
                cancel=lambda:None,central_cone=True)
            self.assertEqual(cached,jobs)
            self.assertEqual(cached_profile['newly_sampled'],0)

    def test_internal_plan_reads_cache_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = dict(rml_path=str(RML), output_dir=tmp, rays_per_point=10000,
                energy_min_ev=400, energy_max_ev=410, energy_step_ev=10, c_values=[2.5])
            document = workbench.inspect_rml(RML)
            cfg = workbench.validate_config(config)
            scope = workbench._internal_cache_scope(dict(beamline=document, optics_mode=cfg['optics_mode'],
                source_band='0.1% full width', effective_controls=workbench.resolve_pgm_controls(document,cfg),
                config=cfg))
            path = Path(tmp) / 'internal_point_cache.sqlite3'
            with contextlib.closing(sqlite3.connect(path)) as db:
                cache = workbench._InternalPointCache(db)
                metrics = dict.fromkeys(workbench._INTERNAL_METRICS, 1.)
                fixed = dict(actual_number_rays=10000,statistics_status='fixed')
                cache.put(workbench._internal_cache_key(scope,400,2.5,None),metrics,fixed,None)
                cache.put(workbench._internal_cache_key(scope,410,2.5,None),metrics,
                          dict(fixed,actual_number_rays=20000),None)
                db.commit()
            before = path.read_bytes()
            survey = workbench.scan_preflight(dict(config,mode='SURVEY',survey_max_ray_points=12),
                                               workbench._SCAN_INTERNAL)
            plan = workbench.scan_preflight(config, workbench._SCAN_INTERNAL)
            self.assertEqual((plan['cache_positions'], plan['new_trace_upper_bound']), (1, 1))
            self.assertEqual((survey['cache_positions'], survey['new_trace_upper_bound']), (1, 12))
            self.assertEqual(path.read_bytes(), before)

    def test_linux_launcher_display_and_installer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = root / 'rayui.sh'
            wrapper.write_text('#!/bin/sh\n')
            wrapper.chmod(0o755)
            cfg = {'output_dir':tmp}
            environment = {'DISPLAY':':1'}
            spec = workbench.rayui_launch_spec(root,cfg,'linux',environment)
            self.assertEqual(spec['command'], [str(wrapper.resolve()),'-b'])
            with patch('shutil.which', return_value=None):
                with self.assertRaisesRegex(workbench.RayUIError, 'Qt display'):
                    workbench.rayui_launch_spec(wrapper,cfg,'linux',{})
                plugins = root / 'plugins' / 'platforms'
                plugins.mkdir(parents=True)
                (plugins / 'libqoffscreen.so').touch()
                spec = workbench.rayui_launch_spec(wrapper,cfg,'linux',{})
                self.assertEqual(spec['env']['QT_QPA_PLATFORM'], 'offscreen')
            installer = root / 'rayui-installer'
            installer.write_bytes(b'\x7fELF')
            with self.assertRaisesRegex(ValueError, 'installer first'):
                workbench.resolve_rayui_executable(installer,'linux')

    def test_auto_retains_eight_after_a_slower_trial(self):
        choose = workbench._AutoScanThroughput(12,0)
        context = dict(energy_eV=400,cff=2.5,harmonic=3,passes=1)
        self.assertEqual(choose.choose(12,1000,0),8)
        for index in range(16):
            choose.observe(1000,1,index+1,index+2,context)
        self.assertEqual(choose.choose(12,1000,18),10)
        for index in range(20):
            choose.observe(1000,3,19+3*index,22+3*index,context)
        self.assertEqual(choose.choose(12,1000,80),8)
        self.assertLess(choose.last_comparison['ratio'],1.)

    def test_internal_auto_workers_ignore_rayless_bragg_alignment(self):
        mib = 1024**2
        selection = dict(advisory_memory_limit=12, estimated_worker_memory_bytes=1024*mib,
                         available_memory_bytes=16*1024*mib)
        workers = workbench._InternalAutoWorkers(12, selection, 0.)
        targets = []
        for index in range(64):
            workers.observe((None, None, index, index+1., 1, dict(launched_rays_total=0)))
            targets.append(workers.choose(63-index, index+1.))

        self.assertEqual(targets, [8]*64)
        self.assertEqual(workers.completed, 64)
        self.assertIsNone(workers.baseline)
        workers.resources(4*1024*mib, 16*1024*mib, [], 0, 65.)
        self.assertEqual(workers.target, 2)

    def test_internal_auto_workers_benchmark_traced_points(self):
        selection = dict(advisory_memory_limit=12, estimated_worker_memory_bytes=1024**3,
                         available_memory_bytes=16*1024**3)
        workers = workbench._InternalAutoWorkers(12, selection, 0.)
        for index in range(16):
            workers.observe((None, None, index, index+1., 1, dict(launched_rays_total=1000)))
        self.assertEqual(workers.choose(64, 16.), 9)
        self.assertEqual(workers.baseline, (8, 8000.))

        for index in range(18):
            start = 16.+2*index
            workers.observe((None, None, start, start+2., 1, dict(launched_rays_total=1000)))
        self.assertEqual(workers.choose(46, 52.), 8)
        self.assertIsNone(workers.baseline)

    def test_readonly_rml_source_range_releases_serial_client(self):
        beamline = ROOT/'files'/'rml/Section_12'/'U17-DCM-CAT.rml'
        info = workbench.inspect_beamline(beamline)
        class FakeRay:
            numeric_parameter_io = dict(reads=0,writes=0,skips=0,fallbacks=0)

            def __init__(self, _program, worker_id, **_kwargs):
                self.harmonic = int(worker_id[-2:])
                self.process = None

            def start(self):
                pass

            def load(self, path):
                self.path = path

            def setparam_numeric_if_needed(self, *_):
                pass

            def getparam_float(self, _source, parameter):
                return {'undulatorMinimalEnergyAtnthHarmonic':100,
                        'undulatorMaximalEnergyAtnthHarmonic':5000,
                        'photonsPerSecAtHarmonicsPerMilleBW':self.harmonic}[parameter]

            def close(self):
                pass

        @contextlib.contextmanager
        def readonly(path):
            yield path

        with tempfile.TemporaryDirectory() as tmp:
            cancel = Path(tmp)/'cancel'
            timer = threading.Timer(3.,cancel.touch)
            settings = dict(workbench.DEFAULT_CONFIG)
            with patch.multiple(workbench, RayBackgroundClient=FakeRay,
                    _lightweight_profile_rml=readonly, RayMemoryGate=None,
                    stagger_ray_start=lambda:None,suggested_worker_count=lambda *_,**__:1,
                    OUTPUT_DIR=Path(tmp), UNDULATOR_HARMONICS=(1,3,5),
                    _CONFIG=settings, _CANCEL_FILE=cancel,
                    _RUN_INPUT_FINGERPRINTS={}, _SOURCE_PROFILE_METADATA={}):
                timer.start()
                try:
                    jobs, _ = workbench._source_profile_jobs(info,[3000,4000])
                finally:
                    timer.cancel()
                    timer.join()
                self.assertEqual([job.harmonic for job in jobs],[5,5])


if __name__ == '__main__':
    unittest.main()
