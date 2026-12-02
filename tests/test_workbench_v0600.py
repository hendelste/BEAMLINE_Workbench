import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

import beamline_workbench_v0600 as workbench
from beamline_core.cooling import _surface_triangles, create_cooling_figure


ROOT = Path(__file__).resolve().parents[1]
RML = ROOT / 'files' / 'ELISA_LB_SH.rml'


class WorkbenchTests(unittest.TestCase):
    def test_dipole_sideview_shows_source_divergence_to_first_aperture(self):
        document = workbench.inspect_rml(ROOT/'files'/'ENERGIZE_SH.rml')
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
        document = workbench.inspect_rml(ROOT/'files'/'ENERGIZE_SH.rml')
        layout = workbench.build_beamline_layout(document,schematic=True)
        figure = workbench.build_schematic_figure(layout)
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
        ruler = [text.get_text() for text in figure.axes[-1].texts]
        self.assertIn('29.724',ruler)
        detail = workbench.build_schematic_figure(layout,longitudinal_range=layout['range_hints_m']['pgm'])
        detail_names = [text.get_text() for text in detail.axes[0].texts]
        self.assertIn('Plane Mirror',detail_names)
        self.assertIn('Plane Grating',detail_names)
        self.assertNotIn('Dipole',detail_names)

    def test_internal_sideview_uses_weighted_rays_and_needs_no_rayui(self):
        rml = ROOT/'files'/'ENERGIZE_SH.rml'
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
        document = workbench.inspect_rml(ROOT/'files'/'sotexs_2400_MLtest_SH.rml')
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
            ('sotexs_1200_Pt_Az_270_SH.rml', ['mirror','mirror','grating']),
            ('EMIL/U17-DCM-CAT.rml', ['mirror','crystal','crystal']),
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

    def test_rml_document_hash(self):
        samples = sorted((ROOT / 'files').rglob('*.rml'))
        self.assertTrue(samples)
        for path in samples:
            with self.subTest(path=path.name):
                document = workbench.inspect_rml(path)
                self.assertEqual(document['rml_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertTrue(document['components'])

    def test_configuration_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'settings.json'
            workbench.save_config(file, {'rml_path': RML, 'harmonics': '7,3,3'})
            self.assertEqual(workbench.load_config(file)['harmonics'], [3, 7])
            self.assertEqual(json.loads(file.read_text())['application'], 'BEAMLINE Workbench 0.600')
            file.write_text('[]')
            with self.assertRaisesRegex(ValueError, 'JSON object'):
                workbench.load_config(file)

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
            self.assertTrue(Path(path).with_suffix('.csv').is_file())
            np.testing.assert_array_equal(result['harmonic'], [3, 5])
            figure = workbench.create_plot_figure(result, kind='map', metric='beamline_flux')
            coordinate = figure.axes[0].format_coord
            self.assertIn('H3 · exact RAY', coordinate(2000., 1.5))
            self.assertIn('H5 · SURVEY estimate', coordinate(3000., 1.5))
            self.assertIn('H5 · SURVEY display interp.', coordinate(2500., 2.))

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
            self.assertEqual(spec['command'], [str(wrapper),'-b'])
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

    def test_readonly_rml_source_range_releases_serial_client(self):
        beamline = ROOT/'files'/'EMIL'/'U17-DCM-CAT.rml'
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
