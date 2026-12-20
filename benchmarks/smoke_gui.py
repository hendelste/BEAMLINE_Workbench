"""Construct the existing desktop against isolated user data; requires a display."""
import faulthandler
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch


def process_events(root, step):
    """Run the actual Tk loop for a bounded turn, even with recurring UI timers."""
    # Bound stalls between steps, not the combined runtime of all worker jobs.
    if __name__ == '__main__':
        faulthandler.dump_traceback_later(120, exit=True)
    print(f'Tk check: {step}', flush=True)
    # Finish pending geometry and mapping before starting the timer. On
    # macOS a busy layout can otherwise outlast the entire event turn.
    root.update_idletasks()
    root.after(100, root.quit)
    root.mainloop()


def check_rml_edit_before_energy(app, root, examples):
    """Reproduce the idle layout loop when Energy has not yet been mapped."""
    from beamline_core.working_point import WorkingPoint
    from beamline_core.workspace_navigation import _example_source_note
    pgm = examples / 'rml/Section_12' / 'UE48-PGM-CAT.rml'
    assert not _example_source_note(pgm)
    for path in (examples / 'rml/Section_12').glob('*.rml'):
        assert not _example_source_note(path), path
    original = pgm.read_bytes()
    app._activate_beamline_rml(pgm)
    app.apply_working_point(WorkingPoint(650., 2.25, 3))
    app._nav_links['rml'].invoke()
    # Tk on macOS can ignore synthetic selection events on an unmapped widget.
    root.deiconify()
    process_events(root, 'beamline before first energy view')
    root.update_idletasks()
    editor = app._beamline_element_choice
    assert editor.winfo_ismapped(), 'Beamline editor is not visible'
    editor.current(1)
    editor.event_generate('<<ComboboxSelected>>', when='tail')
    process_events(root, 'select entrance aperture')
    assert app._beamline_selected_index == 1, 'Beamline selection did not reach the editor'
    app._beamline_key_inputs['openingHeight'][1].set('1.4')
    app._beamline_apply_parameters.invoke()
    process_events(root, 'apply aperture edit')
    root.update_idletasks()
    assert app.rml_document['summary'].get('original_path')
    assert pgm.read_bytes() == original
    with patch('tkinter.messagebox.askyesno', return_value=True):
        app._beamline_original_button.invoke()
    assert not app.rml_document['summary'].get('original_path')
    app._activate_beamline_rml(examples / 'rml/Section_03/ELISA_LB_SH.rml')
    app._nav_groups['Start'].invoke()
    process_events(root, 'restore example')


def check_monodesign_workers(app, root, examples, errors):
    """Run both real buttons with a small grid and no inherited checkout path."""
    app._activate_beamline_rml(examples/'rml/Section_15/ENERGIZE_SH.rml')
    app._show_mono_design_kind('pgm')
    process_events(root, 'ENERGIZE MonoDesign')
    for key, value in dict(energy_min_ev='990', energy_max_ev='1010', energy_step_ev='10',
                           c_values='2.2, 2.3', rays_per_point='8192', max_ray_processes='1').items():
        app.variables[key].set(value)
    md = app._mono_design
    md.beam_profile_source.set('RML profile')
    md.variables['example_energy_eV'].set('1000')
    md.variables['example_c'].set('2.25')
    process_events(root, 'RML profile settings')
    expected = dict(energy_min_ev=990, energy_max_ev=1010, energy_step_ev=10,
                    c_start=2.2, c_stop=2.3, c_step=0.1)
    for key, value in expected.items():
        assert float(md.grid_entries[key].get()) == value, key
    step = md.grid_entries['c_step']
    step.delete(0, 'end')
    step.insert(0, '0')
    assert md.calc_button.instate(['disabled'])
    step.delete(0, 'end')
    step.insert(0, '0.1')
    assert not md.calc_button.instate(['disabled'])
    assert list(app._mono_design_scan_grid()[1]) == [2.2, 2.3]
    assert not md.trace_profile_button.winfo_manager()
    assert not md.setup_page_buttons['Profile'][1].winfo_manager()
    assert [int(w.grid_info()['column']) for w in (md.beam_notice, md.calc_button)] == [0, 2]
    assert 'broadband' in md.beam_notice.cget('text')
    with patch.dict(os.environ, PYTHONPATH='', BEAMLINE_MONODESIGN_CACHE=str(examples.parent/'mono-cache')):
        for index, source in enumerate(('Beam height', 'RML profile', 'RML profile', 'UE48', 'UE48')):
            if index == 3:
                app._activate_beamline_rml(examples/'rml/Section_12'/'UE48-PGM-CAT.rml')
                app._show_mono_design_kind('pgm')
                process_events(root, 'UE48 MonoDesign')
                md.variables['example_energy_eV'].set('650')
                md.variables['example_c'].set('2.25')
            elif index == 2:
                md.variables['example_energy_eV'].set('500')
                md.variables['example_c'].set('1.7')
            if md.param_view.get() != 'Scan settings':
                md.setup_page_buttons['Scan settings'][1].invoke()
                process_events(root, 'open Scan settings')
            assert md.beam_selector.winfo_ismapped(), 'Incident beam selector is not visible'
            md.beam_selector.set(source if index < 3 else 'RML profile')
            md.beam_selector.event_generate('<<ComboboxSelected>>', when='tail')
            process_events(root, 'select incident beam')
            assert bool(md.trace_profile_button.winfo_manager()) == (index >= 3)
            notice = md.beam_notice.cget('text')
            assert ('uniform' in notice) == (index == 0 or index >= 3), (index, source, notice)
            button = md.trace_profile_button if index == 3 else md.calc_button
            print('Tk check:', button.cget('text'), flush=True)
            previous = md.result
            button.invoke()
            assert md.busy, (md.last_error, errors)
            deadline = time.monotonic() + 90
            while md.busy and time.monotonic() < deadline:
                root.after(100, root.quit)
                root.mainloop()
            assert not errors, errors
            assert not md.busy and md.result and md.result is not previous, md.last_error
            profile = md.result['summary'].get('incident_profile')
            if index == 0:
                assert not profile and 'Uniform beam' in md.design_result_caption.get()
                continue
            assert profile['number_of_rays'] > 0 and profile['cdf'][-1] > .999
            if index < 3:
                assert 'Dipole' in md.design_result_caption.get()
                assert profile['rml'] == 'ENERGIZE_SH.rml'
                assert profile['edges_eV'][::len(profile['bands'])] == [990., 1010.]
                assert all(row['effective_rays'] >= 16384 for row in profile['bands'])
                if index == 2:
                    assert 'Cached profile.' in ' '.join(md.result['summary']['notes'])
                    import numpy as np
                    md._select_optic_view(2)
                    process_events(root, 'Mirror before local refinement')
                    axis = next(iter(md.single_plot.axes_map))
                    axis.set_xlim(992, 998)
                    axis.set_ylim(2.21, 2.23)
                    md.cross_section._set_c(2.28)
                    before = md.result
                    md.refine_button.nametowidget(md.refine_button.cget('menu')).invoke(0)
                    assert md.busy, (md.last_error, errors)
                    deadline = time.monotonic() + 90
                    while md.busy and time.monotonic() < deadline:
                        process_events(root, 'Refine map')
                    assert not errors and not md.busy and md.result is not before, (md.last_error, errors)
                    md._select_optic_view(2)
                    process_events(root, 'Refined mirror')
                    md.design_menu_button.nametowidget(md.design_menu_button.cget('menu')).invoke('Cross section')
                    process_events(root, 'Refined cross section')
                    pane = md.cross_section
                    assert pane.data['panel'] == 2 and 2.21 <= pane.data['c'] <= 2.23, pane.source_text.get()
                    assert len(pane._refined_spans) == 1
                    assert len(md.result['energies']) > len(before['energies'])
                    np.testing.assert_array_equal(pane.line.get_xdata(), md.result['energies'])
                    row = pane.data['row_lower']
                    np.testing.assert_allclose(pane.line.get_ydata(), 100*md.result['optics']['mirror_reflectivity'][row])
                    pane._set_c(2.28)
                    pane.flush()
                    assert not pane._refined_spans and 'Outside' in pane.source_text.get()
            else:
                assert 'RML profile' in md.design_result_caption.get()
                assert profile['rml'] == 'UE48-PGM-CAT.rml'
                assert (profile['energy_eV'], profile['c']) == (650., 2.25)
            if index in (2, 4):
                assert profile == previous['summary']['incident_profile']
    app._activate_beamline_rml(examples/'rml/Section_15/ENERGIZE_SH.rml')
    process_events(root, 'back to dipole')


def check_mechanical_settings(app, root, examples):
    """Even byte-identical RML files can represent separate instruments."""
    first = examples/'rml/Section_15/ENERGIZE_SH.rml'
    second = examples.parent/'copy'/first.name
    second.parent.mkdir(exist_ok=True)
    original = first.read_bytes()
    second.write_bytes(original)
    md = app._mono_design
    v = md.variables
    default = float(v['crit_distance'].get())
    if md.param_view.get() != 'PGM':
        md.setup_page_buttons['PGM'][1].invoke()
    process_events(root, 'open mechanical settings')
    area = md.inspector_scroll
    width = area.canvas.winfo_pixels(area.canvas.itemcget(area.window_id, 'width'))
    assert width > 0, 'Unconstrained inspector width can cause a Tk layout loop'
    if area.canvas.winfo_ismapped():
        assert width == area.canvas.winfo_width()
    v['crit_distance'].set('2.66')
    v['theta_min_deg'].set('72.1')
    v['mirror_length_mm'].set('221.12345678')
    md.geometry_auto_buttons['mirror_axis_dx_mm'].invoke()
    v['mirror_axis_dx_mm'].set('-0.375')
    app._activate_beamline_rml(second)
    process_events(root, 'independent mechanical settings')
    assert float(v['crit_distance'].get()) == default
    assert v['mirror_axis_dx_auto'].get()
    v['crit_distance'].set('3.42')
    app._activate_beamline_rml(first)
    process_events(root, 'restore mechanical settings')
    assert float(v['crit_distance'].get()) == 2.66
    assert float(v['theta_min_deg'].get()) == 72.1
    assert float(v['mirror_length_mm'].get()) == 221.12345678
    assert not v['mirror_axis_dx_auto'].get() and float(v['mirror_axis_dx_mm'].get()) == -.375
    assert float(v['mirror_downstream_edge_offset_mm'].get()) == (
        float(v['optic_dx_mm'].get()) - 221.12345678/2)
    v['crit_distance'].set('-1')
    app._activate_beamline_rml(second)
    assert float(v['crit_distance'].get()) == 3.42
    app._activate_beamline_rml(first)
    assert float(v['crit_distance'].get()) == 2.66
    md.mechanics_reset.invoke()
    app._activate_beamline_rml(second)
    app._activate_beamline_rml(first)
    assert float(v['crit_distance'].get()) == default
    assert first.read_bytes() == second.read_bytes() == original


def check_heatload_cancel(app, root, errors):
    """The Stop button must appear during a real power calculation."""
    app._nav_links['heatload'].invoke()
    process_events(root, 'Heatload')
    with patch.dict(os.environ, PYTHONPATH=''):
        app.heatload_run_button.invoke()
        assert app.busy and app._heat_stop_button.winfo_manager(), errors
        assert app._heat_stop_button.instate(['!disabled'])
        app._heat_stop_button.invoke()
        deadline = time.monotonic() + 30
        while app.busy and time.monotonic() < deadline:
            root.after(100, root.quit)
            root.mainloop()
        assert not app.busy and not app._heat_stop_button.winfo_manager()
        assert app.heatload_run_button.instate(['!disabled'])


def main():
    with tempfile.TemporaryDirectory(prefix='beamline gui ') as directory:
        folder = Path(directory)
        os.environ['BEAMLINE_WORKBENCH_SETTINGS'] = str(folder/'settings.json')
        from beamline_core import paths
        with patch.object(paths, 'data_dir', return_value=folder):
            examples = paths.prepare_examples()
            import tkinter as tk
            from tkinter import messagebox
            from beamline_core.workbench_gui import BeamlineWorkbench
            from beamline_workbench.api import default_config
            config = default_config()
            config.update(rml_path=str(examples/'rml/Section_03/ELISA_LB_SH.rml'), output_dir=str(folder/'results'))
            def unexpected_dialog(self, **options):
                raise AssertionError(f'Unexpected Tk dialog: {self.options!r}')

            print('Tk check: create desktop', flush=True)
            root = tk.Tk()
            root.withdraw()
            dialogs = patch.object(messagebox.Message, 'show', unexpected_dialog)
            dialogs.start()
            try:
                callback_errors = []
                root.report_callback_exception = lambda typ, value, tb: callback_errors.append(value)
                app = BeamlineWorkbench(root, initial_config=config)
                root.update_idletasks()
                process_events(root, "initial beamline")
                # Exercise the actual Tk distance type used by the cooling dialogs.
                from beamline_core.workbench_gui import _flow_workbench_buttons
                from tkinter import ttk
                row = ttk.Frame(root, height=1)
                action = ttk.Button(row, text='Optic')
                with patch.object(row, 'winfo_width', return_value=240):
                    _flow_workbench_buttons(row, [action])
                    _flow_workbench_buttons(row, [action])
                    assert row.winfo_pixels(row.cget('height')) == action.winfo_reqheight()
                row.destroy()
                assert app.rml_document is not None
                assert tuple(app._nav_groups) == ('Start', 'Design', 'Performance', 'Engineering', 'Results', 'Tools')
                assert all(button.cget('image') for button in app._nav_groups.values())
                assert app.point_button.cget('image') and app.point_button.master == app._nav_primary
                check_rml_edit_before_energy(app, root, examples)
                with patch.object(app, 'start_calculation') as start:
                    app._nav_groups['Performance'].invoke()
                    process_events(root, "Performance")
                    for key in ('map', 'footprint', '2d'):
                        app._nav_links[key].invoke()
                        process_events(root, key)
                        assert app._nav_active == 'Performance' and app._nav_last['Performance'] == key
                        assert bool(app._scan_range_row.winfo_manager()) == (key != 'footprint')
                        assert bool(app._edge_controls.winfo_manager()) == (key == '2d')
                        assert bool(app.scan_buttons[0][0].winfo_manager()) == (key != 'footprint')
                        assert app._energy_figure_export.instate(['disabled'])
                        start.assert_not_called()
                        assert app._scan_shortcut() == 'break'
                        if key == 'footprint':
                            start.assert_called_once_with(point_action='point')
                        else:
                            start.assert_called_once_with()
                        start.reset_mock()
                    app._nav_groups['Start'].invoke()
                    process_events(root, "Start")
                    assert app._nav_active == 'Start'
                    start.assert_not_called()
                print('Tk check: construct MonoDesign', flush=True)
                app._show_mono_design_kind('pgm')
                root.update_idletasks()
                assert app._mono_design is not None
                # Moving controls to Toplevels must retain all original bindings.
                def descendants(parent):
                    for child in parent.winfo_children():
                        yield child
                        yield from descendants(child)

                bound = {str(widget.cget(key)) for widget in descendants(root)
                         for key in ('textvariable', 'variable') if key in widget.keys()}
                missing = [key for key, var in app.variables.items() if str(var) not in bound]
                assert not missing, missing
                assert app.variables['undulator_sync'].get() == 'On-axis resonance'
                assert app.variables['front_width_mm'] is app._heat_values['front_width_mm']
                assert app.variables['front_height_mm'] is app._heat_values['front_height_mm']
                for button, popup, body in app._parameter_panels:
                    assert popup.state() == 'withdrawn', popup.title()
                    assert button.cget('command') and button.cget('image'), popup.title()
                    assert body.winfo_toplevel() == popup
                assert app._source_gap_button.instate(['disabled'])  # ELISA uses a dipole
                from beamline_core.working_point import WorkingPoint
                pgm = examples / 'rml/Section_12' / 'UE48-PGM-CAT.rml'
                dcm = examples / 'rml/Section_12' / 'U17-DCM-CAT.rml'
                if pgm.exists() and dcm.exists():
                    app._activate_beamline_rml(pgm)
                    app.apply_working_point(WorkingPoint(650., 2.25, 3))
                    process_events(root, "PGM working point")
                    assert app.source_energy.get() == app.point_energy.get() == '650'
                    assert app.sideview_trace_energy.get() == app._heat_values['energy_eV'].get() == '650'
                    assert app._misalignment_tab.point[2].get() == '3'
                    assert app._mono_design.variables['example_energy_eV'].get() == '650'
                    app.scan_context.start('point', action='point')
                    app.scan_context.accept()
                    app.variables['front_width_mm'].set('1.234')
                    app.result = {'metadata': {}, 'c_values': [2.25]}
                    process_events(root, "input differences")
                    assert app.scan_context.differences()
                    assert 'previous data' in app.scan_context.tag.cget('text')
                    app.result = None
                    same = folder / 'identical.rml'
                    same.write_bytes(pgm.read_bytes())
                    app._activate_beamline_rml(same)
                    assert app.source_energy.get() == app.point_energy.get() == '100'
                    app.variables['rays_per_point'].set('65536')
                    app._activate_beamline_rml(dcm)
                    process_events(root, "DCM working point")
                    assert int(app.variables['rays_per_point'].get()) >= 262144
                    assert int(app.variables['adaptive_min_rays'].get()) >= 262144
                    assert app.variables['adaptive_rays'].get()
                    assert app.point_energy.get() == '3000'
                    from beamline_core import workbench_engine as engine
                    assert app._heat_sampling.get() == 'Fine ×4'
                    app._nav_links['broadband'].invoke()
                    process_events(root, 'CAT Broadband')
                    app._heat_result = engine.calculate_heatload(
                        engine.inspect_rml(dcm), energy_eV=3000, harmonic=3,
                        sampling='Quick', cache_directory=folder / 'bb-cache')
                    app._broadband_changed()
                    for key, value in [('element', app._bb_editors['element'].cget('values')[-1]),
                                       ('window', 'Passband ±0.05%'), ('harmonic', 'By harmonic'),
                                       ('harmonic', 'H4')]:
                        widget = app._bb_editors[key]
                        widget.set(value)
                        widget.event_generate('<<ComboboxSelected>>')
                        process_events(root, 'Broadband ' + value)
                        assert app._bb_vars[key].get() == value and not callback_errors, callback_errors
                    assert 'H4' in app.plot_panels['broadband'].figure._suptitle.get_text()
                    assert not app.point_c.get() and not app.common_point
                    assert app.scan_context.review
                    app._misalignment_tab.refresh()
                    assert app._misalignment_tab.prepare_button.instate(['disabled'])
                    app._activate_beamline_rml(Path(__file__).resolve().parents[1] /
                                              'files/rml/Section_04/sotexs_2400_MLtest_SH.rml')
                    assert int(app.variables['rays_per_point'].get()) == 65536
                    app._energy_result_view.set('2d')
                    process_events(root, "SoTeXS energy curves")
                    assert app._default_bragg_curve()
                    app._activate_beamline_rml(dcm)
                check_monodesign_workers(app, root, examples, callback_errors)
                check_mechanical_settings(app, root, examples)
                from beamline_core import theme
                assert theme.is_light and app.appearance.get() == 'Light'
                result = app._mono_design.result
                for parent, mode in ((app._workspace_beamline.master, 'Dark'),
                                     (app.tabs['setup'], 'Light')):
                    control = next(w for w in descendants(parent) if isinstance(w, ttk.Radiobutton)
                                   and str(w.cget('variable')) == str(app.appearance)
                                   and str(w.cget('value')) == mode)
                    control.invoke()
                    process_events(root, mode)
                    assert theme.is_light == (mode == 'Light')
                    assert app._mono_design.result is result and not app._mono_design.busy
                check_heatload_cancel(app, root, callback_errors)
                if pgm.exists():
                    from beamline_core.bessy import CENTRES, load_library
                    app._nav_open('dashboard')
                    process_events(root, 'Home')
                    app.bessy_tile.event_generate('<Button-1>')
                    process_events(root, 'BESSY II')
                    hall = app.bessy
                    assert hall.canvas.winfo_ismapped()
                    for i, (x, y) in enumerate(CENTRES, 1):
                        hall.canvas.event_generate('<Button-1>', x=round(hall.left+x*hall.scale),
                                                   y=round(hall.top+y*hall.scale))
                        assert hall.number == i and hall.tree.get_children()
                    with patch.object(hall, 'path', folder / 'test-hall.json'):
                        hall.choose(None)
                        hall.tree.item('ELISA', open=True)
                        hall.tree.item('EMIL', open=True)
                        key = 'EMIL / UE48-PGM · CAT'
                        hall.tree.see(key)
                        hall.tree.selection_set(key)
                        process_events(root, 'EMIL')
                        assert hall.use.instate(['!disabled'])
                        assert hall.tree.set(key, 'file') == pgm.name
                        assert hall.detail.cget('text').startswith('Default')
                        with patch('beamline_core.workbench_gui.ask_open_file', return_value=str(dcm)):
                            hall.assign_button.invoke()
                        hall.refresh()
                        assert hall.file_for(key) == str(dcm.resolve())
                        assert hall.detail.cget('text').startswith('Manual')
                        with patch('tkinter.messagebox.askyesno', return_value=True):
                            hall.unlink.invoke()
                            assert Path(hall.file_for(key)).name == pgm.name
                            hall.unlink.invoke()
                            assert hall.use.instate(['disabled'])
                        hall.tree.item('ELISA', open=True)
                        hall.tree.see(key)
                        process_events(root, 'Restore and unlink default')
                        position = hall.tree.yview()[0]
                        with patch('beamline_core.workbench_gui.ask_open_file', return_value=str(pgm)):
                            hall.assign_button.invoke()
                        process_events(root, 'Assign without moving the list')
                        assert hall.number is None and hall.tree.selection() == (key,)
                        assert hall.tree.item('ELISA', 'open') and hall.tree.item('EMIL', 'open')
                        assert hall.tree.yview()[0] == position
                        assert hall.tree.set(key, 'file') == pgm.name
                        assert load_library(hall.path)['files'][key] == str(pgm.resolve())
                        with patch('tkinter.simpledialog.askstring', side_effect=['My EMIL', 'My CAT']):
                            for item in ('EMIL', key):
                                hall.tree.selection_set(item)
                                process_events(root, 'Select before rename')
                                hall.rename_button.invoke()
                        hall.refresh()
                        assert hall.tree.item('EMIL', 'text') == 'My EMIL'
                        assert hall.tree.item(key, 'text') == 'My CAT'
                        def double_click_row(row, column):
                            hall.tree.see(row)
                            process_events(root, 'Show BESSY II row')
                            x, y, w, h = hall.tree.bbox(row, column)
                            for _ in range(2):
                                for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                                    hall.tree.event_generate(event, x=x+w//2, y=y+h//2)
                            process_events(root, 'Open BESSY II row')
                            assert app.right_tabs.select() == str(app.tabs['rml'])

                        double_click_row(key, 'file')
                        assert app.rml_document['summary']['filename'] == pgm.name
                        app._nav_open('bessy')
                        hall.choose(15)
                        double_click_row('ENERGIZE', '#0')
                        assert app.rml_document['summary']['filename'] == 'ENERGIZE_SH.rml'
                        app._nav_open('bessy')
                        hall.choose(12)
                        hall.tree.selection_set(key)
                        process_events(root, 'Select branch')
                        hall.use.invoke()
                        process_events(root, 'Use beamline')
                        assert app.right_tabs.select() == str(app.tabs['rml'])
                        assert app.rml_document['summary']['filename'] == pgm.name
                assert not callback_errors, callback_errors
                print("Tk check: close desktop", flush=True)
            finally:
                dialogs.stop()
                root.destroy()
    print('Desktop, example loading, and MonoDesign construction passed.')

if __name__ == '__main__':
    faulthandler.dump_traceback_later(120, exit=True)
    try:
        main()
    except Exception as exc:
        if os.environ.get('GITHUB_ACTIONS'):
            import traceback
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            detail = str(exc).replace('%', '%25').replace('\r', '%0D').replace('\n', '%0A')
            print(f'::error::{Path(frame.filename).name} line {frame.lineno} {type(exc).__name__} {detail}')
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
