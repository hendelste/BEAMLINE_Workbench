"""Construct the existing desktop against isolated user data; requires a display."""
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


def main():
    with tempfile.TemporaryDirectory(prefix='beamline gui ') as directory:
        folder = Path(directory)
        os.environ['BEAMLINE_WORKBENCH_SETTINGS'] = str(folder/'settings.json')
        from beamline_core import paths
        with patch.object(paths, 'data_dir', return_value=folder):
            examples = paths.prepare_examples()
            import tkinter as tk
            from beamline_core.workbench_gui import BeamlineWorkbench
            from beamline_workbench.api import default_config
            config = default_config()
            config.update(rml_path=str(examples/'ELISA_LB_SH.rml'), output_dir=str(folder/'results'))
            root = tk.Tk()
            root.withdraw()
            try:
                callback_errors = []
                root.report_callback_exception = lambda typ, value, tb: callback_errors.append(value)
                app = BeamlineWorkbench(root, initial_config=config)
                root.update_idletasks()
                root.update()
                assert app.rml_document is not None
                assert tuple(app._nav_groups) == ('Start', 'Design', 'Performance', 'Engineering', 'Results', 'Tools')
                assert all(button.cget('image') for button in app._nav_groups.values())
                assert app.point_button.cget('image') and app.point_button.master == app._nav_primary
                with patch.object(app, 'start_calculation', side_effect=AssertionError('unexpected trace')):
                    app._nav_groups['Performance'].invoke()
                    root.update()
                    for key in ('map', 'footprint', '2d'):
                        app._nav_links[key].invoke()
                        root.update()
                        assert app._nav_active == 'Performance' and app._nav_last['Performance'] == key
                    app._nav_groups['Start'].invoke()
                    root.update()
                    assert app._nav_active == 'Start'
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
                pgm = examples / 'EMIL' / 'UE48-PGM-CAT.rml'
                dcm = examples / 'EMIL' / 'U17-DCM-CAT.rml'
                if pgm.exists() and dcm.exists():
                    app._activate_beamline_rml(pgm)
                    app.apply_working_point(WorkingPoint(650., 2.25, 3))
                    root.update()
                    assert app.source_energy.get() == app.point_energy.get() == '650'
                    assert app.sideview_trace_energy.get() == app._heat_values['energy_eV'].get() == '650'
                    assert app._misalignment_tab.point[2].get() == '3'
                    assert app._mono_design.variables['example_energy_eV'].get() == '650'
                    app.scan_context.start('point', action='point')
                    app.scan_context.accept()
                    app.variables['front_width_mm'].set('1.234')
                    app.result = {'metadata': {}, 'c_values': [2.25]}
                    root.update()
                    assert app.scan_context.differences()
                    assert 'previous data' in app.scan_context.tag.cget('text')
                    app.result = None
                    same = folder / 'identical.rml'
                    same.write_bytes(pgm.read_bytes())
                    app._activate_beamline_rml(same)
                    assert app.source_energy.get() == app.point_energy.get() == '100'
                    app._activate_beamline_rml(dcm)
                    root.update()
                    assert app.point_energy.get() == '3000'
                    assert not app.point_c.get() and not app.common_point
                    assert app.scan_context.review
                    app._misalignment_tab.refresh()
                    assert app._misalignment_tab.prepare_button.instate(['disabled'])
                assert not callback_errors, callback_errors
            finally:
                root.destroy()
    print('Desktop, example loading, and MonoDesign construction passed.')

if __name__ == '__main__':
    main()
