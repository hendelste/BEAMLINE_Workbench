"""Initialize a writable installation before importing the Workbench."""

import ctypes
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


DATA_ENV = 'BEAMLINE_WORKBENCH_PORTABLE_DATA'


def copy_missing(source, destination):
    for bundled in source.rglob('*'):
        if not bundled.is_file():
            continue
        path = destination / bundled.relative_to(source)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(bundled, temporary)
            # Windows rename leaves an existing destination intact if another
            # instance has just seeded the same file.
            temporary.rename(path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)


def data_locations():
    override = os.environ.get(DATA_ENV)
    if override:
        yield Path(override).resolve()
        return
    yield Path(sys.executable).resolve().parent / 'BEAMLINE_Workbench_data'
    local = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    root = local / 'BEAMLINE_Workbench_Portable'
    shared = root / 'data'
    if not shared.is_dir():
        # Older releases used one fallback per version. Reuse the newest
        # existing location so its settings and results remain accessible.
        try:
            previous = []
            for entry in root.iterdir():
                version = re.fullmatch(r'v(\d+(?:\.\d+)+)(?:-r(\d+))?', entry.name)
                if version and entry.is_dir():
                    numbers = tuple(map(int, version[1].split('.')))
                    previous.append((numbers, int(version[2] or 0), entry))
        except OSError:
            previous = []
        if previous:
            yield max(previous)[2]
    yield shared


def prepare_data(bundle):
    for directory in data_locations():
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
            copy_missing(bundle / 'portable_files', directory / 'files')
            copy_missing(bundle / 'licenses', directory / 'licenses')
        except OSError as error:
            last_error = error
        else:
            os.environ[DATA_ENV] = str(directory)
            os.environ.setdefault('BEAMLINE_WORKBENCH_SETTINGS', str(directory / 'settings.json'))
            os.environ.setdefault('MPLCONFIGDIR', str(directory / 'matplotlib'))
            return
    raise OSError('Could not set up a writable Workbench data directory.') from last_error


def check_tk():
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    try:
        root.withdraw()
        figure = Figure(figsize=(2, 1))
        figure.add_subplot().plot([0, 1], [0, 1])
        FigureCanvasTkAgg(figure, master=root).draw()
    finally:
        root.destroy()
    print('Tk and Matplotlib canvas initialized.')


def check_misalignment():
    import time
    import tkinter as tk

    import numpy as np
    from beamline_core.configuration import DEFAULT_CONFIG
    from beamline_core.workbench_gui import BeamlineWorkbench

    data = Path(os.environ[DATA_ENV])
    path = data / 'files' / 'rml/Section_08/NAP-LEEM_SH_gaussU.rml'
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda _type, value, _traceback: errors.append(value)

    def wait_for(ready):
        deadline = time.monotonic() + 45.
        while time.monotonic() < deadline:
            root.update()
            if errors:
                raise RuntimeError('Misalignment widget callback failed.') from errors[0]
            if ready():
                return
            time.sleep(.01)
        raise RuntimeError(f'Misalignment did not finish. {tab.note.get()}')

    try:
        with tempfile.TemporaryDirectory(dir=data, prefix='misalignment-check-') as scratch:
            os.environ['BEAMLINE_WORKBENCH_SETTINGS'] = str(Path(scratch) / 'settings.json')
            config = dict(DEFAULT_CONFIG, rml_path=str(path), output_dir=scratch,
                          front_width_mm=.4, front_height_mm=.3)
            app = BeamlineWorkbench(root, config)
            app.right_tabs.select(app.tabs['misalignment'])
            tab = app._misalignment_tab
            tab.refresh()
            aperture = next(i for i, (_, name) in enumerate(tab.observations) if name == 'AU1')
            tab.observation_choice.current(aperture)
            tab.observation_changed()
            wait_for(lambda: tab.prepared is not None and tab.job is None)
            tab.select(tab.observations[aperture][0]-1)
            tab.editors[0].set('0.12')
            tab.editors[1].set('-0.07')

            def transmission():
                plot = tab.footprint_plot
                percentages = []
                for axis, hits, passed, clipped in zip(plot.axes, plot.hits, plot.accepted, plot.clipped):
                    x, y = hits[:, :2].T
                    outside_x, outside_y = abs(x) > .2, abs(y) > .15
                    if not (np.any(outside_x & ~outside_y) and np.any(outside_y & ~outside_x)):
                        raise RuntimeError('The test aperture did not clip along both axes.')
                    np.testing.assert_array_equal(passed, ~(outside_x | outside_y))
                    np.testing.assert_array_equal(clipped.get_offsets(), hits[~passed, :2]*1000.)
                    percent = 100.*hits[passed, 2].sum()/hits[:, 2].sum()
                    if axis.get_title(loc='right') != f'Transmitted {percent:.4g}%':
                        raise RuntimeError('The footprint did not display the weighted transmitted flux.')
                    percentages.append(percent)
                return percentages

            tab.view.set('Preview incident')
            tab.show_view()
            wait_for(lambda: tab.footprint_plot.has_data and tab.preview_timer is None)
            preview = transmission()
            tab.view.set('Precise incident')
            tab.show_view()
            tab.trace_button.invoke()
            wait_for(lambda: tab.precise_result is not None and tab.footprint_plot.has_data and tab.preview_timer is None)
            precise = transmission()
            np.testing.assert_allclose(preview, precise, rtol=.01)
            if abs(precise[0]-precise[1]) <= .01:
                raise RuntimeError('Moving the aperture did not change its transmission.')
    finally:
        root.destroy()
    print(f'Misalignment preview and precise aperture clipping passed ({precise[0]:.4g}% / {precise[1]:.4g}%).')


def check_desktop_exports(scan_result, design_directory):
    import tkinter as tk
    from unittest.mock import patch

    from beamline_core import contamination, mono_design_gui, rml_editing, workbench_gui
    from beamline_core.absorption_edges import _EdgeGuides
    from beamline_core.configuration import DEFAULT_CONFIG
    from beamline_core.mono_design_engine import read_result

    data = Path(os.environ[DATA_ENV])
    root = tk.Tk()
    root.withdraw()
    root.attributes('-alpha', 0.)
    errors = []
    root.report_callback_exception = lambda _type, value, _traceback: errors.append(value)
    with tempfile.TemporaryDirectory(dir=data, prefix='desktop-check-') as scratch:
        folder = Path(scratch)
        os.environ['BEAMLINE_WORKBENCH_SETTINGS'] = str(folder / 'settings.json')
        config = dict(DEFAULT_CONFIG, output_dir=str(folder),
                      rml_path=str(data / 'files' / 'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml'))
        app = workbench_gui.BeamlineWorkbench(root, config, result_path=scan_result)
        messages = workbench_gui.messagebox

        def unexpected_dialog(title, message, **_options):
            raise RuntimeError(f'{title}: {message}')

        try:
            with patch.object(messages, 'showerror', side_effect=unexpected_dialog):
                app.right_tabs.select(app.tabs['dashboard'])
                root.deiconify()
                for size in ('1320x920', '1000x660', '1000x450'):
                    root.geometry(size)
                    root.update()
                    for card, _, _, _, badge in app._home_tasks.values():
                        if not badge.winfo_ismapped() or badge.winfo_y() + badge.winfo_height() > card.winfo_height():
                            raise RuntimeError(f'The Home tracer caption is clipped at {size}: {badge.cget("text")}')
                for key, (_, link, _, _, _) in app._home_tasks.items():
                    app.right_tabs.select(app.tabs['dashboard'])
                    root.update()
                    link.invoke()
                    root.update()
                    if app.right_tabs.select() != str(app.tabs[key]):
                        raise RuntimeError(f'The Home tile did not open {key}.')
                for tab in app.tabs.values():
                    app.right_tabs.select(tab)
                    root.update()
                    if app.right_tabs.select() != str(tab):
                        raise RuntimeError('A Workbench tab could not be opened.')

                app.right_tabs.select(app.tabs['energy'])
                root.update()
                app._populate_energy_edge_menu()
                app._energy_edge_menu.invoke(0)
                if not any(edge.key == ('C', 'K') for edge in app._visible_energy_edges()):
                    raise RuntimeError('The ELISA scan did not expose the carbon absorption edge.')
                for key in ('map', '2d'):
                    app._select_energy_view(key)
                    root.update()
                    app._render_current()
                    figure = app.plot_panels[key].figure
                    if not figure.findobj(match=_EdgeGuides):
                        raise RuntimeError(f'The {key} view did not draw its absorption edges.')
                with patch.object(app, '_ask_ascii_export',
                                  return_value=(str(folder / 'energy.txt'), 'ascii-origin')):
                    app.export_data()
                with patch.object(workbench_gui, 'ask_save_file', return_value=str(folder / 'energy.png')):
                    app.export_figure('2d')

                app.right_tabs.select(app.tabs['monodesign'])
                root.update()
                design = app._mono_design
                design_result = read_result(design_directory)
                design.apply_parameters(design_result['parameters'])
                design.show_result(design_result)
                root.update()
                with patch.object(mono_design_gui, 'ask_save_file', return_value=str(folder / 'design.txt')):
                    design.export_button.invoke()
                with patch.object(mono_design_gui, 'ask_save_file', return_value=str(folder / 'design.png')):
                    design.save_plot_button.invoke()

                beamline = folder / 'UE48-PGM-CAT.rml'
                shutil.copyfile(data / 'files' / 'rml/Section_12' / beamline.name, beamline)
                app._activate_beamline_rml(beamline, show_error=True)
                document = app._scan_rml_document()
                index = next(i for i, element in enumerate(document['components'])
                             if element['type'] == 'Plane Grating')
                app.right_tabs.select(app.tabs['rml'])
                app._set_beamline_element(index, document['components'][index])
                root.update()
                if (not app._beamline_contamination_panel.winfo_ismapped()
                        or app._beamline_film_enabled.get() or app._beamline_film_thickness.get() != '0'):
                    raise RuntimeError('The packaged Beamline editor did not show the default contamination settings.')
                app._beamline_film_toggle.invoke()
                app._beamline_film_thickness.set('5')
                app._beamline_apply_parameters.invoke()
                revised = app._scan_rml_document()['components'][index].get('contamination')
                if revised != contamination.settings(True, 'C', 2., 5.):
                    raise RuntimeError('The packaged Beamline editor did not save its contamination film.')
                document = app._scan_rml_document()
                index = next(i for i, element in enumerate(document['components'])
                             if element['type'] == 'Plane Mirror')
                app._set_beamline_element(index, document['components'][index])
                material = app._beamline_key_inputs['materialCoating1'][2]
                density = app._beamline_key_inputs['densityCoating1'][1]
                if 'Au' not in material['values']:
                    raise RuntimeError('The packaged Beamline editor did not show coating materials.')
                material.set('Au')
                material.event_generate('<<ComboboxSelected>>')
                root.update()
                if density.get() != rml_editing.suggested_density('Au'):
                    raise RuntimeError('Selecting a coating did not populate its density.')
                density.set('18.7')
                app._beamline_apply_parameters.invoke()
                saved = {row['id']: row['text'] for row in
                         app._scan_rml_document()['components'][index]['parameters']}
                if saved['materialCoating1'] != 'Au' or float(saved['densityCoating1']) != 18.7:
                    raise RuntimeError('The packaged Beamline editor did not save the edited coating density.')

            for name in ('energy', 'design'):
                if len((folder / f'{name}.txt').read_text(encoding='utf-8-sig').splitlines()) < 2:
                    raise RuntimeError(f'{name} data export did not contain rows.')
                with (folder / f'{name}.png').open('rb') as image:
                    if image.read(8) != b'\x89PNG\r\n\x1a\n':
                        raise RuntimeError(f'{name} figure export is not a PNG.')
            if errors:
                raise RuntimeError('Desktop callback failed.') from errors[0]
        finally:
            app.close()
    print('Home tiles, tabs, contamination, coating density, absorption edges, and ASCII/PNG exports passed.')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding='utf-8', errors='backslashreplace', write_through=True)

    try:
        prepare_data(Path(sys._MEIPASS))
    except OSError as error:
        if len(sys.argv) == 1:
            ctypes.windll.user32.MessageBoxW(None, f'{error}\n{error.__cause__}', 'BEAMLINE Workbench', 0x10)
        else:
            print(error, file=sys.stderr)
        raise SystemExit(1) from error

    if sys.argv[1:] == ['--portable-check-tk']:
        check_tk()
    elif sys.argv[1:] == ['--portable-check-misalignment']:
        check_misalignment()
    elif len(sys.argv) == 4 and sys.argv[1] == '--portable-check-desktop':
        check_desktop_exports(*sys.argv[2:])
    else:
        from beamline_workbench import main

        raise SystemExit(main())
