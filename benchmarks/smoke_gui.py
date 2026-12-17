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
                app = BeamlineWorkbench(root, initial_config=config)
                root.update_idletasks()
                root.update()
                assert app.rml_document is not None
                app._show_mono_design_kind('pgm')
                root.update_idletasks()
                assert app._mono_design is not None
            finally:
                root.destroy()
    print('Desktop, example loading, and MonoDesign construction passed.')

if __name__ == '__main__':
    main()
