"""File pickers with the native Windows Common Item Dialog."""

import sys
from contextlib import contextmanager


def ask_open_file(*, parent, title, initialdir=None, filetypes=()):
    if sys.platform == 'win32':
        try:
            path, _ = _windows_file_dialog(parent, title, initialdir, filetypes, mode='open')
            return path
        except (AttributeError, OSError):
            pass
    from tkinter import filedialog

    with _dialog_dpi(-2):
        return filedialog.askopenfilename(parent=parent, title=title, initialdir=initialdir, filetypes=filetypes)


def ask_save_file(*, parent, title, initialdir=None, initialfile='', defaultextension='',
                  filetypes=(), typevariable=None, strict_filetypes=False):
    if sys.platform == 'win32':
        selected = typevariable.get() if typevariable is not None else ''
        try:
            path, label = _windows_file_dialog(parent, title, initialdir, filetypes, mode='save',
                                               initialfile=initialfile, defaultextension=defaultextension,
                                               selected_type=selected, strict_filetypes=strict_filetypes)
        except (AttributeError, OSError):
            pass
        else:
            if path and label and typevariable is not None:
                typevariable.set(label)
            return path
    from tkinter import filedialog

    with _dialog_dpi(-2):
        return filedialog.asksaveasfilename(parent=parent, title=title, initialdir=initialdir,
                                            initialfile=initialfile, defaultextension=defaultextension,
                                            filetypes=filetypes, typevariable=typevariable)


def ask_directory(*, parent, title, initialdir=None):
    if sys.platform == 'win32':
        try:
            path, _ = _windows_file_dialog(parent, title, initialdir, (), mode='folder')
            return path
        except (AttributeError, OSError):
            pass
    from tkinter import filedialog

    with _dialog_dpi(-2):
        return filedialog.askdirectory(parent=parent, title=title, initialdir=initialdir)


@contextmanager
def _dialog_dpi(context):
    """Keep the Windows picker scaling temporary, including when it is cancelled."""
    previous = None
    if sys.platform == 'win32':
        import ctypes as c

        try:
            set_context = c.windll.user32.SetThreadDpiAwarenessContext
        except AttributeError:
            pass  # Older Windows versions have only a process-wide DPI context.
        else:
            set_context.argtypes = (c.c_void_p,)
            set_context.restype = c.c_void_p
            previous = set_context(c.c_void_p(context))
    try:
        yield
    finally:
        if previous:
            set_context(previous)


def _windows_file_dialog(parent, title, initialdir, filetypes, *, mode, initialfile='',
                         defaultextension='', selected_type='', strict_filetypes=False):
    import ctypes as c
    from ctypes import wintypes as w
    from uuid import UUID

    class GUID(c.Structure):
        _fields_ = [('value', c.c_ubyte * 16)]

    class Filter(c.Structure):
        _fields_ = [('label', w.LPCWSTR), ('patterns', w.LPCWSTR)]

    def guid(value):
        return GUID.from_buffer_copy(UUID(value).bytes_le)

    def method(obj, slot, result, *arguments):
        table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(result, c.c_void_p, *arguments)(table[slot])

    def check(code):
        if code < 0:
            raise OSError(f'Windows file picker returned 0x{code & 0xffffffff:08x}.')

    ole = c.windll.ole32
    shell = c.windll.shell32
    user = c.windll.user32
    ole.CoInitializeEx.argtypes = (c.c_void_p, w.DWORD)
    ole.CoCreateInstance.argtypes = (c.POINTER(GUID), c.c_void_p, w.DWORD,
                                    c.POINTER(GUID), c.POINTER(c.c_void_p))
    ole.CoTaskMemFree.argtypes = (c.c_void_p,)
    shell.SHCreateItemFromParsingName.argtypes = (w.LPCWSTR, c.c_void_p,
                                                c.POINTER(GUID), c.POINTER(c.c_void_p))
    user.GetAncestor.argtypes = (w.HWND, w.UINT)
    user.GetAncestor.restype = w.HWND

    if mode == 'save':
        clsid = guid('C0B4E2F3-BA21-4773-8DBA-335EC946EB8B')  # FileSaveDialog
        iid_dialog = guid('84BCCD23-5FDE-4CDB-AEA4-AF64B83D78AB')
    else:
        clsid = guid('DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7')  # FileOpenDialog
        iid_dialog = guid('D57C7288-D4AD-4768-BE02-9D969532D960')
    iid_shell_item = guid('43826D1E-E718-42EE-BC55-A1E261C37BFE')
    dialog, folder, selected, path = (c.c_void_p() for _ in range(4))
    check(ole.CoInitializeEx(None, 2))  # COINIT_APARTMENTTHREADED
    try:
        check(ole.CoCreateInstance(c.byref(clsid), None, 1, c.byref(iid_dialog), c.byref(dialog)))
        # IFileDialog slots after IUnknown and IModalWindow.
        options = w.DWORD()
        check(method(dialog, 10, c.c_long, c.POINTER(w.DWORD))(dialog, c.byref(options)))
        flags = options.value | 0x40 | 0x08  # FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR
        if mode == 'folder':
            flags |= 0x20  # FOS_PICKFOLDERS
        if strict_filetypes and mode == 'save':
            flags |= 0x04  # FOS_STRICTFILETYPES
        check(method(dialog, 9, c.c_long, w.DWORD)(dialog, flags))
        check(method(dialog, 17, c.c_long, w.LPCWSTR)(dialog, title))
        if filetypes:
            filters = (Filter * len(filetypes))(*(Filter(label, ';'.join(patterns.split()))
                                                  for label, patterns in filetypes))
            check(method(dialog, 4, c.c_long, w.UINT, c.POINTER(Filter))(dialog, len(filters), filters))
            if mode == 'save':
                labels = [label for label, _ in filetypes]
                index = labels.index(selected_type) + 1 if selected_type in labels else 1
                check(method(dialog, 5, c.c_long, w.UINT)(dialog, index))
        if defaultextension:
            check(method(dialog, 22, c.c_long, w.LPCWSTR)(dialog, defaultextension.lstrip('.')))
        if initialfile:
            check(method(dialog, 15, c.c_long, w.LPCWSTR)(dialog, initialfile))
        if initialdir and shell.SHCreateItemFromParsingName(str(initialdir), None, c.byref(iid_shell_item),
                                                           c.byref(folder)) >= 0:
            check(method(dialog, 12, c.c_long, c.c_void_p)(dialog, folder))
        hwnd = parent.winfo_id()
        owner = user.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT
        with _dialog_dpi(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            status = method(dialog, 3, c.c_long, w.HWND)(dialog, owner)
        if status & 0xffffffff == 0x800704c7:  # ERROR_CANCELLED
            return '', ''
        check(status)
        check(method(dialog, 20, c.c_long, c.POINTER(c.c_void_p))(dialog, c.byref(selected)))
        check(method(selected, 5, c.c_long, w.DWORD, c.POINTER(c.c_void_p))(
            selected, 0x80058000, c.byref(path)))  # SIGDN_FILESYSPATH
        label = ''
        if mode == 'save' and filetypes:
            index = w.UINT()
            check(method(dialog, 6, c.c_long, c.POINTER(w.UINT))(dialog, c.byref(index)))
            if 1 <= index.value <= len(filetypes):
                label = filetypes[index.value - 1][0]
        return c.wstring_at(path), label
    finally:
        if path:
            ole.CoTaskMemFree(path)
        for obj in (selected, folder, dialog):
            if obj:
                method(obj, 2, w.ULONG)(obj)
        ole.CoUninitialize()
