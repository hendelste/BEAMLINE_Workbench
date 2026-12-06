"""File pickers with the native Windows Common Item Dialog."""

import sys


def ask_open_file(*, parent, title, initialdir=None, filetypes=()):
    if sys.platform == 'win32':
        try:
            return _windows_open_file(parent, title, initialdir, filetypes)
        except (AttributeError, OSError):
            pass
    from tkinter import filedialog

    return filedialog.askopenfilename(parent=parent, title=title, initialdir=initialdir, filetypes=filetypes)


def _windows_open_file(parent, title, initialdir, filetypes):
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

    clsid = guid('DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7')  # FileOpenDialog
    iid_open = guid('D57C7288-D4AD-4768-BE02-9D969532D960')
    iid_shell_item = guid('43826D1E-E718-42EE-BC55-A1E261C37BFE')
    dialog, folder, selected, path = (c.c_void_p() for _ in range(4))
    check(ole.CoInitializeEx(None, 2))  # COINIT_APARTMENTTHREADED
    try:
        check(ole.CoCreateInstance(c.byref(clsid), None, 1, c.byref(iid_open), c.byref(dialog)))
        # IFileDialog slots after IUnknown and IModalWindow.
        options = w.DWORD()
        check(method(dialog, 10, c.c_long, c.POINTER(w.DWORD))(dialog, c.byref(options)))
        check(method(dialog, 9, c.c_long, w.DWORD)(dialog, options.value | 0x40))  # FOS_FORCEFILESYSTEM
        check(method(dialog, 17, c.c_long, w.LPCWSTR)(dialog, title))
        if filetypes:
            filters = (Filter * len(filetypes))(*(Filter(label, ';'.join(patterns.split()))
                                                   for label, patterns in filetypes))
            check(method(dialog, 4, c.c_long, w.UINT, c.POINTER(Filter))(dialog, len(filters), filters))
        if initialdir and shell.SHCreateItemFromParsingName(str(initialdir), None, c.byref(iid_shell_item),
                                                           c.byref(folder)) >= 0:
            check(method(dialog, 12, c.c_long, c.c_void_p)(dialog, folder))
        hwnd = parent.winfo_id()
        owner = user.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT
        status = method(dialog, 3, c.c_long, w.HWND)(dialog, owner)
        if status & 0xffffffff == 0x800704c7:  # ERROR_CANCELLED
            return ''
        check(status)
        check(method(dialog, 20, c.c_long, c.POINTER(c.c_void_p))(dialog, c.byref(selected)))
        check(method(selected, 5, c.c_long, w.DWORD, c.POINTER(c.c_void_p))(
            selected, 0x80058000, c.byref(path)))  # SIGDN_FILESYSPATH
        return c.wstring_at(path)
    finally:
        if path:
            ole.CoTaskMemFree(path)
        for obj in (selected, folder, dialog):
            if obj:
                method(obj, 2, w.ULONG)(obj)
        ole.CoUninitialize()
