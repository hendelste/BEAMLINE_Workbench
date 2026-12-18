"""Graphite and amber (Dark) or white and cobalt (Light). Shared by Tk and plots, without process-wide settings."""

BASE = '#14161a'
HEADER = '#191b20'
PANEL = '#202329'
FIELD = '#292e36'
HOVER = '#383f4a'
GRID = '#393e47'
EDGE = '#596372'
INK = '#f3f4f6'
MUTED = '#c0c4ce'
DISABLED = '#9ba3b0'
AMBER = '#ffb447'
BRIGHT = '#ffcb79'
ON_AMBER = '#1f170c'
SELECTED = '#413320'
RED = '#ff8796'
ERROR = '#482831'
GREEN = '#84d6a5'
SUCCESS = '#203b34'
BLUE = '#78baff'
INFO = '#22344b'
CYAN = '#4bd6d1'
PURPLE = '#c19aff'
PINK = '#f48ac6'
ORANGE = '#ff9468'
SERIES = (AMBER, BLUE, CYAN, RED, PURPLE, GREEN, PINK, ORANGE)


DARK = {key: value for key, value in globals().items() if key.isupper() and isinstance(value, str)}
LIGHT = dict(
    BASE='#eef3fa', HEADER='#e2edff', PANEL='#ffffff', FIELD='#f4f7fc',
    HOVER='#dce8f8', GRID='#d8e1ee', EDGE='#8194af', INK='#122744',
    MUTED='#465c77', DISABLED='#606f85', AMBER='#205ac5', BRIGHT='#143e94',
    ON_AMBER='#fefefe', SELECTED='#dbe9ff', RED='#af223f', ERROR='#ffeaed',
    GREEN='#136d49', SUCCESS='#e2f5ee', BLUE='#154782', INFO='#e8f1ff',
    CYAN='#007773', PURPLE='#7347af', PINK='#a73f86', ORANGE='#b85014',
)
is_light = False


def set_light(enabled):
    """Select the palette for newly constructed Workbench views and exports."""
    global is_light, SERIES
    is_light = enabled
    globals().update(LIGHT if enabled else DARK)
    SERIES = (AMBER, BLUE, CYAN, RED, PURPLE, GREEN, PINK, ORANGE)


def replacements():
    source, target = (DARK, LIGHT) if is_light else (LIGHT, DARK)
    return {value: target[key] for key, value in source.items()}


def harmonic_color(order):
    """Keep the same harmonic identifiable even when earlier branches are absent."""
    order = max(1, int(order or 1))
    index = order // 2 if order % 2 else order // 2 + 3
    return SERIES[index % len(SERIES)]


def configure_controls(style, root):
    """Style Tk defaults too, including widgets created later in dialogs."""
    root.configure(background=BASE)
    for option, value in {
        'background': PANEL, 'foreground': INK, 'activeBackground': HOVER,
        'activeForeground': INK, 'disabledForeground': DISABLED, 'disabledBackground': FIELD,
        'highlightBackground': PANEL, 'highlightColor': AMBER, 'insertBackground': INK,
        'selectBackground': AMBER, 'selectForeground': ON_AMBER, 'selectColor': SELECTED,
        'font': 'TkDefaultFont', 'Menu.font': 'TkMenuFont', 'Text.font': 'TkTextFont',
        'Listbox.background': FIELD, 'Listbox.foreground': INK,
        'TCombobox*Listbox.background': FIELD, 'TCombobox*Listbox.foreground': INK,
        'TCombobox*Listbox.selectBackground': AMBER, 'TCombobox*Listbox.selectForeground': ON_AMBER,
    }.items():
        root.option_add('*' + option, value)
    style.configure('.', background=BASE, foreground=INK, font='TkDefaultFont',
                    fieldbackground=FIELD, bordercolor=EDGE, lightcolor=GRID, darkcolor=GRID,
                    troughcolor=BASE, focuscolor=AMBER, arrowcolor=INK, insertcolor=INK,
                    selectbackground=AMBER, selectforeground=ON_AMBER)
    style.map('.', background=[('disabled', PANEL), ('active', HOVER)],
              foreground=[('disabled', DISABLED)], bordercolor=[('focus', AMBER)])
    for name in ('TCheckbutton', 'TRadiobutton'):
        style.configure(name, background=PANEL, indicatorbackground=FIELD, indicatorforeground=ON_AMBER)
        style.map(name, background=[('active', HOVER)],
                  indicatorbackground=[('disabled', EDGE), ('selected', AMBER), ('active', HOVER)],
                  indicatorforeground=[('selected', ON_AMBER), ('!selected', INK)])
    for name in ('TButton', 'TMenubutton', 'Toolbutton'):
        style.configure(name, background=FIELD, foreground=INK, bordercolor=EDGE, relief='flat',
                        lightcolor=FIELD, darkcolor=FIELD, borderwidth=1)
        style.map(name, background=[('disabled', PANEL), ('pressed', SELECTED),
                                    ('selected', SELECTED), ('active', HOVER)],
                  foreground=[('disabled', DISABLED), ('selected', AMBER)],
                  bordercolor=[('focus', AMBER), ('active', MUTED)])
    for name in ('TEntry', 'TSpinbox', 'TCombobox'):
        style.configure(name, fieldbackground=FIELD, background=FIELD, foreground=INK,
                        lightcolor=FIELD, darkcolor=FIELD, bordercolor=EDGE, insertcolor=INK)
        style.map(name, bordercolor=[('invalid', RED), ('focus', AMBER)],
                  fieldbackground=[('invalid', ERROR), ('disabled', PANEL), ('readonly', FIELD)],
                  foreground=[('disabled', DISABLED), ('readonly', INK)],
                  selectbackground=[('!focus', FIELD)], selectforeground=[('!focus', INK)])
    for name in ('Run.TButton', 'Primary.TButton', 'Calc.TButton', 'Mono.Calc.TButton'):
        style.configure(name, background=AMBER, foreground=ON_AMBER, bordercolor=AMBER,
                        lightcolor=AMBER, darkcolor=AMBER, font='TkHeadingFont', borderwidth=1)
        style.map(name, background=[('disabled', FIELD), ('pressed', '#12367a' if is_light else '#eba23c'), ('active', BRIGHT)],
                  foreground=[('disabled', DISABLED), ('!disabled', ON_AMBER)],
                  **{edge: [('disabled', GRID), ('focus', INK), ('!disabled', AMBER)]
                     for edge in ('bordercolor', 'lightcolor', 'darkcolor')})
    style.configure('Stop.TButton', foreground=RED, background=ERROR, bordercolor=RED)
    style.map('Stop.TButton', background=[('disabled', PANEL), ('active', '#ffdae0' if is_light else '#653040')],
              foreground=[('disabled', DISABLED)], bordercolor=[('disabled', GRID), ('focus', RED)])
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, borderwidth=0)
    style.configure('Treeview.Heading', background=FIELD, foreground=AMBER, font='TkHeadingFont')
    style.map('Treeview', background=[('selected', AMBER)], foreground=[('selected', ON_AMBER)])
    style.configure('TNotebook.Tab', background=FIELD, font='TkHeadingFont', borderwidth=0)
    style.map('TNotebook.Tab', background=[('selected', SELECTED), ('active', HOVER)],
              foreground=[('selected', AMBER), ('active', INK)])
    style.configure('TScale', background=EDGE, troughcolor=BASE)
    style.configure('TProgressbar', background=AMBER, troughcolor=FIELD)
    style.configure('TLabelframe', background=PANEL, bordercolor=EDGE)
    style.configure('TLabelframe.Label', background=PANEL, foreground=AMBER, font='TkHeadingFont')
