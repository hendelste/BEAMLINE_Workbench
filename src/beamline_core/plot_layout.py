"""Fit figure-level annotations to the width of the current plot viewport."""

def use_manual_plot_layout(figure):
    """Clear the inherited layout engine before applying explicit subplot margins."""
    from matplotlib import rc_context

    with rc_context({'figure.autolayout':False,'figure.constrained_layout.use':False}):
        figure.set_layout_engine(None)


def _wrap_annotation(text, width, measure):
    lines = []
    for paragraph in text.split('\n'):
        line = ''
        for word in paragraph.split():
            candidate = f'{line} {word}' if line else word
            if line and measure(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return '\n'.join(lines)


def fit_figure_annotations(figure, renderer):
    """Keep long headers and footnotes visible and restore their size on widening."""
    from matplotlib import cbook
    from matplotlib.layout_engine import ConstrainedLayoutEngine, TightLayoutEngine

    bounds = figure.bbox
    gutter = renderer.points_to_pixels(3)
    for ax in figure.axes:
        label = ax.xaxis.label
        details = getattr(label, '_workbench_footprint_details', None)
        if details:
            lines = []
            for item in details:
                candidate = '   ·   '.join([lines[-1], item]) if lines else item
                width = renderer.get_text_width_height_descent(candidate, label.get_fontproperties(), False)[0]
                if not lines or width > .78*bounds.width:
                    lines.append(item)
                else:
                    lines[-1] = candidate
            label.set_text('Local X [mm]\n'+'\n'.join(lines))
    for label in figure.texts:
        if not label.get_visible() or not label.get_text().strip() or label.get_wrap():
            continue
        x, _ = label.get_transform().transform(label.get_position())
        room_left = x-bounds.x0-gutter
        room_right = bounds.x1-x-gutter
        alignment = label.get_horizontalalignment()
        if alignment == 'center':
            available = 2*min(room_left,room_right)
        else:
            available = room_right if alignment == 'left' else room_left
        if available <= 0:
            continue
        original_size = getattr(label, '_workbench_annotation_size', label.get_fontsize())
        label._workbench_annotation_size = original_size
        text = label.get_text()
        if text != getattr(label, '_workbench_fitted_text', None):
            label._workbench_annotation_text = text
        text = label._workbench_annotation_text
        layout_key = (available, figure.dpi, text)
        if layout_key == getattr(label,'_workbench_annotation_layout',None):
            continue
        label._workbench_annotation_layout = layout_key
        font = label.get_fontproperties().copy()
        font.set_size(original_size)
        def measure(line):
            return renderer.get_text_width_height_descent(line,font,
                ismath=cbook.is_math_text(line) if label.get_parse_math() else False)[0]
        if (isinstance(figure.get_layout_engine(),(ConstrainedLayoutEngine,TightLayoutEngine)) and
                not cbook.is_math_text(text) and
                label in (getattr(figure,'_suptitle',None),getattr(figure,'_supxlabel',None))):
            text = _wrap_annotation(text,available,measure)
        if text != label.get_text():
            label.set_text(text)
        label._workbench_fitted_text = text
        width = max(measure(line) for line in text.split('\n'))
        if width <= 0:
            continue
        fitted_size = original_size*min(1.0,available/width)
        if abs(label.get_fontsize()-fitted_size) > .05:
            label.set_fontsize(fitted_size)
        # FreeType's hinted pixel sizes can differ from a proportional estimate.
        for _ in range(3):
            actual_width = label.get_window_extent(renderer).width
            if actual_width <= available:
                break
            fitted_size *= available/(actual_width+2)
            label.set_fontsize(fitted_size)
