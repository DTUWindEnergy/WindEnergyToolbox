import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from wetb.hawc2.sensor_search import SensorSearch
from wetb.gtsdf.gtsdf import load


def dlc_colors(count):
    """Return the configured DLC colors without repeating them."""
    colors = ['#4477AA', '#FF9800','#A6D854', '#AA3377', '#66CCEE',
              '#F4C300', '#EE6677', '#332288', '#7A5CFA', '#BBBBBB',
              '#994455', '#44AA99', '#CCBB44', '#661100',  '#228833',
              '#004D40', '#F5D0A9', '#8822CC', '#333333', '#B85C00',
              '#C4B5FD','#8C6D31']
    if count > len(colors):
        raise ValueError(f'DLC plots support at most {len(colors)} distinct colors; got {count}.')
    return colors[:count]


def write_text_file(output_path, text, encoding="utf-8"):
    """Write ``text`` to ``output_path``, creating missing parent directories.

    Returns the normalized ``Path`` used for the write. This helper has filesystem
    side effects and overwrites an existing file at the requested path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding=encoding)
    return output_path


def latex_escape(value):
    """Return ``value`` as text with LaTeX-special characters escaped.

    ``None`` becomes an empty string. Use this for plain text placed in LaTeX;
    it intentionally does not preserve existing LaTeX markup.
    """
    if value is None:
        return ""

    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }

    return re.sub(
        r"[\\&%$#_{}~^]",
        lambda match: replacements[match.group(0)],
        text,
    )


def latex_filename(value):
    """Return a filename for display as literal LaTeX text.

    ``\\detokenize`` keeps path separators and underscores visible, rather
    than rendering a Windows path separator as ``\\textbackslash{}``.  The
    typewriter font also makes source-file names distinguishable in tables.
    """
    if value is None:
        return ""
    return rf"\texttt{{\detokenize{{{value}}}}}"


def get_component_ids(component_match, nc_file):
    """Select report sensors using the same filters as SensorSearch.

    A missing or non-sensor-indexed metadata coordinate cannot satisfy a
    requested filter, so that dataset has no matches.
    """
    if 'sensor_name' not in nc_file.coords:
        return []
    fields = {'name': 'sensor_name', 'unit': 'sensor_unit',
              'desc': 'sensor_description', 'htc': 'htc_input'}
    metadata = {}
    for field, coordinate in fields.items():
        coord = nc_file.coords.get(coordinate)
        if coord is not None and coord.dims == ('sensor_name',):
            metadata['names' if field == 'name' else 'units' if field == 'unit' else field] = coord.values
    for field in component_match:
        required = 'htc' if field == 'label' else field
        if required != 'id' and required not in fields:
            raise ValueError(f'Unknown SensorSearch field: {field}')
        if required != 'id' and fields[required] not in nc_file.coords:
            return []
        if required != 'id' and nc_file.coords[fields[required]].dims != ('sensor_name',):
            return []
    return SensorSearch(**metadata).get_sensor_id(**component_match).tolist()


def latex_path(path, relative_to=None):
    """Return a POSIX path suitable for LaTeX ``\\input`` and graphics commands.

    When ``relative_to`` is supplied, ``path`` must be beneath it and is made
    relative to that directory before conversion.
    """
    path = Path(path)
    if relative_to is not None:
        path = path.relative_to(Path(relative_to))
    return path.as_posix()


def chunked(items, chunk_size):
    """Gives consecutive groups containing at most ``chunk_size`` items.

    The report uses this to split many plot tasks into figure pages with a
    limited number of subplots. For example, five tasks with ``chunk_size=2``
    yield pages containing two, two, and one task. The final group may therefore
    be shorter. ``items`` must support ``len`` and slicing.
    """
    for idx in range(0, len(items), chunk_size):
        yield items[idx:idx + chunk_size]


def ensure_output_dir(save_dir):
    """Create ``save_dir`` and return it as a ``Path``, or return ``None`` unchanged.
    """
    if save_dir is None:
        return None
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def normalize_sensor_ids(sensor_input, sort_sensors=True):
    """sorts and converts given ids into ordered array for plotting.
    """
    sensors = list(sensor_input)
    return sorted(sensors) if sort_sensors else sensors


def group_load_sensors(data, sensor_ids):
    """Group matching Fx/Fy/Fz and Mx/My/Mz channels; retain other sensors."""
    groups = {}
    for position, sensor_id in enumerate(sensor_ids):
        name = str(data.sensor_name.values[sensor_id])
        description = (str(data.sensor_description.values[sensor_id])
                       if 'sensor_description' in data.coords else name)
        match = re.search(r'(?i)\b([fm])([xyz])\b', description)
        if not match:
            match = re.search(r'(?i)\b([fm])([xyz])\b', name)
            description = name
        if match:
            key = (match.group(1).lower(),
                   (description[:match.start()] + description[match.end():]).strip().lower())
            order = 'xyz'.index(match.group(2).lower())
        else:
            key = ('other', position)
            order = 0
        groups.setdefault(key, []).append((order, position, sensor_id))
    return [[(position, sensor_id) for _, position, sensor_id in sorted(group)[start:start + 3]]
            for group in groups.values() for start in range(0, len(group), 3)]


def normalize_dlc_filter(dlcs):
    """Return selected DLC labels as strings, or ``None`` for all DLCs."""
    if dlcs in (None, "all"):
        return None
    if isinstance(dlcs, (str, int, float)):
        return [str(dlcs)]
    return [str(dlc) for dlc in dlcs]


def normalize_m_values(m_value, sensors, name="m_value"):
    """Return one fatigue exponent for each selected sensor.

    A scalar ``m_value`` is broadcast to every sensor; an array-like value must
    have exactly one entry per sensor. Raises ``ValueError`` with ``name`` in the
    message when lengths differ.
    """
    values = np.asarray(m_value)
    if values.ndim == 0:
        values = np.full(len(sensors), values.item())
    if len(sensors) != len(values):
        raise ValueError(f"sensor_input and {name} must have same length")
    return values


def make_subplot_grid(polar=False, n_panels=6):
    """Create a compact report subplot grid and return its flat axes array.

    The layout grows from one panel through a maximum of six panels. This keeps
    short final pages (for example, two remaining DLCs) from reserving the
    empty height of the standard 3-by-2 grid. Set ``polar`` for polar axes.
    """
    if not 1 <= n_panels <= 6:
        raise ValueError("n_panels must be between one and six")

    if n_panels == 1:
        nrows, ncols = 1, 1
    elif n_panels == 2:
        nrows, ncols = 1, 2
    elif n_panels <= 4:
        nrows, ncols = 2, 2
    else:
        nrows, ncols = 3, 2

    subplot_kw = {"polar": True} if polar else None
    fig, axes = _get_plt().subplots(
        nrows,
        ncols,
        figsize=(7 * ncols, 5 * nrows),
        subplot_kw=subplot_kw,
        squeeze=False,
    )
    return fig, axes.ravel()


def finish_subplot_grid(fig, axes, used_count, save_path=None, show=True):
    """Finalize a subplot page after ``used_count`` panels were populated."""
    for ax in axes[used_count:]:
        ax.axis("off")

    fig.tight_layout()
    finish_figure(fig, save_path=save_path, show=show, close_all=True)


def finish_figure(fig, save_path=None, show=True, close_all=False):
    """Save, display or close ``fig`` according to the requested output mode."""
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt = _get_plt()
    if show:
        plt.show()
    else:
        plt.close(fig)

    if close_all:
        plt.close("all")


def _get_plt():
    """Import Matplotlib only for helpers that create or finalize figures."""
    import matplotlib.pyplot as plt
    return plt




def resolve_component_sensors(results_dir, components):
    """Resolve component sensor indices from the first result file.

    All result files must contain the same sensors in the same order.

    Parameters
    ----------
    results_dir : Path
        Directory containing simulation result files.
    components : iterable of Component
        Components and their sensor matching rules.

    Returns
    -------
    tuple of lists
        Six-channel component tuples for extreme loads, followed by force
        and moment sensor pairs for directional loads.
    """
    result_files = sorted(results_dir.rglob('*.hdf5'))
    if not result_files:
        raise FileNotFoundError(f'No *.hdf5 files found in {results_dir}')
    _, _, info = load(str(result_files[0]))
    search = SensorSearch(names=info['attribute_names'], units=info['attribute_units'],
                          desc=info['attribute_descriptions'], htc=info.get('htc_input'))
    sensors_info, directional_sensors_info = [], []
    for component in components:
        matched_ids = set(search.get_sensor_id(**component.match))
        indices = {}
        for channel in ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'):
            candidates = search(name=channel)
            candidates = candidates[
                candidates['id'].isin(matched_ids)
                & candidates['name'].str.match(rf'^\s*{channel}(?:\s|$)', case=False)
            ]
            if len(candidates) == 1:
                indices[channel] = int(candidates['id'].iloc[0])
            else:
                warnings.warn(
                    f"{component.name}: {channel} has {len(candidates)} matches "
                    f"(sensor IDs: {candidates['id'].tolist()}); dependent sensor inputs are omitted.",
                    stacklevel=2,
                )
        load_components = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
        if all(channel in indices for channel in load_components):
            sensors_info.append((component.name, *(indices[channel] for channel in load_components)))
        for label, x, y in (('force', 'Fx', 'Fy'), ('moment', 'Mx', 'My')):
            if x in indices and y in indices:
                directional_sensors_info.append((f'{component.name} {label}', indices[x], indices[y]))
    return sensors_info, directional_sensors_info


