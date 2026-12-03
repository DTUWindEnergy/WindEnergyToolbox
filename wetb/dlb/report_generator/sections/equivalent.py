import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

from wetb.dlb.report_generator.dlb_latex import (
    detect_force,
    fit_table_latex_to_page,
    include_equivalent_png_files,
    latex_escape,
)
from wetb.dlb.report_generator.dlb_utils import finish_figure, finish_subplot_grid, make_subplot_grid
from wetb.dlb.report_generator.dlb_utils import (
    dlc_colors, ensure_output_dir, group_load_sensors, normalize_m_values, normalize_sensor_ids, write_text_file,
)
from wetb.dlb.report_generator.sections.base import ReportSection


def plot_dlb_equivalent_bar(
    dlb_equivalent_loads,
    sensor_input,
    m_value,
    component=None,
    sort_sensors: bool = True,
    save_dir: str | None = None,
    show: bool = True,
):
    """
    Plot long-term DEL summary bars for selected sensors.

    dlb_equivalent_loads can be either one weighted equivalent-load DataArray or
    a dict of case_name -> weighted equivalent-load DataArray for comparison.
    """
    if isinstance(dlb_equivalent_loads, dict):
        case_loads = dlb_equivalent_loads
    else:
        # Use a synthetic label to give the single-case and comparison paths
        # the same grouped-bar implementation.
        case_loads = {"DEL": dlb_equivalent_loads}

    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    m_values = normalize_m_values(m_value, sensors)

    reference = next(iter(case_loads.values()))
    selected = reference.isel(sensor_name=sensors)
    units = [
        unit for unit in np.unique(selected.sensor_unit.values)
        if str(unit) != "nan"
    ]

    # Loads with different physical units cannot share a meaningful y-axis.
    # Each unit therefore receives a separate row of grouped bars.

    save_dir = ensure_output_dir(save_dir)
    if save_dir is not None:
        title = component or "Equivalent Loads"
        safe_component = str(title).replace(" ", "_").replace(":", "")
        for stale_file in save_dir.glob(f"{safe_component}_DEL_summary_*.png"):
            stale_file.unlink()

    if not units:
        return

    title = component or "Equivalent Loads"
    case_names = list(case_loads.keys())
    max_labels = max(
        len([
            sensor_id for sensor_id in sensors
            if str(reference.sensor_unit.values[sensor_id]) == str(unit)
        ])
        for unit in units
    )
    fig_height = max(4.0 * len(units), 4.5)
    fig_width = max(8, max_labels * 1.2)
    fig, axes = plt.subplots(
        len(units),
        1,
        figsize=(fig_width, fig_height),
        squeeze=False,
    )

    for ax, unit in zip(axes.ravel(), units):
        unit_sensor_positions = [
            pos for pos, sensor_id in enumerate(sensors)
            if str(reference.sensor_unit.values[sensor_id]) == str(unit)
        ]
        if not unit_sensor_positions:
            continue

        labels = [
            str(reference.sensor_name.values[sensors[pos]])
            for pos in unit_sensor_positions
        ]
        x = np.arange(len(labels))
        width = min(0.8 / max(len(case_names), 1), 0.35)

        for case_idx, case_name in enumerate(case_names):
            da_case = case_loads[case_name]
            values = []

            for pos in unit_sensor_positions:
                sensor_id = sensors[pos]
                m_val = m_values[pos]
                value = da_case.isel(sensor_name=sensor_id).sel(m=m_val).item()
                values.append(value)

            # Centre the case bars around each sensor tick regardless of the
            # number of compared report cases.
            offset = (case_idx - (len(case_names) - 1) / 2) * width
            ax.bar(x + offset, values, width=width, label=str(case_name))

        ax.set_xlabel("Sensor name")
        ax.set_ylabel(str(unit))
        ax.set_title(f"{str(unit)}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.3)
        if len(case_names) > 1:
            ax.legend()

    fig.suptitle(f"{title} lifetime DEL comparison")
    fig.tight_layout()

    save_path = None
    if save_dir is not None:
        fname = f"{safe_component}_DEL_summary.png"
        save_path = save_dir / fname

    finish_figure(fig, save_path=save_path, show=show, close_all=True)


def plot_fatigue_summary_damage(
    damage, sensor_input, m_values, fatigue_dlcs=None, wind_speed_dlc=None,
    component=None, save_dir=None, show=True,
):
    """Plot DLC damage percentages together and wind-speed damage per sensor."""
    if fatigue_dlcs is not None:
        damage = damage.sel(dlc=damage.dlc.astype(str).isin([str(d) for d in fatigue_dlcs]))
    if not damage.sizes['dlc']:
        return []
    dlc_by_label = {str(dlc): dlc for dlc in damage.dlc.values}
    if wind_speed_dlc is None or str(wind_speed_dlc) not in dlc_by_label:
        wind_speed_dlc = next(iter(dlc_by_label))
    index_by_dlc = damage.sum('wsp')
    sensors = list(sensor_input)
    m_values = normalize_m_values(m_values, sensors, name='m_values')
    save_dir = ensure_output_dir(save_dir)
    output_paths = []
    valid = []
    for sensor_id, m_value in zip(sensors, m_values):
        values = np.asarray(index_by_dlc.isel(sensor_name=sensor_id).sel(m=m_value).values, dtype=float)
        total_index = values.sum()
        if np.isfinite(total_index) and total_index > 0:
            valid.append((sensor_id, m_value, values / total_index * 100))
    if not valid:
        return output_paths

    fig, ax = plt.subplots(figsize=(max(8, len(valid) * 1.2), 6))
    x = np.arange(len(valid))
    bottom = np.zeros(len(valid))
    colors = dlc_colors(len(dlc_by_label))
    small_counts = np.zeros(len(valid), dtype=int)
    for index, dlc in enumerate(dlc_by_label):
        values = np.array([entry[2][index] for entry in valid])
        ax.bar(x, values, bottom=bottom, color=colors[index],
               label=dlc if dlc.upper().startswith('DLC') else f'DLC{dlc}')
        rgb = to_rgb(colors[index])
        text_color = 'black' if sum(a * b for a, b in zip(rgb, (0.299, 0.587, 0.114))) > 0.55 else 'white'
        for position, value in enumerate(values):
            center = bottom[position] + value / 2
            if value >= 5:
                ax.text(x[position], center, f'{value:.1f}%', ha='center', va='center',
                        color=text_color, fontsize=8)
            else:
                label = '<0.1%' if 0 < value < 0.05 else f'{value:.1f}%'
                ax.annotate(label, xy=(x[position], center),
                            xytext=(x[position], 104 + 4 * small_counts[position]),
                            ha='center', va='center', fontsize=7,
                            arrowprops={'arrowstyle': '-', 'color': colors[index], 'lw': 0.6})
                small_counts[position] += 1
        bottom += values
    ax.set(xlabel='Sensor', ylabel='Fatigue damage contribution [%]',
           title=f'{component or ""} fatigue damage contribution by DLC'.strip(),
           ylim=(0, 100 if not small_counts.any() else 108 + 4 * (small_counts.max() - 1)))
    ax.set_xticks(x, [f'{damage.sensor_name.values[sensor_id]} (m={m_value})'
                      for sensor_id, m_value, _ in valid],
                  rotation=45, ha='right')
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center',
               ncol=min(4, len(dlc_by_label)))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_path = None
    if save_dir is not None:
        name = str(component or 'component').replace(' ', '_').replace(':', '').replace('/', '_')
        save_path = save_dir / f'{name}_fatigue_damage_summary_by_dlc.png'
        output_paths.append(save_path)
    finish_figure(fig, save_path=save_path, show=show)

    output_paths.extend(plot_wind_speed_damage(
        {'Baseline': damage}, sensors, m_values, wind_speed_dlc, component, save_dir, show))
    return output_paths

def plot_fatigue_summary_damage_cases(
    case_data, sensor_input, m_values, fatigue_dlcs=None, wind_speed_dlc=None,
    component=None, save_dir=None, show=True,
):
    """Compare DLC damage shares and wind-speed damage for each sensor."""
    if fatigue_dlcs is not None:
        case_data = {name: data.sel(dlc=data.dlc.astype(str).isin([str(d) for d in fatigue_dlcs]))
                     for name, data in case_data.items()}
    case_names = list(case_data)
    reference = case_data[case_names[0]]
    dlcs = sorted({str(dlc) for data in case_data.values() for dlc in data.dlc.values})
    if not dlcs:
        return []
    if wind_speed_dlc is None or str(wind_speed_dlc) not in dlcs:
        wind_speed_dlc = dlcs[0]
    sensors = list(sensor_input)
    m_values = normalize_m_values(m_values, sensors, name='m_values')
    save_dir = ensure_output_dir(save_dir)
    output_paths = []
    entries = []
    for sensor_id, m_value in zip(sensors, m_values):
        cases = []
        for data in case_data.values():
            by_dlc = data.sum('wsp').isel(sensor_name=sensor_id).sel(m=m_value)
            values = {str(dlc): float(value) for dlc, value in zip(by_dlc.dlc.values, by_dlc.values)}
            total = sum(values.values())
            cases.append((values, total))
        entries.append((sensor_id, m_value, cases))

    fig, ax = plt.subplots(figsize=(max(10, len(entries) * 2.4), 6))
    colors = dlc_colors(len(dlcs))
    width = 0.34
    small_counts = np.zeros((len(entries), len(case_names)), dtype=int)
    for case_idx, case_name in enumerate(case_names):
        positions = np.arange(len(entries)) + (case_idx - (len(case_names) - 1) / 2) * width
        bottom = np.zeros(len(entries))
        for dlc_idx, dlc in enumerate(dlcs):
            values = np.array([case[case_idx][0].get(dlc, 0) / case[case_idx][1] * 100
                               if np.isfinite(case[case_idx][1]) and case[case_idx][1] > 0 else 0
                               for _, _, case in entries])
            ax.bar(positions, values, width=width * 0.85, bottom=bottom, color=colors[dlc_idx],
                   label=(dlc if dlc.upper().startswith('DLC') else f'DLC{dlc}') if case_idx == 0 else '_nolegend_')
            rgb = to_rgb(colors[dlc_idx])
            text_color = 'black' if sum(a * b for a, b in zip(rgb, (0.299, 0.587, 0.114))) > 0.55 else 'white'
            for idx, value in enumerate(values):
                if not np.isfinite(entries[idx][2][case_idx][1]) or entries[idx][2][case_idx][1] <= 0:
                    continue
                center = bottom[idx] + value / 2
                if value >= 5:
                    ax.text(positions[idx], center, f'{value:.1f}%', ha='center', va='center',
                            color=text_color, fontsize=7)
                else:
                    label = '<0.1%' if 0 < value < 0.05 else f'{value:.1f}%'
                    ax.annotate(label, xy=(positions[idx], center),
                                xytext=(positions[idx], 104 + 4 * small_counts[idx, case_idx]),
                                ha='center', va='center', fontsize=6,
                                arrowprops={'arrowstyle': '-', 'color': colors[dlc_idx], 'lw': 0.6})
                    small_counts[idx, case_idx] += 1
            bottom += values
        for idx, position in enumerate(positions):
            ax.text(position, -2, str(case_name), ha='center', va='top', fontsize=7, clip_on=False)
            if not np.isfinite(entries[idx][2][case_idx][1]) or entries[idx][2][case_idx][1] <= 0:
                ax.text(position, 50, 'N/A', ha='center', va='center', fontsize=8)

    labels = []
    for sensor_id, m_value, cases in entries:
        baseline, comparison = cases[0][1], cases[1][1]
        change = ((comparison / baseline - 1) * 100
                  if np.isfinite(baseline) and baseline > 0 and np.isfinite(comparison) else None)
        change_label = f'{change:+.1f}%' if change is not None else 'N/A'
        labels.append(f'{reference.sensor_name.values[sensor_id]} (m={m_value})\nTotal damage index change: {change_label}')
    ax.set_xticks(np.arange(len(entries)), labels, rotation=30, ha='right')
    ax.tick_params(axis='x', pad=22)
    ax.set(ylabel='Fatigue damage contribution [%]', title=f'{component or ""} fatigue damage contribution by DLC'.strip(),
           ylim=(0, 100 if not small_counts.any() else 108 + 4 * (small_counts.max() - 1)))
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=min(4, len(dlcs)))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_path = None
    if save_dir is not None:
        name = str(component or 'component').replace(' ', '_').replace(':', '').replace('/', '_')
        save_path = save_dir / f'{name}_fatigue_damage_comparison_by_dlc.png'
        output_paths.append(save_path)
    finish_figure(fig, save_path=save_path, show=show)

    output_paths.extend(plot_wind_speed_damage(
        case_data, sensors, m_values, wind_speed_dlc, component, save_dir, show))
    return output_paths


def plot_wind_speed_damage(case_data, sensors, m_values, dlc, component, save_dir, show):
    """Create appendix figures with up to six sensor panels per page."""
    reference = next(iter(case_data.values()))
    output_dir = ensure_output_dir(save_dir.parent / 'appendix_wind_speed') if save_dir is not None else None
    if output_dir is not None:
        for path in output_dir.glob('*wind_speed_damage_*.png'):
            path.unlink()
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    speeds = sorted({float(wsp) for data in case_data.values()
                     for wsp in data.where(data.dlc.astype(str) == str(dlc), drop=True).wsp.values})
    entries = list(zip(sensors, m_values))
    paths = []
    for start in range(0, len(entries), 6):
        page = entries[start:start + 6]
        fig, axes = make_subplot_grid(n_panels=len(page))
        for ax, (sensor_id, m_value) in zip(axes, page):
            width = 0.8 / len(case_data)
            for index, (case_name, data) in enumerate(case_data.items()):
                selected = data.where(data.dlc.astype(str) == str(dlc), drop=True)
                if not selected.sizes['dlc']:
                    continue
                values = selected.isel(dlc=0, sensor_name=sensor_id).sel(m=m_value)
                by_speed = dict(zip(map(float, values.wsp.values), values.values))
                heights = [by_speed.get(speed, np.nan) for speed in speeds]
                offset = (index - (len(case_data) - 1) / 2) * width
                ax.bar(np.arange(len(speeds)) + offset, heights, width=width,
                       color=colors[index % len(colors)], label=case_name)
            ax.set(xlabel='Wind speed [m/s]', ylabel='Fatigue damage index',
                   title=f'{reference.sensor_name.values[sensor_id]} (m={m_value})')
            ax.set_xticks(np.arange(len(speeds)), [f'{speed:g}' for speed in speeds], rotation=45)
            ax.grid(axis='y', alpha=0.3)
        if len(case_data) > 1:
            handles, labels = [], []
            for ax in axes:
                for handle, label in zip(*ax.get_legend_handles_labels()):
                    if label not in labels:
                        handles.append(handle)
                        labels.append(label)
            fig.legend(handles, labels, loc='lower center', ncol=len(labels))
        fig.suptitle(f'{component or ""} fatigue damage index by wind speed'.strip())
        fig.tight_layout(rect=(0, 0.05 if len(case_data) > 1 else 0, 1, 0.96))
        save_path = None
        if output_dir is not None:
            name = str(component or 'component').replace(' ', '_').replace(':', '').replace('/', '_')
            save_path = output_dir / f'{name}_wind_speed_damage_{start // 6 + 1}.png'
            paths.append(save_path)
        finish_figure(fig, save_path=save_path, show=show, close_all=True)
    return paths

def plot_dlb_equivalent(
    da: xr.DataArray, sensor_input, m_value, component=None, sort_sensors=True,
    save_dir=None, show=True, plots_per_file=6, _ax=None,
):
    """Plot short-term equivalent loads for all DLCs on one axis per sensor."""
    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    m_values = normalize_m_values(m_value, sensors)
    save_dir = ensure_output_dir(save_dir)
    for sensor_id, m_val in zip(sensors, m_values):
        sensor = da.isel(sensor_name=sensor_id).sel(m=m_val)
        if _ax is None:
            fig, axes = make_subplot_grid(n_panels=1)
            ax = axes[0]
        else:
            ax = _ax
        dlcs = np.unique(sensor.dlc.values)
        colors = dlc_colors(len(dlcs))
        for i, dlc in enumerate(dlcs):
            values = sensor.where(sensor.dlc == dlc, drop=True)
            ax.plot(values.wsp.values, values.values, linestyle="", marker="o", alpha=0.6,
                    color=colors[i], label=f"DLC {dlc}")
        title = (f"{component} {sensor.sensor_name.values}" if component is not None
                 else str(sensor.sensor_description.values) if "sensor_description" in sensor.coords
                 else str(sensor.sensor_name.values))
        ax.set(xlabel="Wind Speed [m/s]", ylabel=f"Short-term DEL [{sensor.sensor_unit.values}]",
               title=title)
        ax.grid(True)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=10, loc='upper center',
                      bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(handles)))
        save_path = None
        if save_dir is not None:
            name = str(title).replace(' ', '_').replace(':', '').replace('/', '_')
            save_path = save_dir / f"{name}_equivalent_all_DLCs.png"
        if _ax is None:
            finish_subplot_grid(fig, axes, 1, save_path=save_path, show=show)


def plot_dlb_equivalent_cases(
    case_data, sensor_input, m_value, component=None, sort_sensors=True,
    save_dir=None, show=True, plots_per_file=6, _ax=None,
):
    """Compare short-term equivalent loads for all DLCs on one axis per sensor."""
    reference = next(iter(case_data.values()))
    sensors = normalize_sensor_ids(sensor_input, sort_sensors)
    m_values = normalize_m_values(m_value, sensors)
    speeds = np.unique(np.concatenate([data.wsp.values for data in case_data.values()]))
    offset = np.min(np.diff(speeds)) * 0.08 if len(speeds) > 1 else 0.2
    save_dir = ensure_output_dir(save_dir)
    for sensor_id, m_val in zip(sensors, m_values):
        sensor = reference.isel(sensor_name=sensor_id).sel(m=m_val)
        dlcs = sorted({str(dlc) for data in case_data.values() for dlc in np.unique(data.dlc.values)})
        colors = dlc_colors(len(dlcs))
        if _ax is None:
            fig, axes = make_subplot_grid(n_panels=1)
            ax = axes[0]
        else:
            ax = _ax
        for dlc_idx, dlc in enumerate(dlcs):
            color = colors[dlc_idx]
            for case_idx, data in enumerate(case_data.values()):
                values = data.isel(sensor_name=sensor_id).sel(m=m_val)
                values = values.where(values.dlc.astype(str) == dlc, drop=True)
                if not values.filename.size:
                    continue
                ax.plot(values.wsp.values + (-offset if case_idx == 0 else offset), values.values,
                        linestyle="", marker="o", color=color,
                        markerfacecolor=color if case_idx == 0 else "none", markeredgecolor=color,
                        alpha=0.6 if case_idx == 0 else 1)
        handles = [Line2D([], [], linestyle="", marker="o", color=colors[i],
                          alpha=0.6, label=f"DLC {dlc}") for i, dlc in enumerate(dlcs)]
        handles += [Line2D([], [], linestyle="", marker="o", color="black",
                           markerfacecolor="black" if i == 0 else "none",
                           alpha=0.6 if i == 0 else 1, label=case_name)
                    for i, case_name in enumerate(case_data)]
        title = (f"{component} {sensor.sensor_name.values}" if component is not None
                 else str(sensor.sensor_name.values))
        ax.set(xlabel="Wind Speed [m/s]", ylabel=f"Short-term DEL [{sensor.sensor_unit.values}]",
               title=title)
        ax.grid(True)
        if handles:
            ax.legend(handles=handles, fontsize=10, loc='upper center',
                      bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(handles)))
        save_path = None
        if save_dir is not None:
            name = str(title).replace(' ', '_').replace(':', '').replace('/', '_')
            save_path = save_dir / f"{name}_equivalent_all_DLCs.png"
        if _ax is None:
            finish_subplot_grid(fig, axes, 1, save_path=save_path, show=show)

class EquivalentLoadsSection(ReportSection):
    """Generate lifetime and short-term equivalent-load report outputs."""
    key = "equivalent"
    short_term_dataset_key = "equivalent"
    precomputed_dataset_key = "dlb_equivalent"
    damage_dataset_key = "damage"
    dataset_keys = (
        short_term_dataset_key,
        precomputed_dataset_key,
        damage_dataset_key,
    )
    latex_title = "Equivalent Loads"
    latex_table_subdirectory = "latex_tables/eq_load"
    latex_figure_subdirectory = "figures/equivalent"

    def render_latex_figures(self, figure_folder, relative_to=None):
        """Group equivalent-load figures by sensor and comparison output."""
        return include_equivalent_png_files(figure_folder, relative_to)

    def is_available(self):
        """Return whether any equivalent-load input is available."""
        reference_data = self.report.case_data[self.report.reference_case]
        return any(dataset_key in reference_data for dataset_key in self.dataset_keys)

    @staticmethod
    def dlb_equivalent_loads_to_latex(
        equivalent_loads, sensor_input, m_values, component="", special_name=None,
        output_path=None, float_format="%.3e", caption="DLB Custom Sensor Ranking",
        label="tab:dlb_custom",
    ):
        """Render selected lifetime equivalent loads as a LaTeX table."""
        if isinstance(equivalent_loads, dict):
            case_datasets, reference_loads = equivalent_loads, next(iter(equivalent_loads.values()))
        else:
            case_datasets, reference_loads = {None: equivalent_loads}, equivalent_loads
        if len(sensor_input) != len(m_values):
            raise ValueError("selected_sensors and m_values must have same length")
        if special_name is not None and len(special_name) != len(sensor_input):
            raise ValueError("special_name must match length of selected_sensors")

        rows = []
        for position, (index, m_value) in enumerate(zip(sensor_input, m_values)):
            original_name = str(reference_loads.sensor_name.values[index])
            sensor_name = special_name[position] if special_name is not None else original_name
            for case_name, case_loads in case_datasets.items():
                row = {
                    "Sensor": latex_escape(sensor_name if special_name else component + sensor_name),
                    "m": m_value,
                    "Value": case_loads.isel(sensor_name=index).sel(m=m_value).item(),
                    "Unit": latex_escape(reference_loads.sensor_unit.values[index]),
                    "Description": latex_escape(reference_loads.sensor_description.values[index]),
                }
                if special_name:
                    row["Force"] = latex_escape(detect_force(original_name))
                if case_name is not None:
                    row["Case"] = latex_escape(case_name)
                rows.append(row)

        dataframe = pd.DataFrame(rows)
        dataframe = dataframe.sort_values(
            [column for column in ["Sensor", "m", "Case", "Value"] if column in dataframe.columns]
        ).reset_index(drop=True)
        counts, multirow, previous = dataframe["Sensor"].value_counts().to_dict(), [], None
        for sensor in dataframe["Sensor"]:
            multirow.append(f"\\multirow{{{counts[sensor]}}}{{*}}{{{sensor}}}" if sensor != previous else "")
            previous = sensor
        dataframe["Sensor"] = multirow
        columns = ["Sensor", "Force"] if special_name else ["Sensor"]
        if "Case" in dataframe:
            columns.append("Case")
        dataframe = dataframe[columns + ["m", "Value", "Unit", "Description"]]
        latex = fit_table_latex_to_page(dataframe.to_latex(
            index=False, float_format=float_format, longtable=False, escape=False,
            caption=caption, label=label, column_format="l" * len(dataframe.columns),
        ))
        if output_path:
            write_text_file(output_path, latex)
        return dataframe

    def generate(self, component_name, component):
        """Generate equivalent-load tables and figures for one component."""
        component_path = self.component_path(component_name)
        base_path = self.report.output_dir / component_path
        data = self.report.case_data[self.report.reference_case]
        aggregate = data.get(self.precomputed_dataset_key)
        aggregate_cases = {name: case_data[self.precomputed_dataset_key]
                           for name, case_data in self.report.case_data.items()
                           if self.precomputed_dataset_key in case_data}
        aggregate_ids = component.sensor_ids.get(self.precomputed_dataset_key, [])
        summary_dir = base_path / "figures" / "equivalent" / "summary"
        if len(self.report.case_data) == 1:
            self.clear_matching_files(summary_dir, '*DEL_summary.png')
        if aggregate is not None and aggregate_ids:
            m_values = normalize_m_values(component.fatigue_m, aggregate_ids)
            values = aggregate_cases if len(aggregate_cases) > 1 else aggregate
            self.dlb_equivalent_loads_to_latex(
                values, sensor_input=aggregate_ids, m_values=m_values,
                component=f"{component_name} ", caption=f"Lifetime DEL for {component_name}",
                label=f"tab:Equivalent_loads_{component_path}",
                output_path=str(base_path / "latex_tables" / "eq_load" / f"{component_path}.tex"),
            )
            if len(self.report.case_data) > 1:
                plot_dlb_equivalent_bar(
                    values, sensor_input=aggregate_ids, m_value=m_values, component=component_name,
                    save_dir=str(summary_dir), show=False,
                )

        self.clear_matching_files(summary_dir.parent / 'appendix_wind_speed', '*wind_speed_damage_*.png')
        for stale_pattern in ("*_damage_contribution_m*.png", "*_wind_speed_damage_*.png", "*fatigue_damage_summary*.png", "*fatigue_damage_comparison*.png"):
            self.clear_matching_files(summary_dir, stale_pattern)
        if self.damage_dataset_key in data:
            damage_ids = component.sensor_ids.get(self.damage_dataset_key, [])
            if damage_ids:
                damage_cases = {
                    case_name: case_data[self.damage_dataset_key]
                    for case_name, case_data in self.report.case_data.items()
                }
                damage_values = damage_cases if len(damage_cases) > 1 else data[self.damage_dataset_key]
                damage_plot = (
                    plot_fatigue_summary_damage_cases
                    if len(damage_cases) > 1 else plot_fatigue_summary_damage
                )
                damage_plot(
                    damage_values, sensor_input=damage_ids,
                    m_values=normalize_m_values(component.fatigue_m, damage_ids),
                    fatigue_dlcs=self.selected_fatigue_dlcs(), component=component_name,
                    save_dir=summary_dir, show=False,
                )

        if self.short_term_dataset_key not in data:
            print(
                f"WARNING: Skipping short-term equivalent-load plots for "
                f"'{component_name}': no raw 'equivalent' dataset was loaded. "
                "Precomputed DEL tables, summary plots, and damage figures for "
                "supplied datasets will still be generated."
            )
            return

        sensor_ids = component.sensor_ids.get(self.short_term_dataset_key, [])
        m_values = normalize_m_values(component.fatigue_m, sensor_ids)
        equivalent_cases = {
            case_name: case_data[self.short_term_dataset_key]
            for case_name, case_data in self.report.case_data.items()
        }
        equivalent_dir = base_path / 'figures' / 'equivalent'
        for sensor_id in sensor_ids:
            name = str(data[self.short_term_dataset_key].sensor_name.values[sensor_id])
            slug = name.strip().lower().replace(' ', '_').replace(':', '')
            self.clear_matching_files(equivalent_dir / f'{component_path}_{slug}', '*.png')
            self.clear_matching_files(equivalent_dir / 'comparison' / f'{component_path}_{slug}', '*.png')
        figure_dir = equivalent_dir / 'grouped'
        self.clear_matching_files(figure_dir, '*.png')
        figure_dir.mkdir(parents=True, exist_ok=True)
        values = data[self.short_term_dataset_key] if len(equivalent_cases) == 1 else equivalent_cases
        plot_function = plot_dlb_equivalent if len(equivalent_cases) == 1 else plot_dlb_equivalent_cases
        for group_index, group in enumerate(group_load_sensors(data[self.short_term_dataset_key], sensor_ids), 1):
            fig, axes = plt.subplots(len(group), 1, figsize=(8, 3.3 * len(group)), squeeze=False)
            handles = labels = None
            for ax, (local_idx, sensor_id) in zip(axes.ravel(), group):
                plot_function(values, sensor_input=[sensor_id], m_value=[m_values[local_idx]],
                              component=component_name, _ax=ax)
                legend = ax.get_legend()
                if legend is not None:
                    if handles is None:
                        handles = legend.legend_handles
                        labels = [text.get_text() for text in legend.get_texts()]
                    legend.remove()
            if handles:
                fig.legend(handles, labels, loc='lower center', ncol=min(4, len(handles)), fontsize=9)
            fig.tight_layout(rect=(0, min(0.25, 0.04 + 0.025 * ((len(handles or []) + 3) // 4)), 1, 1))
            finish_figure(fig, save_path=figure_dir / f'{component_path}_short_term_DEL_{group_index}.png',
                          show=False, close_all=True)